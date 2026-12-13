import glob
import numpy as np
import matplotlib.pyplot as plt
import re

from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

from skimage import exposure

from scripts_.load_vk_data import parse_vk6_file
from scripts_.load_vk_data import parse_vk4_file, parse_vk4_file_stitched_tile
from scripts_.plot_vk_data import plot_height_data, plot_reflected_light
from scripts_.tilt_correction import baseplane_filter
from scripts_.tilt_correction import fit_least_squares_plane
from scripts_.feature_enhancement import feature_enhancement_proceedings, feature_enhancement_1, gaussian_filter_height




def histogram_equalize(image):
    """
    Apply histogram equalization to a single tile.
    NaN values are preserved.
    """

    image = np.asarray(image, dtype=float)

    valid = np.isfinite(image)

    equalized_image = np.full(
        image.shape,
        np.nan,
        dtype=float
    )

    if np.any(valid):
        equalized_image[valid] = exposure.equalize_hist(
            image[valid]
        )

    return equalized_image







def plot_hist_equalized_image_stitched(
    file_name,
    mode,
    overlap_x_um=None,
    overlap_y_um=None,
    vmin=None,
    vmax=None,
    hist_equalize=False,
    X_range=None,
    Y_range=None,
    plot=True,
    colormap='gray'
):
    """
    Load, optionally histogram-equalize and stitch VK4/VK6 tiles.

    Parameters
    ----------
    file_name : str or Path
        Path or glob pattern for VK4/VK6 files.

    mode : str
        'orig', 'optical', 'tilt_corr' or 'feat_enhanced'

    overlap_x_um : float, optional
        Overlap between tiles in x direction in micrometers.

    overlap_y_um : float, optional
        Overlap between tiles in y direction in micrometers.

    vmin, vmax : float, optional
        Color limits for plotting.

    hist_equalize : bool
        Apply histogram equalization individually to each tile.

    X_range : tuple, optional
        Range of X tiles, e.g. (1, 3).

    Y_range : tuple, optional
        Range of Y tiles, e.g. (1, 2).

    plot : bool
        True: Plot image and return axis.
        False: Return stitched NumPy array.

    colormap : str
        Colormap used for plotting.

    Returns
    -------
    ax : matplotlib axis, if plot=True
    big : ndarray, if plot=False
    """

    if mode not in [
        'orig',
        'optical',
        'tilt_corr',
        'feat_enhanced'
    ]:
        raise ValueError('Invalid mode.')

    if hist_equalize and (vmin is not None or vmax is not None):
        raise ValueError(
            "vmin and vmax are not used with histogram equalization."
        )

    if mode == 'optical' and (vmin is not None or vmax is not None):
        raise ValueError(
            "vmin and vmax are not supported for optical images."
        )

    files = [
        Path(f) for f in glob.glob(str(file_name))
    ]

    if not files:
        raise FileNotFoundError(
            f"No VK4/VK6 files found: {file_name}"
        )

    tiles = {}
    calibration = None

    for f in files:

        m = re.search(r"_Y(\d+)_X(\d+)", f.name)

        if not m:
            continue

        y = int(m.group(1))
        x = int(m.group(2))

        # Select requested tiles
        if X_range is not None:
            if not (X_range[0] <= x <= X_range[1]):
                continue

        if Y_range is not None:
            if not (Y_range[0] <= y <= Y_range[1]):
                continue

        # Load VK4/VK6
        if f.suffix.lower() == '.vk6':

            data_vk6 = parse_vk6_file(f)
            data_vk4 = parse_vk4_file(data_vk6['Vk4File'])

        elif f.suffix.lower() == '.vk4':

            with open(f, 'rb') as vk4_file:
                data_vk4 = parse_vk4_file(vk4_file)

        else:
            raise ValueError(
                f"Unsupported file format: {f.suffix}"
            )

        conditions = data_vk4['measurement_conditions']

        calibration_x = conditions['x_length_per_pixel']
        calibration_y = conditions['y_length_per_pixel']

        current_calibration = [
            calibration_x,
            calibration_y
        ]

        if calibration is None:
            calibration = current_calibration

        elif not np.allclose(calibration, current_calibration):
            raise ValueError(
                f"Calibration mismatch in tile {f.name}."
            )

        magnification = conditions['lens_magnification']

        overlap_dict = {
            100: (150, 120),
            200: (80, 60),
            500: (35, 25),
            1500: (8, 5)
        }

        if overlap_x_um is None or overlap_y_um is None:

            if magnification not in overlap_dict:
                raise ValueError(
                    f"Unsupported lens magnification: {magnification}"
                )

            default_x_um, default_y_um = overlap_dict[magnification]

            if overlap_x_um is None:
                overlap_x_um = default_x_um

            if overlap_y_um is None:
                overlap_y_um = default_y_um

        # Calibration in nm/pixel
        calibration_x_um = calibration_x / 1000
        calibration_y_um = calibration_y / 1000

        overlap_x_px = int(round(
            overlap_x_um / calibration_x_um
        ))

        overlap_y_px = int(round(
            overlap_y_um / calibration_y_um
        ))

        # Load image data
        if mode == 'orig':

            img = data_vk4['img_height_data']

            h = img['height']
            w = img['width']

            tile = np.asarray(
                img['data'],
                dtype=float
            ).reshape(h, w)

        elif mode == 'optical':

            img = data_vk4['img_light_data']

            h = img['height']
            w = img['width']

            tile = np.asarray(
                img['data'],
                dtype=float
            ).reshape(h, w)

        elif mode == 'tilt_corr':

            data_vk4_tilt_corr = baseplane_filter(
                data_vk4,
                100
            )

            img = data_vk4_tilt_corr['img_height_data']

            h = img['height']
            w = img['width']

            data = np.asarray(
                data_vk4_tilt_corr['baseplane_subtracted'],
                dtype=float
            )

            if data.size != h * w:
                raise ValueError(
                    f"Tile Y{y}_X{x}: baseplane_subtracted "
                    f"contains {data.size} values, expected {h*w}."
                )

            tile = data.reshape(h, w)

        elif mode == 'feat_enhanced':

            data_vk4_tilt_corr = baseplane_filter(
                data_vk4,
                100
            )

            data_vk4_feat_enhanced = feature_enhancement_1(
                data_vk4_tilt_corr
            )

            img = data_vk4_feat_enhanced['img_height_data']

            h = img['height']
            w = img['width']

            data = np.asarray(
                data_vk4_feat_enhanced['feature_enhanced'],
                dtype=float
            )

            if data.size != h * w:
                raise ValueError(
                    f"Tile Y{y}_X{x}: feature_enhanced "
                    f"contains {data.size} values, expected {h*w}."
                )

            tile = data.reshape(h, w)

        if tile.size == 0:
            raise ValueError(
                f"Tile Y{y}_X{x} is empty."
            )

        # Validate overlap
        if overlap_x_px < 0 or overlap_y_px < 0:
            raise ValueError("Negative overlap.")

        if overlap_x_px >= w or overlap_y_px >= h:
            raise ValueError(
                f"Overlap too large for tile Y{y}_X{x}."
            )

        # Histogram equalization BEFORE stitching
        if hist_equalize:
            tile = histogram_equalize(tile)

        # Crop overlap at bottom and right edges
        tile = tile[
            :h - overlap_y_px,
            :w - overlap_x_px
        ]

        if tile.size == 0:
            raise ValueError(
                f"Tile Y{y}_X{x} became empty after cropping."
            )

        tiles[(y, x)] = tile

    if not tiles:
        raise ValueError(
            "No tiles found in the selected X/Y range."
        )

    # Determine tile grid
    ys = [y for y, x in tiles]
    xs = [x for y, x in tiles]

    min_y = min(ys)
    max_y = max(ys)

    min_x = min(xs)
    max_x = max(xs)

    tile_h, tile_w = next(iter(tiles.values())).shape

    # Check tile dimensions
    for (y, x), tile in tiles.items():

        if tile.shape != (tile_h, tile_w):
            raise ValueError(
                f"Tile Y{y}_X{x} has shape {tile.shape}, "
                f"expected {(tile_h, tile_w)}."
            )

    # Create stitched image
    big_h = (max_y - min_y + 1) * tile_h
    big_w = (max_x - min_x + 1) * tile_w

    big = np.full(
        (big_h, big_w),
        np.nan,
        dtype=float
    )

    # Stitch tiles
    for (y, x), tile in tiles.items():

        y0 = (y - min_y) * tile_h
        x0 = (x - min_x) * tile_w

        big[
            y0:y0 + tile_h,
            x0:x0 + tile_w
        ] = tile

    if not np.any(np.isfinite(big)):
        raise ValueError(
            "Stitched image contains no finite values."
        )

    height_px, width_px = big.shape

    # Return array without plotting
    if not plot:
        return big

    # Plot histogram-equalized image
    if hist_equalize:

        fig, ax = plt.subplots(figsize=(10, 8))

        extent = [
            0,
            width_px * calibration_x_um,
            height_px * calibration_y_um,
            0
        ]

        ax.imshow(
            big,
            cmap=colormap,
            vmin=0,
            vmax=1,
            extent=extent,
            interpolation='nearest',
            aspect='equal'
        )

        ax.set_xlabel('X (µm)')
        ax.set_ylabel('Y (µm)')
        ax.set_title('Histogram equalized stitched image')

    # Plot optical image
    elif mode == 'optical':

        ax = plot_reflected_light(
            big,
            width_px,
            height_px,
            calibration=calibration,
            colormap=colormap,
            scale='absolute'
        )

    # Plot height image
    else:

        ax = plot_height_data(
            big,
            width_px,
            height_px,
            calibration=calibration,
            scale='absolute',
            vmin=vmin,
            vmax=vmax
        )

    return ax








def histogram_equalize_image(image):
    """
    Histogram equalization of a single image.

    Parameters
    ----------
    image : ndarray
        Height image of a single tile.

    Returns
    -------
    equalized_image : ndarray
        Histogram-equalized image with values between 0 and 1.
    """

    image = np.asarray(image, dtype=float)

    valid = np.isfinite(image)

    equalized_image = np.full(
        image.shape,
        np.nan,
        dtype=float
    )

    if np.any(valid):
        equalized_image[valid] = exposure.equalize_hist(
            image[valid]
        )

    return equalized_image  




def hist_equalize1(img_array, data_type='original', vmin=None, vmax=None, colormap='gray'):
    '''
    Function for plotting a histogram equalized image.

    Parameters:
    img_array: dict, Dictionary containing VK4 data (e.g. data_1_vk4_tiltcorr)
    data_type: str, Type of height data to plot (e.g. 'baseplane_subtracted', 'gaussian_filtered')
    vmin: float, Minimum value for color scale (default: None)
    vmax: float, Maximum value for color scale (default: None)
    colormap: str, Colormap to use (default: 'gray')

    Returns:
    ax: matplotlib axis object
    '''
    # Extrahieren der Bilddaten basierend auf data_type
    if data_type == 'original':
        image = img_array['img_height_data']['data']
    elif data_type == 'baseplane':
        image = img_array['baseplane']
    elif data_type == 'baseplane_fit':
        image = img_array['baseplane_fit']
    elif data_type == 'baseplane_subtracted':
        image = img_array['baseplane_subtracted']
    elif data_type == 'gaussian_filtered':
        image = img_array['gaussian_filtered']
    elif data_type == 'feature_enhanced':
        image = img_array['feature_enhanced']
    else:
        raise ValueError('data_type must be one of: "original", "baseplane", "baseplane_fit", "baseplane_subtracted", "gaussian_filtered", "feature_enhanced"')

    # Normalisierung auf Wertebereich 0 bis 1
    image_normalized = exposure.rescale_intensity(
        image,
        in_range='image',
        out_range=(0, 1)
    )

    # Globale Histogramm-Equalisierung
    hist_equalized = exposure.equalize_hist(image_normalized)

    # Bildgrößen und Kalibrierung
    img_height = img_array['img_height_data']['height']
    img_width = img_array['img_height_data']['width']
    calibration_x = img_array['measurement_conditions']['x_length_per_pixel'] * 1e-6  # µm/Pixel
    calibration_y = img_array['measurement_conditions']['y_length_per_pixel'] * 1e-6  # µm/Pixel

    # Figure erstellen
    fig, ax = plt.subplots(figsize=(8, 8))

    # Umrechnung der Höhenwerte in sinnvolle Einheiten (nm/µm)
    if np.nanmax(np.abs(hist_equalized)) <= 1:
        hist_equalized = hist_equalized * 1e3
        cbar_label = 'Height (nm)'
    else:
        cbar_label = 'Height (µm)' if np.nanmax(np.abs(hist_equalized)) < 1000 else 'Height (nm)'

    # Color Scale Limits setzen
    if vmin is None:
        vmin = np.nanmin(hist_equalized)
    if vmax is None:
        vmax = np.nanmax(hist_equalized)
    if vmin >= vmax:
        return ax