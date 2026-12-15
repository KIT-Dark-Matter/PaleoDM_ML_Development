import glob
import re
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from skimage import exposure
from skimage.filters import median, threshold_local
from skimage.morphology import disk
from skimage.measure import label, regionprops, find_contours

from scripts_.load_vk_data import parse_vk6_file, parse_vk4_file
from scripts_.tilt_correction import baseplane_filter
from scripts_.feature_enhancement import feature_enhancement_1




def load_vk_tile(file_path):
    file_path = Path(file_path)

    if file_path.suffix.lower() == '.vk6':
        data_vk6 = parse_vk6_file(file_path)
        data_vk4 = parse_vk4_file(data_vk6['Vk4File'])

    elif file_path.suffix.lower() == '.vk4':
        with open(file_path, 'rb') as f:
            data_vk4 = parse_vk4_file(f)

    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    conditions = data_vk4['measurement_conditions']

    # Rohkalibrierung wie in plot_stitched_height_image_from_vk
    calibration_x = float(conditions['x_length_per_pixel'])
    calibration_y = float(conditions['y_length_per_pixel'])

    magnification = conditions['lens_magnification']

    return (
        data_vk4,
        calibration_x,
        calibration_y,
        magnification
    )





def get_tile_image(data_vk4, mode):

    if mode == 'orig':
        img = data_vk4['img_height_data']

        tile = np.asarray(
            img['data'],
            dtype=float
        ).reshape(img['height'], img['width'])

    elif mode == 'optical':
        img = data_vk4['img_light_data']

        tile = np.asarray(
            img['data'],
            dtype=float
        ).reshape(img['height'], img['width'])

    elif mode == 'tilt_corr':
        data_vk4 = baseplane_filter(data_vk4, 100)

        img = data_vk4['img_height_data']

        data = np.asarray(
            data_vk4['baseplane_subtracted'],
            dtype=float
        )

        if data.size != img['height'] * img['width']:
            raise ValueError("Invalid baseplane_subtracted dimensions.")

        tile = data.reshape(img['height'], img['width'])

    elif mode == 'feat_enhanced':
        data_vk4 = baseplane_filter(data_vk4, 100)
        data_vk4 = feature_enhancement_1(data_vk4)

        img = data_vk4['img_height_data']

        data = np.asarray(
            data_vk4['feature_enhanced'],
            dtype=float
        )

        if data.size != img['height'] * img['width']:
            raise ValueError("Invalid feature_enhanced dimensions.")

        tile = data.reshape(img['height'], img['width'])

    else:
        raise ValueError(
            "mode must be 'orig', 'optical', 'tilt_corr' or 'feat_enhanced'"
        )

    if tile.ndim != 2 or tile.size == 0:
        raise ValueError("Invalid tile image.")

    return tile





def histogram_equalize(image):

    image = np.asarray(image, dtype=float)

    valid = np.isfinite(image)

    result = np.full(
        image.shape,
        np.nan,
        dtype=float
    )

    if np.any(valid):
        result[valid] = exposure.equalize_hist(
            image[valid]
        )

    return result





def stitch_tiles(
    file_name,
    mode='tilt_corr',
    overlap_x_um=None,
    overlap_y_um=None,
    X_range=None,
    Y_range=None,
    hist_equalize=False,
    mask_function=None
):

    files = sorted(
        Path(f) for f in glob.glob(str(file_name))
    )

    if not files:
        raise FileNotFoundError(
            f"No files found: {file_name}"
        )

    overlap_dict = {
        100: (150, 120),
        200: (80, 60),
        500: (35, 25),
        1500: (8, 5)
    }

    tiles = {}
    masks = {}

    calibration = None
    magnification = None

    for f in files:

        m = re.search(r'_Y(\d+)_X(\d+)', f.name)

        if m is None:
            continue

        y = int(m.group(1))
        x = int(m.group(2))

        if X_range is not None and not X_range[0] <= x <= X_range[1]:
            continue

        if Y_range is not None and not Y_range[0] <= y <= Y_range[1]:
            continue

        data_vk4, calibration_x, calibration_y, mag = load_vk_tile(f)

        current_calibration = (
            calibration_x,
            calibration_y
        )

        if calibration is None:
            calibration = current_calibration
            magnification = mag

        elif not np.allclose(calibration, current_calibration):
            raise ValueError(
                f"Calibration mismatch in tile {f.name}"
            )

        if overlap_x_um is None or overlap_y_um is None:

            if magnification not in overlap_dict:
                raise ValueError(
                    f"Unknown overlap for magnification {magnification}. "
                    "Please specify overlap_x_um and overlap_y_um."
                )

            default_x, default_y = overlap_dict[magnification]

            if overlap_x_um is None:
                overlap_x_um = default_x

            if overlap_y_um is None:
                overlap_y_um = default_y

        # Rohkalibrierung in nm/Pixel
        # Umrechnung für Overlap-Berechnung in µm/Pixel
        calibration_x_um = calibration_x / 1000.0
        calibration_y_um = calibration_y / 1000.0

        overlap_x_px = int(round(
            overlap_x_um / calibration_x_um
        ))

        overlap_y_px = int(round(
            overlap_y_um / calibration_y_um
        ))

        tile = get_tile_image(
            data_vk4,
            mode
        )

        # Equalisierung pro Tile, vor dem Stitching
        if hist_equalize:
            tile = histogram_equalize(tile)

        h, w = tile.shape

        if overlap_x_px < 0 or overlap_y_px < 0:
            raise ValueError("Overlap cannot be negative.")

        if overlap_x_px >= w or overlap_y_px >= h:
            raise ValueError(
                f"Overlap too large for tile {f.name}: "
                f"{overlap_x_px} x {overlap_y_px} px, "
                f"tile size {w} x {h} px."
            )

        # Maske auf dem vollständigen Tile erstellen
        if mask_function is not None:

            mask = mask_function(
                tile,
                calibration_x_um,
                calibration_y_um
            )

            if mask.shape != tile.shape:
                raise ValueError(
                    f"Mask shape {mask.shape} differs from tile shape {tile.shape}"
                )

            masks[(y, x)] = mask[
                :h - overlap_y_px,
                :w - overlap_x_px
            ]

        # Image crop
        tile = tile[
            :h - overlap_y_px,
            :w - overlap_x_px
        ]

        tiles[(y, x)] = tile

    if not tiles:
        raise ValueError(
            "No tiles found in selected X/Y range."
        )

    tile_h, tile_w = next(iter(tiles.values())).shape

    for (y, x), tile in tiles.items():

        if tile.shape != (tile_h, tile_w):
            raise ValueError(
                f"Tile Y{y}_X{x} has shape {tile.shape}, "
                f"expected {(tile_h, tile_w)}."
            )

    min_y = min(y for y, x in tiles)
    max_y = max(y for y, x in tiles)

    min_x = min(x for y, x in tiles)
    max_x = max(x for y, x in tiles)

    big_h = (max_y - min_y + 1) * tile_h
    big_w = (max_x - min_x + 1) * tile_w

    big = np.full(
        (big_h, big_w),
        np.nan,
        dtype=float
    )

    big_mask = (
        np.zeros((big_h, big_w), dtype=bool)
        if mask_function is not None
        else None
    )

    for (y, x), tile in tiles.items():

        y0 = (y - min_y) * tile_h
        x0 = (x - min_x) * tile_w

        big[
            y0:y0 + tile_h,
            x0:x0 + tile_w
        ] = tile

        if mask_function is not None:

            mask = masks[(y, x)]

            big_mask[
                y0:y0 + tile_h,
                x0:x0 + tile_w
            ] = mask

    if big.size == 0:
        raise ValueError("Stitched image is empty.")

    if not np.any(np.isfinite(big)):
        raise ValueError("Stitched image contains no finite values.")

    return big, calibration, big_mask





def plot_hist_equalized_image_stitched(
    file_name,
    mode='tilt_corr',
    overlap_x_um=None,
    overlap_y_um=None,
    X_range=None,
    Y_range=None,
    hist_equalize=True,
    plot=True,
    colormap='gray',
    figsize=(12, 8)
):
    """
    Stitch VK4/VK6 tiles and plot the histogram-equalized image.

    Parameters
    ----------
    file_name : str or Path
        Path or glob pattern for VK4/VK6 files.

    mode : str
        'orig', 'optical', 'tilt_corr' or 'feat_enhanced'.

    overlap_x_um, overlap_y_um : float
        Overlap between tiles in micrometers.

    X_range, Y_range : tuple, optional
        Inclusive tile index ranges.

    hist_equalize : bool
        Apply histogram equalization to each tile before stitching.

    plot : bool
        If True, display the stitched image.

    colormap : str
        Matplotlib colormap.

    figsize : tuple
        Figure size.

    Returns
    -------
    ax : matplotlib axis or None
        Plot axis, if plot=True.

    big : ndarray
        Stitched image.

    calibration : list
        Original calibration values.
    """

    # Stitch tiles
    big, calibration, _ = stitch_tiles(
        file_name,
        mode=mode,
        overlap_x_um=overlap_x_um,
        overlap_y_um=overlap_y_um,
        X_range=X_range,
        Y_range=Y_range,
        hist_equalize=hist_equalize
    )

    # Calibration
    calibration_x_um = calibration[0] * 1e-6
    calibration_y_um = calibration[1] * 1e-6

    height_px, width_px = big.shape

    width_um = width_px * calibration_x_um
    height_um = height_px * calibration_y_um

    if not plot:
        return None, big, calibration

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    ax.imshow(
        big,
        cmap=colormap,
        origin='upper',
        extent=[
            0,
            width_um,
            0,
            height_um
        ],
        aspect='equal'
    )

    ax.set_xlabel('X [µm]')
    ax.set_ylabel('Y [µm]')

    ax.set_xlim(0, width_um)
    ax.set_ylim(0, height_um)

    ax.set_title(
        'Histogram Equalized Stitched Image'
    )

    plt.tight_layout()

    return ax, big, calibration





def measure_label_and_regionprops_stitched(
    file_pattern,
    overlap_x_um,
    overlap_y_um,
    X_range=None,
    Y_range=None,
    threshold=0.2,
    min_area_um2=1.0,
    max_area_um2=10.0,
    max_aspect_ratio=5.5,
    max_eccentricity=0.9,
    median_radius=1,
    figsize=(12, 8)
):
    """
    Detects etch pits in a stitched, tilt-corrected and
    histogram-equalized height image.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Plot with detected etch pits.
    filtered_mask : ndarray
        Binary mask containing the detected etch pits.
    labels_filtered : ndarray
        Label image of the filtered etch pits.
    """

    # --------------------------------------------------
    # 1. Load single VK6 file or stitch multiple tiles
    # --------------------------------------------------

    file_path = Path(file_pattern)

    if file_path.is_file() and file_path.suffix.lower() == ".vk6":

        print("Loading single VK6 file...")

        vk6_data = parse_vk6_file(file_path)
        vk4_data = parse_vk4_file(vk6_data['Vk4File'])

        # Tilt correction
        vk4_data = baseplane_filter(vk4_data, percentage=90)

        # Original tilt-corrected height image in µm
        image_tiltcorr = vk4_data['baseplane_subtracted']

        # Calibration
        conditions = vk4_data['measurement_conditions']

        calibration_x_um = conditions['x_length_per_pixel'] * 1e-6
        calibration_y_um = conditions['y_length_per_pixel'] * 1e-6

        pixel_area_um2 = calibration_x_um * calibration_y_um

        # Histogram equalization
        valid_pixels = np.isfinite(image_tiltcorr)

        image_equalized = np.full(
            image_tiltcorr.shape,
            np.nan,
            dtype=float
        )

        image_equalized[valid_pixels] = exposure.equalize_hist(
            image_tiltcorr[valid_pixels]
        )

    else:

        print("Stitching tiles...")

        # Tilt-corrected image (original height values)
        image_tiltcorr, calibration, _ = stitch_tiles(
            file_pattern,
            mode='tilt_corr',
            overlap_x_um=overlap_x_um,
            overlap_y_um=overlap_y_um,
            X_range=X_range,
            Y_range=Y_range,
            hist_equalize=False
        )

        # Histogram-equalized image for detection
        image_equalized, _, _ = stitch_tiles(
            file_pattern,
            mode='tilt_corr',
            overlap_x_um=overlap_x_um,
            overlap_y_um=overlap_y_um,
            X_range=X_range,
            Y_range=Y_range,
            hist_equalize=True
        )

        # Calibration
        calibration_x_um = calibration[0] * 1e-6
        calibration_y_um = calibration[1] * 1e-6

        pixel_area_um2 = calibration_x_um * calibration_y_um

    # --------------------------------------------------
    # 2. Median filtering
    # --------------------------------------------------

    image_filtered = median(
        image_equalized,
        footprint=disk(median_radius)
    )

    # --------------------------------------------------
    # 4. Thresholding
    # --------------------------------------------------

    valid_pixels = np.isfinite(image_filtered)

    mask = np.zeros(image_equalized.shape, dtype=bool)
    mask[valid_pixels] = image_filtered[valid_pixels] < threshold

    # --------------------------------------------------
    # 5. Connected component labeling
    # --------------------------------------------------

    labels = label(mask, connectivity=2)
    regions = regionprops(labels)

    # --------------------------------------------------
    # 6. Filter objects by area, aspect ratio and eccentricity
    # --------------------------------------------------

    filtered_mask = np.zeros_like(mask, dtype=bool)

    for region in regions:

        # Area in µm²
        area_um2 = region.area * pixel_area_um2

        # Bounding box dimensions in pixels
        minr, minc, maxr, maxc = region.bbox

        height_um = (maxr - minr) * calibration_y_um
        width_um = (maxc - minc) * calibration_x_um

        # Aspect ratio
        min_dimension = min(height_um, width_um)

        if min_dimension <= 0:
            continue

        aspect_ratio = max(height_um, width_um) / min_dimension

        # Eccentricity
        eccentricity = region.eccentricity

        # Apply filters
        if (
            min_area_um2 <= area_um2 <= max_area_um2
            and aspect_ratio <= max_aspect_ratio
            and eccentricity <= max_eccentricity
        ):
            filtered_mask[labels == region.label] = True

    # --------------------------------------------------
    # 7. Create final labels
    # --------------------------------------------------

    labels_filtered = label(filtered_mask, connectivity=2)

    number_of_pits = labels_filtered.max()

    # --------------------------------------------------
    # Plot image and numbered etch pits
    # --------------------------------------------------

    height_px, width_px = image_equalized.shape

    width_um = width_px * calibration_x_um
    height_um = height_px * calibration_y_um

    fig, ax = plt.subplots(figsize=figsize)

    # Only flip the background image to match contour orientation
    ax.imshow(
        np.flipud(image_equalized),
        cmap='gray',
        origin='lower',
        extent=[
            0,
            width_um,
            0,
            height_um
        ],
        aspect='equal'
    )

    # Plot contours and numbers
    regions_filtered = regionprops(labels_filtered)

    for region in regions_filtered:

        # Contour of this individual etch pit
        single_pit_mask = labels_filtered == region.label

        contours = find_contours(
            single_pit_mask.astype(float),
            level=0.5
        )

        for contour in contours:

            x = contour[:, 1] * calibration_x_um
            y = (height_px - contour[:, 0]) * calibration_y_um

            ax.plot(
                x,
                y,
                color='red',
                linewidth=0.8
            )

        # Centroid position
        centroid_y, centroid_x = region.centroid

        x_center = centroid_x * calibration_x_um
        y_center = (height_px - centroid_y) * calibration_y_um

        # Number each etch pit
        ax.text(
            x_center,
            y_center,
            str(region.label),
            color='yellow',
            fontsize=8,
            fontweight='bold',
            ha='center',
            va='center',
            bbox=dict(
                facecolor='black',
                alpha=0.6,
                edgecolor='none',
                pad=1
            )
        )

    ax.set_xlabel('X [µm]')
    ax.set_ylabel('Y [µm]')

    ax.set_xlim(0, width_um)
    ax.set_ylim(0, height_um)

    ax.set_title(
        f'Detected Etch Pits: {len(regions_filtered)}'
    )

    plt.tight_layout()

    print(f'Number of detected Etch Pits: {number_of_pits}')
    print(f'Pixel area: {pixel_area_um2:.6f} µm²')

    print("Final labels shape:", labels_filtered.shape)
    return ax, filtered_mask, labels_filtered, image_tiltcorr





def plot_etch_pit_profile(
    H,
    labels_filtered,
    calibration_x_um,
    pit_number=1,
    margin=10
):
    """
    Plot horizontal height profile through the minimum of a selected etch pit.

    Parameters
    ----------
    H : ndarray
        Tilt-corrected height image.

    labels_filtered : ndarray
        Label image returned by detect_etch_pits_stitched().

    calibration_x_um : float
        X calibration in µm/pixel.

    pit_number : int
        Number of the etch pit to analyze.

    margin : int
        Margin around the etch pit in pixels.

    Returns
    -------
    fig, ax, profile, x_um
    """

    # --------------------------------------------------
    # 1. Get selected etch pit
    # --------------------------------------------------

    regions = regionprops(labels_filtered)

    selected_region = next(
        (region for region in regions if region.label == pit_number),
        None
    )

    if selected_region is None:
        raise ValueError(
            f"Etch Pit {pit_number} not found. "
            f"Available labels: {[r.label for r in regions]}"
        )

    # --------------------------------------------------
    # 2. Bounding box
    # --------------------------------------------------

    minr, minc, maxr, maxc = selected_region.bbox

    r1 = max(0, minr - margin)
    c1 = max(0, minc - margin)

    r2 = min(H.shape[0], maxr + margin)
    c2 = min(H.shape[1], maxc + margin)

    roi = H[r1:r2, c1:c2]

    roi_mask = (
        labels_filtered[r1:r2, c1:c2]
        == selected_region.label
    )

    # --------------------------------------------------
    # 3. Find actual height minimum within etch pit
    # --------------------------------------------------

    pit_heights = np.where(
        roi_mask & np.isfinite(roi),
        roi,
        np.inf
    )

    if not np.any(np.isfinite(pit_heights)):
        raise ValueError(
            f"Etch Pit {pit_number} contains no valid height values."
        )

    min_position = np.unravel_index(
        np.argmin(pit_heights),
        pit_heights.shape
    )

    min_row, min_col = min_position

    # --------------------------------------------------
    # 4. Horizontal profile through minimum
    # --------------------------------------------------

    profile = roi[min_row, :]

    x_um = (
        np.arange(len(profile)) + c1 + 0.5
    ) * calibration_x_um

    min_x_um = x_um[min_col]
    min_height = profile[min_col]

    # --------------------------------------------------
    # 5. Plot
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        x_um,
        profile,
        color='blue',
        label='Height profile'
    )

    ax.scatter(
        min_x_um,
        min_height,
        color='red',
        label='Etch Pit Minimum',
        zorder=3
    )

    ax.set_xlabel('X (µm)')
    ax.set_ylabel('Height (µm)')

    ax.set_title(
        f'Cross-section through minimum - Etch Pit {pit_number}'
    )

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

    return fig, ax, profile, x_um