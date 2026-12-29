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





def measure_offset(
    file1,
    file2,
    direction='x',
    mode='orig',
    vmin=None,
    vmax=None
):
    """
    Measure overlap between two neighboring VK4/VK6 tiles.

    The overlap is calculated in micrometers (µm).

    Parameters
    ----------
    file1, file2 : str or Path
        Paths to neighboring VK4/VK6 files.

    direction : str
        'x' = horizontal neighbors
        'y' = vertical neighbors

    mode : str
        'orig', 'tilt_corr' or 'feat_enhanced'

    vmin, vmax : float, optional
        Limits for the height color scale.

    Returns
    -------
    overlap_um : float
        Estimated overlap in micrometers.
    """

    def load_tile(file_name):

        file_name = Path(file_name)

        if file_name.suffix.lower() == '.vk6':
            data_vk6 = parse_vk6_file(file_name)
            data_vk4 = parse_vk4_file(data_vk6['Vk4File'])

        elif file_name.suffix.lower() == '.vk4':
            with open(file_name, 'rb') as f:
                data_vk4 = parse_vk4_file(f)

        else:
            raise ValueError(
                f"Unsupported file format: {file_name.suffix}"
            )

        if mode == 'orig':
            img = data_vk4['img_height_data']
            data = img['data']

        elif mode == 'tilt_corr':
            data_vk4_corr = baseplane_filter(data_vk4, 100)
            img = data_vk4_corr['img_height_data']
            data = data_vk4_corr['baseplane_subtracted']

        elif mode == 'feat_enhanced':
            data_vk4_corr = baseplane_filter(data_vk4, 100)
            data_vk4_enhanced = feature_enhancement_1(
                data_vk4_corr
            )
            img = data_vk4_enhanced['img_height_data']
            data = data_vk4_enhanced['feature_enhanced']

        else:
            raise ValueError(
                "mode must be 'orig', 'tilt_corr' "
                "or 'feat_enhanced'"
            )

        h = img['height']
        w = img['width']

        tile = np.asarray(data, dtype=float)

        if tile.size != h * w:
            raise ValueError(
                f"Expected {h*w} values, got {tile.size}"
            )

        tile = tile.reshape(h, w)

        calibration = data_vk4['measurement_conditions']

        calibration_x = calibration['x_length_per_pixel']
        calibration_y = calibration['y_length_per_pixel']

        return tile, calibration_x, calibration_y

    # Load both tiles
    tile1, cal_x1, cal_y1 = load_tile(file1)
    tile2, cal_x2, cal_y2 = load_tile(file2)

    # Check calibration consistency
    if not np.isclose(cal_x1, cal_x2):
        raise ValueError("X calibration differs between tiles.")

    if not np.isclose(cal_y1, cal_y2):
        raise ValueError("Y calibration differs between tiles.")

    # Calibration is given in nm/pixel.
    calibration_x_um = cal_x1 / 1000
    calibration_y_um = cal_y1 / 1000

    # Display tiles
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(
        tile1,
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )
    axes[0].set_title(Path(file1).name)
    axes[0].set_xlabel('X [pixels]')
    axes[0].set_ylabel('Y [pixels]')

    axes[1].imshow(
        tile2,
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )
    axes[1].set_title(Path(file2).name)
    axes[1].set_xlabel('X [pixels]')
    axes[1].set_ylabel('Y [pixels]')

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(1)

    print("Click the feature in Tile 1.")

    point1 = fig.ginput(
        1,
        timeout=0,
        show_clicks=True
    )

    if len(point1) == 0:
        plt.close(fig)
        raise RuntimeError("No click registered in Tile 1.")

    print("Click the same feature in Tile 2.")

    point2 = fig.ginput(
        1,
        timeout=0,
        show_clicks=True
    )

    if len(point2) == 0:
        plt.close(fig)
        raise RuntimeError("No click registered in Tile 2.")

    plt.close(fig)

    x1, y1 = point1[0]
    x2, y2 = point2[0]

    if len(point1) != 1 or len(point2) != 1:
        plt.close(fig)
        raise RuntimeError(
            "Two points were not selected. "
            "Please click once in each tile."
        )

    x1, y1 = point1[0]
    x2, y2 = point2[0]

    
    # Calculate overlap and Y-offset

    if direction == 'x':

        if tile1.shape[0] != tile2.shape[0]:
            raise ValueError(
                "Tile heights differ. Check the selected tiles."
            )

        overlap_px = tile1.shape[1] - x1 + x2
        overlap_um = overlap_px * calibration_x_um

        # Y-offset between horizontal neighboring tiles
        offset_y_px = y2 - y1
        offset_y_um = offset_y_px * calibration_y_um

        print(f"Measured X-overlap: {overlap_px:.2f} pixels")
        print(f"Measured X-overlap: {overlap_um:.3f} µm")
        print(f"Y-offset: {offset_y_px:.2f} pixels")
        print(f"Y-offset: {offset_y_um:.3f} µm")

        return overlap_um, offset_y_um

    elif direction == 'y':

        if tile1.shape[1] != tile2.shape[1]:
            raise ValueError(
                "Tile widths differ. Check the selected tiles."
            )

        overlap_px = tile1.shape[0] - y1 + y2
        overlap_um = overlap_px * calibration_y_um

        # X-offset between vertical neighboring tiles
        offset_x_px = x2 - x1
        offset_x_um = offset_x_px * calibration_x_um

        print(f"Measured Y-overlap: {overlap_px:.2f} pixels")
        print(f"Measured Y-overlap: {overlap_um:.3f} µm")
        print(f"X-offset: {offset_x_px:.2f} pixels")
        print(f"X-offset: {offset_x_um:.3f} µm")

        return overlap_um, offset_x_um

    else:
        raise ValueError("direction must be 'x' or 'y'")






def measure_overlap(
    file1,
    file2,
    direction='x',
    mode='orig',
    vmin=None,
    vmax=None
):
    """
    Measure overlap between two neighboring VK4/VK6 tiles.

    The overlap is calculated in micrometers (µm).

    Parameters
    ----------
    file1, file2 : str or Path
        Paths to neighboring VK4/VK6 files.

    direction : str
        'x' = horizontal neighbors
        'y' = vertical neighbors

    mode : str
        'orig', 'tilt_corr' or 'feat_enhanced'

    vmin, vmax : float, optional
        Limits for the height color scale.

    Returns
    -------
    overlap_um : float
        Estimated overlap in micrometers.
    """

    def load_tile(file_name):

        file_name = Path(file_name)

        if file_name.suffix.lower() == '.vk6':
            data_vk6 = parse_vk6_file(file_name)
            data_vk4 = parse_vk4_file(data_vk6['Vk4File'])

        elif file_name.suffix.lower() == '.vk4':
            with open(file_name, 'rb') as f:
                data_vk4 = parse_vk4_file(f)

        else:
            raise ValueError(
                f"Unsupported file format: {file_name.suffix}"
            )

        if mode == 'orig':
            img = data_vk4['img_height_data']
            data = img['data']

        elif mode == 'tilt_corr':
            data_vk4_corr = baseplane_filter(data_vk4, 100)
            img = data_vk4_corr['img_height_data']
            data = data_vk4_corr['baseplane_subtracted']

        elif mode == 'feat_enhanced':
            data_vk4_corr = baseplane_filter(data_vk4, 100)
            data_vk4_enhanced = feature_enhancement_1(
                data_vk4_corr
            )
            img = data_vk4_enhanced['img_height_data']
            data = data_vk4_enhanced['feature_enhanced']

        else:
            raise ValueError(
                "mode must be 'orig', 'tilt_corr' "
                "or 'feat_enhanced'"
            )

        h = img['height']
        w = img['width']

        tile = np.asarray(data, dtype=float)

        if tile.size != h * w:
            raise ValueError(
                f"Expected {h*w} values, got {tile.size}"
            )

        tile = tile.reshape(h, w)

        calibration = data_vk4['measurement_conditions']

        calibration_x = calibration['x_length_per_pixel']
        calibration_y = calibration['y_length_per_pixel']

        return tile, calibration_x, calibration_y

    # Load both tiles
    tile1, cal_x1, cal_y1 = load_tile(file1)
    tile2, cal_x2, cal_y2 = load_tile(file2)

    # Check calibration consistency
    if not np.isclose(cal_x1, cal_x2):
        raise ValueError("X calibration differs between tiles.")

    if not np.isclose(cal_y1, cal_y2):
        raise ValueError("Y calibration differs between tiles.")

    # Calibration is given in nm/pixel.
    calibration_x_um = cal_x1 / 1000
    calibration_y_um = cal_y1 / 1000

    # Display tiles
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(
        tile1,
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )
    axes[0].set_title(Path(file1).name)
    axes[0].set_xlabel('X [pixels]')
    axes[0].set_ylabel('Y [pixels]')

    axes[1].imshow(
        tile2,
        cmap='viridis',
        vmin=vmin,
        vmax=vmax
    )
    axes[1].set_title(Path(file2).name)
    axes[1].set_xlabel('X [pixels]')
    axes[1].set_ylabel('Y [pixels]')

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(1)

    print("Click the feature in Tile 1.")

    point1 = fig.ginput(
        1,
        timeout=0,
        show_clicks=True
    )

    if len(point1) == 0:
        plt.close(fig)
        raise RuntimeError("No click registered in Tile 1.")

    print("Click the same feature in Tile 2.")

    point2 = fig.ginput(
        1,
        timeout=0,
        show_clicks=True
    )

    if len(point2) == 0:
        plt.close(fig)
        raise RuntimeError("No click registered in Tile 2.")

    plt.close(fig)

    x1, y1 = point1[0]
    x2, y2 = point2[0]

    if len(point1) != 1 or len(point2) != 1:
        plt.close(fig)
        raise RuntimeError(
            "Two points were not selected. "
            "Please click once in each tile."
        )

    x1, y1 = point1[0]
    x2, y2 = point2[0]

    # Calculate overlap in pixels
    if direction == 'x':

        if tile1.shape[0] != tile2.shape[0]:
            raise ValueError(
                "Tile heights differ. Check the selected tiles."
            )

        overlap_px = tile1.shape[1] - x1 + x2
        overlap_um = overlap_px * calibration_x_um

    elif direction == 'y':

        if tile1.shape[1] != tile2.shape[1]:
            raise ValueError(
                "Tile widths differ. Check the selected tiles."
            )

        overlap_px = tile1.shape[0] - y1 + y2
        overlap_um = overlap_px * calibration_y_um

    else:
        raise ValueError("direction must be 'x' or 'y'")

    print(f"Measured overlap: {overlap_px:.2f} pixels")
    print(f"Measured overlap: {overlap_um:.3f} µm")

    return overlap_um






def plot_stitched_height_image_from_vk(
    file_name,
    mode,
    overlap_x_um=None,
    overlap_y_um=None,
    vmin=None,
    vmax=None
):
    """
    Plot stitched VK4/VK6 image consisting of multiple tiles.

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

    vmin : float, optional
        Lower limit of the height color scale.

    vmax : float, optional
        Upper limit of the height color scale.

    Returns
    -------
    ax : matplotlib axis
        Axis object of the plotted image.
    """

    assert mode in [
        'orig',
        'optical',
        'tilt_corr',
        'feat_enhanced'
    ], 'Invalid mode'

    if mode == 'optical' and (vmin is not None or vmax is not None):
        raise ValueError(
            "vmin and vmax are only supported for height images, "
            "not for optical images."
        )

    files = glob.glob(str(file_name))
    files = [Path(f) for f in files]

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

        calibration_x = data_vk4[
            'measurement_conditions'
        ]['x_length_per_pixel']

        calibration_y = data_vk4[
            'measurement_conditions'
        ]['y_length_per_pixel']

        calibration = [
            calibration_x,
            calibration_y
        ]

        magnification = data_vk4[
            'measurement_conditions'
        ]['lens_magnification']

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

        # Calibration is given in nm/pixel.
        # Convert nm/pixel to µm/pixel.
        calibration_x_um = calibration_x / 1000
        calibration_y_um = calibration_y / 1000

        overlap_x_px = int(round(
            overlap_x_um / calibration_x_um
        ))

        overlap_y_px = int(round(
            overlap_y_um / calibration_y_um
        ))

        if mode == 'orig':
            img = data_vk4['img_height_data']
            h = img['height']
            w = img['width']
            data = img['data']
            tile = np.asarray(data).reshape(h, w)

        elif mode == 'optical':
            img = data_vk4['img_light_data']
            h = img['height']
            w = img['width']
            data = img['data']
            tile = np.asarray(data).reshape(h, w)

        elif mode == 'tilt_corr':
            data_vk4_tilt_corr = baseplane_filter(
                data_vk4,
                100
            )

            img = data_vk4_tilt_corr['img_height_data']
            h = img['height']
            w = img['width']

            data = np.asarray(
                data_vk4_tilt_corr['baseplane_subtracted']
            )

            if data.size != h * w:
                raise ValueError(
                    f"Tile Y{y}_X{x}: baseplane_subtracted "
                    f"contains {data.size} values, but expected "
                    f"{h*w} ({h} x {w}). Check baseplane_filter()."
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
                data_vk4_feat_enhanced['feature_enhanced']
            )

            if data.size != h * w:
                raise ValueError(
                    f"Tile Y{y}_X{x}: feature_enhanced "
                    f"contains {data.size} values, but expected "
                    f"{h*w} ({h} x {w})."
                )

            tile = data.reshape(h, w)

        if tile.size == 0:
            raise ValueError(
                f"Tile Y{y}_X{x} is empty before cropping."
            )

        if overlap_x_px < 0 or overlap_y_px < 0:
            raise ValueError(
                f"Negative overlap for tile Y{y}_X{x}"
            )

        if overlap_x_px >= w or overlap_y_px >= h:
            raise ValueError(
                f"Overlap too large for tile Y{y}_X{x}. "
                f"Tile size=({h}, {w}), "
                f"overlap=({overlap_y_px}, {overlap_x_px})"
            )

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
            f"No tiles found. Files processed: "
            f"{[str(f) for f in files]}"
        )

    ys = [y for y, x in tiles]
    xs = [x for y, x in tiles]

    min_y = min(ys)
    max_y = max(ys)
    min_x = min(xs)
    max_x = max(xs)

    tile_h, tile_w = next(iter(tiles.values())).shape

    for (y, x), tile in tiles.items():
        if tile.shape != (tile_h, tile_w):
            raise ValueError(
                f"Tile Y{y}_X{x} has shape {tile.shape}, "
                f"but expected {(tile_h, tile_w)}. "
                f"Check calibration and overlap cropping."
            )

    big_h = (max_y - min_y + 1) * tile_h
    big_w = (max_x - min_x + 1) * tile_w

    big = np.full(
        (big_h, big_w),
        np.nan,
        dtype=float
    )

    for (y, x), tile in tiles.items():
        y0 = (y - min_y) * tile_h
        x0 = (x - min_x) * tile_w

        big[
            y0:y0 + tile_h,
            x0:x0 + tile_w
        ] = tile

    if big.size == 0:
        raise ValueError("Stitched image is empty.")

    if not np.any(np.isfinite(big)):
        raise ValueError(
            "Stitched image contains no finite values. "
            "Check the tile data and stitching process."
        )

    height_px, width_px = big.shape

    if mode == 'optical':
        ax = plot_reflected_light(
            big,
            width_px,
            height_px,
            calibration=calibration,
            colormap='gray',
            scale='absolute'
        )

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






#def plot_stitched_height_image_from_vk(file_name, mode):
def plot_stitched_height_image_from_vk_old(
    file_name,
    mode,
    overlap_x_um=None,
    overlap_y_um=None
):
    '''
    function for plotting the stitched image consisting of VK4 or VK6 file tiles

    Parameters:
    file_name: str, the path to the VK4/VK6 files, file names must correspond to default name by Keyence: 
               'YearMonthDayHourMinuteSecond_Y*_X*.vk4' or 'YearMonthDayHourMinuteSecond_Y*_X*.vk6'
    mode: str, tiles include either original or tilt corrected data, must be either 'orig' or 'tilt_corr'
    overlap_x_um: float, overlap between tiles in x direction in µm
    overlap_y_um: float, overlap between tiles in y direction in µm
    
    Returns:
    ax: matplotlib axis object, the axis object of the plot

    '''
    
    assert mode in ['orig', 'optical', 'tilt_corr', 'feat_enhanced'], 'mode must be either "orig", "optical", "tilt_corr" or "feat_enhanced"'

    files = glob.glob(str(file_name))
    files = [Path(f) for f in files]

    tiles = {}

    for f in files:

        m = re.search(r"_Y(\d+)_X(\d+)", f.name)
        
        if m:
            
            y, x = int(m.group(1)), int(m.group(2))

            if f.suffix.lower() == '.vk6':
                data_vk6 = parse_vk6_file(f)
                data_vk4 = parse_vk4_file(data_vk6['Vk4File'])

            elif f.suffix.lower() == '.vk4':
                with open(f, 'rb') as vk4_file:
                    data_vk4 = parse_vk4_file(vk4_file)

            else:
                raise ValueError('File must be .vk4 or .vk6')

            calibration_x = data_vk4['measurement_conditions']['x_length_per_pixel']
            calibration_y = data_vk4['measurement_conditions']['y_length_per_pixel']
            calibration = [calibration_x, calibration_y]

            ## overlap
            #if data_vk4['measurement_conditions']['lens_magnification'] == 100:
            #    overlap_x_px = int(round(150 / (calibration_x/1e6)))
            #    overlap_y_px = int(round(120 / (calibration_y/1e6)))
            #if data_vk4['measurement_conditions']['lens_magnification'] == 200:
            #    overlap_x_px = int(round(80 / (calibration_x/1e6)))
            #    overlap_y_px = int(round(60 / (calibration_y/1e6)))            
            #if data_vk4['measurement_conditions']['lens_magnification'] == 500:
            #    overlap_x_px = int(round(35 / (calibration_x/1e6)))
            #    overlap_y_px = int(round(25 / (calibration_y/1e6)))
            #if data_vk4['measurement_conditions']['lens_magnification'] == 1500:
            #    overlap_x_px = int(round(8 / (calibration_x/1e6)))
            #    overlap_y_px = int(round(5 / (calibration_y/1e6)))
            # overlap
            if overlap_x_um is None or overlap_y_um is None:

                magnification = data_vk4['measurement_conditions']['lens_magnification']

                overlap_dict = {
                    100: (150, 120),
                    200: (80, 60),
                    500: (35, 25),
                    1500: (8, 5)
                }

                if magnification not in overlap_dict:
                    raise ValueError(f"Unsupported lens magnification: {magnification}")

                default_x_um, default_y_um = overlap_dict[magnification]

                if overlap_x_um is None:
                    overlap_x_um = default_x_um

                if overlap_y_um is None:
                    overlap_y_um = default_y_um

            overlap_x_px = int(round(overlap_x_um / (calibration_x / 1e6)))
            overlap_y_px = int(round(overlap_y_um / (calibration_y / 1e6)))
                        
            if mode == 'orig':
                img = data_vk4['img_height_data']
                h = img['height']
                w = img['width']
                data = img['data']

                tile = data.reshape(h,w)
                tile = tile[:h-overlap_y_px, :w-overlap_x_px]
                tiles[(y, x)] = tile

            elif mode == 'optical':
                img = data_vk4['img_light_data']
                h = img['height']
                w = img['width']
                data = img['data']

                tile = data.reshape(h,w)
                tile = tile[:h-overlap_y_px, :w-overlap_x_px]
                tiles[(y, x)] = tile

            elif mode == 'tilt_corr':
                data_vk4_tilt_corr = baseplane_filter(data_vk4, 100)
                img = data_vk4_tilt_corr['img_height_data']
                h = img['height']
                w = img['width']
                data = img['data']

                tile = data_vk4_tilt_corr['baseplane_subtracted'].reshape(h, w)
                tile = tile[:h-overlap_y_px, :w-overlap_x_px]
                tiles[(y, x)] = tile
            
            elif mode == 'feat_enhanced':
                data_vk4_tilt_corr = baseplane_filter(data_vk4, 100)
                data_vk4_feat_enhanced = feature_enhancement_1(data_vk4_tilt_corr)
                img = data_vk4_feat_enhanced['img_height_data']
                h = img['height']
                w = img['width']
                data = img['data']

                tile = data_vk4_feat_enhanced['feature_enhanced'].reshape(h, w)
                tile = tile[:h-overlap_y_px, :w-overlap_x_px]
                tiles[(y, x)] = tile



    if not tiles:
        raise ValueError(f"No tiles found. Files processed: {[str(f) for f in files]}")
    
    # grid size
    #max_y = max(y for y, _ in tiles)
    #max_x = max(x for _, x in tiles)

    ys = [y for y, _ in tiles]
    xs = [x for _, x in tiles]

    min_y, max_y = min(ys), max(ys)
    min_x, max_x = min(xs), max(xs)
    
    # big image
    #tile_h, tile_w = next(iter(tiles.values())).shape
    #big = np.zeros((max_y * tile_h, max_x * tile_w))

    tile_h, tile_w = next(iter(tiles.values())).shape

    big_h = (max_y - min_y + 1) * tile_h
    big_w = (max_x - min_x + 1) * tile_w

    big = np.full((big_h, big_w), np.nan)
    
    # stitch
    for (y, x), tile in tiles.items():
        #y0 = (y - 1) * tile_h
        #x0 = (x - 1) * tile_w
        y0 = (y - min_y) * tile_h
        x0 = (x - min_x) * tile_w
        big[y0:y0 + tile_h, x0:x0 + tile_w] = tile
    
    # plot    
    height_px, width_px = big.shape
    #print(big.shape)

    if mode == 'optical':
        ax = plot_reflected_light(
            big,
            width_px,
            height_px,
            calibration=calibration,
            colormap='gray',
            scale='absolute'
        )

    else:
        ax = plot_height_data(
            big,
            width_px,
            height_px,
            calibration=calibration,
            scale='absolute'
        )
    #plt.savefig('Stitched image')

    return ax




def plot_stitched_height_image_from_vk_2(file_name, mode, overlap_x_um, overlap_y_um):
    '''
    function for plotting the stitched image consisting of VK4 or VK6 file tiles

    Parameters:
    file_name: str, the path to the VK4/VK6 files, file names must correspond to default name by Keyence: 
               'YearMonthDayHourMinuteSecond_Y*_X*.vk4' or 'YearMonthDayHourMinuteSecond_Y*_X*.vk6'
    mode: str, tiles include either original or tilt corrected data, must be either 'orig' or 'tilt_corr'
    overlap_x_um: float, overlap between tiles in x direction in µm
    overlap_y_um: float, overlap between tiles in y direction in µm
    
    Returns:
    ax: matplotlib axis object, the axis object of the plot

    '''
    
    assert mode in ['orig', 'tilt_corr'], 'mode must be either "orig" or "tilt_corr"'

    files = glob.glob(str(file_name))
    files = [Path(f) for f in files]

    tiles = {}

    for f in files:

        m = re.search(r"_Y(\d+)_X(\d+)", f.name)
        
        if m:
            
            y, x = int(m.group(1)), int(m.group(2))

            if f.suffix.lower() == '.vk6':
                data_vk6 = parse_vk6_file(f)
                data_vk4 = parse_vk4_file_stitched_tile(data_vk6['Vk4File'])

            elif f.suffix.lower() == '.vk4':
                with open(f, 'rb') as vk4_file:
                    data_vk4 = parse_vk4_file_stitched_tile(vk4_file)

            else:
                raise ValueError('File must be .vk4 or .vk6')
            
            calibration = data_vk4['measurement_conditions']['x_length_per_pixel']
            overlap_x_px = int(round(overlap_x_um / (calibration/1e6)))
            overlap_y_px = int(round(overlap_y_um / (calibration/1e6)))
            
            
            img = data_vk4['img_height_data']
            h = img['height']
            w = img['width']
            data = img['data']

            tile = data.reshape(h,w)
            tile = tile[:h-overlap_y_px, :w-overlap_x_px]
            tiles[(y, x)] = tile


    if not tiles:
        raise ValueError(f"No tiles found. Files processed: {[str(f) for f in files]}")


    ys = [y for y, _ in tiles]
    xs = [x for _, x in tiles]

    min_y, max_y = min(ys), max(ys)
    min_x, max_x = min(xs), max(xs)
    

    tile_h, tile_w = next(iter(tiles.values())).shape

    big_h = (max_y - min_y + 1) * tile_h
    big_w = (max_x - min_x + 1) * tile_w

    big = np.full((big_h, big_w), np.nan)
    
    # stitch
    for (y, x), tile in tiles.items():
        #y0 = (y - 1) * tile_h
        #x0 = (x - 1) * tile_w
        y0 = (y - min_y) * tile_h
        x0 = (x - min_x) * tile_w
        big[y0:y0 + tile_h, x0:x0 + tile_w] = tile

    
    # tilt correction
    if mode == "tilt_corr":
        baseplane = np.where(big < np.nanpercentile(big, 20), np.nan, big)

        baseplane_fit = fit_least_squares_plane(baseplane)

        big = big - baseplane_fit

    
    # plot    
    height_px, width_px = big.shape
    #print(big.shape)
    
    ax = plot_height_data(
        big,
        width_px,
        height_px,
        calibration=calibration,
        colormap='plasma',
        scale='absolute'
    )
    #plt.savefig('Stitched image')

    return ax