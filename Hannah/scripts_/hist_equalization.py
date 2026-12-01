import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

def hist_equalize(img_array, data_type='original', vmin=None, vmax=None, colormap='gray'):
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