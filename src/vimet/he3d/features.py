"""H&E features on a section's MSI raster.

Fixed transforms only (nothing is fitted): colour deconvolution (skimage rgb2hed: haematoxylin, eosin, residual)
and grey level of the H&E; per MSI pixel the mean and SD of the H&E pixels inside it (area aggregation; the
section's H&E spans the same field as its MSI raster, as for the tissue border); means also smoothed at 1 and 2 MSI
pixels. Returns (16, h, w) float32.
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.color import rgb2hed, rgb2gray


def he_features(rgb_chw: np.ndarray, shape) -> np.ndarray:
    rgb = np.moveaxis(np.asarray(rgb_chw), 0, -1)
    rgb = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else max(float(rgb.max()), 1.0))
    maps = list(np.moveaxis(rgb2hed(rgb), -1, 0)) + [rgb2gray(rgb)]
    h, w = shape
    means, sds = [], []
    for m in maps:
        m = m.astype(np.float32)
        mu = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
        m2 = cv2.resize(m * m, (w, h), interpolation=cv2.INTER_AREA)
        means.append(mu)
        sds.append(np.sqrt(np.maximum(m2 - mu * mu, 0)))
    smooth = [ndimage.gaussian_filter(mu, s) for s in (1, 2) for mu in means]
    return np.stack(means + sds + smooth).astype(np.float32)
