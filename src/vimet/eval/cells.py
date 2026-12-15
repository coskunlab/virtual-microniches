"""High-res cell information aggregated to the MSI pixel (inputs for the "+ cells" baselines).

Per MSI pixel, from the guide-grid pixels it covers: nuclear-channel IF mean and std (log1p), nuclear
area fraction, nucleus count, and nuclear density smoothed at several guide-pixel scales. Only nuclear
channels are used (the other guide channels are dual-labelled targets or their close correlates).
"""
import numpy as np
from scipy import ndimage

from vimet.data import Sample
from vimet.eval.data import MSIMatrix


def _pixel_of_guide(guide_shape, msi_shape):
    H, W = guide_shape
    h, w = msi_shape
    pr = np.minimum((np.arange(H) * h) // H, h - 1)
    pc = np.minimum((np.arange(W) * w) // W, w - 1)
    return (pr[:, None] * w + pc[None, :]).ravel()


def cell_pixel_features(s: Sample, M: MSIMatrix, channels, density_sigmas_px=(2, 6, 16)) -> np.ndarray:
    """(n_pixels, F) features for the measured MSI pixels of M."""
    h, w = M.shape
    pid = _pixel_of_guide(s.guide.shape[1:], M.shape)
    n_all = h * w
    cnt = np.bincount(pid, minlength=n_all).astype(np.float64)

    def pmean(img):
        return np.bincount(pid, weights=img.ravel().astype(np.float64), minlength=n_all) / np.maximum(cnt, 1)

    cols = []
    for c in channels:
        g = np.log1p(s.guide[c].astype(np.float32))
        m = pmean(g)
        cols += [m, np.sqrt(np.maximum(pmean(g ** 2) - m ** 2, 0))]
    lab = s.nuclei
    nuc = (lab > 0).astype(np.float32)
    cols.append(pmean(nuc))
    ids = np.unique(lab[lab > 0])
    cen = np.array(ndimage.center_of_mass(np.ones_like(nuc), lab, ids)).astype(int)
    cols.append(np.bincount(pid.reshape(lab.shape)[cen[:, 0], cen[:, 1]], minlength=n_all).astype(np.float64))
    for sg in density_sigmas_px:
        cols.append(pmean(ndimage.gaussian_filter(nuc, sg)))
    F = np.stack(cols, 1).reshape(h, w, -1)
    return F[M.rc[:, 0], M.rc[:, 1]].astype(np.float32)
