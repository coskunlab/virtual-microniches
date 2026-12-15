"""Inputs of the 2D models from a Sample. All coordinates are µm in the guide frame:
MSI pixel (r, c) has its centre at ((r + 0.5) * ratio_r, (c + 0.5) * ratio_c) guide pixels, where
ratio = guide shape / MSI shape (the registered grids cover the same field of view)."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter

from vimet.data import Sample
from vimet.eval import MSIMatrix, msi_matrix


@dataclass
class Prepared:
    M: MSIMatrix
    pix_um: np.ndarray        # (P, 2) MSI pixel centres, µm
    ratio: np.ndarray         # (2,) guide px per MSI px
    guide_um: float           # µm per guide px
    msi_um: float             # µm per MSI px (mean of both axes)
    tissue: np.ndarray        # (H, W) tissue mask on the guide grid
    nuclei_rc: np.ndarray     # (N, 2) nucleus centroids, guide px (empty if none)


def prepare(s: Sample) -> Prepared:
    M = msi_matrix(s)
    gh, gw = s.guide.shape[1:]
    ratio = np.array([gh / M.shape[0], gw / M.shape[1]])
    g_um = float(s.guide_um_per_px)
    pix_um = (M.rc + 0.5) * ratio * g_um
    tissue = s.tissue_mask()
    lab = s.nuclei
    if lab is not None:
        ids = np.arange(1, lab.max() + 1)
        nuc = np.array(ndi.center_of_mass(np.ones_like(lab, dtype=np.uint8), lab, ids))
    else:
        nuc = np.zeros((0, 2))
    return Prepared(M, pix_um, ratio, g_um, float(ratio.mean() * g_um), tissue, nuc)


def density_from_points(points_rc, shape, sigma_px):
    """Smoothed density of points (row, col) on a grid, e.g. nuclei on the guide grid."""
    d = np.zeros(shape, float)
    points_rc = points_rc[np.isfinite(points_rc).all(1)]   # label ids without pixels have no centroid
    r = np.clip(np.round(points_rc[:, 0]).astype(int), 0, shape[0] - 1)
    c = np.clip(np.round(points_rc[:, 1]).astype(int), 0, shape[1] - 1)
    np.add.at(d, (r, c), 1.0)
    return gaussian_filter(d, sigma_px)
