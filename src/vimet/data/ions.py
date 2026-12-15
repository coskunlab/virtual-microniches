"""Ion selection for the public three-dimensional DESI datasets.

Spectra are centroided; peaks are assigned to fixed m/z bins of BIN_WIDTH_DA, bins are ranked by
total intensity over the whole volume, and the ranking is cut at its knee (`knee_from_scores`).
Used by scripts/prep_3d/.
"""
import numpy as np

BIN_WIDTH_DA = 0.01   # DESI-Orbitrap mass accuracy is better than 0.01 Da in this m/z range


def bin_key(mz):
    """Integer m/z bin of each peak (bin centre = key * BIN_WIDTH_DA)."""
    return np.round(np.asarray(mz) / BIN_WIDTH_DA).astype(np.int64)


def knee_from_scores(scores_desc, min_k=8):
    """Number of top items to keep from a descending score curve: the point farthest from the
    straight line joining the first and last points (x = rank, y = score scaled to 0-1)."""
    s = np.asarray(scores_desc, dtype=float)
    if len(s) < min_k:
        return len(s)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    xs = np.arange(1, len(s) + 1, dtype=float)
    p1, p2 = np.array([xs[0], s[0]]), np.array([xs[-1], s[-1]])
    v = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-12)
    d = np.abs(np.cross(v, np.vstack([xs, s]).T - p1))
    return int(max(min_k, np.argmax(d) + 1))
