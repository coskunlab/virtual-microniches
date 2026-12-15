"""Baselines every model result is reported against. All operate in the same transformed space as the
model: per-pixel normalisation fit on the *input* channels only, then log1p.

Channel prediction (input channels -> held-out channels), readout trained on training pixels and scored
on held-out pixels of the same sample (or on another sample, leave-one-sample-out):
- tic_only          held-out channel ~ a + b * log(total input signal)  (shared ion-yield floor)
- pixel_regression  ridge on the pixel's own input-channel vector (no spatial context)
- spatial_regression ridge on the pixel's inputs + Gaussian-smoothed inputs (local context, no guide)
- *_cells / cells_only same + high-res nuclear features aggregated to the pixel (vimet.eval.cells)

Pixel hold-out (same channels, missing pixels):
- interpolation     Gaussian-weighted average of observed neighbouring pixels (normalised convolution)
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(-2, 4, 13)
TIC_FLOOR = 0.1


def normalize(X_in: np.ndarray, X_out: np.ndarray | None = None):
    """TIC-normalise by the input channels' per-pixel total (scaled to its median; the total is floored at
    TIC_FLOOR x median), then log1p.
    Returns (input_t, output_t, log_tic). Output channels use the same per-pixel factor."""
    tic = X_in.sum(1)
    med = np.median(tic[tic > 0])
    scale = med / np.maximum(tic, TIC_FLOOR * med)  # floor: near-empty input pixels (tissue edges) must not explode
    xi = np.log1p(X_in * scale[:, None])
    xo = None if X_out is None else np.log1p(X_out * scale[:, None])
    return xi, xo, np.log1p(tic)


def _smooth_features(xi: np.ndarray, rc: np.ndarray, shape, sigma: float) -> np.ndarray:
    out = np.empty_like(xi)
    w = np.zeros(shape); w[rc[:, 0], rc[:, 1]] = 1
    ws = gaussian_filter(w, sigma)
    for j in range(xi.shape[1]):
        img = np.zeros(shape); img[rc[:, 0], rc[:, 1]] = xi[:, j]
        out[:, j] = (gaussian_filter(img, sigma) / np.maximum(ws, 1e-6))[rc[:, 0], rc[:, 1]]
    return out


def features(kind: str, xi, log_tic, rc, shape, sigma=2.0, cells=None):
    """`*_cells` kinds append high-res cell features aggregated to the pixel (vimet.eval.cells), smoothed
    alongside the MSI inputs for the spatial variant; `cells_only` uses cell features alone."""
    if kind == "tic_only":
        return log_tic[:, None]
    if kind == "pixel_regression":
        return xi
    if kind == "spatial_regression":
        return np.hstack([xi, _smooth_features(xi, rc, shape, sigma)])
    if kind == "cells_only":
        return np.hstack([cells, _smooth_features(cells, rc, shape, sigma)])
    if kind == "pixel_regression_cells":
        return np.hstack([xi, cells])
    if kind == "spatial_regression_cells":
        return np.hstack([xi, _smooth_features(xi, rc, shape, sigma), cells, _smooth_features(cells, rc, shape, sigma)])
    raise ValueError(kind)


def fit_predict(F_train, Y_train, F_test):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    model.fit(F_train, Y_train)
    return model.predict(F_test).reshape(len(F_test), -1)  # 2-D even for a single target


def interpolate(values: np.ndarray, rc: np.ndarray, shape, observed: np.ndarray, sigma=1.5) -> np.ndarray:
    """Fill every pixel from observed pixels only. values: (n_pixels, n_channels)."""
    o = rc[observed]
    w = np.zeros(shape); w[o[:, 0], o[:, 1]] = 1
    ws = gaussian_filter(w, sigma)
    out = np.empty_like(values)
    for j in range(values.shape[1]):
        img = np.zeros(shape); img[o[:, 0], o[:, 1]] = values[observed, j]
        out[:, j] = (gaussian_filter(img, sigma) / np.maximum(ws, 1e-6))[rc[:, 0], rc[:, 1]]
    return out
