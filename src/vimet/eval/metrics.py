"""Per-channel agreement between predicted and measured values on the MSI grid (tissue pixels only)."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def channel_metrics(y_true: np.ndarray, y_pred: np.ndarray, names) -> pd.DataFrame:
    """y_*: (n_pixels, n_channels) in the same (transformed) space. One row per channel."""
    rows = []
    for j, name in enumerate(names):
        t, p = y_true[:, j], y_pred[:, j]
        ok = np.isfinite(t) & np.isfinite(p)
        t, p = t[ok], p[ok]
        const = t.std() == 0 or p.std() == 0
        rows.append(dict(
            channel=name,
            pearson_r=np.nan if const else pearsonr(t, p)[0],
            spearman_rho=np.nan if const else spearmanr(t, p)[0],
            nrmse=np.sqrt(np.mean((t - p) ** 2)) / (t.std() + 1e-12),
            n_pixels=int(ok.sum()),
        ))
    return pd.DataFrame(rows)
