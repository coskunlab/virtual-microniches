"""Channel grouping for leakage-safe channel splits.

Channels that carry (nearly) the same spatial information — isotopologues, adducts of one molecule,
in-source fragments, near-identical lipids — must land in the same fold. Names/m/z are not reliable
enough across datasets to identify all of these, so groups are defined from the data: hierarchical
clustering of channels on spatial correlation (average linkage), cut at `r_merge`. Within-modality only.
"""
import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def lipid_class(name: str) -> str:
    """'PE O-36:4' -> 'PE O', 'SHexCer(d36:1) [M-H]- 806.5' -> 'SHexCer', 'm/z 201.03' -> ''."""
    m = re.match(r"\s*([A-Za-z0-9]+(?:\s?O-)?)", str(name))
    if not m or name.startswith("m/z"):
        return ""
    return m.group(1).replace("O-", "O").strip()


def correlation_groups(X: np.ndarray, r_merge: float = 0.9) -> np.ndarray:
    """Group id per channel: channels whose average-linkage spatial correlation >= r_merge share a group.
    X: (n_pixels, n_channels), ideally log1p-transformed."""
    if X.shape[1] == 1:
        return np.zeros(1, int)
    r = np.corrcoef(X.T)
    r = np.nan_to_num(r, nan=0.0)
    d = np.clip(1 - r, 0, 2)
    np.fill_diagonal(d, 0)
    Z = linkage(squareform(d, checks=False), method="average")
    return fcluster(Z, t=1 - r_merge, criterion="distance") - 1


def channel_groups(X: np.ndarray, channels: pd.DataFrame, r_merge: float = 0.9) -> pd.DataFrame:
    """Channel table + `group` column (unique across modalities) + `lipid_class`."""
    out = channels.copy()
    out["group"] = -1
    nxt = 0
    for mod, idx in out.groupby("modality").groups.items():
        idx = np.asarray(list(idx))
        Xm = X[:, idx]  # normalise within the modality first, so a shared ion-yield signal does not merge channels
        tic = Xm.sum(1, keepdims=True)
        med = np.median(tic[tic > 0])
        Xm = np.log1p(Xm * med / np.maximum(tic, 0.1 * med))
        g = correlation_groups(Xm, r_merge)
        out.loc[idx, "group"] = g + nxt
        nxt += g.max() + 1
    out["lipid_class"] = [lipid_class(n) if m == "lipid" else "" for n, m in zip(out["name"], out["modality"])]
    return out
