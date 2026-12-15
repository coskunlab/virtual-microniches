"""Share of variance kept by the 20 principal components used for niches (descriptive, no pass rule).

    python scripts/64_pca_variance_check.py [--tag ...]

2D: lipid niche features exactly as scripts/17 (normalised lipids + smoothed copy, centred per tissue, standardised,
pooled over the brains of a series, 60,000 random pixels). 3D: the fully measured stacks exactly as scripts/53
(per-section z-score per ion, pooled, 60,000 random pixels). Table: variance.csv (cumulative share at 10, 20, 30).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from vimet.data import load_sample
from vimet.eval import msi_matrix
from vimet.eval.baselines import _smooth_features, normalize
from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(ROOT / "config/experiments/niches_condition.yaml")
run = start_run("pca_variance_check", config=dict(niches_condition=cfg), tag=args.tag or "pca20")
rows = []


def share(P, name, n_features):
    P = P[np.random.default_rng(0).choice(len(P), min(60000, len(P)), replace=False)]
    ev = np.cumsum(PCA(min(30, P.shape[1]), random_state=0).fit(P).explained_variance_ratio_)
    rows.append(dict(data=name, features=n_features, pc10=ev[9], pc20=ev[19], pc30=ev[min(29, len(ev) - 1)]))
    print(rows[-1], flush=True)


for ds, dc in cfg["datasets"].items():
    Fs = []
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        M = msi_matrix(s)
        ch = M.channels
        il = ch.index[ch.modality == cfg["input_modality"]].to_numpy()
        io = ch.index[ch.modality != cfg["input_modality"]].to_numpy()
        xi, _, _ = normalize(M.X[:, il], M.X[:, io])
        F = np.hstack([xi, _smooth_features(xi, M.rc, M.shape, cfg["sigma_px"])]).astype(np.float32)
        if cfg.get("center_per_tissue"):
            F -= np.median(F, axis=0, keepdims=True)
        Fs.append(F)
    P = np.concatenate(Fs)
    share(StandardScaler().fit_transform(P), ds, P.shape[1])

for ds in ["human_livermet_desi3d", "human_crc_desi3d"]:
    H = HeldOut3D(ds)
    Z = [(v - v.mean(0)) / (v.std(0) + 1e-6) for v in (H.truth(i) for i in range(H.n))]
    P = np.concatenate(Z)
    share(P, ds, P.shape[1])

run.save_csv(pd.DataFrame(rows), "variance")
