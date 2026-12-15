"""2D model gain by spatial scale, coarse vs fine (descriptive, no pass rule).

    python scripts/54_scale_2d.py [--tag ...]

Lipid targets and inputs exactly as scripts/48. Model = saved leave-one-brain-out lipid predictions (scripts/51
predict runs, seed 0). Baseline = the best lipid baseline of the replication run (triomic: if_multiscale MLP;
clozapine: if_subpixel MLP), refit leave-one-brain-out on lipid targets only (seed 0).
Scale split per channel image (tissue pixels; Gaussian smoothing normalised by tissue support, sigma 4 MSI px):
coarse = smoothed, fine = image - coarse. Per held-out brain and channel: Pearson r of model / baseline coarse and
fine parts with the measured coarse and fine parts.
Tables: channels.csv, summary.csv.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from vimet.data import load_sample
from vimet.eval.baselines import _smooth_features
from vimet.eval.readout import readout
from vimet.crossmodal.inputs import density_from_points
from vimet.crossmodal.inputs import prepare
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--sigma", type=float, default=4.0)   # MSI px; 4 = frozen Y1 value, others = sensitivity check
args = ap.parse_args()
SIGMA = args.sigma
CFG = dict(sigma_px=SIGMA, pred_runs={
    "mouse_brain_ad_triomic": ("outputs/runs/niches_predicted/20261114_185229_predict_ad_triomic", "if_multiscale"),
    "mouse_brain_clozapine": ("outputs/runs/niches_predicted/20261114_185607_predict_clozapine", "if_subpixel")})
run = start_run("scale_2d", config=CFG, tag=args.tag or "y1")
rep = load_yaml(ROOT / "config/experiments/if_replication.yaml")
frozen = load_yaml(ROOT / rep["frozen_from"])
R = frozen["subpixel"]


def zs(A):
    return (A - A.mean(0, keepdims=True)) / (A.std(0, keepdims=True) + 1e-6)


def load(ds, sid):
    s = load_sample(ds, sid)
    P = prepare(s)
    M, ch = P.M, P.M.channels
    X = M.X.astype(np.float32)
    lip = ch.index[ch.modality == "lipid"].to_numpy()
    tic = X[:, lip].sum(1)
    med = np.median(tic[tic > 0])
    Y = zs(np.log1p(X[:, lip] * (med / np.maximum(tic, 0.1 * med))[:, None])).astype(np.float32)
    tis = P.tissue
    dens = density_from_points(P.nuclei_rc, tis.shape, frozen["nuclear_prior_sigma_px"]).astype(np.float32)
    base = [np.log1p(s.guide[c].astype(np.float32)) for c in frozen["guide_channels"]] + [dens]
    base = [(b - b[tis].mean()) / (b[tis].std() + 1e-6) for b in base]
    h, w = M.shape
    hi = np.stack([cv2.resize(b, (w * R, h * R), interpolation=cv2.INTER_AREA) for b in base])
    sub = F.pixel_unshuffle(torch.as_tensor(hi)[None], R)[0].numpy()
    rc = M.rc
    ms = []
    for b in base:
        for sg in frozen["guide_sigmas_px"]:
            g = gaussian_filter(b, sg) if sg else b
            ms.append(cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)[rc[:, 0], rc[:, 1]])
    ms = np.stack(ms, 1)
    feats = dict(if_multiscale=zs(np.hstack([ms] + [_smooth_features(ms, rc, M.shape, sg) for sg in frozen["msi_sigmas_px"]])),
                 if_subpixel=zs(sub[:, rc[:, 0], rc[:, 1]].T))
    return dict(rc=rc, shape=M.shape, Y=Y, feats=feats)


def split(V, rc, shape):
    """(coarse, fine) per channel on tissue pixels; smoothing normalised by tissue support."""
    m = np.zeros(shape, np.float32); m[rc[:, 0], rc[:, 1]] = 1
    den = gaussian_filter(m, SIGMA)[rc[:, 0], rc[:, 1]]
    C = np.empty_like(V)
    for j in range(V.shape[1]):
        img = np.zeros(shape, np.float32); img[rc[:, 0], rc[:, 1]] = V[:, j]
        C[:, j] = gaussian_filter(img, SIGMA)[rc[:, 0], rc[:, 1]] / np.maximum(den, 1e-6)
    return C, V - C


def r_cols(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)


rows = []
for ds, (prun, best) in CFG["pred_runs"].items():
    samples = rep["datasets"][ds]["samples"]
    D = {s: load(ds, s) for s in samples}
    for t in samples:
        tr = [o for o in samples if o != t]
        z = np.load(ROOT / prun / "preds" / f"{ds}__{t}__s0.npz")
        assert (z["rc"] == D[t]["rc"]).all() and z["lipid"].shape == D[t]["Y"].shape
        Pb = readout("mlp", np.vstack([D[o]["feats"][best] for o in tr]), np.vstack([D[o]["Y"] for o in tr]),
                     D[t]["feats"][best], 0)
        Yc, Yf = split(D[t]["Y"], D[t]["rc"], D[t]["shape"])
        for name, P in [("model", z["lipid"]), (f"{best}_mlp", Pb)]:
            Pc, Pf = split(P, D[t]["rc"], D[t]["shape"])
            for scale, a, b in [("coarse", Pc, Yc), ("fine", Pf, Yf), ("whole", P, D[t]["Y"])]:
                rows += [dict(dataset=ds, held_out=t, method=name, role="model" if name == "model" else "best_baseline",
                              scale=scale, channel=j, pearson_r=float(v)) for j, v in enumerate(r_cols(a, b))]
        cur = pd.DataFrame(rows)
        cur = cur[(cur.dataset == ds) & (cur.held_out == t)]
        print(ds, t, cur.groupby(["scale", "role"]).pearson_r.median().round(3).to_dict(), flush=True)
    run.save_csv(pd.DataFrame(rows), "channels")
df = pd.DataFrame(rows)
summ = df.groupby(["dataset", "held_out", "scale", "role"]).pearson_r.median().unstack("role").reset_index()
summ["gain"] = summ["model"] - summ["best_baseline"]
run.save_csv(summ, "summary")
print(summ.round(3).to_string())
