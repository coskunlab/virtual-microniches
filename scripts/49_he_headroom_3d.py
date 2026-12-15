"""Headroom check for a fine-resolution H&E model in 3D (development data only).

    python scripts/49_he_headroom_3d.py [--dataset human_crc_desi3d] [--sections N] [--steps N] [--tag ...]

Question: how much of a section's MSI does its own H&E predict, with no MSI from any other section, and does it carry
what 3D Gaussian reconstruction misses? Leave one section out over evenly spaced held-out sections; models trained
on all other sections (2D, section by section, as the 2D IF model):
  he_subpixel_unet  H&E (haematoxylin, eosin, residual, grey) area-resampled to R x the MSI grid, space-to-depth
                    (R^2 x 4 channels per MSI pixel) + tissue indicator -> U-Net (K = 1, the frozen 2D recipe)
  he_stats_ridge    the current 3D model's H&E features (vimet.he3d.features, means / SDs / smoothed) -> ridge
  gauss3d           3D Gaussian from all other sections (fixed setting sigma_xy 1 px, sigma_z = spacing)
Targets: per-section preprocessing of vimet.eval.heldout3d (TIC, log1p), z-scored within the section over tissue.
Scores per held-out section: median r over channels (r); and median r of each H&E prediction with the part gauss3d
misses (resid_r = r(P, Y - gauss3d)), i.e. headroom for a correction.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.color import rgb2gray, rgb2hed
from sklearn.linear_model import Ridge

from vimet.crossmodal import fit, predict_image
from vimet.eval import pixel_holdout
from vimet.eval.heldout3d import HeldOut3D, med_r
from vimet.he3d.features import he_features
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="human_crc_desi3d")
ap.add_argument("--sections", type=int, default=6)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--R", type=int, default=8)
ap.add_argument("--tag", default="")
args = ap.parse_args()
frozen = load_yaml("config/experiments/if_protein_2d.yaml")
run = start_run("he_headroom_3d", config=vars(args), tag=args.tag or args.dataset.replace("human_", ""))
DEV, R = "cuda", args.R

H = HeldOut3D(args.dataset)
print(f"{args.dataset}: {H.n} sections, {H.C} channels, spacing {H.dz:.0f} µm", flush=True)


def zs(A):
    return (A - A.mean(0, keepdims=True)) / (A.std(0, keepdims=True) + 1e-6)


def he_maps(i):
    rgb = np.moveaxis(np.asarray(H.vol.sections[i].guide), 0, -1)
    rgb = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else max(float(rgb.max()), 1.0))
    return np.stack(list(np.moveaxis(rgb2hed(rgb), -1, 0)) + [rgb2gray(rgb)]).astype(np.float32)


S = {}
for i in range(H.n):
    m = H.data[i][1]
    h, w = m.shape
    maps = he_maps(i)
    maps = (maps - maps.mean((1, 2), keepdims=True)) / (maps.std((1, 2), keepdims=True) + 1e-6)
    hi = np.stack([cv2.resize(c, (w * R, h * R), interpolation=cv2.INTER_AREA) for c in maps])
    sub = F.pixel_unshuffle(torch.as_tensor(hi)[None], R)[0].numpy()
    rc = np.argwhere(m)
    Y = zs(H.truth(i))
    stats = he_features(H.vol.sections[i].guide, m.shape)[:, rc[:, 0], rc[:, 1]].T
    S[i] = dict(m=m, rc=rc, Y=Y, sub=sub, stats=stats)


def tensors(i, pix):
    d = S[i]
    ind = d["m"][None].astype(np.float32)
    X = np.concatenate([d["sub"] * ind, ind])
    Yimg = np.zeros((H.C,) + d["m"].shape, np.float32)
    Yimg[:, d["rc"][:, 0], d["rc"][:, 1]] = d["Y"].T
    msk = np.zeros(d["m"].shape, bool)
    msk[d["rc"][pix, 0], d["rc"][pix, 1]] = True
    return tuple(torch.as_tensor(a, device=DEV) for a in (X, Yimg, msk))


inner = [t for t in range(1, H.n - 1)]
held = [inner[k] for k in np.unique(np.linspace(0, len(inner) - 1, args.sections).astype(int))]
rows, t0 = [], time.time()
mp = dict(frozen["model"], steps=args.steps, crop=48, amp=True)
for t in held:
    tr = [o for o in range(H.n) if o != t]
    d = S[t]
    Y = d["Y"]
    G = zs(H.gauss(t, tr, (1, H.dz))[0])
    res = Y - G
    preds = {}
    rg = Ridge(1.0).fit(zs(np.vstack([S[o]["stats"] for o in tr])), np.vstack([S[o]["Y"] for o in tr]))
    preds["he_stats_ridge"] = rg.predict(zs(d["stats"]))
    trn = [tensors(o, ~pixel_holdout(S[o]["rc"], **frozen["val_holdout"])) for o in tr]
    val = [tensors(o, pixel_holdout(S[o]["rc"], **frozen["val_holdout"])) for o in tr]
    X = tensors(t, np.ones(len(d["rc"]), bool))[0]
    net = fit(trn, val, X.shape[0], H.C, **mp)
    P, _ = predict_image(net, X)
    preds["he_subpixel_unet"] = P[:, d["rc"][:, 0], d["rc"][:, 1]].T.cpu().numpy()
    del net
    torch.cuda.empty_cache()
    preds["gauss3d"] = G
    preds["mean_he_gauss3d"] = (zs(preds["he_subpixel_unet"]) + G) / 2   # untuned equal-weight blend (headroom only)
    for k, P in preds.items():
        rows.append(dict(dataset=args.dataset, held_out=H.vol.sections[t].sample_id, method=k, r=med_r(P, Y),
                         resid_r=med_r(P, res) if k != "gauss3d" else np.nan))
    print(f"{rows[-1]['held_out']} ({time.time() - t0:.0f}s): " +
          " ".join(f"{r['method']} r={r['r']:.3f}/res={r['resid_r']:.3f}" for r in rows[-4:]), flush=True)
    run.save_csv(pd.DataFrame(rows), "sections")

df = pd.DataFrame(rows)
summ = df.groupby("method")[["r", "resid_r"]].median().reset_index()
run.save_csv(summ, "summary")
print(summ.round(3).to_string())
