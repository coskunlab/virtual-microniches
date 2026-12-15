"""ViMET in 2D, development and first test: immunofluorescence -> MALDI-IHC protein panel in unseen samples (pre-registered).

    python scripts/46_if_protein_2d.py --mode dev  [--variants 0 1 ...] [--steps N] [--tag ...]
    python scripts/46_if_protein_2d.py --mode test [--tag ...]

dev:  leave-one-replicate-out over mouse_brain_ad_reps.  test: train on all ad_reps, predict mouse_brain_ad_he.
Inputs (every method): log IF (MBP, H2A.X) and nuclear density on the guide grid, standardised within the sample
over tissue, area-resampled to exactly 8x the MSI grid. Targets: log1p MALDI-IHC panel minus the dual-labelled
channels, z-scored within the sample.
  model      space-to-depth (8x8 IF sub-pixels per MSI pixel = 192 channels) + tissue indicator -> NicheUNet
  baselines  if_pixel, if_multiscale, if_subpixel (see), ridge and MLP
Metric: Pearson r per protein over the held-out sample's tissue pixels.
Tables: channels.csv, summary.csv, niches.csv, tests.csv (test only).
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
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon

from vimet.crossmodal import fit, predict_image
from vimet.data import load_sample
from vimet.eval import channel_metrics, pixel_holdout
from vimet.eval.baselines import _smooth_features
from vimet.eval.readout import readout
from vimet.crossmodal.inputs import density_from_points
from vimet.crossmodal.inputs import prepare
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/if_protein_2d.yaml")
ap.add_argument("--mode", choices=["dev", "test"], required=True)
ap.add_argument("--variants", type=int, nargs="*")
ap.add_argument("--steps", type=int, help="dev only: override model steps")
ap.add_argument("--no_baselines", action="store_true", help="dev only")
ap.add_argument("--amp", action="store_true", help="dev only: bfloat16 training (speed check)")
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(args.config)
run = start_run(cfg["experiment"], config=dict(cfg, cli=vars(args)), tag=args.tag or args.mode)
if args.mode == "dev":
    grid = [dict(cfg["model"], **g, **({"steps": args.steps} if args.steps else {}), amp=args.amp) for g in cfg["dev"]["grid"]]
    jobs = [(v, grid[v], 0) for v in (args.variants or range(len(grid)))]
else:
    jobs = [(-1, cfg["model"], s) for s in cfg["test"]["seeds"]] + [(-2, dict(cfg["model"], K=8), 0)]   # + niche variant (descriptive)
DEV = "cuda"
R = cfg["subpixel"]                                            # IF sub-pixels per MSI pixel along each axis


def zs(A, axis=0):
    return (A - A.mean(axis, keepdims=True)) / (A.std(axis, keepdims=True) + 1e-6)


def load(ds, sid):
    s = load_sample(ds, sid)
    P = prepare(s)
    M = P.M
    ch = M.channels
    keep = ch.index[(ch.modality == "protein") & ~ch.name.isin(cfg["exclude_targets"])].to_numpy()
    Y = zs(np.log1p(M.X[:, keep].astype(np.float32)))                 # within-sample z-score
    tis = P.tissue
    dens = density_from_points(P.nuclei_rc, tis.shape, cfg["nuclear_prior_sigma_px"]).astype(np.float32)
    base = [np.log1p(s.guide[c].astype(np.float32)) for c in cfg["guide_channels"]] + [dens]
    base = [(b - b[tis].mean()) / (b[tis].std() + 1e-6) for b in base]   # within-sample, over tissue
    h, w = M.shape
    hi = np.stack([cv2.resize(b, (w * R, h * R), interpolation=cv2.INTER_AREA) for b in base])   # (3, R h, R w)
    sub = F.pixel_unshuffle(torch.as_tensor(hi)[None], R)[0].numpy()     # (3 R^2, h, w)
    rc = M.rc
    px = sub[:, rc[:, 0], rc[:, 1]].T                                    # (n, 3 R^2)
    area = hi.reshape(len(base), h, R, w, R).mean((2, 4))[:, rc[:, 0], rc[:, 1]].T   # (n, 3)
    ms = []
    for b in base:
        for sg in cfg["guide_sigmas_px"]:
            g = gaussian_filter(b, sg) if sg else b
            ms.append(cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)[rc[:, 0], rc[:, 1]])
    ms = np.stack(ms, 1)
    multiscale = np.hstack([ms] + [_smooth_features(ms, rc, M.shape, sg) for sg in cfg["msi_sigmas_px"]])
    feats = dict(if_pixel=zs(area), if_multiscale=zs(multiscale), if_subpixel=zs(px))
    print(f"{ds}/{sid}: {len(rc)} px, grid {M.shape}, {len(keep)} targets", flush=True)
    return dict(M=M, Y=Y, names=ch.name.to_numpy()[keep], sub=sub, feats=feats,
                val=pixel_holdout(rc, **cfg["val_holdout"]))


def image(values, M):
    img = np.zeros((values.shape[1],) + tuple(M.shape), np.float32)
    img[:, M.rc[:, 0], M.rc[:, 1]] = values.T
    return img


def tensors(d, pix):
    M = d["M"]
    ind = np.zeros((1,) + tuple(M.shape), np.float32)
    ind[0, M.rc[:, 0], M.rc[:, 1]] = 1
    X = np.concatenate([d["sub"] * ind, ind])
    msk = np.zeros(M.shape, bool)
    msk[M.rc[pix, 0], M.rc[pix, 1]] = True
    return tuple(torch.as_tensor(a, device=DEV) for a in (X, image(d["Y"], M), msk))


if args.mode == "dev":
    D = {sid: load(cfg["dev"]["dataset"], sid) for sid in cfg["dev"]["samples"]}
    folds = [([o for o in D if o != t], t) for t in D]
else:
    D = {sid: load(cfg["dev"]["dataset"], sid) for sid in cfg["dev"]["samples"]}
    for sid in cfg["test"]["samples"]:
        D[sid] = load(cfg["test"]["dataset"], sid)
    folds = [(list(cfg["dev"]["samples"]), t) for t in cfg["test"]["samples"]]
names = next(iter(D.values()))["names"]
assert all((d["names"] == names).all() for d in D.values()), "protein panels differ"

rows, extra = [], []
t0 = time.time()
cache = {}
for train, test in folds:
    dt = D[test]

    def add(method, pred, variant=-1, seed=0):
        rows.append(channel_metrics(dt["Y"], pred, names).assign(held_out=test, method=method, variant=variant, seed=seed))

    if not args.no_baselines:
        for rep in dt["feats"]:
            for ro in ["ridge", "mlp"]:
                add(f"{rep}_{ro}", readout(ro, np.vstack([D[o]["feats"][rep] for o in train]),
                                           np.vstack([D[o]["Y"] for o in train]), dt["feats"][rep], 0))
    key = tuple(train)
    if key not in cache:
        cache = {key: ([tensors(D[o], ~D[o]["val"]) for o in train], [tensors(D[o], D[o]["val"]) for o in train])}
    tr, va = cache[key]
    Xte = tensors(dt, np.ones(len(dt["M"].rc), bool))[0]
    for v, mp, seed in jobs:
        ens = mp.get("ensemble", 1)
        preds = []
        for e in range(ens):
            net = fit(tr, va, Xte.shape[0], len(names), **dict(mp, seed=seed * 100 + e if ens > 1 else seed))
            P, A = predict_image(net, Xte)
            M = dt["M"]
            preds.append(P[:, M.rc[:, 0], M.rc[:, 1]].T.cpu().numpy())
            extra.append(dict(held_out=test, variant=v, seed=seed, member=e, best_step=net.best_step))
            del net
            torch.cuda.empty_cache()
        name = ("model" if v == -1 else "niche_variant") if args.mode == "test" else ("niche_unet" if mp["K"] > 1 else "unet_no_niches")
        add(name, np.mean(preds, 0), v, seed)
    cur = pd.concat(rows)
    cur = cur[cur.held_out == test]
    print(f"{test} ({time.time() - t0:.0f}s): " + " ".join(
        f"{m}[{v}]={g.pearson_r.median():.3f}" for (m, v), g in cur.groupby(["method", "variant"])), flush=True)
    run.save_csv(pd.concat(rows), "channels")
    run.save_csv(pd.DataFrame(extra), "niches")

chn = pd.concat(rows)
summ = chn.groupby(["method", "variant", "seed", "held_out"]).pearson_r.median().unstack("held_out")
summ["mean"] = summ.mean(axis=1)
summ = summ.reset_index()
run.save_csv(summ, "summary")
print(summ.round(3).to_string())
if args.mode == "test":
    bl = chn[~chn.method.isin(["model", "niche_variant"])]
    best = bl.groupby("method").pearson_r.median().idxmax()
    b = bl[bl.method == best].set_index(["held_out", "channel"]).pearson_r
    tests = []
    for seed, e in chn[chn.method == "model"].groupby("seed"):
        a = e.set_index(["held_out", "channel"]).pearson_r.loc[b.index]
        ok = a.notna() & b.notna()
        wins = sum(a[ok].xs(h).median() > b[ok].xs(h).median() for h in cfg["test"]["samples"])
        p = wilcoxon(a[ok], b[ok], alternative="greater").pvalue
        tests.append(dict(seed=seed, best_baseline=best, n=int(ok.sum()), median_model=a[ok].median(),
                          median_baseline=b[ok].median(), p_greater=p, samples_won=int(wins),
                          passed=bool(p < 0.05 and wins == len(cfg["test"]["samples"]))))
    tests = pd.DataFrame(tests)
    run.save_csv(tests, "tests")
    print(tests.round(4).to_string())
