"""ViMET sub-pixel output on dual-labelled targets (pre-registered).

    python scripts/50_subpixel_2d.py --mode dev  [--variants 0 1 ...] [--tag ...]
    python scripts/50_subpixel_2d.py --mode test [--tag ...]
    python scripts/50_subpixel_2d.py --mode display     (frozen model, whole test sections, for the gallery figure)

Per target t (MBP, H2A.X): inputs = bicubic(measured MSI of t), the OTHER guide IF channel (swap guide) and nuclear
density; a small CNN gives a residual on bicubic (last layer zero-initialised), and a consistency step makes the
area average of the output equal the measured pixels. Training only uses measured MSI: the native image is
area-downsampled by `factor`, upsampled again, and the network learns the residual back to the measured native
pixels (inputs resampled to the native grid). It is then applied once at the guide grid (about 8x native).
Scoring = fixed 512 px crops, Spearman rho vs the target's IF per band, vs bicubic;
controls: block-shuffled and shifted guide.
dev: leave one replicate out (mouse_brain_ad_reps).  test: train on all replicates, score mouse_brain_ad_he.
Tables: scores.csv, crops.csv, tests.csv (test only).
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
import torch.nn as nn
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr, wilcoxon

from vimet.data import load_sample
from vimet.crossmodal.inputs import density_from_points
from vimet.crossmodal.inputs import prepare
from vimet.utils.config import dataset_config, load_yaml
from vimet.subpixel import Net, apply, area, cubic, z  # noqa: F401  (shared with scripts/60)
from vimet.subpixel import fit as _fit, train_pair as train_inputs
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/subpixel_2d.yaml")
ap.add_argument("--mode", choices=["dev", "test", "display"], required=True)
ap.add_argument("--variants", type=int, nargs="*")
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(args.config)
run = start_run(cfg["experiment"], config=dict(cfg, cli=vars(args)), tag=args.tag or args.mode)
DEV = "cuda"
C = cfg["crops"]
if args.mode == "dev":
    grid = [dict(cfg["model"], **g) for g in cfg["dev"]["grid"]]
    jobs = [(v, grid[v]) for v in (args.variants or range(len(grid)))]
else:
    jobs = [(-1, cfg["model"])]


def fit(pairs, mp, seed):
    return _fit(pairs, mp, seed, device=DEV)


def load(ds, sid):
    s = load_sample(ds, sid)
    P = prepare(s)
    dc = dataset_config(ds)
    gch = list(dc["guide"]["channels"])
    guide = np.asarray(s.guide).astype(np.float32)
    tis = s.tissue_mask()
    dens = density_from_points(P.nuclei_rc, tis.shape, cfg["nuclear_prior_sigma_px"]).astype(np.float32)
    names = s.channels.name.tolist()
    out = {}
    for g, m in dc["guide"]["dual_label"].items():
        native = np.log1p(np.asarray(s.msi[names.index(m)], np.float32))
        h, w = native.shape
        ntis = area(tis.astype(np.float32), (h, w)) > 0.5
        other = [np.log1p(guide[i]) for i in range(len(gch)) if gch[i] != g]
        assert len(other) == 1
        out[g] = dict(native=z(native, ntis), ntis=ntis, other=z(other[0], tis), dens=z(dens, tis),
                      IF=guide[gch.index(g)], tis=tis)
    print(f"{ds}/{sid}: native {native.shape}, guide {tis.shape}", flush=True)
    return out


def shuffle_blocks(img, b, rng):
    h, w = img.shape
    blocks = [img[r:r + b, c:c + b] for r in range(0, h, b) for c in range(0, w, b)]
    order = rng.permutation(len(blocks))
    out, k = np.empty_like(img), 0
    for r in range(0, h, b):
        for c in range(0, w, b):
            out[r:r + b, c:c + b] = blocks[order[k]]; k += 1
    return out


def bands(x, y):
    out = {}
    for lo, hi in cfg["bands_px"] + [[0, None]]:
        f = (lambda a: a) if hi is None else (lambda a: (gaussian_filter(a, lo) if lo else a) - gaussian_filter(a, hi))
        out["full" if hi is None else f"{lo * 2.6:.0f}-{hi * 2.6:.0f} µm"] = spearmanr(f(x).ravel(), f(y).ravel())[0]
    return out


def crops(tis):
    n = C["size_px"]
    rng = np.random.default_rng(C["seed"])
    cand = np.argwhere(tis[:-n:16, :-n:16]) * 16
    cand = cand[[tis[r:r + n, c:c + n].mean() >= C["min_tissue"] for r, c in cand]]
    return cand[rng.choice(len(cand), C["n"], replace=False)]


dev = {sid: load(cfg["dev"]["dataset"], sid) for sid in cfg["dev"]["samples"]}
if args.mode == "display":
    # Display only: the frozen model applied to whole test sections; no score or test uses these.
    # Niches for outlines: k-means on the measured protein panel without the two dual-labelled targets.
    from sklearn.cluster import KMeans
    (run.root / "sections").mkdir(exist_ok=True)
    mp = cfg["model"]
    nets = {g: fit([train_inputs(dev[o][g], mp["factor"]) for o in dev], mp, cfg["seed"]) for g in next(iter(dev.values()))}
    for sid in cfg["test"]["samples"]:
        ds = cfg["test"]["dataset"]
        D = load(ds, sid)
        s = load_sample(ds, sid)
        ch = s.channels
        keep = ch.index[(ch.modality == "protein") & ~ch.name.isin(list(dataset_config(ds)["guide"]["dual_label"].values()))]
        ntis = next(iter(D.values()))["ntis"]
        X = np.log1p(np.asarray(s.msi, np.float32)[keep][:, ntis].T)
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        lab = np.full(ntis.shape, -1, np.int16)
        lab[ntis] = KMeans(cfg["display"]["niches"], n_init=10, random_state=0).fit_predict(X)
        for g, net in nets.items():
            d = D[g]
            out, bic = apply(net, d, d["other"])
            np.savez_compressed(run.root / "sections" / f"{sid}_{g.replace(' ', '_')}.npz",
                                IF=d["IF"].astype(np.float32), native=d["native"].astype(np.float32),
                                bicubic=bic.astype(np.float16), subpixel=out.astype(np.float16), tissue=d["tis"],
                                native_tissue=d["ntis"], niches=lab, guide=d["other"].astype(np.float16),
                                guide_um=2.6, native_um=2.6 * d["tis"].shape[0] / d["native"].shape[0])
            print("saved", sid, g, flush=True)
    sys.exit(0)
if args.mode == "dev":
    folds = [([o for o in dev if o != t], dev[t], t) for t in dev]
else:
    folds = [(list(dev), load(cfg["test"]["dataset"], t), t) for t in cfg["test"]["samples"]]
targets = list(next(iter(dev.values())))
rows, crop_rows = [], []
t0 = time.time()
for train, D, test in folds:
    for g in targets:
        d = D[g]
        n = C["size_px"]
        H, W = d["tis"].shape
        for v, mp in jobs:
            net = fit([train_inputs(dev[o][g], mp["factor"]) for o in train], mp, cfg["seed"])
            out, bic = apply(net, d, d["other"])
            shifted, _ = apply(net, d, np.roll(d["other"], (H // 2, W // 2), axis=(0, 1)))
            for k, (r0, c0) in enumerate(crops(d["tis"])):
                sl = (slice(r0, r0 + n), slice(c0, c0 + n))
                oth = d["other"].copy()
                oth[sl] = shuffle_blocks(oth[sl], cfg["shuffle_block_px"], np.random.default_rng(k))
                shuf, _ = apply(net, d, oth)
                meths = [("Sub-pixel", out), ("Sub-pixel, shuffled guide", shuf), ("Sub-pixel, shifted guide", shifted)]
                if v == jobs[0][0]:
                    meths.append(("bicubic", bic))
                for meth, img in meths:
                    for band, rho in bands(d["IF"][sl], img[sl]).items():
                        rows.append(dict(sample=test, target=g, crop=k, variant=v, method=meth, band=band, spearman_rho=rho))
                crop_rows.append(dict(sample=test, target=g, crop=k, row0=int(r0), col0=int(c0)))
                if args.mode == "test":                       # arrays for figures (no rerun needed)
                    (run.root / "crops").mkdir(exist_ok=True)
                    np.savez_compressed(run.root / "crops" / f"{test}_{g.replace(' ', '_')}_{k}.npz", IF=d["IF"][sl],
                                        guide=d["other"][sl], nuclei=d["dens"][sl], bicubic=bic[sl], subpixel=out[sl],
                                        subpixel_shuffled=shuf[sl], subpixel_shifted=shifted[sl], origin=(r0, c0))
            del net
            torch.cuda.empty_cache()
            sc = pd.DataFrame(rows)
            cur = sc[(sc["sample"] == test) & (sc.target == g) & (sc.band.isin(["3-8 µm", "8-21 µm", "full"]))]
            print(f"{test} {g} v{v} ({time.time() - t0:.0f}s):\n" +
                  cur.groupby(["method", "band"]).spearman_rho.median().unstack().round(3).to_string(), flush=True)
        run.save_csv(pd.DataFrame(rows), "scores")
        run.save_csv(pd.DataFrame(crop_rows).drop_duplicates(), "crops")

sc = pd.DataFrame(rows)
print(sc.groupby(["variant", "band", "method"]).spearman_rho.median().unstack().round(3).to_string())
if args.mode == "test":
    key = ["sample", "target", "crop"]
    tests = []
    b = sc[sc.method == "bicubic"].set_index(key + ["band"]).spearman_rho
    a = sc[sc.method == "Sub-pixel"].set_index(key + ["band"]).spearman_rho
    for band in ["3-8 µm", "8-21 µm"]:
        x, y = a.xs(band, level="band"), b.xs(band, level="band").loc[a.xs(band, level="band").index]
        p = wilcoxon(x, y, alternative="greater").pvalue
        both = all(x.xs(t, level="target").median() > y.xs(t, level="target").median() for t in targets)
        tests.append(dict(test="accuracy", band=band, n=len(x), median_subpixel=x.median(), median_bicubic=y.median(),
                          p_greater=p, higher_in_both_targets=both, passed=bool(p < 0.05 and both)))
    full = sc[sc.band == "full"].pivot_table(index=key, columns="method", values="spearman_rho")
    for ctl in ["Sub-pixel, shuffled guide", "Sub-pixel, shifted guide"]:
        p = wilcoxon(full["Sub-pixel"], full[ctl], alternative="greater").pvalue
        tests.append(dict(test="guide dependence", band="full", n=len(full), median_subpixel=full["Sub-pixel"].median(),
                          median_bicubic=full[ctl].median(), p_greater=p, control=ctl, passed=bool(p < 0.05)))
    tests = pd.DataFrame(tests)
    tests["test1_passed"] = bool(tests[tests.test == "accuracy"].passed.any())
    run.save_csv(tests, "tests")
    print(tests.round(4).to_string())
