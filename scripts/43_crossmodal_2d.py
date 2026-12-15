"""Earlier model from which the ViMET 2D network design came: lipid images -> proteins and transcripts, leave-one-sample-out.

    python scripts/43_crossmodal_2d.py --mode dev  [--variants 0 1 ...] [--no_baselines] [--tag ...]
    python scripts/43_crossmodal_2d.py --mode test [--tag ...]

Per held-out sample (LOSO) and split (lipid -> protein / transcript):
  inputs  lipids, normalised by `vimet.eval.baselines.normalize` (input channels only); nuclear guide channel only
          (guide ch 1; ch 0 is a dual-labelled target and never used) at the benchmark's scales + nuclear density,
          area-averaged to the MSI grid
  baselines  spatial_regression, pca_spatial_guide, pca_multiscale_guide, each with ridge and MLP readouts; PCA fit
          on the training samples only
  model   vimet.crossmodal NicheUNet (K niches; K = 1 = ablation), trained on the training samples' images, early
          stopping on held-out pixel blocks of the training samples
Metric: Pearson r per target channel over all tissue pixels of the held-out sample.
Tables: channels.csv (one row per held-out sample / split / method / channel), summary.csv, tests.csv (test only).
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
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from vimet.crossmodal import fit, predict_image
from vimet.data import load_sample
from vimet.eval import channel_metrics, modality_split, normalize, pixel_holdout
from vimet.eval.baselines import _smooth_features
from vimet.eval.readout import readout
from vimet.crossmodal.inputs import density_from_points
from vimet.crossmodal.inputs import prepare
from vimet.utils.config import load_yaml, paths
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/crossmodal_2d.yaml")
ap.add_argument("--mode", choices=["dev", "test"], required=True)
ap.add_argument("--variants", type=int, nargs="*")
ap.add_argument("--no_baselines", action="store_true", help="dev only: skip baselines (reuse an earlier dev run)")
ap.add_argument("--sample_norm", action="store_true",
                help="z-score inputs, guide features and targets within each sample (baselines and model alike)")
ap.add_argument("--steps", type=int, help="dev only: override model steps (quick screening)")
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(args.config)
part = cfg[args.mode]
SAMPLE_NORM = bool(args.sample_norm or cfg.get("sample_norm", False))   # frozen in config for the test
run = start_run(cfg["experiment"], config=dict(cfg, cli=vars(args)), tag=args.tag or args.mode)
if args.mode == "dev":
    grid = [dict(cfg["model"], **g, **({"steps": args.steps} if args.steps else {})) for g in part["grid"]]
    jobs = [(v, grid[v], 0) for v in (args.variants or range(len(grid)))]
    if 0 in [j[0] for j in jobs]:
        jobs.append((0.5, dict(grid[0], K=1), 0))             # ablation of the default: no niches
else:
    jobs = [(-1, cfg["model"], s) for s in part["seeds"]] + [(-2, dict(cfg["model"], K=1), 0)]
DEV = "cuda"
G = cfg["guide"]

# --- data -------------------------------------------------------------------------------------------
D = {}
for sid in part["samples"]:
    s = load_sample(part["dataset"], sid)
    P = prepare(s)
    M = P.M
    prior = density_from_points(P.nuclei_rc, P.tissue.shape, G["nuclear_prior_sigma_px"])
    base = [np.log1p(s.guide[c].astype(np.float32)) for c in G["channels"]] + [prior.astype(np.float32)]
    maps = [gaussian_filter(b, sg) if sg else b for b in base for sg in G["sigmas_px"]]
    gf = np.stack([cv2.resize(m, (M.shape[1], M.shape[0]), interpolation=cv2.INTER_AREA)[M.rc[:, 0], M.rc[:, 1]]
                   for m in maps], 1).astype(np.float32)
    D[sid] = dict(M=M, gf=gf, val=pixel_holdout(M.rc, **cfg["val_holdout"]))
    print(f"{sid}: {len(M.X)} px, grid {M.shape}", flush=True)
ch = D[part["samples"][0]]["M"].channels
splits = [modality_split(ch, "lipid", tm, cfg["exclude_targets"]) for tm in part["target_modalities"]]
for d in D.values():
    d["xi"], d["yo"] = {}, {}
    for sp in splits:
        d["xi"][sp.name], d["yo"][sp.name], _ = normalize(d["M"].X[:, sp.train], d["M"].X[:, sp.test])
        if SAMPLE_NORM:                       # Pearson r per channel is unchanged by a per-sample affine map
            for key in ("xi", "yo"):
                A_ = d[key][sp.name]
                d[key][sp.name] = (A_ - A_.mean(0)) / (A_.std(0) + 1e-6)
    if SAMPLE_NORM:
        d["gf"] = (d["gf"] - d["gf"].mean(0)) / (d["gf"].std(0) + 1e-6)


def image(values, M, fill=0.0):
    img = np.full((values.shape[1],) + tuple(M.shape), fill, np.float32)
    img[:, M.rc[:, 0], M.rc[:, 1]] = values.T
    return img


def kmeans(X, K):
    return KMeans(K, n_init=4, random_state=0).fit_predict(X)


import hashlib, json
_bkey = json.dumps(dict(ds=part["dataset"], samples=part["samples"], sample_norm=SAMPLE_NORM, guide=G,
                        exclude=cfg["exclude_targets"], pca=cfg["pca_dims"], s=cfg["spatial_sigma_px"],
                        ms=cfg["multiscale_sigmas_px"]), sort_keys=True)
BCACHE = paths()["outputs"] / "cache" / "crossmodal_2d" / hashlib.md5(_bkey.encode()).hexdigest()[:10]
BCACHE.mkdir(parents=True, exist_ok=True)       # baseline predictions (model-free, deterministic given the key)
rows, extra = [], []
t0 = time.time()
for test_sid in part["samples"]:
    train = [s_ for s_ in part["samples"] if s_ != test_sid]
    for sp in splits:
        names = ch.name.to_numpy()[sp.test]
        dt = D[test_sid]
        Yt = dt["yo"][sp.name]

        def add(method, pred, variant=-1, seed=0):
            rows.append(channel_metrics(Yt, pred, names).assign(held_out=test_sid, split=sp.name, method=method,
                                                                variant=variant, seed=seed))

        # baselines --------------------------------------------------------------------------------
        need = not args.no_baselines and not all((BCACHE / f"{test_sid}_{sp.name}_{r}_{o}.npy").exists() for r in
                   ["spatial_regression", "pca_spatial_guide", "pca_multiscale_guide"] for o in ["ridge", "mlp"])
        if not args.no_baselines and not need:
            for r in ["spatial_regression", "pca_spatial_guide", "pca_multiscale_guide"]:
                for o in ["ridge", "mlp"]:
                    add(f"{r}_{o}", np.load(BCACHE / f"{test_sid}_{sp.name}_{r}_{o}.npy"))
        if need:
            pca = PCA(cfg["pca_dims"], random_state=0).fit(np.concatenate([D[o]["xi"][sp.name] for o in train]))
            feats = {}
            for sid_ in part["samples"]:
                d = D[sid_]
                xi, M = d["xi"][sp.name], d["M"]
                pc = pca.transform(xi)
                sm = lambda F, sg: _smooth_features(F, M.rc, M.shape, sg)
                feats[sid_] = dict(spatial_regression=np.hstack([xi, sm(xi, cfg["spatial_sigma_px"])]),
                                   pca_spatial_guide=np.hstack([pc, sm(pc, cfg["spatial_sigma_px"]), d["gf"]]),
                                   pca_multiscale_guide=np.hstack([pc] + [sm(pc, sg) for sg in cfg["multiscale_sigmas_px"]] + [d["gf"]]))
            for rep in feats[test_sid]:
                for ro in ["ridge", "mlp"]:
                    cf = BCACHE / f"{test_sid}_{sp.name}_{rep}_{ro}.npy"
                    if cf.exists():
                        pred = np.load(cf)
                    else:
                        pred = readout(ro, np.vstack([feats[o][rep] for o in train]),
                                       np.vstack([D[o]["yo"][sp.name] for o in train]), feats[test_sid][rep], 0)
                        np.save(cf, pred)
                    add(f"{rep}_{ro}", pred)
        # model --------------------------------------------------------------------------------------
        ridge_base = None
        if any(mp.get("residual") for _, mp, _ in jobs):         # spatial ridge, as each sample would see it under LOSO
            sr = {o: np.hstack([D[o]["xi"][sp.name], _smooth_features(D[o]["xi"][sp.name], D[o]["M"].rc, D[o]["M"].shape,
                                                                      cfg["spatial_sigma_px"])]) for o in part["samples"]}
            ridge_base = {test_sid: readout("ridge", np.vstack([sr[o] for o in train]),
                                            np.vstack([D[o]["yo"][sp.name] for o in train]), sr[test_sid])}
            for o in train:                                       # cross-fit: trained on the other training sample(s)
                rest = [q for q in train if q != o]
                ridge_base[o] = readout("ridge", np.vstack([sr[q] for q in rest]),
                                        np.vstack([D[q]["yo"][sp.name] for q in rest]), sr[o])
        xin = {o: np.hstack([D[o]["xi"][sp.name], D[o]["gf"]]) for o in part["samples"]}
        Xtr = np.concatenate([xin[o] for o in train])
        Ytr = np.concatenate([D[o]["yo"][sp.name] for o in train])
        xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-6
        ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-6

        def tensors(o, pix, residual=False):
            M = D[o]["M"]
            cols = [(xin[o] - xm) / xs, np.ones((len(M.rc), 1), np.float32)]
            Yv = (D[o]["yo"][sp.name] - ym) / ys
            if residual:                                          # base as input; target = what the base misses
                cols.append((ridge_base[o] - ym) / ys)
                Yv = (D[o]["yo"][sp.name] - ridge_base[o]) / ys
            X = image(np.hstack(cols), M)
            Y = image(Yv, M)
            msk = np.zeros(M.shape, bool)
            msk[M.rc[pix, 0], M.rc[pix, 1]] = True
            return tuple(torch.as_tensor(a, device=DEV) for a in (X, Y, msk))

        lab_lipid = kmeans(dt["xi"][sp.name], cfg["model"]["K"])
        for v, mp, seed in jobs:
            res = bool(mp.get("residual"))
            tr_imgs = [tensors(o, ~D[o]["val"], res) for o in train]
            va_imgs = [tensors(o, D[o]["val"], res) for o in train]
            Xte = tensors(test_sid, np.ones(len(dt["M"].rc), bool), res)[0]
            net = fit(tr_imgs, va_imgs, Xte.shape[0], Yt.shape[1], **dict(mp, seed=seed, zero_init=res))
            P, A = predict_image(net, Xte)
            M = dt["M"]
            pred = P[:, M.rc[:, 0], M.rc[:, 1]].T.cpu().numpy() * ys + (ridge_base[test_sid] if res else ym)
            add(("niche_unet" if mp["K"] > 1 else "unet_no_niches") + ("_residual" if res else ""), pred, v, seed)
            if mp["K"] > 1:
                a = A[:, M.rc[:, 0], M.rc[:, 1]].argmax(0).cpu().numpy()
                extra.append(dict(held_out=test_sid, split=sp.name, variant=v, seed=seed, best_step=net.best_step,
                                  n_niches_used=int((np.bincount(a, minlength=mp["K"]) > 0.01 * len(a)).sum()),
                                  ari_vs_lipid_kmeans=adjusted_rand_score(lab_lipid, a)))
            del net
            torch.cuda.empty_cache()
        cur = pd.concat(rows)
        cur = cur[(cur.held_out == test_sid) & (cur.split == sp.name)]
        print(f"{test_sid} {sp.name} ({time.time() - t0:.0f}s): " + " ".join(
            f"{m}[{v}]={g.pearson_r.median():.3f}" for (m, v), g in cur.groupby(["method", "variant"])), flush=True)
        run.save_csv(pd.concat(rows), "channels")
        if extra:
            run.save_csv(pd.DataFrame(extra), "niches")

chn = pd.concat(rows)
summ = chn.groupby(["split", "method", "variant", "seed", "held_out"]).pearson_r.median().unstack("held_out")
summ["mean_over_samples"] = summ.mean(1)
summ = summ.reset_index()
run.save_csv(summ, "summary")
print(summ.round(3).to_string())
if args.mode == "test":
    tests = []
    for sp_name, d in chn.groupby("split"):
        bl = d[~d.method.str.contains("unet")]
        best = bl.groupby("method").pearson_r.median().idxmax()
        b = bl[bl.method == best].set_index(["held_out", "channel"]).pearson_r
        for seed, e in d[d.method == "niche_unet"].groupby("seed"):
            a = e.set_index(["held_out", "channel"]).pearson_r.loc[b.index]
            ok = a.notna() & b.notna()
            wins = sum(a[ok].xs(h).median() > b[ok].xs(h).median() for h in part["samples"])
            p = wilcoxon(a[ok], b[ok], alternative="greater").pvalue
            tests.append(dict(split=sp_name, seed=seed, best_baseline=best, n=int(ok.sum()), median_model=a[ok].median(),
                              median_baseline=b[ok].median(), p_greater=p, samples_won=wins,
                              passed=bool(p < 0.05 and wins >= 2)))
    tests = pd.DataFrame(tests)
    run.save_csv(tests, "tests")
    print(tests.round(4).to_string())
