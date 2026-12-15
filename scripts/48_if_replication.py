"""ViMET in 2D: test on the triomic and clozapine series, leaving one brain out, with the settings fixed in scripts/46.

    python scripts/48_if_replication.py --dataset mouse_brain_clozapine [--tag ...]
    python scripts/48_if_replication.py --dataset mouse_brain_ad_triomic [--tag ...]
    python scripts/48_if_replication.py --config ... --dataset ... --merge <run> <run> <run>    (tests over the folds)

--only runs a subset of held-out samples (one per computer); --merge pools their channels.csv and runs the tests.
Config keys (defaults = the original runs): seeds, amp (bfloat16 training), plain_variant (also fit K = 1).

Leave one sample out within the dataset. Inputs (every method): the dataset's two IF channels and nuclear density,
standardised within the sample over tissue, area-resampled to 8x the MSI grid. Targets (one model predicts all,
scored per modality): lipids (TIC over lipid channels, floored, log1p), proteins and transcripts (log1p), each
z-scored within the sample; channels the IF measures directly are excluded (config `exclude_targets`).
  model          niche U-Net (K = 8), frozen settings, 3-network ensemble, seeds 0-2 (seed 0 decides)
  plain_variant  the same with K = 1 (descriptive)
  baselines      if_pixel, if_multiscale, if_subpixel x ridge / MLP
Pass per modality: one-sided paired Wilcoxon over (held-out sample, channel) vs the best baseline of that modality,
p < 0.05, AND higher median r in >= 2 of 3 samples.
Tables: channels.csv, summary.csv, tests.csv; niche memberships of each held-out sample (seed 0, first network) in
niches/<sample>.npz.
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
ap.add_argument("--config", default="config/experiments/if_replication.yaml")
ap.add_argument("--dataset", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--only", nargs="*", help="held-out samples to run (default all)")
ap.add_argument("--merge", nargs="*", help="run folders whose channels.csv to pool; no training")
args = ap.parse_args()
cfg = load_yaml(args.config)
dcfg = cfg["datasets"][args.dataset]
frozen = load_yaml(cfg["frozen_from"])                          # the frozen recipe, unchanged
model = dict(frozen["model"], K=dcfg.get("main_K", cfg["main_K"]), amp=cfg.get("amp", False))
run = start_run(cfg["experiment"], config=dict(cfg, frozen_model=frozen["model"], cli=vars(args)),
                tag=args.tag or args.dataset.replace("mouse_brain_", ""))
(run.root / "niches").mkdir(exist_ok=True)
jobs = [("model", model, s) for s in cfg["seeds"]] + ([("plain_variant", dict(model, K=dcfg.get("variant_K", 1)), 0)] if cfg.get("plain_variant", True) else [])
DEV = "cuda"
R = dcfg.get("subpixel", frozen["subpixel"])        # guide pixels per MSI pixel (8 mouse, 5 CRC IMC)


def zs(A, axis=0):
    return (A - A.mean(axis, keepdims=True)) / (A.std(axis, keepdims=True) + 1e-6)


def load(sid):
    s = load_sample(args.dataset, sid)
    P = prepare(s)
    M = P.M
    ch = M.channels
    X = M.X.astype(np.float32)
    blocks, mods, names = [], [], []
    lip = ch.index[ch.modality == "lipid"].to_numpy()
    for mod in dcfg["target_modalities"]:
        idx = ch.index[(ch.modality == mod) & ~ch.name.isin(dcfg["exclude_targets"])].to_numpy()
        V = X[:, idx]
        if mod == "lipid":                                     # TIC over lipid channels, floored (as everywhere)
            tic = X[:, lip].sum(1)
            med = np.median(tic[tic > 0])
            V = V * (med / np.maximum(tic, 0.1 * med))[:, None]
        blocks.append(zs(np.log1p(V)))
        mods += [mod] * len(idx)
        names += ch.name.to_numpy()[idx].tolist()
    Y = np.hstack(blocks).astype(np.float32)
    tis = P.tissue
    dens = density_from_points(P.nuclei_rc, tis.shape, frozen["nuclear_prior_sigma_px"]).astype(np.float32)
    gch = [c if isinstance(c, int) else next(i for i, n in enumerate(s.guide_channels) if n.split("_", 1)[-1] == c)
           for c in dcfg.get("guide_channels", frozen["guide_channels"])]
    base = [np.log1p(s.guide[c].astype(np.float32)) for c in gch] + [dens]
    base = [(b - b[tis].mean()) / (b[tis].std() + 1e-6) for b in base]
    h, w = M.shape
    hi = np.stack([cv2.resize(b, (w * R, h * R), interpolation=cv2.INTER_AREA) for b in base])
    sub = F.pixel_unshuffle(torch.as_tensor(hi)[None], R)[0].numpy()
    rc = M.rc
    px = sub[:, rc[:, 0], rc[:, 1]].T
    area = hi.reshape(len(base), h, R, w, R).mean((2, 4))[:, rc[:, 0], rc[:, 1]].T
    ms = []
    for b in base:
        for sg in frozen["guide_sigmas_px"]:
            g = gaussian_filter(b, sg) if sg else b
            ms.append(cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)[rc[:, 0], rc[:, 1]])
    ms = np.stack(ms, 1)
    multiscale = np.hstack([ms] + [_smooth_features(ms, rc, M.shape, sg) for sg in frozen["msi_sigmas_px"]])
    feats = dict(if_pixel=zs(area), if_multiscale=zs(multiscale), if_subpixel=zs(px))
    print(f"{sid}: {len(rc)} px, grid {M.shape}, targets " +
          ", ".join(f"{m} {mods.count(m)}" for m in dcfg["target_modalities"]), flush=True)
    return dict(M=M, Y=Y, mods=np.array(mods), names=np.array(names), sub=sub, feats=feats,
                val=pixel_holdout(rc, **frozen["val_holdout"]))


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


if args.merge:
    rows = [pd.read_csv(Path(r) / "tables" / "channels.csv") for r in args.merge]
    held = pd.concat(rows).held_out
    assert sorted(held.unique()) == sorted(dcfg["samples"]) and not held.groupby(held).size().pipe(
        lambda n: (n != n.iloc[0]).any()), "merge: every held-out sample exactly once"
D = {} if args.merge else {sid: load(sid) for sid in dcfg["samples"]}
if not args.merge:
    names, mods = D[dcfg["samples"][0]]["names"], D[dcfg["samples"][0]]["mods"]
    assert all((d["names"] == names).all() for d in D.values()), "panels differ between samples"
    rows = []
t0 = time.time()
GROUP = load_yaml(f"config/datasets/{args.dataset}.yaml")["samples"]
def group(sid):                                                # fold unit: the sample, or its patient
    return GROUP[sid][dcfg["fold_by"]] if dcfg.get("fold_by") else sid
heldout_sets = {}
for sid in dcfg["samples"]:
    heldout_sets.setdefault(group(sid), []).append(sid)
# One training per fold: the held-out samples of a fold (one sample, or both tissues of a patient) share the same
# training set and seeds, so the models are trained once and applied to each of them (identical to training per
# sample).
todo = [] if args.merge else [t for t in dcfg["samples"] if not args.only or t in args.only]
for g in dict.fromkeys(group(t) for t in todo):
    tests = [t for t in todo if group(t) == g]
    train = [o for o in dcfg["samples"] if group(o) != g]

    def add(test, method, pred, seed=0):
        rows.append(channel_metrics(D[test]["Y"], pred, names).assign(modality=mods, held_out=test, method=method,
                                                                       seed=seed))

    for rep in D[tests[0]]["feats"]:
        for ro in ["ridge", "mlp"]:
            P = readout(ro, np.vstack([D[o]["feats"][rep] for o in train]), np.vstack([D[o]["Y"] for o in train]),
                        np.vstack([D[t]["feats"][rep] for t in tests]), 0)
            cuts = np.cumsum([len(D[t]["Y"]) for t in tests])[:-1]
            for t, Pt in zip(tests, np.split(P, cuts)):
                add(t, f"{rep}_{ro}", Pt)
    tr = [tensors(D[o], ~D[o]["val"]) for o in train]
    va = [tensors(D[o], D[o]["val"]) for o in train]
    Xte = {t: tensors(D[t], np.ones(len(D[t]["M"].rc), bool))[0] for t in tests}
    for name, mp, seed in jobs:
        ens = mp.get("ensemble", 1)
        preds = {t: [] for t in tests}
        for e in range(ens):
            net = fit(tr, va, Xte[tests[0]].shape[0], len(names), **dict(mp, seed=seed * 100 + e if ens > 1 else seed))
            for t in tests:
                M = D[t]["M"]
                P, A = predict_image(net, Xte[t])
                preds[t].append(P[:, M.rc[:, 0], M.rc[:, 1]].T.cpu().numpy())
                if name == "model" and seed == 0 and e == 0:      # niche maps
                    np.savez_compressed(run.root / "niches" / f"{t}.npz", A=A.cpu().numpy().astype(np.float16),
                                        rc=M.rc, shape=np.array(M.shape))
            del net
            torch.cuda.empty_cache()
        for t in tests:
            add(t, name, np.mean(preds[t], 0), seed)
    for test in tests:
        cur = pd.concat(rows)
        cur = cur[(cur.held_out == test) & (cur.seed == 0)]
        print(f"{test} ({time.time() - t0:.0f}s): " + " | ".join(
            f"{mod}: " + " ".join(f"{m}={g_.pearson_r.median():.3f}" for m, g_ in d.groupby("method"))
            for mod, d in cur.groupby("modality")), flush=True)
    run.save_csv(pd.concat(rows), "channels")

chn = pd.concat(rows)
if args.only and set(args.only) != set(dcfg["samples"]):
    print("subset run: tables/channels.csv saved; pool the folds with --merge"); sys.exit()
summ = chn.groupby(["modality", "method", "seed", "held_out"]).pearson_r.median().unstack("held_out")
summ["mean"] = summ.mean(axis=1)
summ = summ.reset_index()
run.save_csv(summ, "summary")
tests = []
for mod, d in chn.groupby("modality"):
    bl = d[~d.method.isin(["model", "plain_variant"])]
    best = bl.groupby("method").pearson_r.median().idxmax()
    b = bl[bl.method == best].set_index(["held_out", "channel"]).pearson_r
    for seed, e in d[d.method == "model"].groupby("seed"):
        a = e.set_index(["held_out", "channel"]).pearson_r.loc[b.index]
        ok = a.notna() & b.notna()
        gi = a[ok].index.get_level_values(0).map(group)
        wins = sum(a[ok][gi == g].median() > b[ok][gi == g].median() for g in heldout_sets)
        p = wilcoxon(a[ok], b[ok], alternative="greater").pvalue
        tests.append(dict(dataset=args.dataset, modality=mod, seed=seed, best_baseline=best, n=int(ok.sum()),
                          median_model=a[ok].median(), median_baseline=b[ok].median(), p_greater=p,
                          samples_won=int(wins), passed=bool(p < 0.05 and wins >= 2)))
tests = pd.DataFrame(tests)
run.save_csv(tests, "tests")
print(summ.round(3).to_string())
print(tests.round(4).to_string())
