"""Niches from the frozen 2D model's predicted lipid images; disease / dose contrasts on measured readouts
(pre-registered).

    python scripts/51_niches_predicted.py predict --dataset mouse_brain_ad_triomic [--only ad1] [--seeds 0] [--tag ...]
    python scripts/51_niches_predicted.py score --pred_runs <run> [<run> ...] [--tag ...]

predict: leave one brain out; the frozen if_replication model (K = 8, ensemble) trained on the other two brains
predicts the held-out brain's lipid images from its IF + nuclear density. Saved per brain / seed in preds/, with the
IF-only multi-scale features (comparator) of that brain.
score: niches as in scripts/17 (lipid features + smoothed copy, per-tissue centring, pooled PCA / k-means), with
K = the reference run's K, from (a) predicted lipids (per seed), (b) IF-only features, (c) measured lipids
(reference, recomputed as a check). Readouts are the measured proteins / transcripts exactly as in scripts/17.
Niche-mean differences vs the reference condition, tissue-wide part removed (scripts/18), niches matched to the
reference by maximum pixel overlap (Hungarian, pooled over brains).
Test D per dataset: Spearman rho over matched (niche, readout, sample) residuals vs reference; pass if
rho(model, seed 0) >= rho_min and rho(model) > rho(IF-only), one-sided paired bootstrap over readouts.
Tables: residuals.csv, matching.csv, ari.csv, headlines.csv, tests.csv.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vimet.crossmodal import fit, predict_image
from vimet.data import load_sample
from vimet.eval import msi_matrix, pixel_holdout
from vimet.eval.baselines import _smooth_features, normalize
from vimet.crossmodal.inputs import density_from_points
from vimet.crossmodal.inputs import prepare
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["predict", "score"])
ap.add_argument("--config", default="config/experiments/niches_predicted.yaml")
ap.add_argument("--dataset")
ap.add_argument("--only", nargs="*")
ap.add_argument("--seeds", nargs="*", type=int)
ap.add_argument("--pred_runs", nargs="*")
ap.add_argument("--tag", default="")
ap.add_argument("--save_maps", action="store_true",
                help="also save all modalities (model, measured, best baseline per modality) for the figure image grid")
ap.add_argument("--norm_nonzero", action="store_true",
                help="POST HOC check, not the frozen test: guide mean/SD from non-zero tissue pixels only")
ap.add_argument("--smoke_steps", type=int, help="code check only (tag smoke); never for the test")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
rep = load_yaml(ROOT / cfg["replication_config"])
frozen = load_yaml(ROOT / rep["frozen_from"])
ccfg = load_yaml(ROOT / cfg["condition_config"])
DEV, R = "cuda", frozen["subpixel"]


def zs(A, axis=0):
    return (A - A.mean(axis, keepdims=True)) / (A.std(axis, keepdims=True) + 1e-6)


def load_if(ds, sid):
    """Model inputs and targets exactly as scripts/48 (targets: all modalities of the frozen run)."""
    dcfg = rep["datasets"][ds]
    s = load_sample(ds, sid)
    P = prepare(s)
    M, ch = P.M, P.M.channels
    X = M.X.astype(np.float32)
    lip = ch.index[ch.modality == "lipid"].to_numpy()
    blocks, mods, names = [], [], []
    for mod in dcfg["target_modalities"]:
        idx = ch.index[(ch.modality == mod) & ~ch.name.isin(dcfg["exclude_targets"])].to_numpy()
        V = X[:, idx]
        if mod == "lipid":
            tic = X[:, lip].sum(1)
            med = np.median(tic[tic > 0])
            V = V * (med / np.maximum(tic, 0.1 * med))[:, None]
        blocks.append(zs(np.log1p(V)))
        mods += [mod] * len(idx)
        names += list(ch.name.iloc[idx])
    Y = np.hstack(blocks).astype(np.float32)
    tis = P.tissue
    dens = density_from_points(P.nuclei_rc, tis.shape, frozen["nuclear_prior_sigma_px"]).astype(np.float32)
    base = [np.log1p(s.guide[c].astype(np.float32)) for c in frozen["guide_channels"]] + [dens]
    if args.norm_nonzero:   # post hoc: blank (zero) guide pixels left out of the scaling; density unchanged
        base = [(b - b[tis & (b > 0)].mean()) / (b[tis & (b > 0)].std() + 1e-6) if i < len(base) - 1 else (b - b[tis].mean()) / (b[tis].std() + 1e-6)
                for i, b in enumerate(base)]
    else:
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
    multiscale = zs(np.hstack([ms] + [_smooth_features(ms, rc, M.shape, sg) for sg in frozen["msi_sigmas_px"]]))
    return dict(M=M, Y=Y, lipid=np.array(mods) == "lipid", mods=np.array(mods), names=np.array(names), sub=sub, multiscale=multiscale.astype(np.float32),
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


# ---------------------------------------------------------------- predict
if args.stage == "predict":
    ds = args.dataset
    samples = rep["datasets"][ds]["samples"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    assert set(seeds) <= set(cfg["seeds"])
    run = start_run(cfg["experiment"], config=dict(cfg, cli=vars(args)),
                    tag=args.tag or "predict_" + ds.replace("mouse_brain_", ""))
    (run.root / "preds").mkdir(exist_ok=True)
    model = dict(frozen["model"], K=rep["main_K"], amp=cfg["amp"])
    if args.smoke_steps:
        assert "smoke" in args.tag
        model.update(steps=args.smoke_steps, val_every=max(1, args.smoke_steps // 2))
    rep_runs = {"mouse_brain_ad_triomic": "outputs/runs/if_replication/20261113_171256_ad_triomic",
                "mouse_brain_clozapine": "outputs/runs/if_replication/20261113_170322_clozapine"}
    D = {sid: load_if(ds, sid) for sid in samples}
    t0 = time.time()
    for test in [t for t in samples if not args.only or t in args.only]:
        train = [o for o in samples if o != test]
        dt, M = D[test], D[test]["M"]
        tr = [tensors(D[o], ~D[o]["val"]) for o in train]
        va = [tensors(D[o], D[o]["val"]) for o in train]
        Xte = tensors(dt, np.ones(len(M.rc), bool))[0]
        ens = model.get("ensemble", 1)
        for seed in seeds:
            preds = []
            for e in range(ens):
                net = fit(tr, va, Xte.shape[0], dt["Y"].shape[1], **dict(model, seed=seed * 100 + e if ens > 1 else seed))
                P, _ = predict_image(net, Xte)
                preds.append(P[:, M.rc[:, 0], M.rc[:, 1]].T.cpu().numpy())
                del net
                torch.cuda.empty_cache()
            lip = np.mean(preds, 0)[:, dt["lipid"]]
            r = np.median([np.corrcoef(lip[:, j], dt["Y"][:, dt["lipid"]][:, j])[0, 1] for j in range(lip.shape[1])])
            np.savez_compressed(run.root / "preds" / f"{ds}__{test}__s{seed}.npz", lipid=lip.astype(np.float32),
                                rc=M.rc, shape=np.array(M.shape), multiscale=dt["multiscale"])
            print(f"{ds}/{test} seed {seed} ({time.time() - t0:.0f}s): lipid median r {r:.3f}", flush=True)
            if args.save_maps:                    # best baseline per modality = the replication test's (tests.csv)
                from vimet.eval.readout import readout
                best = pd.read_csv(ROOT / rep_runs[ds] / "tables" / "tests.csv").query("seed == 0").set_index("modality").best_baseline
                feat = lambda d, f: d["multiscale"] if f == "if_multiscale" else                     zs(d["sub"][:, d["M"].rc[:, 0], d["M"].rc[:, 1]].T.astype(np.float32))
                PB = np.zeros_like(dt["Y"])
                for mod, b in best.items():
                    f, kind = b.rsplit("_", 1)
                    j = dt["mods"] == mod
                    PB[:, j] = readout(kind, np.vstack([feat(D[o], f) for o in train]),
                                       np.vstack([D[o]["Y"][:, j] for o in train]), feat(dt, f), seed)
                np.savez_compressed(run.root / "preds" / f"maps__{ds}__{test}__s{seed}.npz",
                                    model=np.mean(preds, 0).astype(np.float16), measured=dt["Y"].astype(np.float16),
                                    baseline=PB.astype(np.float16), modality=dt["mods"], names=dt["names"],
                                    best=np.array([f"{m}:{b}" for m, b in best.items()]), rc=M.rc, shape=np.array(M.shape))
    sys.exit()

# ---------------------------------------------------------------- score
run = start_run(cfg["experiment"], config=dict(cfg, cli=vars(args)), tag=args.tag or "score")
preds = {}
for r in args.pred_runs:
    for f in (Path(r) / "preds").glob("*.npz"):
        ds, sid, s = f.stem.split("__")
        preds[(ds, sid, int(s[1:]))] = f
refdir = ROOT / cfg["reference_condition_run"]
ref_spec = pd.read_csv(ROOT / cfg["reference_specific_run"] / "tables" / "niche_specific.csv")
ref_prof = pd.read_csv(refdir / "tables" / "niche_profile.csv")
seeds = sorted({k[2] for k in preds})
rng = np.random.default_rng(0)


def niches(Fs, K):
    """scripts/17 Niches: pooled fit (subsampled), seed 0, assign every pixel."""
    P = np.concatenate(Fs)
    Fit = P[np.random.default_rng(0).choice(len(P), ccfg["fit_max_pixels"], replace=False)] if len(P) > ccfg["fit_max_pixels"] else P
    emb = make_pipeline(StandardScaler(), PCA(min(ccfg["pca_dims"], P.shape[1]), random_state=0)).fit(Fit)
    cent = KMeans(K, n_init=4, random_state=0).fit(emb.transform(Fit)).cluster_centers_
    out = []
    for X in Fs:
        Z = emb.transform(X)
        out.append(np.concatenate([((Z[i:i + 20000, None] - cent[None]) ** 2).sum(-1).argmin(1)
                                   for i in range(0, len(Z), 20000)]))
    return out


def lipid_features(xi, rc, shape):
    F_ = np.hstack([xi, _smooth_features(xi, rc, shape, ccfg["sigma_px"])]).astype(np.float32)
    return F_ - np.median(F_, axis=0, keepdims=True) if ccfg.get("center_per_tissue") else F_


def residuals(L, S, sids, dc, K):
    """Niche-mean readout differences vs reference (scripts/17), tissue-wide median removed (scripts/18)."""
    ref = [s for s in sids if dc["group"][s] == dc["reference"]]
    rows = []
    Lr = np.concatenate([L[r] for r in ref])
    Zr = np.concatenate([S[r]["Z"] for r in ref])
    for s in [x for x in sids if x not in ref]:
        for k in range(K):
            a, b = L[s] == k, Lr == k
            if min(a.sum(), b.sum()) < ccfg["min_niche_px"]:
                continue
            d = S[s]["Z"][a].mean(0) - Zr[b].mean(0)
            rows += [dict(sample=s, niche=k, readout=n, diff=float(v)) for n, v in zip(S[s]["names"], d)]
    df = pd.DataFrame(rows)
    df["resid"] = df["diff"] - df.groupby(["sample", "readout"])["diff"].transform("median")
    return df


def match(L, Lref, sids, K):
    a, b = np.concatenate([L[s] for s in sids]), np.concatenate([Lref[s] for s in sids])
    O = np.zeros((K, K)); np.add.at(O, (a, b), 1)
    r, c = linear_sum_assignment(-O)
    return dict(zip(r, c))


res_rows, match_rows, ari_rows, test_rows, head_rows = [], [], [], [], []
for ds, dc in ccfg["datasets"].items():
    sids = dc["samples"]
    if not all((ds, s, 0) in preds for s in sids):
        print(f"{ds}: seed 0 predictions missing, skipped", flush=True)
        continue
    lab = np.load(refdir / f"labels_{ds}.npz")
    K = int(lab["K"])
    S = {}
    for sid in sids:
        s = load_sample(ds, sid)
        M = msi_matrix(s)
        ch = M.channels
        il = ch.index[ch.modality == ccfg["input_modality"]].to_numpy()
        io = ch.index[(ch.modality != ccfg["input_modality"]) & ~ch.name.isin(ccfg["exclude_targets"])].to_numpy()
        xi, xo, _ = normalize(M.X[:, il], M.X[:, io])
        if ccfg.get("readout_scaling") == "none":                        # one rule
            xo = np.log1p(M.X[:, io])
        assert (lab[f"rc_{sid}"] == M.rc).all(), "pixel sets differ from the reference run"
        S[sid] = dict(rc=M.rc, shape=M.shape, xi=xi, Y=xo,
                      names=[f"{n} ({m})" for n, m in zip(ch.name.iloc[io], ch.modality.iloc[io])])
    Yall = np.concatenate([S[s]["Y"] for s in sids])
    mu, sd = Yall.mean(0), Yall.std(0) + 1e-9
    for s in sids:
        S[s]["Z"] = (S[s]["Y"] - mu) / sd

    def aligned(sid, key, seed=0):
        z = np.load(preds[(ds, sid, seed)])
        assert (z["rc"] == S[sid]["rc"]).all(), "prediction pixels differ"
        return z[key]

    Lref = {s: lab[f"L_{s}"] for s in sids}
    Lmeas = dict(zip(sids, niches([lipid_features(S[s]["xi"], S[s]["rc"], S[s]["shape"]) for s in sids], K)))
    variants = {"measured_recomputed": Lmeas,
                "if_only": dict(zip(sids, niches([aligned(s, "multiscale") - np.median(aligned(s, "multiscale"), 0)
                                                  for s in sids], K)))}
    for seed in seeds:
        if all((ds, s, seed) in preds for s in sids):
            variants[f"model_s{seed}"] = dict(zip(sids, niches(
                [lipid_features(aligned(s, "lipid", seed), S[s]["rc"], S[s]["shape"]) for s in sids], K)))
    ok_ref = set(ref_prof[(ref_prof.dataset == ds) & ref_prof.comparable & ~ref_prof.no_readout].niche)
    ref_long = ref_spec[ref_spec.dataset == ds]
    nonref = [x for x in sids if dc["group"][x] != dc["reference"]]
    ref_long = pd.concat([ref_long[["niche", "readout", f"resid_{x}", "niche_specific"]]
                          .rename(columns={f"resid_{x}": "resid_ref"}).assign(sample=x) for x in nonref])
    ref_long = ref_long[ref_long.niche.isin(ok_ref)].dropna(subset=["resid_ref"])
    merged = {}
    for v, L in variants.items():
        mp = match(L, Lref, sids, K)
        match_rows += [dict(dataset=ds, variant=v, niche=a, ref_niche=b) for a, b in mp.items()]
        ari_rows += [dict(dataset=ds, variant=v, sample=s, ari=adjusted_rand_score(Lref[s], L[s])) for s in sids]
        r = residuals(L, S, sids, dc, K)
        r["ref_niche"] = r.niche.map(mp)
        m = ref_long.merge(r[["sample", "ref_niche", "readout", "resid", "diff"]].rename(columns={"ref_niche": "niche"}),
                           on=["sample", "niche", "readout"], how="left")
        m["resid"] = m["resid"].fillna(0.0)                          # niche too small after matching: no shift found
        merged[v] = m
        res_rows.append(m.assign(dataset=ds, variant=v))
        rho = spearmanr(m.resid_ref, m.resid).correlation
        w = m.pivot_table(index=["niche", "readout"], columns="sample", values="resid")
        hr = m[m.niche_specific].groupby(["niche", "readout"])
        if ds == "mouse_brain_ad_triomic":
            hit = ((np.sign(w[nonref[0]]) == np.sign(w[nonref[1]])) & (w.abs() >= ccfg["headline_composition_sd"]).all(axis=1))
        else:
            hit = (np.sign(w[nonref[0]]) == np.sign(w[nonref[1]] - w[nonref[0]])) & (w[nonref[1]].abs() >= ccfg["headline_composition_sd"])
        refsign = m[m.niche_specific].pivot_table(index=["niche", "readout"], columns="sample", values="resid_ref")
        same = (np.sign(w.loc[refsign.index]) == np.sign(refsign)).all(axis=1)
        rec = int((hit.loc[refsign.index] & same).sum())
        head_rows.append(dict(dataset=ds, variant=v, ref_headlines=len(refsign), recovered=rec, rho=rho))
        print(f"{ds} {v}: rho {rho:.3f}, headlines recovered {rec}/{len(refsign)}, "
              f"ARI {np.mean([adjusted_rand_score(Lref[s], L[s]) for s in sids]):.3f}", flush=True)
    base = merged["if_only"]
    for v in [x for x in merged if x.startswith("model")]:
        m = merged[v]
        keys = m.readout.unique()
        boot = []
        for _ in range(cfg["n_boot"]):
            pick = rng.choice(keys, len(keys), replace=True)
            idx = np.concatenate([np.flatnonzero(m.readout.to_numpy() == k) for k in pick])
            boot.append(spearmanr(m.resid_ref.to_numpy()[idx], m.resid.to_numpy()[idx]).correlation -
                        spearmanr(base.resid_ref.to_numpy()[idx], base.resid.to_numpy()[idx]).correlation)
        boot = np.array(boot)
        rho_m = spearmanr(m.resid_ref, m.resid).correlation
        rho_b = spearmanr(base.resid_ref, base.resid).correlation
        p = float((np.sum(boot <= 0) + 1) / (len(boot) + 1))
        test_rows.append(dict(dataset=ds, variant=v, n_pairs=len(m), rho_model=rho_m, rho_if_only=rho_b,
                              rho_measured_recomputed=spearmanr(merged["measured_recomputed"].resid_ref,
                                                                merged["measured_recomputed"].resid).correlation,
                              p_greater=p, passed=bool(rho_m >= cfg["rho_min"] and p < cfg["alpha"])))
    for name, rows in [("residuals", res_rows), ("matching", match_rows), ("ari", ari_rows),
                       ("headlines", head_rows), ("tests", test_rows)]:
        run.save_csv(pd.concat(rows) if name == "residuals" else pd.DataFrame(rows), name)
print(pd.DataFrame(test_rows).round(4).to_string())
