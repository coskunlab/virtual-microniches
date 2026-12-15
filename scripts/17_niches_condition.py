"""Showcases 3-4: niche shifts between conditions (AD vs WT; clozapine dose).

    python scripts/17_niches_condition.py [--config config/experiments/niches_condition.yaml] [--tag ...]

Niches: lipid channels (TIC + log1p on lipids only) + Gaussian-smoothed copy (sigma_px) -> PCA -> k-means,
fit on pixels pooled over all samples of a dataset; K by stability. Protein / transcript channels (minus
guide-measured targets) are held-out readouts, log1p only (readout_scaling: none; else lipid TIC factor), z-scored per channel
over all pixels of the dataset. Nuclear density (cell features) is a readout too.

Statistics (descriptive; n = 1 tissue per condition, AD 2): per non-reference condition vs reference,
  abundance: difference of niche pixel fraction; composition: difference of niche-mean readout.
  p = pixel-block permutation: 10 x 10-pixel blocks of the compared samples, condition labels shuffled over
  blocks (keeps spatial autocorrelation within blocks), two-sided; BH-FDR per dataset / table.
  Replicate consistency (AD): sign agreement of ad1 - wt1 and ad2 - wt1.

Tables: k_selection.csv, abundance.csv, composition.csv, niche_profile.csv (per niche: readout means, nuclear
density, top lipids by AUC). Arrays: labels_<dataset>.npz (per sample labels + rc + shape).
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import ndimage
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from vimet.data import load_sample
from vimet.eval import msi_matrix
from vimet.eval.baselines import _smooth_features, normalize
from vimet.eval.cells import cell_pixel_features
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niches_condition.yaml")
ap.add_argument("--tag", default="")
ap.add_argument("--k_only", action="store_true",
                help="stability for every K in the config, then stop (descriptive K check; never changes the frozen run)")
args = ap.parse_args()
cfg = load_yaml(args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
rng = np.random.default_rng(0)


class Niches:
    def __init__(self, K, seed):
        self.K, self.seed = K, seed

    def fit(self, F):
        if len(F) > cfg["fit_max_pixels"]:
            F = F[np.random.default_rng(self.seed).choice(len(F), cfg["fit_max_pixels"], replace=False)]
        self.emb = make_pipeline(StandardScaler(), PCA(min(cfg["pca_dims"], F.shape[1]), random_state=self.seed)).fit(F)
        self.cent = KMeans(self.K, n_init=4, random_state=self.seed).fit(self.emb.transform(F)).cluster_centers_
        self.F = F
        return self

    def assign(self, F):
        Z = self.emb.transform(F)
        return ((Z[:, None] - self.cent[None]) ** 2).sum(-1).argmin(1)


def block_stats(sids_, S, K):
    """Per block: niche pixel counts (nb, K) and readout sums per niche (nb, K, J)."""
    C, T = [], []
    for x in sids_:
        L, Z, blk = S[x]["L"], S[x]["Z"], S[x]["block"]
        nb = blk.max() + 1
        c = np.zeros((nb, K)); np.add.at(c, (blk, L), 1)
        t = np.zeros((nb, K, Z.shape[1])); np.add.at(t, (blk, L), Z)
        C.append(c); T.append(t)
    return np.concatenate(C), np.concatenate(T)


def perm_test(Ca, Ta, Cb, Tb, n_perm):
    """Block permutation (condition labels shuffled over blocks), vectorised: every statistic is a ratio of
    block sums, so a permutation is a matrix product. Returns (abundance diff, p), (composition diff, p)."""
    C, T = np.concatenate([Ca, Cb]), np.concatenate([Ta, Tb]).reshape(len(Ca) + len(Cb), -1)
    na, nb = len(Ca), len(C)
    G = np.zeros((n_perm + 1, nb), np.float32)
    G[0, :na] = 1                                                   # row 0 = observed labelling
    for i in range(1, n_perm + 1):
        G[i, rng.permutation(nb)[:na]] = 1
    H = 1 - G

    def stats(W):
        c, t = W @ C, W @ T                                         # (P, K), (P, K*J)
        frac = c / c.sum(1, keepdims=True)
        mean = t.reshape(len(W), C.shape[1], -1) / np.maximum(c, 1)[:, :, None]
        return frac, np.where(c[:, :, None] > 0, mean, np.nan)
    fa, ma = stats(G)
    fb, mb = stats(H)
    da, dm = fa - fb, np.nan_to_num(ma - mb)
    pa = ((np.abs(da[1:]) >= np.abs(da[0]) - 1e-12).sum(0) + 1) / (n_perm + 1)
    pm = ((np.abs(dm[1:]) >= np.abs(dm[0]) - 1e-12).sum(0) + 1) / (n_perm + 1)
    return (da[0], pa), (dm[0], pm)


sel_rows, ab_rows, comp_rows, prof_rows = [], [], [], []
for ds, dc in cfg["datasets"].items():
    S = {}
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        M = msi_matrix(s)
        ch = M.channels
        il = ch.index[ch.modality == cfg["input_modality"]].to_numpy()
        io = ch.index[(ch.modality != cfg["input_modality"]) & ~ch.name.isin(cfg["exclude_targets"])].to_numpy()
        xi, xo, _ = normalize(M.X[:, il], M.X[:, io])
        if cfg.get("readout_scaling") == "none":                         # one rule
            xo = np.log1p(M.X[:, io])
        F = np.hstack([xi, _smooth_features(xi, M.rc, M.shape, cfg["sigma_px"])]).astype(np.float32)
        if cfg.get("center_per_tissue"):                              # remove tissue-level lipid offset
            F -= np.median(F, axis=0, keepdims=True)
        cf = cfg["cell_features"]
        cells = cell_pixel_features(s, M, cf["channels"][ds], cf["density_sigmas_px"])
        S[sid] = dict(F=F, lip=xi, Y=xo, rc=M.rc, shape=M.shape, dens=cells[:, 0],
                      lip_names=ch.name.iloc[il].tolist(),
                      out_names=[f"{n} ({m})" for n, m in zip(ch.name.iloc[io], ch.modality.iloc[io])])
        print(f"{ds}/{sid}: {len(F)} px, {len(io)} readouts", flush=True)
    sids = dc["samples"]
    P = np.concatenate([S[s]["F"] for s in sids])
    stab = {}
    for K in cfg["K"]:
        ms = [Niches(K, sd).fit(P) for sd in range(cfg["stability_seeds"])]
        lab = [m.assign(ms[0].F) for m in ms]
        stab[K] = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(lab, 2)]))
        sel_rows.append(dict(dataset=ds, K=K, stability=stab[K]))
    K = max(stab, key=stab.get)
    run.save_csv(pd.DataFrame(sel_rows), "k_selection")
    if args.k_only:
        print(ds, {k: round(v, 3) for k, v in stab.items()}, flush=True)
        continue
    model = Niches(K, 0).fit(P)
    Yall = np.concatenate([S[s]["Y"] for s in sids])
    mu, sd = Yall.mean(0), Yall.std(0) + 1e-9
    for s in sids:
        S[s]["L"] = model.assign(S[s]["F"])
        S[s]["Z"] = (S[s]["Y"] - mu) / sd
        b = S[s]["rc"] // cfg["block_px"]
        m = np.zeros(S[s]["shape"], bool); m[S[s]["rc"][:, 0], S[s]["rc"][:, 1]] = True
        S[s]["edge"] = (ndimage.distance_transform_edt(m) <= cfg["border_px"])[S[s]["rc"][:, 0], S[s]["rc"][:, 1]]
        S[s]["block"] = np.unique(b[:, 0] * 100000 + b[:, 1], return_inverse=True)[1]
    out_names = S[sids[0]]["out_names"]
    print(f"{ds}: K={K} (stability {stab[K]:.3f})", flush=True)

    # niche profile (all samples pooled)
    Lall = np.concatenate([S[s]["L"] for s in sids])
    Lip = np.concatenate([S[s]["lip"] for s in sids])
    dens = np.concatenate([S[s]["dens"] for s in sids])
    Zall = np.concatenate([S[s]["Z"] for s in sids])
    sub = rng.choice(len(Lall), min(30000, len(Lall)), replace=False)
    for k in range(K):
        y = Lall[sub] == k
        auc = np.array([roc_auc_score(y, Lip[sub, c]) for c in range(Lip.shape[1])]) if 0 < y.sum() < len(y) else np.full(Lip.shape[1], np.nan)
        top = np.argsort(-np.nan_to_num(auc))[:5]
        row = dict(dataset=ds, niche=k, frac=float((Lall == k).mean()), nuclear_density=float(dens[Lall == k].mean()),
                   top_lipids="; ".join(f"{S[sids[0]]['lip_names'][c]} ({auc[c]:.2f})" for c in top))
        row.update({n: float(Zall[Lall == k, j].mean()) for j, n in enumerate(out_names)})
        row["no_readout"] = bool(np.median([row[n] for n in out_names]) < cfg["no_readout_z"])
        edge = np.concatenate([S[s]["edge"] for s in sids])
        row["min_frac_tissue"] = float(min(np.mean(S[s]["L"] == k) for s in sids))
        row["edge_frac"] = float(edge[Lall == k].mean()) if (Lall == k).any() else np.nan
        row["comparable"] = bool(row["min_frac_tissue"] >= cfg["min_niche_frac"] and row["edge_frac"] < cfg["border_frac"])
        prof_rows.append(row)
    run.save_csv(pd.DataFrame(prof_rows), "niche_profile")

    ref = [s for s in sids if dc["group"][s] == dc["reference"]]
    for s in [x for x in sids if dc["group"][x] != dc["reference"]]:
        Ca, Ta = block_stats([s], S, K)
        Cb, Tb = block_stats(ref, S, K)
        (obs, p), (cobs, cp) = perm_test(Ca, Ta, Cb, Tb, cfg["n_perm"])
        for k in range(K):
            ab_rows.append(dict(dataset=ds, sample=s, condition=dc["group"][s], reference=dc["reference"], niche=k,
                                frac_sample=float(np.mean(S[s]["L"] == k)),
                                frac_reference=float(np.mean(np.concatenate([S[r]["L"] for r in ref]) == k)),
                                diff=float(obs[k]), p=float(p[k])))
            nk = int((S[s]["L"] == k).sum())
            nr = int(sum((S[r]["L"] == k).sum() for r in ref))
            ok = min(nk, nr) >= cfg["min_niche_px"]
            for j, n in enumerate(out_names):
                comp_rows.append(dict(dataset=ds, sample=s, condition=dc["group"][s], niche=k, readout=n, n_px=nk,
                                      n_px_reference=nr, diff=float(cobs[k, j]) if ok else np.nan,
                                      p=float(cp[k, j]) if ok else np.nan))
        print(f"{ds} {s} vs {dc['reference']}: done", flush=True)
    np.savez_compressed(run.root / f"labels_{ds}.npz", K=K, **{f"L_{s}": S[s]["L"] for s in sids},
                        **{f"rc_{s}": S[s]["rc"] for s in sids}, **{f"shape_{s}": np.array(S[s]["shape"]) for s in sids})

if args.k_only:                                                   # K check: selection table only
    sys.exit()
ab, comp, prof = pd.DataFrame(ab_rows), pd.DataFrame(comp_rows), pd.DataFrame(prof_rows)
for df in (ab, comp):
    df["q"] = np.nan
    for (ds, smp), g in df.dropna(subset=["p"]).groupby(["dataset", "sample"]):
        df.loc[g.index, "q"] = multipletests(g.p, method="fdr_bh")[1]
    mm = df.merge(prof[["dataset", "niche", "no_readout", "comparable"]], on=["dataset", "niche"], how="left")
    df["no_readout"], df["comparable"] = mm["no_readout"].to_numpy(), mm["comparable"].to_numpy()


def headline(df, key, thr):
    """AD: both replicates same sign and |diff| >= thr. Clozapine: monotonic over doses, |high - 0| >= thr."""
    out = []
    for ds, dc in cfg["datasets"].items():
        t = df[df.dataset == ds]
        w = t.pivot_table(index=key, columns="sample", values="diff")
        nonref = [x for x in dc["samples"] if dc["group"][x] != dc["reference"]]
        if ds == "mouse_brain_ad_triomic":
            a, b = w[nonref[0]], w[nonref[1]]
            h = (np.sign(a) == np.sign(b)) & (a.abs() >= thr) & (b.abs() >= thr)
        else:
            lo, hi = w[nonref[0]], w[nonref[1]]                    # diffs vs dose0
            h = (np.sign(lo) == np.sign(hi - lo)) & (hi.abs() >= thr)
        out.append(h.rename("headline").reset_index().assign(dataset=ds))
    return df.merge(pd.concat(out), on=["dataset"] + key, how="left").assign(
        headline=lambda d: d.headline.fillna(False).astype(bool) & ~d.no_readout.fillna(False).astype(bool)
        & d.comparable.fillna(False).astype(bool))


ab = headline(ab, ["niche"], cfg["headline_abundance"])
comp = headline(comp, ["niche", "readout"], cfg["headline_composition_sd"])
run.save_csv(ab, "abundance")
run.save_csv(comp, "composition")
print(ab.round(3).to_string())
print(comp[comp.headline].groupby(["dataset", "niche"]).readout.unique().to_string())
