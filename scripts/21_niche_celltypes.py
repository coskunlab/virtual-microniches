"""Cell types per lipid niche in human CRC (MALDI lipids -> niches; IMC phenotypes as held-out readout).

    python scripts/21_niche_celltypes.py [--config config/experiments/niche_celltypes.yaml] [--tag ...]

Writes tables/k_selection.csv, cells.csv (cell -> niche, phenotype,
group), enrichment.csv (per tissue, fine and grouped), reported.csv, niche_profile.csv; labels.npz.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vimet.data import load_sample, sample_ids
from vimet.eval import msi_matrix
from vimet.eval.baselines import _smooth_features, normalize
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niche_celltypes.yaml")
ap.add_argument("--tag")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
ds = cfg["dataset"]
group_of = {p: g for g, ps in cfg["groups"].items() for p in ps}


def fit(F, K, seed):
    if len(F) > cfg["fit_max_pixels"]:
        F = F[np.random.default_rng(seed).choice(len(F), cfg["fit_max_pixels"], replace=False)]
    emb = make_pipeline(StandardScaler(), PCA(cfg["pca_dims"], random_state=seed)).fit(F)
    cent = KMeans(K, n_init=4, random_state=seed).fit(emb.transform(F)).cluster_centers_
    return emb, cent, F


def assign(model, F):
    emb, cent, _ = model
    Z = emb.transform(F)
    return ((Z[:, None] - cent[None]) ** 2).sum(-1).argmin(1)


S = {}
for sid in sample_ids(ds):
    s = load_sample(ds, sid)
    M = msi_matrix(s)
    il = M.channels.index[M.channels.modality == cfg["input_modality"]].to_numpy()
    xi, _, _ = normalize(M.X[:, il], M.X[:, il[:1]])
    F = np.hstack([xi, _smooth_features(xi, M.rc, M.shape, cfg["sigma_px"])]).astype(np.float32)
    F -= np.median(F, axis=0, keepdims=True)                        # per-tissue centring
    S[sid] = dict(F=F, lip=xi, rc=M.rc, shape=M.shape, patient=s.meta["patient"],
                  lip_names=M.channels.name.iloc[il].tolist())
    print(f"{sid}: {len(F)} px", flush=True)

P = np.concatenate([S[x]["F"] for x in S])
sel, stab = [], {}
for K in cfg["K"]:
    ms = [fit(P, K, sd) for sd in range(cfg["stability_seeds"])]
    labs = [assign(m, ms[0][2]) for m in ms]
    stab[K] = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labs, 2)]))
    sel.append(dict(K=K, stability=stab[K]))
K = max(stab, key=stab.get)
run.save_csv(pd.DataFrame(sel), "k_selection")
model = fit(P, K, 0)
print(f"K={K} (stability {stab[K]:.3f})", flush=True)

cell_rows, prof_rows = [], []
for sid, d in S.items():
    d["L"] = assign(model, d["F"])
    s = load_sample(ds, sid)
    mask = np.asarray(s.nuclei)
    H, W = mask.shape
    h, w = d["shape"]
    grid = -np.ones((h, w), int)
    grid[d["rc"][:, 0], d["rc"][:, 1]] = d["L"]
    t = pd.DataFrame(regionprops_table(mask, properties=("label", "centroid", "area")))
    r = np.clip((t["centroid-0"] * h / H).astype(int), 0, h - 1)
    c = np.clip((t["centroid-1"] * w / W).astype(int), 0, w - 1)
    ph = s.phenotypes
    t = t.assign(sample=sid, patient=d["patient"], niche=grid[r, c], phenotype=ph.reindex(t["label"]).to_numpy())
    t["group"] = t.phenotype.map(group_of)
    cell_rows.append(t[(t.niche >= 0) & t.phenotype.notna() & (t.phenotype != "Undefined")])
cells = pd.concat(cell_rows, ignore_index=True)
unk = sorted(set(cells.phenotype[cells.group.isna()]))
if unk:
    print("phenotypes without a group (kept as fine only):", unk)
run.save_csv(cells.drop(columns=["centroid-0", "centroid-1"]), "cells")

Lall = np.concatenate([S[x]["L"] for x in S])
Lip = np.concatenate([S[x]["lip"] for x in S])
sub = np.random.default_rng(0).choice(len(Lall), min(30000, len(Lall)), replace=False)
names = S[next(iter(S))]["lip_names"]
for k in range(K):
    y = Lall[sub] == k
    auc = np.array([roc_auc_score(y, Lip[sub, j]) for j in range(Lip.shape[1])]) if 0 < y.sum() < len(y) else np.full(Lip.shape[1], np.nan)
    top = np.argsort(-np.nan_to_num(auc))[:5]
    prof_rows.append(dict(niche=k, frac=float((Lall == k).mean()),
                          **{f"frac_{x}": float((S[x]["L"] == k).mean()) for x in S},
                          top_lipids="; ".join(f"{names[j]} ({auc[j]:.2f})" for j in top)))
run.save_csv(pd.DataFrame(prof_rows), "niche_profile")

enr = []
for level in ("group", "phenotype"):
    c = cells.dropna(subset=[level])
    for sid, g in c.groupby("sample"):
        base = g[level].value_counts(normalize=True)
        for k, gk in g.groupby("niche"):
            if len(gk) < cfg["min_cells"]:
                continue
            f = gk[level].value_counts(normalize=True).reindex(base.index, fill_value=0)
            for typ in base.index:
                enr.append(dict(level=level, sample=sid, patient=S[sid]["patient"], niche=k, type=typ,
                                n_cells=len(gk), frac=f[typ], frac_tissue=base[typ],
                                log2_enrichment=float(np.log2((f[typ] + 1e-3) / (base[typ] + 1e-3)))))
enr = pd.DataFrame(enr)
run.save_csv(enr, "enrichment")
rep = []
thr, mp = cfg["enrich_log2"], cfg["min_patients"]
for (level, k, typ), g in enr.groupby(["level", "niche", "type"]):
    up = g[g.log2_enrichment >= thr].patient.nunique()
    dn = g[g.log2_enrichment <= -thr].patient.nunique()
    rep.append(dict(level=level, niche=k, type=typ, mean_log2=g.log2_enrichment.mean(), patients_up=up,
                    patients_down=dn, n_tissues=len(g), reported=bool(up >= mp or dn >= mp)))
rep = pd.DataFrame(rep)
run.save_csv(rep, "reported")
np.savez_compressed(run.root / "labels.npz", K=K, **{f"L_{x}": S[x]["L"] for x in S},
                    **{f"rc_{x}": S[x]["rc"] for x in S}, **{f"shape_{x}": np.array(S[x]["shape"]) for x in S})
pd.set_option("display.width", 220)
print(pd.DataFrame(prof_rows)[["niche", "frac", "top_lipids"]].to_string())
print(rep[rep.reported & (rep.level == "group")].round(2).to_string())
print("run:", run.root)
