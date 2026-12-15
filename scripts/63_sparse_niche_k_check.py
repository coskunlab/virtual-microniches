"""Sensitivity of the sparse-acquisition niche agreement to the number of niches (descriptive, no pass rule).

    python scripts/63_sparse_niche_k_check.py [--K 6 8 12] [--tag ...]

Uses the saved filled sections of the one-in-four runs (scripts/53, seeds 0-2; no retraining) and reclusters the
fully measured, virtual-filled and Gaussian-filled stacks exactly as scripts/53 (per-section z-score, pooled PCA 20
fitted on 60,000 random pixels, k-means), with K niches. Score: ARI of each filled section to the fully measured stack.
Tables: sections.csv, summary.csv (median ARI over filled sections, sections where virtual > Gaussian).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--K", type=int, nargs="*", default=[6, 8, 12])
ap.add_argument("--tag", default="")
args = ap.parse_args()
RUNS = {"human_livermet_desi3d": "outputs/runs/half_acquisition_3d/20261114_235804_livermet_desi3d_every4",
        "human_crc_desi3d": "outputs/runs/half_acquisition_3d/20261115_000338_crc_desi3d_every4"}
run = start_run("sparse_niche_k_check", config=dict(runs=RUNS, K=args.K), tag=args.tag or "k_check")


def niches(vals, K):
    Z = [(v - v.mean(0)) / (v.std(0) + 1e-6) for v in vals]
    P = np.concatenate(Z)
    fit_ = P[np.random.default_rng(0).choice(len(P), min(60000, len(P)), replace=False)]
    emb = PCA(20, random_state=0).fit(fit_)
    cent = KMeans(K, n_init=4, random_state=0).fit(emb.transform(fit_)).cluster_centers_
    L = np.concatenate([((emb.transform(P[i:i + 20000])[:, None] - cent[None]) ** 2).sum(-1).argmin(1)
                        for i in range(0, len(P), 20000)])
    return np.split(L, np.cumsum([len(v) for v in vals])[:-1])


rows = []
for ds, r in RUNS.items():
    H = HeldOut3D(ds)
    truth = [H.truth(i) for i in range(H.n)]
    for seed in range(3):
        f = ROOT / r / "volumes" / f"{ds}_s{seed}.npz"
        if not f.exists():
            continue
        V = np.load(f)
        fill = [int(t) for t in V["filled"]]
        for K in args.K:
            Lf = niches(truth, K)
            Lm = niches([V[f"pred_{i}"].astype(np.float32) if i in fill else truth[i] for i in range(H.n)], K)
            Lg = niches([V[f"gauss_{i}"].astype(np.float32) if i in fill else truth[i] for i in range(H.n)], K)
            for t in fill:
                rows.append(dict(dataset=ds, seed=seed, K=K, section=H.vol.sections[t].sample_id,
                                 virtual=adjusted_rand_score(Lf[t], Lm[t]), gaussian=adjusted_rand_score(Lf[t], Lg[t])))
            print(ds, seed, K, flush=True)
D = pd.DataFrame(rows)
run.save_csv(D, "sections")
S = D.groupby(["dataset", "K", "seed"]).apply(lambda g: pd.Series(dict(
    virtual=g.virtual.median(), gaussian=g.gaussian.median(), virtual_higher=int((g.virtual > g.gaussian).sum()),
    n=len(g)))).reset_index()
run.save_csv(S, "summary")
print(S.to_string())
