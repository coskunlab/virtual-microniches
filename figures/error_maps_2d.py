"""Supplementary Fig. 13c,d: where the 2D model's lipid predictions differ from the measurement, every held-out brain.

    python figures/error_maps_2d.py

Triomic and clozapine series, seed 0 (saved maps of the niches_predicted runs). Error of a pixel = median over lipids of
|virtual - measured| (z; predictions centred on their own mean, as spatial_2d.py). One grid per series: lipid niches (top)
and error with thin niche borders (bottom), one error scale per series (1st-99th percentile over its brains).
                                                                          error_maps_2d/<dataset>
Table (descriptive, no test): analysed niches, pixels more than 3 px from the tissue edge (as accuracy_border): median
error per niche and per distance to the nearest other niche, and the share of the variance of the error explained by
niche and by distance bin (eta squared).                                  error_maps_2d/summary.csv, by_group.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr

from vimet.viz.images import drop_excluded, excluded_niches, niche_names_for
from vimet.viz.plots import spatial_panels
from vimet.viz.style import sample_label, use_style

use_style()
RUNS = ROOT / "outputs/runs"
NP = RUNS / "niches_predicted"
NICH = RUNS / "niches_condition/20261111_194305_centred"
UM = 20.0
REST, WT, CLZ = "20261116_140111_maps_ad_triomic_rest", "20261116_134550_maps_ad_triomic", "20261116_141656_maps_clozapine"
SERIES = {"mouse_brain_ad_triomic": {"ad1": REST, "ad2": REST, "wt1": WT},
          "mouse_brain_clozapine": {"dose0": CLZ, "dose_low": CLZ, "dose_high": CLZ}}
EDGES = [0, 30, 50, 100, 200, np.inf]                       # um; first bin = pixels touching another niche
OUT = ROOT / "outputs/figures/error_maps_2d"; OUT.mkdir(parents=True, exist_ok=True)


def eta2(v, g):
    s = pd.Series(v).groupby(np.asarray(g))
    return float((s.size() * (s.mean() - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())


summ, grp = [], []
for ds, brains in SERIES.items():
    L, exc, names = np.load(NICH / f"labels_{ds}.npz"), excluded_niches(NICH, ds), niche_names_for(NICH, ds)
    top, bottom, errs, src = [], [], [], []
    for sid, run in brains.items():
        z = np.load(NP / run / "preds" / f"maps__{ds}__{sid}__s0.npz")
        rc, shp, lip = z["rc"], tuple(z["shape"]), z["modality"] == "lipid"
        assert (L[f"rc_{sid}"] == rc).all()
        P = z["model"][:, lip].astype(np.float32); P -= P.mean(0)
        e = np.median(np.abs(P - z["measured"][:, lip].astype(np.float32)), 1)
        ix = (rc[:, 0], rc[:, 1])
        g = -np.ones(shp, int); g[ix] = drop_excluded(L[f"L_{sid}"], exc)
        tis = np.zeros(shp, bool); tis[ix] = True
        E = np.full(shp, np.nan, np.float32); E[ix] = e
        D = np.full(shp, np.inf)
        for k in np.unique(g[g >= 0]):
            D[g == k] = distance_transform_edt(~((g >= 0) & (g != k)))[g == k] * UM
        m = (g >= 0) & (distance_transform_edt(np.pad(tis, 1))[1:-1, 1:-1] > 3)
        v, n, d = E[m].astype(float), g[m], D[m]
        b = np.digitize(d, EDGES[1:-1])
        hi, near = v >= np.percentile(v, 90), d <= 40
        summ.append(dict(dataset=ds, brain=sid, n_px=len(v), eta2_niche=eta2(v, n), eta2_distance=eta2(v, b),
                         spearman_distance=spearmanr(v, d)[0], share_near_border=near.mean(),
                         share_near_border_top10pct_error=near[hi].mean()))
        grp += [dict(dataset=ds, brain=sid, by="niche", group=names.get(k, k), median_error=np.median(v[n == k])) for k in np.unique(n)]
        grp += [dict(dataset=ds, brain=sid, by="distance", group=f"{EDGES[i]}-{EDGES[i + 1]} um", median_error=np.median(v[b == i]))
                for i in np.unique(b)]
        top.append(dict(image=g, kind="niche", um_per_px=UM, niche_names=names, name=f"{sid}_niches"))
        bottom.append(dict(image=E, kind="msi", mask=tis, um_per_px=UM, boundaries=g, boundary_px=1.0, boundary_lw=0.5,
                           boundary_color="white", name=f"{sid}_error", cbar_label="|Virtual - measured| (z)"))
        errs.append(e)
        src.append(pd.DataFrame(dict(brain=sid, r=rc[:, 0], c=rc[:, 1], niche=g[ix], abs_error=e)))
    lo, hi = np.percentile(np.concatenate(errs), [1, 99])
    for p in bottom:
        p.update(vmin=float(lo), vmax=float(hi))
    spatial_panels(top + bottom, f"error_maps_2d/{ds}", ncols=3, panel_size=3.6, row_labels=["Lipid niches", "Prediction error"],
                   col_labels=[sample_label(s) for s in brains], legend_rows=[0], source_data=pd.concat(src))
S, G = pd.DataFrame(summ), pd.DataFrame(grp)
S.to_csv(OUT / "summary.csv", index=False); G.to_csv(OUT / "by_group.csv", index=False)
print(S.round(3).to_string())
for (ds, by), t in G.groupby(["dataset", "by"]):
    print(ds, by); print(t.pivot(index="group", columns="brain", values="median_error").round(3).to_string())
