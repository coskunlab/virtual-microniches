"""Accuracy of the 2D model against distance to the nearest lipid-niche border (descriptive; no test)
. Uses the saved leave-one-brain-out maps of the frozen tests (seed 0).

    python scripts/62_accuracy_border.py

Per held-out brain: lipid niches of the reference run (as
in every display). For every tissue pixel of an analysed niche: distance (um) to the nearest pixel of a different
analysed niche (Euclidean distance transform per niche on the MSI grid). Pixels within 3 MSI pixels of the tissue
edge are left out (edge effects, as the edge rule). Distance bins of 20 um (one MSI pixel) up to 200 um, then
> 200 um. In each bin: Pearson r between predicted and measured over the bin's pixels for every channel, median over
channels; for the model and the best baseline of that test, per modality. Run folder outputs/runs/accuracy_border/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage

from vimet.utils.run import start_run
from vimet.viz.images import drop_excluded, excluded_niches

RUNS = ROOT / "outputs/runs"
NICH = RUNS / "niches_condition/20261111_194305_centred"
MAPS = {"mouse_brain_ad_triomic": ["niches_predicted/20261116_134550_maps_ad_triomic",
                                   "niches_predicted/20261116_140111_maps_ad_triomic_rest"],
        "mouse_brain_clozapine": ["niches_predicted/20261116_141656_maps_clozapine"]}
UM, EDGE_PX, BIN_UM, MAX_UM, MIN_PX = 20.0, 3, 20.0, 200.0, 200
run = start_run("accuracy_border", config=dict(maps=MAPS, niches=str(NICH.relative_to(ROOT)), um_per_px=UM,
                                               edge_px=EDGE_PX, bin_um=BIN_UM, max_um=MAX_UM, min_pixels=MIN_PX),
                tag="triomic_clozapine")


def rcols(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)


rows = []
for ds, runs in MAPS.items():
    L = np.load(NICH / f"labels_{ds}.npz")
    exc = excluded_niches(NICH, ds)
    for f in sorted(p for r in runs for p in (RUNS / r / "preds").glob(f"maps__{ds}__*__s0.npz")):
        sid = f.name.split("__")[2]
        z = np.load(f)
        rc, shp = z["rc"], tuple(z["shape"])
        assert (L[f"rc_{sid}"] == rc).all()
        g = -np.ones(shp, int); g[rc[:, 0], rc[:, 1]] = drop_excluded(L[f"L_{sid}"], exc)
        tis = np.zeros(shp, bool); tis[rc[:, 0], rc[:, 1]] = True
        dist = np.full(shp, np.inf)
        for k in [k for k in np.unique(g) if k >= 0]:
            other = (g >= 0) & (g != k)
            d = ndimage.distance_transform_edt(~other) * UM
            dist[g == k] = d[g == k]
        edge = ndimage.distance_transform_edt(tis) <= EDGE_PX
        dpx = dist[rc[:, 0], rc[:, 1]]
        keep = np.isfinite(dpx) & ~edge[rc[:, 0], rc[:, 1]]
        bins = np.minimum(np.floor(dpx / BIN_UM), MAX_UM / BIN_UM).astype(int)
        best = dict(b.split(":") for b in z["best"])
        mods = z["modality"]
        for mod in np.unique(mods):
            j = mods == mod
            Y, P, Bb = (z[k][:, j].astype(np.float64) for k in ("measured", "model", "baseline"))
            for bi in np.unique(bins[keep]):
                sel = keep & (bins == bi)
                if sel.sum() < MIN_PX:
                    continue
                for meth, X in (("Model", P), ("Best baseline", Bb)):
                    rows.append(dict(dataset=ds, held_out=sid, modality=mod, method=meth,
                                     best_baseline=best.get(mod, ""), bin=int(bi),
                                     distance_um=(bi + 0.5) * BIN_UM if bi < MAX_UM / BIN_UM else MAX_UM + BIN_UM,
                                     n_pixels=int(sel.sum()), median_r=float(np.median(rcols(X[sel], Y[sel])))))
        print(ds, sid, "done", flush=True)
D = pd.DataFrame(rows)
run.save_csv(D, "bins")
S = D.groupby(["dataset", "modality", "method", "distance_um"]).median_r.mean().unstack("distance_um")
run.save_csv(S.reset_index(), "summary")
print(S.round(3).to_string())
