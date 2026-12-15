"""Single-cell nuclear classes within lipid niches.

    python figures/niches_singlecell.py [--run outputs/runs/niche_singlecell/<run>]  (default: latest *_amended)

Panels (outputs/figures/niches_singlecell/):
  validation   MALDI-IHC NeuN per pixel vs fraction of large-class nuclei in that pixel, per tissue
               (both series; the Alzheimer's series is shown for completeness in the supplement)
  classes_mouse_brain_clozapine   per tissue: IF + nuclei (top), nuclei coloured by class with niche
               boundaries (bottom), same windows as niches_cells/zoom
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from vimet.viz.style import SAMPLE_LABELS
from vimet.viz.images import excluded_niches, drop_excluded
import pandas as pd
from skimage.segmentation import find_boundaries

from vimet.data import load_sample
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.style import save_figure, use_style

R = paths()["outputs"] / "runs"
ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((R / "niche_singlecell").glob("*_amended"))[-1]
cfg = load_yaml(run / "config.yaml")
nrun = Path(__file__).resolve().parents[1] / cfg["reuse_nuclei"]
src = Path(__file__).resolve().parents[1] / cfg["condition_run"]
ccfg = load_yaml(src / "config.yaml")
wins = pd.read_csv(sorted((R / "niche_cells").glob("*_split"))[-1] / "tables/zoom_windows.csv")
print("runs:", run.name, nrun.name)
use_style()

nuc = pd.read_csv(nrun / "tables/nuclei.csv")
DS = {"mouse_brain_clozapine": "Clozapine series", "mouse_brain_ad_triomic": "Triomic series"}
px = nuc.groupby(["dataset", "sample", "r", "c"]).agg(n=("large", "size"), frac=("large", "mean"),
                                                       neun=("pixel_NeuN", "first")).reset_index()
px = px[px.n >= 2]
px["NeuN"] = px.groupby(["dataset", "sample"]).neun.transform(lambda x: (x - x.mean()) / x.std())
px["Large-nucleus fraction"] = (np.round(px.frac * 4) / 4)
summ = px.groupby(["dataset", "sample", "Large-nucleus fraction"]).NeuN.median().reset_index()
TN = SAMPLE_LABELS
summ["Tissue"] = summ["sample"].map(TN)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True, gridspec_kw=dict(wspace=0.6))
for ax, (ds, name) in zip(axes, DS.items()):
    plots.line(ax, summ[summ.dataset == ds], "Large-nucleus fraction", "NeuN", hue="Tissue", title=name)
    ax.set_xlabel("Fraction of large nuclei in pixel")
axes[0].set_ylabel("NeuN by MALDI-IHC (z, median)")
save_figure(fig, "niches_singlecell/validation", source_data=summ)
for ds, name in DS.items():                                         # one file per series (Supplementary Fig. 5a, b)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    plots.line(ax, summ[summ.dataset == ds], "Large-nucleus fraction", "NeuN", hue="Tissue", title=name)
    ax.set_xlabel("Fraction of large nuclei in pixel")
    ax.set_ylabel("NeuN by MALDI-IHC (z, median)")
    save_figure(fig, f"niches_singlecell/validation_{ds}", source_data=summ[summ.dataset == ds])

ds = "mouse_brain_clozapine"
dc = ccfg["datasets"][ds]
L = np.load(src / f"labels_{ds}.npz")
top, bottom = [], []
for sid in dc["samples"]:
    s = load_sample(ds, sid)
    w = wins[(wins.dataset == ds) & (wins["sample"] == sid)].iloc[0]
    gu, mu = s.cfg["guide"]["um_per_px"], s.cfg["msi"]["um_per_px"]
    r0, c0, n = int(w.row_um / gu), int(w.col_um / gu), int(w.size_um / gu)
    g = np.asarray(s.guide[:, r0:r0 + n, c0:c0 + n])
    lab = np.asarray(s.nuclei[r0:r0 + n, c0:c0 + n]).astype(np.int64)
    t = nuc[(nuc.dataset == ds) & (nuc["sample"] == sid)]
    cls = np.full(int(lab.max()) + 1, -1)
    ids = t.label.to_numpy()
    keep = ids <= lab.max()
    cls[ids[keep]] = t.large.to_numpy()[keep].astype(int)
    img = np.where(lab > 0, cls[lab], -1)
    h, wd = L[f"shape_{sid}"]
    nic = -np.ones((h, wd), int)
    rc = L[f"rc_{sid}"]
    nic[rc[:, 0], rc[:, 1]] = drop_excluded(L[f"L_{sid}"], excluded_niches(src, ds))
    H, W = s.nuclei.shape
    rr = (np.arange(r0, r0 + n) * h / H).astype(int).clip(0, h - 1)
    cc = (np.arange(c0, c0 + n) * wd / W).astype(int).clip(0, wd - 1)
    nic_g = nic[np.ix_(rr, cc)]                      # labels only, nearest (MSI values never upsampled)
    top.append(dict(image=g, kind="if", um_per_px=gu, channels=s.cfg["guide"]["channels"],
                    outline=find_boundaries(lab, mode="inner"), title=f"{TN[sid]}, IF + nuclei", name=f"if_{sid}"))
    bottom.append(dict(image=img, kind="niche", um_per_px=gu, boundaries=nic_g, boundary_px=H / h, boundary_color=(1.0, 0.85, 0.0),
                       niche_names={0: "Small nucleus", 1: "Large nucleus"},
                       title=f"{TN[sid]}, nuclear class", name=f"class_{sid}"))
plots.spatial_panels(top + bottom, f"niches_singlecell/classes_{ds}", ncols=len(dc["samples"]), panel_size=3.6,
                     source_data=wins[wins.dataset == ds])
