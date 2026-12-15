"""Nuclear density per lipid niche (showcases 3-4) and zoomed views of nuclei at niche boundaries.

    python figures/niches_cells.py [--run outputs/runs/niche_cells/<run>]   (default: latest *_split)

Panels (outputs/figures/niches_cells/):
  density_<dataset>  nuclei per mm^2 per comparable niche and tissue (* = niche-specific change passing the logged rule)
  zoom_<dataset>     per tissue: IF with nucleus outlines (top) and lipid niches (bottom) in one window that
                     contains several comparable niches (window chosen automatically, tables/zoom_windows.csv)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.segmentation import find_boundaries

from vimet.viz.style import sample_label
from vimet.data import load_sample
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.images import niche_names_for, niche_numbers
from vimet.viz.style import save_figure, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((paths()["outputs"] / "runs" / "niche_cells").glob("*_split"))[-1]
print("run:", run)
cfg = load_yaml(run / "config.yaml")
src = Path(__file__).resolve().parents[1] / cfg["condition_run"]
ccfg = load_yaml(src / "config.yaml")
use_style()
d = pd.read_csv(run / "tables/density.csv")
wins = pd.read_csv(run / "tables/zoom_windows.csv")

for ds, dc in ccfg["datasets"].items():
    t = d[(d.dataset == ds) & d.niche.isin(niche_numbers(src, ds))].copy()
    star = set(t[t.headline.fillna(False).astype(bool)].niche)
    t["niche_label"] = [f"Niche {niche_numbers(src, ds)[k]}{' *' if k in star else ''}" for k in t.niche]
    fig, ax = plt.subplots(figsize=(1.1 * t.niche.nunique() + 3, 4.2))
    plots.bar(ax, t, "niche_label", "density_per_mm2", hue="sample", title="Nuclear density per niche")
    ax.set_xlabel("Niche (* niche-specific change, both disease tissues)" if dc["reference"] == "WT"
                  else "Niche (* niche-specific change increasing with dose)")
    ax.set_ylabel("Nuclei per mm²")
    save_figure(fig, f"niches_cells/density_{ds}", source_data=t)

    L = np.load(src / f"labels_{ds}.npz")
    prof = pd.read_csv(src / "tables/niche_profile.csv")
    bad = prof[(prof.dataset == ds) & (prof.no_readout | ~prof.comparable)].niche.tolist()
    top, bottom = [], []
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        w = wins[(wins.dataset == ds) & (wins["sample"] == sid)].iloc[0]
        gu, mu = s.cfg["guide"]["um_per_px"], s.cfg["msi"]["um_per_px"]
        r0, c0, n = int(w.row_um / gu), int(w.col_um / gu), int(w.size_um / gu)
        g = np.asarray(s.guide[:, r0:r0 + n, c0:c0 + n])
        nuc = np.asarray(s.nuclei[r0:r0 + n, c0:c0 + n])
        top.append(dict(image=g, kind="if", um_per_px=gu, channels=s.cfg["guide"]["channels"],
                        outline=find_boundaries(nuc, mode="inner"), title=f"{sample_label(sid)}, IF + nuclei",
                        name=f"if_{sid}"))
        h, wd = L[f"shape_{sid}"]
        img = -np.ones((h, wd), int)
        rc = L[f"rc_{sid}"]
        img[rc[:, 0], rc[:, 1]] = L[f"L_{sid}"]
        img[np.isin(img, bad)] = -1
        a, b, m = int(w.row_um / mu), int(w.col_um / mu), int(w.size_um / mu)
        bottom.append(dict(image=img[a:a + m, b:b + m], kind="niche", um_per_px=mu, 
                           title=f"{sample_label(sid)}, lipid niches", name=f"niches_{sid}", niche_names=niche_names_for(src, ds)))
    plots.spatial_panels(top + bottom, f"niches_cells/zoom_{ds}", ncols=len(dc["samples"]), panel_size=3.6,
                         source_data=wins[wins.dataset == ds])
