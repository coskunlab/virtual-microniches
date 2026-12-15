"""Cell types per lipid niche, human CRC (MALDI lipid niches; IMC phenotypes as readout).

    python figures/niches_celltypes.py [--run outputs/runs/niche_celltypes/<run>]   (default: latest)

Panels (outputs/figures/niches_celltypes/):
  maps         per tissue: lipid niches (top) and cells coloured by cell type (bottom; cell outlines from the
               published mask, Undefined cells left blank)
  enrichment   mean log2 enrichment of each cell type per niche over tissues (* = reported: |log2| >= 1, same
               sign, >= 2 of 3 patients)
  composition  mean fraction of each cell type among a niche's cells
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vimet.data import load_sample, sample_ids
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.style import sample_label, save_figure, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((paths()["outputs"] / "runs" / "niche_celltypes").glob("*"))[-1]
print("run:", run)
cfg = load_yaml(run / "config.yaml")
use_style()
ds = cfg["dataset"]
L = np.load(run / "labels.npz")
K = int(L["K"])
groups = list(cfg["groups"])
gid = {g: K + i for i, g in enumerate(groups)}                   # offset ids: cell colours differ from niche colours
group_of = {p: g for g, ps in cfg["groups"].items() for p in ps}

top, bottom = [], []
for sid in sample_ids(ds):
    s = load_sample(ds, sid)
    h, w = L[f"shape_{sid}"]
    img = -np.ones((h, w), int)
    rc = L[f"rc_{sid}"]
    img[rc[:, 0], rc[:, 1]] = L[f"L_{sid}"]
    top.append(dict(image=img, kind="niche", um_per_px=s.cfg["msi"]["um_per_px"], title=sample_label(sid), niche_names={k: f"Niche {k + 1}" for k in range(int(L["K"]))},
                    name=f"niches_{sid}"))
    mask = np.asarray(s.nuclei)
    lut = np.full(mask.max() + 1, -1, int)
    ph = s.phenotypes
    ids = ph.index.to_numpy()
    lut[ids[ids <= mask.max()]] = [gid.get(group_of.get(p), -1) for p in ph.to_numpy()[ids <= mask.max()]]
    bottom.append(dict(image=lut[mask], kind="niche", um_per_px=s.cfg["guide"]["um_per_px"],
                       niche_names={v: k for k, v in gid.items()}, title=None, name=f"cells_{sid}"))
n = len(top)
plots.spatial_panels(top + bottom, "niches_celltypes/maps", ncols=n, panel_size=2.8, row_labels=["Lipid niches", "Cell types"])

rep = pd.read_csv(run / "tables/reported.csv")
enr = pd.read_csv(run / "tables/enrichment.csv")
e = enr[enr.level == "group"]
m = e.pivot_table(index="type", columns="niche", values="log2_enrichment", aggfunc="mean").reindex(groups)
star = rep[(rep.level == "group") & rep.reported].set_index(["type", "niche"]).index
m.columns = [f"Niche {k + 1}" for k in m.columns]
annot = m.copy().astype(object)
for t in m.index:
    for c in m.columns:
        v = m.loc[t, c]
        annot.loc[t, c] = "" if pd.isna(v) else f"{v:.1f}{'*' if (t, int(c.split()[1]) - 1) in star else ''}"
fig, ax = plt.subplots(figsize=(0.9 * m.shape[1] + 4, 0.55 * m.shape[0] + 1.8))
plots.heatmap(ax, m, diverging=True, annot=False, cbar_label="log2 enrichment (mean over tissues)",
              title="Cell types enriched in lipid niches")
for i, t in enumerate(m.index):
    for j, c in enumerate(m.columns):
        ax.text(j + 0.5, i + 0.5, annot.loc[t, c], ha="center", va="center", fontsize=9)
save_figure(fig, "niches_celltypes/enrichment", source_data=m.reset_index())

f = e.pivot_table(index="type", columns="niche", values="frac", aggfunc="mean").reindex(groups)
f.columns = [f"Niche {k + 1}" for k in f.columns]
fig, ax = plt.subplots(figsize=(0.9 * f.shape[1] + 4, 0.55 * f.shape[0] + 1.8))
plots.heatmap(ax, f, annot=True, fmt=".2f", cbar_label="Fraction of the niche's cells", title="Cell type composition")
save_figure(fig, "niches_celltypes/composition", source_data=f.reset_index())
