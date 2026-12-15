"""Niche shifts between conditions (showcases 3-4): AD vs WT (triomic), clozapine dose.

    python figures/niches_condition.py [--run outputs/runs/niches_condition/<run>]   (default: latest *_centred)

Panels (outputs/figures/niches_condition/):
  maps_<dataset>         IF guide (top) and lipid niches (bottom) per sample; no-readout niches gray
  tissue_wide_<dataset>    dot plot: median readout shift over niches vs reference, one dot per animal
  niche_specific_<dataset> shift minus tissue-wide shift for niche x readout pairs passing the rule
Abundance is not plotted: sections are cut at different planes.
Rules (headline = replicate agreement / monotonic dose + effect size).
"""
import re
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vimet.viz.style import sample_label
from vimet.data import load_sample
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.images import excluded_niches, niche_anatomy, niche_names_for, niche_numbers
from vimet.viz.style import save_figure, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((paths()["outputs"] / "runs" / "niches_condition").glob("*_centred"))[-1]
print("run:", run)
cfg = load_yaml(run / "config.yaml")
use_style()
ab = pd.read_csv(run / "tables/abundance.csv")
comp = pd.read_csv(run / "tables/composition.csv")
prof = pd.read_csv(run / "tables/niche_profile.csv")
srun = sorted((paths()["outputs"] / "runs" / "niche_specific").glob("*_centred"))[-1]
spec = pd.read_csv(srun / "tables/niche_specific.csv")
_shown = [n in niche_numbers(run, d) for d, n in zip(spec.dataset, spec.niche)]            # niches hidden on figures are analysed, not drawn
print("reported changes in niches not drawn:", spec[spec.niche_specific & ~np.array(_shown)][["dataset", "niche", "readout"]].to_dict("records"))
spec = spec[_shown]
wide = pd.read_csv(srun / "tables/tissue_wide.csv")

for ds, dc in cfg["datasets"].items():
    L = np.load(run / f"labels_{ds}.npz")
    bad = sorted(excluded_niches(run, ds))                       # edge niches + display exclusions
    panels = []
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        g = s.guide
        H, W = g.shape[1:]
        h, w = L[f"shape_{sid}"]
        panels.append(dict(image=g, kind="if", mask=s.tissue_mask((H, W)), um_per_px=s.cfg["guide"]["um_per_px"],
                           title=f"{sample_label(sid)}, IF", name=f"if_{sid}",
                           channels=s.cfg["guide"]["channels"]))
    for sid in dc["samples"]:
        h, w = L[f"shape_{sid}"]
        rc = L[f"rc_{sid}"]
        img = -np.ones((h, w), int)
        img[rc[:, 0], rc[:, 1]] = L[f"L_{sid}"]
        img[np.isin(img, bad)] = -1                            # edge niches: not analysed, not drawn
        panels.append(dict(image=img, kind="niche", um_per_px=load_sample(ds, sid).cfg["msi"]["um_per_px"],
                           title=f"{sample_label(sid)}, lipid niches", name=f"niches_{sid}",
                           niche_names=niche_names_for(run, ds)))
    plots.spatial_panels(panels, f"niches_condition/maps_{ds}", ncols=len(dc["samples"]), panel_size=3.6,
                         source_data=prof[prof.dataset == ds], legend_by_row="below")   # IF and niche legends (niche key on 2a)

    # tissue-wide shifts (median over niches) and niche-specific residuals
    ref = dc["reference"]
    REF_NAME = {"WT": "wild type", "none": "vehicle", "dose0": "vehicle"}
    others = [x for x in dc["samples"] if dc["group"][x] != ref]
    w = wide[(wide.dataset == ds) & wide.tissue_wide]
    if len(w):                                                     # dot plot: short list, two animals per row
        m = w.set_index("readout")[[f"wide_{x}" for x in others]]
        m.columns = others
        m = m.loc[m.mean(axis=1).sort_values(ascending=False).index]
        long = m.reset_index().melt(id_vars="readout", var_name="Animal", value_name="shift")
        long["Protein"] = (long.readout.str.replace(" (protein)", "", regex=False)
                           .str.replace("Amyloid-B42", "Amyloid-β42").str.replace("B-Actin", "β-Actin"))
        fig, ax = plt.subplots(figsize=(4.6, 0.42 * len(m) + 1.4))
        plots.dots(ax, long, "shift", "Protein", hue="Animal", title="Tissue-wide changes")
        ax.set_xlabel(f"Median change vs {ref} (SD)")
        save_figure(fig, f"niches_condition/tissue_wide_{ds}", source_data=long)
    sp = spec[(spec.dataset == ds) & spec.niche_specific]
    if len(sp):
        m = sp.set_index(["niche", "readout"])[[f"resid_{x}" for x in others]]
        m.columns = others
        m.index = [f"niche {niche_numbers(run, ds)[k]}: {r}" for k, r in m.index]
        fig, ax = plt.subplots(figsize=(2.2 * m.shape[1] + 4, 0.38 * len(m) + 1.5))
        plots.heatmap(ax, m, diverging=True, annot=True, fmt=".2f",
                      cbar_label=f"Shift vs {REF_NAME.get(ref, ref)} minus tissue-wide (SD)", title="Niche-specific shifts")
        save_figure(fig, f"niches_condition/niche_specific_{ds}", source_data=m.reset_index())

# Fig. 4c: niche-specific shifts, both series side by side; rows clustered, niche colour bar
from vimet.viz.style import NICHE_PALETTE, PROTEIN_LABELS
SERIES = {"mouse_brain_ad_triomic": ("Triomic series", {"ad1": "AD 1", "ad2": "AD 2"}),
          "mouse_brain_clozapine": ("Clozapine series", {"dose_low": "Low dose", "dose_high": "High dose"})}
mats = []
for ds, (nm, cols) in SERIES.items():
    sp = spec[(spec.dataset == ds) & spec.niche_specific]
    m = sp.set_index(["niche", "readout"])[[f"resid_{x}" for x in cols]]
    m.columns = list(cols.values())
    short = lambda k: {"Cortical": "Cell layers"}.get(*[re.split(r",| and ", niche_anatomy(ds).get(
        k, f"Niche {niche_numbers(run, ds)[k]}"))[0].strip()] * 2)
    m.index = [(k, f"{short(k)}: {PROTEIN_LABELS.get(r.replace(' (protein)', ''), r.replace(' (protein)', ''))}")
               for k, r in m.index]
    mats.append((nm, m))
fig, axs = plt.subplots(1, 2, figsize=(11, 0.25 * max(len(m) for _, m in mats) + 2.2),
                        gridspec_kw=dict(wspace=1.45))
src = []
for ax, (nm, m) in zip(axs, mats):
    rcol = {lab: NICHE_PALETTE[k % len(NICHE_PALETTE)] for k, lab in m.index}
    m2 = m.copy(); m2.index = [lab for _, lab in m.index]
    plots.heatmap(ax, m2, diverging=True, annot=True, fmt=".2f", cbar_label="Shift minus" + chr(10) + "tissue-wide (SD)",
                  title=nm, cluster_rows=True, row_colors=rcol)
    src.append(m2.reset_index().assign(series=nm))
fig.subplots_adjust(left=0.16)                                  # room for the left colour-bar label
save_figure(fig, "niches_condition/niche_specific", source_data=pd.concat(src))
