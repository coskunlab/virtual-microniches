"""Supplementary figure: how close each model is to the noise ceiling (descriptive).

    python figures/noise_ceiling.py

One bar chart. Groups: 2D readouts per series (held-out brains of the frozen tests, seed 0; points = channel x brain)
and the 3D liver volume at 100 / 200 / 500 um (points = withheld sections, seed 0). Bars: noise ceiling (sqrt of the
correlation between horizontally adjacent measured pixels), model, and the baseline of each test (2D: best baseline;
3D: Gaussian). Mean and 95% CI.                                                   noise_ceiling/ceiling
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd

from vimet.viz.plots import bar
from vimet.viz.style import save_figure, use_style, SERIES_QUALIFIED

use_style()
RUNS = ROOT / "outputs/runs"
C2 = RUNS / "noise_ceiling_2d/20261117_124510_all"
C3 = RUNS / "noise_ceiling_3d/20261116_235803_livermet"
H3 = RUNS / "he_fine_3d"
TEST3 = {1: "20261114_150531_test_livermet_k1_s0", 2: "20261114_145405_test_livermet_k2",
         5: "20261117_004923_test_livermet_k5_s0"}
SER = {k: SERIES_QUALIFIED[k] for k in ("mouse_brain_ad_triomic", "mouse_brain_clozapine", "mouse_brain_ad_he")}
MOD = {"lipid": "lipids", "protein": "proteins", "transcript": "transcripts"}
LEV = ["Noise ceiling", "Virtual", "Baseline"]

rows = []
d2 = pd.read_csv(C2 / "tables" / "channels.csv")
for _, r in d2.iterrows():
    g = f"2D: {SER[r.dataset]} {MOD[r.modality]}"
    for lev, col in zip(LEV, ["ceiling_r", "model_r", "baseline_r"]):
        rows.append(dict(group=g, Estimate=lev, r=r[col]))
ceil = pd.read_csv(C3 / "tables" / "sections.csv").set_index("section").ceiling_r
for k, run in TEST3.items():
    d = pd.read_csv(H3 / run / "tables" / "sections.csv")
    w = d[(d.seed == 0) & d.method.isin(["he_fine", "gauss3d"])].pivot_table(index="held_out", columns="method",
                                                                             values="r")
    g = f"3D: liver, {100 * k} µm"
    for sec, r in w.iterrows():
        for lev, v in zip(LEV, [ceil[sec], r.he_fine, r.gauss3d]):
            rows.append(dict(group=g, Estimate=lev, r=v))
D = pd.DataFrame(rows).dropna()
order = list(dict.fromkeys(D.group))
fig, ax = plt.subplots(figsize=(15, 5.2))
bar(ax, D.rename(columns={"r": "Correlation with measured (r)"}), "group", "Correlation with measured (r)",
    hue="Estimate", order=order)
ax.set_xlabel("")
ax.set_ylim(None, 1)
save_figure(fig, "noise_ceiling/ceiling", source_data=D)
print(D.groupby(["group", "Estimate"]).r.agg(["mean", "size"]).round(3).to_string())
