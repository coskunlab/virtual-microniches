"""Figure 3e and 4d-e: the 2D model inside the niche biology (run niche_residuals/...231219_test).

    python figures/niche_residuals.py

3e  model accuracy within each niche, niches with vs without a region-specific protein change, both series [box]
    (W1, descriptive: no test)                                                   niche_residuals/accuracy
4d  lipid changes per niche and lipid, contrast 1 vs contrast 2 (Alzheimer's: ad1 vs ad2, each minus wild type;
    clozapine: low vs high dose, each minus no drug), measured vs residual (test E), seed 0 [scatter]
                                                                                 niche_residuals/consistency
4e  consistency (Spearman rho) per seed, measured vs residual, P = test E seed 0 (one-sided paired bootstrap over
    lipids, 2,000) [bar]                                                         niche_residuals/tests
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd

from vimet.viz.plots import bar, box, legend_above, scatter
from vimet.viz.style import save_figure, use_style

use_style()
T = ROOT / "outputs/runs/niche_residuals/20261208_225458_one_rule/tables"
DS = {"mouse_brain_ad_triomic": "Triomic series", "mouse_brain_clozapine": "Clozapine series"}
KIND = {"measured": "Measured lipids", "residual": "Residual"}

# ---------------- 3e ----------------
acc = pd.read_csv(T / "niche_accuracy.csv").query("seed == 0").copy()
acc["Series"] = acc.dataset.map(DS)
acc["Niche"] = acc.niche_specific_headline.map({True: "With region-specific change", False: "Without region-specific change"})
fig, ax = plt.subplots(figsize=(6.0, 4.6))
box(ax, acc.rename(columns={"median_r": "Virtual accuracy per niche (median r)"}), "Series",
    "Virtual accuracy per niche (median r)", hue="Niche", order=list(DS.values()))
ax.set_xlabel("")
save_figure(fig, "niche_residuals/accuracy", source_data=acc)

# ---------------- 4d ----------------
con = pd.read_csv(T / "contrasts.csv").query("seed == 0")
pairs = {"mouse_brain_ad_triomic": ("ad1", "ad2", "AD 1 vs wild type", "AD 2 vs wild type"),
         "mouse_brain_clozapine": ("dose_low", "dose_high", "Low dose vs vehicle", "High dose vs vehicle")}
te = pd.read_csv(T / "tests.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
src = []
for ax, (ds, (a, b, la, lb)) in zip(axs, pairs.items()):
    w = con[con.dataset == ds].pivot_table(index=["kind", "niche", "lipid"], columns="sample", values="value").reset_index()
    w["Lipids"] = w.kind.map(KIND)
    w = w.rename(columns={a: la, b: lb})
    t0 = te[(te.dataset == ds) & (te.seed == 0)].iloc[0]
    sh = w.sample(frac=1, random_state=0)                        # mixed draw order; measured first for colours
    sh = pd.concat([sh[sh.kind == "measured"].head(1), sh.drop(sh[sh.kind == "measured"].index[:1])])
    scatter(ax, sh, la, lb, hue="Lipids",
            title=f"{DS[ds]}"+chr(10)+f"ρ = {t0.rho_measured:.2f} measured, {t0.rho_residual:.2f} residual")
    ax.axhline(0, color="0.8", lw=0.8, zorder=0); ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    if ax is axs[0]:
        ax.get_legend().remove()
    else:
        legend_above(ax)
    src.append(w.assign(dataset=ds))
save_figure(fig, "niche_residuals/consistency", source_data=pd.concat(src))

# ---------------- 4e ----------------
long = pd.concat([te.assign(kind=KIND["measured"], rho=te.rho_measured), te.assign(kind=KIND["residual"], rho=te.rho_residual)])
long["Series"] = long.dataset.map(DS)
p0 = te[te.seed == 0].set_index("dataset").p_residual_greater
fig, ax = plt.subplots(figsize=(6.0, 4.6))
bar(ax, long.rename(columns={"rho": "Consistency (Spearman ρ)", "kind": "Lipids"}), "Series", "Consistency (Spearman ρ)",
    hue="Lipids", order=list(DS.values()),
    brackets=[((DS[d], KIND["measured"]), (DS[d], KIND["residual"]), p0[d]) for d in DS])
ax.axhline(0, color="0.6", lw=0.8)
ax.set_xlabel("")
save_figure(fig, "niche_residuals/tests", source_data=long)
