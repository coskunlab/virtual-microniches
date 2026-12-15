"""Supplementary figures for the two models: S1, S6, S9, S10.

    python figures/supplement_models.py

S1a crossmodal_2d/channels_all  correlation per channel, every method, per dataset and modality, seed 0 [box]
S1b crossmodal_2d/scale         gain over the best baseline (median r per held-out brain), coarse vs fine (Y1,
                                descriptive) [box]
S6  niches_predicted/agreement  niches from predicted lipids vs measured-lipid niches (V, test D): consistency of
                                region-specific readout changes with the reference (rho) and niche agreement (ARI);
                                model (seeds as points) vs IF-only niches [bar]
S9  he_fine_3d/development      colorectal development: gain over the Gaussian per variant vs spacing (a) and the
                                learned H&E blend weight of the frozen variant (b) [line]
S10 he_fine_3d/seeds            liver tests per seed: A (r, 100 um), B (r, 200 um), F (r, 500 um), C (niche ARI, 100 um); model,
                                Gaussian, model without H&E (seed 0) [bar]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd

from vimet.viz.plots import bar, box, legend_above, line
from vimet.viz.style import save_figure, use_style, SERIES_QUALIFIED

use_style()
R = ROOT / "outputs/runs"
MOD = {"lipid": "Lipids", "protein": "Proteins", "transcript": "Transcripts"}
DSN = {"mouse_brain_ad_triomic": "Triomic series", "mouse_brain_clozapine": "Clozapine series"}
METH = {"model": "Virtual", "if_pixel_ridge": "Pixel, ridge", "if_pixel_mlp": "Pixel, MLP",
        "if_multiscale_ridge": "Multi-scale, ridge", "if_multiscale_mlp": "Multi-scale, MLP",
        "if_subpixel_ridge": "Sub-pixel, ridge", "if_subpixel_mlp": "Sub-pixel, MLP"}

# ---------------- S1a ----------------
runs = {SERIES_QUALIFIED["mouse_brain_ad_he"]: R / "if_protein_2d/20261113_162003_test_ad_he",
        SERIES_QUALIFIED["mouse_brain_ad_triomic"]: R / "if_replication/20261113_171256_ad_triomic",
        SERIES_QUALIFIED["mouse_brain_clozapine"]: R / "if_replication/20261113_170322_clozapine"}
parts = []
for nm, run in runs.items():
    c = pd.read_csv(run / "tables/channels.csv")
    if "modality" not in c:
        c["modality"] = "protein"
    c = c[(c.seed == 0) & c.method.isin(METH)]
    parts.append(c.assign(group=nm + ", " + c.modality.map(MOD).str.lower(), Method=c.method.map(METH)))
A = pd.concat(parts)
groups = list(dict.fromkeys(A.group))
fig, axs = plt.subplots(2, 3, figsize=(18, 9), sharey=True)
for ax, g in zip(axs.flat, groups):
    box(ax, A[A.group == g].rename(columns={"pearson_r": "Correlation with measured (r)"}), "Method",
        "Correlation with measured (r)", order=list(METH.values()), title=g, rotate=45)
    ax.set_xlabel("")
fig.tight_layout()
save_figure(fig, "crossmodal_2d/channels_all", source_data=A)

# ---------------- S1b ----------------
sc = pd.read_csv(R / "scale_2d/20261115_002615_y1/tables/summary.csv")
sc = sc[sc.scale.isin(["coarse", "fine"])].assign(
    Series=lambda d: d.dataset.map(DSN), Scale=lambda d: d.scale.map({"coarse": "Broad pattern", "fine": "Fine detail"}))
fig, ax = plt.subplots(figsize=(6.4, 4.6))
box(ax, sc.rename(columns={"gain": "Gain over best baseline (r)"}), "Series", "Gain over best baseline (r)", hue="Scale")
ax.axhline(0, color="0.6", lw=0.8, zorder=0); ax.set_xlabel("")
save_figure(fig, "crossmodal_2d/scale", source_data=sc)

# ---------------- S6 ----------------
T = R / "niches_predicted/20261114_215548_test/tables"
te = pd.read_csv(T / "tests.csv")
ari = pd.read_csv(T / "ari.csv")
rows = []
for _, t in te.iterrows():
    rows.append(dict(dataset=t.dataset, kind="Virtual lipids", metric="Niche changes vs measured niches (ρ)", value=t.rho_model))
for ds in te.dataset.unique():
    rows.append(dict(dataset=ds, kind="IF only", metric="Niche changes vs measured niches (ρ)",
                     value=te[te.dataset == ds].rho_if_only.iloc[0]))
for _, a in ari[ari.variant != "measured_recomputed"].iterrows():
    rows.append(dict(dataset=a.dataset, kind="IF only" if a.variant == "if_only" else "Virtual lipids",
                     metric="Niche maps vs measured niches (ARI)", value=a.ari))
S6 = pd.DataFrame(rows).assign(Series=lambda d: d.dataset.map(DSN))
S6 = S6.sort_values("kind", key=lambda k: k != "Virtual lipids", kind="stable")   # same colours in both panels
p0 = te[te.variant == "model_s0"].set_index("dataset").p_greater
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, (met, g) in zip(axs, S6.groupby("metric", sort=False)):
    br = [((DSN[d], "Virtual lipids"), (DSN[d], "IF only"), p0[d]) for d in DSN] if "ρ" in met else None
    bar(ax, g.rename(columns={"value": met, "kind": "Niches from"}), "Series", met, hue="Niches from",
        order=list(DSN.values()), brackets=br)
    ax.set_xlabel("")
    ax.set_title("Condition effects reproduced" if "ρ" in met else "Niches reproduced", fontweight="bold", pad=34)
    if ax is axs[0]:
        ax.get_legend().remove()
save_figure(fig, "niches_predicted/agreement", source_data=S6)

# ---------------- S9 ----------------
H3 = R / "he_fine_3d"
VN = {0: "Default", 1: "No H&E", 2: "No neighbours", 3: "Wider", 4: "Coarser H&E (R = 4)", 5: "Late fusion",
      6: "Late fusion, ensemble (frozen)"}
dev = pd.concat([pd.read_csv(H3 / r / "tables/sections.csv") for r in
                 ["20261114_124609_dev_v01", "20261114_124812_dev_v23", "20261114_124829_dev_v4",
                  "20261114_131256_dev_v5_pc3", "20261114_135323_dev_v6_k1", "20261114_135441_dev_v6_k2",
                  "20261114_135430_dev_v6_k5"]])
dev = dev[dev.seed == 0]
g = dev[dev.method == "gauss3d"].drop_duplicates(["k", "held_out"]).set_index(["k", "held_out"]).r
m = dev[dev.method.isin(["he_fine", "no_he"]) & dev.variant.isin(VN)].copy()
m["Gain over Gaussian (r)"] = m.r.to_numpy() - g.reindex(list(zip(m.k, m.held_out))).to_numpy()
m["Variant"] = m.variant.map(VN)
m["Spacing (µm)"] = 100 * m.k
w6 = m[m.variant == 6].rename(columns={"he_weight": "Learned H&E weight (median over ions)"})
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(wspace=1.0))
line(axs[0], m, "Spacing (µm)", "Gain over Gaussian (r)", hue="Variant")
axs[0].axhline(0, color="0.6", lw=0.8, zorder=0); axs[0].set_xticks([100, 200, 500])
legend_above(axs[0])
line(axs[1], w6, "Spacing (µm)", "Learned H&E weight (median over ions)")
axs[1].set_xticks([100, 200, 500])
save_figure(fig, "he_fine_3d/development", source_data=m)

# ---------------- S10 ----------------
runs = {"k1s0": "20261114_150531_test_livermet_k1_s0", "k1s12": "20261114_150626_test_livermet_k1_s12",
        "k2": "20261114_145405_test_livermet_k2", "k5s0": "20261117_004923_test_livermet_k5_s0",
        "k5s12": "20261117_014404_test_livermet_k5_s12"}                  # k5 = test F
sec = pd.concat([pd.read_csv(H3 / r / "tables/sections.csv") for r in runs.values()])
MM = {"he_fine": "Virtual", "gauss3d": "Gaussian", "no_he": "Virtual without H&E"}
sec = sec[sec.method.isin(MM)].drop_duplicates(["k", "seed", "method", "held_out"])
rows = []
for (k, seed, meth), d in sec.groupby(["k", "seed", "method"]):
    if meth == "gauss3d" and seed != 0:
        continue
    for metric, lab in [("r", "r"), ("ari", "ARI")]:
        if metric == "ari" and k != 1:
            continue
        name = {(1, "r"): "Pearson r, 100 µm", (2, "r"): "Pearson r, 200 µm", (1, "ari"): "Niche ARI, 100 µm",
                (5, "r"): "Pearson r, 500 µm"}[(k, metric)]
        rows.append(dict(test=name, Method=MM[meth], seed=seed, value=d[metric].median()))
S10 = pd.DataFrame(rows)
S10 = S10.sort_values("Method", key=lambda k: k.map({"Virtual": 0, "Gaussian": 1, "Virtual without H&E": 2}), kind="stable")
order = ["Pearson r, 100 µm", "Pearson r, 200 µm", "Pearson r, 500 µm", "Niche ARI, 100 µm"]
P = {}
for key, k in [("k1s0", 1), ("k2", 2), ("k5s0", 5)]:
    t = pd.read_csv(H3 / runs[key] / "tables/tests.csv").query("seed == 0").set_index("metric").p_greater
    P[{1: order[0], 2: order[1], 5: order[2]}[k]] = t["r"]
    if k == 1:
        P[order[3]] = t["ari"]
fig, ax = plt.subplots(figsize=(12, 4.8))
bar(ax, S10.rename(columns={"value": "Median over withheld sections"}), "test", "Median over withheld sections",
    hue="Method", order=order, brackets=[((o, "Virtual"), (o, "Gaussian"), P[o]) for o in order])
ax.set_xlabel("")
ax.set_ylim(0, None)
save_figure(fig, "he_fine_3d/seeds", source_data=S10)
print(S10.pivot_table(index="test", columns="Method", values="value", aggfunc="mean").round(3))
