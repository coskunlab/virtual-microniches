"""Figure 2: the 2D model predicts MSI from immunofluorescence.

    python figures/crossmodal_2d.py

a  test design schematic                                        schematics/test_design
b  lipid row, triomic wt1 (held out): measured, model, best baseline   crossmodal_2d/maps_lipid_mouse_brain_ad_triomic
   (all three modalities: Supplementary Fig. 6a)               crossmodal_2d/maps_mouse_brain_ad_triomic
c  correlation per channel, model vs best baseline, triomic [box]   crossmodal_2d/channels
d  replication over datasets and modalities [bar]                crossmodal_2d/replication
e  per held-out brain and modality [scatter]                     crossmodal_2d/brains

Seed 0 throughout (the seed that decides each test). Best baseline = the one named in each test's tests.csv.
P = the pre-registered one-sided Wilcoxon signed-rank test over channels x held-out brains (tests.csv).
Example rows of b: per modality, the channel with the median model correlation in wt1 (rule stated in the caption).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from vimet.viz.style import molecule_label
from vimet.viz.style import SAMPLE_LABELS
from vimet.viz import schematic as S
from vimet.viz.plots import bar, box, legend_above, line, scatter, spatial_panels
from vimet.viz.style import save_figure, use_style, SERIES_QUALIFIED

ap = argparse.ArgumentParser()
ap.add_argument("--maps_run", default=None, help="niches_predicted run with maps__*.npz (scripts/51 --save_maps)")
ap.add_argument("--all_maps_runs", nargs="*", help="runs with maps__*.npz for every held-out brain (S2)")
args = ap.parse_args()
use_style()
RUNS = ROOT / "outputs/runs"
TESTS = {  # dataset label -> (run, held-out column, has modality column)
    SERIES_QUALIFIED["mouse_brain_ad_he"]: RUNS / "if_protein_2d/20261113_162003_test_ad_he",
    SERIES_QUALIFIED["mouse_brain_ad_triomic"]: RUNS / "if_replication/20261113_171256_ad_triomic",
    SERIES_QUALIFIED["mouse_brain_clozapine"]: RUNS / "if_replication/20261113_170322_clozapine",
}
MOD = {"lipid": "Lipids", "protein": "Proteins", "transcript": "Transcripts"}




def chan_structure(Y, rc, shp):
    """Spatial structure of each measured channel: correlation of each pixel with the mean of its 4 neighbours."""
    out = []
    for j in range(Y.shape[1]):
        im = np.full((shp[0] + 2, shp[1] + 2), np.nan, np.float32); im[rc[:, 0] + 1, rc[:, 1] + 1] = Y[:, j]
        nb = np.stack([im[rc[:, 0], rc[:, 1] + 1], im[rc[:, 0] + 2, rc[:, 1] + 1],
                       im[rc[:, 0] + 1, rc[:, 1]], im[rc[:, 0] + 1, rc[:, 1] + 2]])
        k = np.isfinite(nb).sum(0); ok = k > 0
        m = np.where(ok, np.nansum(nb, 0) / np.maximum(k, 1), 0)
        out.append(np.corrcoef(Y[ok, j], m[ok])[0, 1])
    return np.array(out)


def pick_example(idx, gain, struct):
    """Rule: among the more spatially structured half of the channels, the one with the median gain over the best baseline."""
    top = idx[struct[idx] >= np.median(struct[idx])]
    return top[np.argsort(gain[top])[len(top) // 2]]

def rng(v):
    """Own colour range per image: median +/- 2.5 robust SD (IQR / 1.35), within the 1st-99th percentile.
    Robust to dark dropouts and voids, which otherwise stretch the range and saturate the bulk of the tissue."""
    q1, med, q3 = np.percentile(v, [25, 50, 75]); sd = (q3 - q1) / 1.35
    p1, p99 = np.percentile(v, [1, 99])
    return dict(vmin=max(med - 2.5 * sd, p1), vmax=min(med + 2.5 * sd, p99))

def load(name, run):
    ch = pd.read_csv(run / "tables" / "channels.csv")
    te = pd.read_csv(run / "tables" / "tests.csv")
    if "modality" not in ch:
        ch["modality"] = "protein"
        te["modality"] = "protein"
    ch = ch[ch.seed == 0]
    te = te[te.seed == 0]
    out = []
    for _, t in te.iterrows():
        c = ch[ch.modality == t.modality]
        for meth, role in [("model", "Virtual"), (t.best_baseline, "Best baseline")]:
            d = c[c.method == meth][["channel", "held_out", "pearson_r"]].copy()
            d["role"] = role
            d["modality"] = MOD[t.modality]
            d["dataset"] = name
            d["baseline_name"] = t.best_baseline
            d["p"] = t.p_greater
            out.append(d)
    return pd.concat(out)


ALL = pd.concat([load(n, r) for n, r in TESTS.items()])

# a: test design schematic is drawn by figures/schematics_models.py

# ---------------- c: per channel, triomic [box] ----------------
tri = ALL[ALL.dataset == "Triomic series"]
order = [MOD[m] for m in ["lipid", "protein", "transcript"]]
fig, ax = plt.subplots(figsize=(6.5, 4.6))
box(ax, tri.rename(columns={"pearson_r": "Correlation with measured (r)", "role": "Method"}),
    "modality", "Correlation with measured (r)", hue="Method", order=order,
    brackets=[((m, "Virtual"), (m, "Best baseline"), tri[tri.modality == m].p.iloc[0]) for m in order])
ax.set_xlabel("")
save_figure(fig, "crossmodal_2d/channels", source_data=tri)

# ---------------- d: replication [bar], one point per held-out brain ----------------
per_brain = ALL.groupby(["dataset", "modality", "held_out", "role"]).pearson_r.median().reset_index()
per_brain = per_brain.sort_values("role", key=lambda r: r != "Virtual", kind="stable")
per_brain["group"] = per_brain.dataset + "\n" + per_brain.modality
groups = list(dict.fromkeys(per_brain.sort_values(["dataset", "modality"], key=lambda s: s.map(
    {**{k: i for i, k in enumerate(TESTS)}, **{v: i for i, v in enumerate(order)}})).group))
pmap = ALL.groupby(["dataset", "modality"]).p.first()
fig, ax = plt.subplots(figsize=(11, 4.8))
bar(ax, per_brain.rename(columns={"pearson_r": "Median r per brain", "role": "Method"}), "group",
    "Median r per brain", hue="Method", order=groups,
    brackets=[((g, "Virtual"), (g, "Best baseline"), pmap[tuple(g.split("\n"))]) for g in groups])
ax.set_xlabel("")
save_figure(fig, "crossmodal_2d/replication", source_data=per_brain)

# ---------------- e: per brain and modality [scatter] ----------------
w = per_brain.pivot_table(index=["dataset", "modality", "held_out"], columns="role", values="pearson_r").reset_index()
w["Dataset, modality"] = w.dataset + ", " + w.modality.str.lower()
w = w.rename(columns={"Best baseline": "Best baseline, median r", "Virtual": "Virtual, median r"})
fig, ax = plt.subplots(figsize=(6.2, 5.0))
scatter(ax, w, "Best baseline, median r", "Virtual, median r", hue="Dataset, modality", identity_line=True)
legend_above(ax, max_cols=2)                                   # two columns: no wider than the plot
save_figure(fig, "crossmodal_2d/brains", source_data=w)
print(per_brain.pivot_table(index=["dataset", "modality"], columns="role", values="pearson_r", aggfunc="mean").round(3))

# ---------------- accuracy against distance to the nearest niche border (Fig. 3f) [line] ----------------
# scripts/62 (descriptive): lipids, per held-out brain and 20 um distance bin, median over lipids of r; mean and 95% CI
# over brains. Last bin = more than 200 um.
AB = sorted((RUNS / "accuracy_border").glob("*_triomic_clozapine"))[-1]
ab = pd.read_csv(AB / "tables" / "bins.csv")
ab = ab[ab.modality == "lipid"].replace({"method": {"Model": "Virtual", "model": "Virtual"}}).rename(columns={"method": "Method", "median_r": "Median r over lipids",
                                                 "distance_um": "Distance to nearest niche border (µm)"})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, (dsn, title) in zip(axs, [("mouse_brain_ad_triomic", "Triomic series, lipids"),
                                  ("mouse_brain_clozapine", "Clozapine series, lipids")]):
    line(ax, ab[ab.dataset == dsn], "Distance to nearest niche border (µm)", "Median r over lipids", hue="Method",
         title=title)
    ax.set_xticks([30, 70, 110, 150, 190, 220], ["20", "60", "100", "140", "180", ">200"])
axs[1].get_legend().remove()
save_figure(fig, "crossmodal_2d/border_distance", source_data=ab)

# ---------------- b: image grid, triomic wt1 (held out) ----------------
if args.maps_run:
    from vimet.data import load_sample
    ds, sid = "mouse_brain_ad_triomic", "wt1"
    z = np.load(ROOT / args.maps_run / "preds" / f"maps__{ds}__{sid}__s0.npz")
    rc, shp = z["rc"], tuple(z["shape"])
    Ym, Pm, Pb = (z[k].astype(np.float32) for k in ("measured", "model", "baseline"))
    Pm, Pb = Pm - Pm.mean(0), Pb - Pb.mean(0)   # display: each prediction centred on its own mean (no measured data; r unchanged)
    mods, names = z["modality"], z["names"]
    best = dict(b.split(":") for b in z["best"])
    s = load_sample(ds, sid)
    gu = np.asarray(s.guide, np.float32)[:, ::4, ::4]
    gm = s.tissue_mask(gu.shape[1:], scale=0.25)
    msi_um, guide_um = float(s.cfg["msi"]["um_per_px"]), float(s.cfg["guide"]["um_per_px"]) * 4
    tis = np.zeros(shp, bool); tis[rc[:, 0], rc[:, 1]] = True

    def r_cols(A, B):
        A = A - A.mean(0); B = B - B.mean(0)
        return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)

    def img(v):
        out = np.full(shp, np.nan, np.float32); out[rc[:, 0], rc[:, 1]] = v
        return out
    rm, rb = r_cols(Pm, Ym), r_cols(Pb, Ym)
    st = chan_structure(Ym, rc, shp)
    # thin lipid-niche borders (Fig. 2); the region zoomed in c is boxed on c's whole-section IF
    from vimet.viz.images import drop_excluded, excluded_niches, niche_names_for
    NICH = ROOT / "outputs/runs/niches_condition/20261111_194305_centred"
    Lb = np.load(NICH / f"labels_{ds}.npz")
    nich = -np.ones(shp, int); nich[rc[:, 0], rc[:, 1]] = drop_excluded(Lb[f"L_{sid}"], excluded_niches(NICH, ds))
    BKW = dict(boundaries=nich, boundary_px=1.0, boundary_lw=0.6, niche_names=niche_names_for(NICH, ds))
    panels, rows, src = [], [], []
    for mod in ["lipid", "protein", "transcript"]:
        idx = np.where(mods == mod)[0]
        j = pick_example(idx, rm - rb, st)                       # rule: see pick_example
        nm = molecule_label(str(names[j]).split(" (")[0], ds)
        panels += [dict(image=img(Ym[:, j]), kind="msi", mask=tis, **BKW, name=f"{mod}_measured", title=nm, um_per_px=msi_um,
                        cbar=True, cbar_label="Abundance (z)", **rng(Ym[:, j])),
                   dict(image=img(Pm[:, j]), kind="msi", mask=tis, **BKW, name=f"{mod}_model", title=f"r = {rm[j]:.2f}",
                        um_per_px=msi_um, cbar=True, cbar_label="Abundance (z)", **rng(Pm[:, j])),
                   dict(image=img(Pb[:, j]), kind="msi", mask=tis, **BKW, name=f"{mod}_baseline", title=f"r = {rb[j]:.2f}",
                        um_per_px=msi_um, cbar=True, cbar_label="Abundance (z)", **rng(Pb[:, j]))]
        rows.append(MOD[mod])
        src.append(dict(modality=mod, channel=str(names[j]), r_model=rm[j], r_baseline=rb[j], best_baseline=best[mod]))
    spatial_panels(panels, f"crossmodal_2d/maps_{ds}", ncols=3, panel_size=3.2, row_labels=rows, wspace=0.45,
                   col_labels=["Measured", "Virtual", "Best baseline"], legend_rows=[2], source_data=pd.DataFrame(src))
    # main Fig. 3b: the lipid row alone (same panels and colour ranges); the full grid is Supplementary Fig. 6a
    spatial_panels(panels[:3], f"crossmodal_2d/maps_lipid_{ds}", ncols=3, panel_size=3.2, row_labels=rows[:1], wspace=0.45,
                   col_labels=["Measured", "Virtual", "Best baseline"], source_data=pd.DataFrame(src[:1]))
    print(pd.DataFrame(src))


# ---------------- S2: every held-out brain and modality (structured median-gain channel per brain and modality) ----------------
if args.all_maps_runs:
    from vimet.data import load_sample
    files = sorted(f for r_ in args.all_maps_runs for f in (ROOT / r_ / "preds").glob("maps__*.npz"))
    by_ds = {}
    for f in files:
        _, ds, sid, _ = f.stem.split("__")
        by_ds.setdefault(ds, []).append((sid, f))
    for ds, items in by_ds.items():
        panels, rows, src = [], [], []
        SN = SAMPLE_LABELS
        for sid, f in sorted(items, key=lambda x: list(SN).index(x[0])):
            z = np.load(f)
            rc, shp = z["rc"], tuple(z["shape"])
            Ym, Pm, Pb = (z[k].astype(np.float32) for k in ("measured", "model", "baseline"))
            Pm, Pb = Pm - Pm.mean(0), Pb - Pb.mean(0)   # display: each prediction centred on its own mean (no measured data; r unchanged)
            um = float(load_sample(ds, sid).cfg["msi"]["um_per_px"])
            tis = np.zeros(shp, bool); tis[rc[:, 0], rc[:, 1]] = True

            def img(v):
                o = np.full(shp, np.nan, np.float32); o[rc[:, 0], rc[:, 1]] = v
                return o

            def rcol(A, B):
                A = A - A.mean(0); B = B - B.mean(0)
                return (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)
            rm, rb = rcol(Pm, Ym), rcol(Pb, Ym)
            st = chan_structure(Ym, rc, shp)
            for mod in [m_ for m_ in ["lipid", "protein", "transcript"] if m_ in set(z["modality"])]:
                idx = np.where(z["modality"] == mod)[0]
                j = pick_example(idx, rm - rb, st)   # rule: see pick_example
                lo, hi = np.percentile(Ym[:, j], [5, 99])
                nm = molecule_label(str(z["names"][j]).split(" (")[0].split(" [")[0].replace("_", " "), ds)
                kw = dict(kind="msi", mask=tis, um_per_px=um, cbar=True, cbar_label="Abundance (z)")
                panels += [dict(image=img(Ym[:, j]), name=f"{sid}_{mod}_measured", title=nm, **kw, **rng(Ym[:, j])),
                           dict(image=img(Pm[:, j]), name=f"{sid}_{mod}_model", title=f"r = {rm[j]:.2f}", **kw, **rng(Pm[:, j])),
                           dict(image=img(Pb[:, j]), name=f"{sid}_{mod}_baseline", title=f"r = {rb[j]:.2f}", **kw, **rng(Pb[:, j]))]
                rows.append(f"{SN[sid]}\n{MOD[mod]}")
                src.append(dict(held_out=sid, modality=mod, channel=str(z["names"][j]), r_model=rm[j], r_baseline=rb[j]))
        spatial_panels(panels, f"crossmodal_2d/maps_all_{ds}", ncols=3, panel_size=3.0, row_labels=rows, wspace=0.45,
                       col_labels=["Measured", "Virtual", "Best baseline"], legend_rows=[2], source_data=pd.DataFrame(src))
