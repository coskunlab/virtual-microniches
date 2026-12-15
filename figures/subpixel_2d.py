"""Sub-pixel output on dual-labelled targets.

    python figures/subpixel_2d.py [--test_run ...]   (default: latest subpixel_2d *_test)

Panels (outputs/figures/subpixel_2d/):
  crops     one crop per brain and target: target IF | bicubic | sub-pixel | swap guide
  bands     rank correlation with the target's IF per spatial scale, sub-pixel vs bicubic (points = crops)
  controls  whole-image rank correlation with the real, block-shuffled and shifted guide (points = crops)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from vimet.utils.config import paths
from vimet.viz import plots
from vimet.viz.style import save_figure, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--test_run")
args = ap.parse_args()
R = paths()["outputs"] / "runs" / "subpixel_2d"
run = Path(args.test_run) if args.test_run else sorted(R.glob("*_test"))[-1]
use_style()
DS = "mouse_brain_ad_he"
TG = {"MBP": "MBP", "Histone H2A.X": "H2A.X"}
GUIDE = {"MBP": "H2A.X", "Histone H2A.X": "MBP"}
BRAIN = {"ad": "AD", "wt": "Wild type"}
ZOOM = 154                               # 400 µm at 2.6 µm per pixel (display only; scores use the full crop)
EX = 0                                   # crop index shown per brain and target (all crops in the source data)


def if_one(img, protein):
    """Single IF channel in the series colour (MBP red, H2A.X green)."""
    img = np.asarray(img, np.float32)
    z = np.zeros_like(img)
    return np.stack([img, z] if protein == "MBP" else [z, img])


sc = pd.read_csv(run / "tables/scores.csv")
cr = pd.read_csv(run / "tables/crops.csv")

# a: example crops
panels, rows = [], []
for sid in ["ad", "wt"]:
    for g in TG:
        Z = np.load(run / "crops" / f"{sid}_{g.replace(' ', '_')}_{EX}.npz")
        q0 = (Z["IF"].shape[0] - ZOOM) // 2                        # central 400 µm of the scored crop
        X = {key: Z[key][q0:q0 + ZOOM, q0:q0 + ZOOM] for key in ["IF", "bicubic", "subpixel", "guide"]}
        rows.append(BRAIN[sid] + chr(10) + TG[g])
        lo, hi = np.percentile(np.concatenate([X["bicubic"].ravel(), X["subpixel"].ravel()]), [1, 99.5])
        panels.append(dict(image=if_one(X["IF"], TG[g]), kind="if", channels=["MBP", "H2A.X"], um_per_px=2.6, name=f"{sid}_{g}_if"))
        panels.append(dict(image=if_one(X["guide"], GUIDE[g]), kind="if", channels=["MBP", "H2A.X"], um_per_px=2.6, name=f"{sid}_{g}_guide"))
        for key in ["bicubic", "subpixel"]:
            panels.append(dict(image=X[key], kind="msi", um_per_px=2.6, vmin=lo, vmax=hi, cbar_label="Intensity",
                               name=f"{sid}_{g}_{key}"))
plots.spatial_panels(panels, "subpixel_2d/crops", ncols=4, panel_size=2.6, wspace=0.12, row_labels=rows,
                     col_labels=["Target IF", "Input IF", "Bicubic", "Sub-pixel"],
                     source_data=cr)

# b: spatial scales, sub-pixel vs bicubic
bands = ["3-8 µm", "8-21 µm", "21-78 µm", "full"]
d = sc[sc.method.isin(["Sub-pixel", "bicubic"]) & sc.band.isin(bands)].copy()
d = d.sort_values("method", ascending=False)
d["Method"] = d.method.map({"Sub-pixel": "Sub-pixel", "bicubic": "Bicubic"})
d["Scale"] = d.band.replace({"full": "Whole image"})
piv = d.pivot_table(index=["sample", "target", "crop"], columns=["Method", "Scale"], values="spearman_rho")
order = [b if b != "full" else "Whole image" for b in bands]
br = []
for s in order:
    p = wilcoxon(piv[("Sub-pixel", s)], piv[("Bicubic", s)], alternative="greater").pvalue
    br.append((s, s, p))
fig, ax = plt.subplots(figsize=(7.2, 4.0))
plots.box(ax, d, "Scale", "spearman_rho", hue="Method", order=order)
plots.brackets(ax, order, [((s, "Sub-pixel"), (s, "Bicubic"), p) for s, _, p in br],
               ymax=float(d.spearman_rho.max()), hue_offsets=plots._hue_offsets(order, ["Sub-pixel", "Bicubic"]))
ax.set_xlabel("Spatial scale")
ax.set_ylabel("Rank correlation with\nimmunofluorescence")
save_figure(fig, "subpixel_2d/bands", source_data=d)

# c: IF-input controls, whole image
c = sc[(sc.band == "full") & sc.method.str.startswith("Sub-pixel")].copy()
c["IF input"] = c.method.map({"Sub-pixel": "Real", "Sub-pixel, shuffled guide": "Block-shuffled",
                           "Sub-pixel, shifted guide": "Shifted"})
pc = c.pivot_table(index=["sample", "target", "crop"], columns="IF input", values="spearman_rho")
gord = ["Real", "Block-shuffled", "Shifted"]
cb = [("Real", o, wilcoxon(pc["Real"], pc[o], alternative="greater").pvalue) for o in gord[1:]]
fig, ax = plt.subplots(figsize=(4.2, 4.0))
plots.box(ax, c, "IF input", "spearman_rho", order=gord, brackets=cb)
ax.set_xlabel("IF input")
ax.set_ylabel("Rank correlation with\nimmunofluorescence")
save_figure(fig, "subpixel_2d/controls", source_data=c)
print("bands:", [(s, f"{p:.2g}") for s, _, p in br], "controls:", [(o, f"{p:.2g}") for _, o, p in cb])

# Supplementary Fig. 13e: border placement against the IF border
BR = paths()["outputs"] / "runs" / "subpixel_borders"
brun = sorted(BR.glob("*_test"))[-1]
bd = pd.read_csv(brun / "tables" / "borders.csv")
bd["Method"] = bd.method.map({"subpixel": "Sub-pixel", "bicubic": "Bicubic"})
bd["Protein"] = bd.target.str.replace("Histone_", "", regex=False)
pb = bd.pivot_table(index=["sample", "target", "crop"], columns="Method", values="border_distance_um")
p_b = wilcoxon(pb["Sub-pixel"], pb["Bicubic"], alternative="less").pvalue
dd = (pb["Sub-pixel"] - pb["Bicubic"]).rename("difference_um").reset_index()
dd["Protein"] = dd.target.str.replace("Histone_", "", regex=False)
fig, ax = plt.subplots(figsize=(3.4, 4.0))
ax.axhline(0, color="0.6", lw=0.8, zorder=0)
plots.box(ax, dd, "Protein", "difference_um", order=["MBP", "H2A.X"], title=plots.format_p(p_b) + " (all 16 regions)")
ax.set_xlabel("")
ax.set_ylabel("Border distance, sub-pixel\nminus bicubic (µm)")
save_figure(fig, "subpixel_2d/borders", source_data=dd)
print("borders P", f"{p_b:.2g}")

# ---------------- Supplementary Fig. 14: placement of tissue borders ----------------
from scipy.ndimage import gaussian_filter as _gf
from skimage.filters import threshold_otsu as _otsu


def _high(a):
    s_ = _gf(np.nan_to_num(np.asarray(a, np.float64)), 2)
    return (s_ > _otsu(s_)).astype(int)


def _draw(m, min_um2=2000):
    """Display only: drop islands and holes smaller than min_um2 so the main borders stay readable (scoring uses all)."""
    from skimage.morphology import remove_small_holes, remove_small_objects
    k = int(min_um2 / 2.6 ** 2)
    return remove_small_holes(remove_small_objects(m.astype(bool), k), k).astype(int)


# a: per protein, the region with the median gain (sub-pixel minus bicubic distance; rule fixed with the figure)
tr = paths()["outputs"] / "runs" / "subpixel_2d" / run.name
panels, rows_, src_ = [], [], []
for prot, tgt, smp in [("MBP", "MBP", "ad"), ("MBP", "MBP", "wt")]:
    # rule: the region of this brain whose MBP IF is most structured above the MSI pixel (SD after 20 um smoothing / raw SD)
    sel = dd[(dd.target == tgt) & (dd["sample"] == smp)].copy()
    def _struct(c_):
        a_ = np.nan_to_num(np.load(run / "crops" / f"{smp}_{tgt}_{int(c_)}.npz")["IF"].astype(np.float64))
        return _gf(a_, 8).std() / a_.std()
    sel["structure"] = sel.crop.map(_struct)
    r_ = sel.sort_values("structure").iloc[-1]
    Z = np.load(run / "crops" / f"{r_['sample']}_{tgt}_{int(r_['crop'])}.npz")
    truth = _draw(_high(Z["IF"]))
    _dist = lambda m_: f"Distance {bd[(bd['sample'] == smp) & (bd.target == tgt) & (bd.crop == int(r_['crop'])) & (bd.method == m_)].border_distance_um.iloc[0]:.1f} µm"
    lo_, hi_ = np.percentile(np.concatenate([Z["bicubic"].ravel(), Z["subpixel"].ravel()]), [1, 99.5])
    lo_i, hi_i = np.percentile(Z["IF"], [1, 99.5])
    kw = dict(kind="msi", um_per_px=2.6, cbar_label="Intensity", boundaries2=truth, boundary2_color="white",
              boundary2_label="Border in the immunofluorescence", boundary_px=1.0, boundary_lw=1.4)
    panels += [dict(image=Z["IF"], vmin=lo_i, vmax=hi_i, name=f"{prot}_IF", **kw),
               dict(image=Z["subpixel"], vmin=lo_, vmax=hi_, name=f"{prot}_subpixel", title=_dist("subpixel"), boundaries=_draw(_high(Z["subpixel"])),
                    boundary_color="#ffe100", boundary_label="Border in this image", **kw),
               dict(image=Z["bicubic"], vmin=lo_, vmax=hi_, name=f"{prot}_bicubic", title=_dist("bicubic"), boundaries=_draw(_high(Z["bicubic"])),
                    boundary_color="#ffe100", boundary_label="Border in this image", **kw)]
    rows_.append({"ad": "AD", "wt": "Wild type"}[smp])
    src_.append(dict(protein=prot, sample=r_["sample"], crop=int(r_["crop"]), structure=r_["structure"], difference_um=r_["difference_um"]))
plots.spatial_panels(panels, "subpixel_borders/overlays", ncols=3, panel_size=3.0, row_labels=rows_, wspace=0.45,
                     col_labels=["Immunofluorescence", "Sub-pixel", "Bicubic"], source_data=pd.DataFrame(src_))

# b: paired distances per region
fig, ax = plt.subplots(figsize=(3.6, 4.0))
plots.box(ax, bd, "Method", "border_distance_um", order=["Sub-pixel", "Bicubic"], brackets=[("Sub-pixel", "Bicubic", p_b)])
for _, rr in pb.iterrows():
    ax.plot([0, 1], [rr["Sub-pixel"], rr["Bicubic"]], color="0.75", lw=0.6, zorder=0)
ax.set_xlabel("")
ax.set_ylabel("Distance to the border in the\nimmunofluorescence (µm)")
save_figure(fig, "subpixel_borders/pairs", source_data=bd)

# c: difference per protein (as computed above)
fig, ax = plt.subplots(figsize=(3.4, 4.0))
ax.axhline(0, color="0.6", lw=0.8, zorder=0)
plots.box(ax, dd, "Protein", "difference_um", order=["MBP", "H2A.X"], title=plots.format_p(p_b) + " (all 16 regions)")
ax.set_xlabel("")
ax.set_ylabel("Border distance, sub-pixel\nminus bicubic (µm)")
save_figure(fig, "subpixel_borders/difference", source_data=dd)
