"""Workflow schematics (panel a of each main figure), drawn from real thumbnails.

    python figures/schematics.py

Panels (outputs/figures/schematics/):
  pipeline     lipids -> normalise -> smooth -> compress -> cluster -> niches; IF / nuclei / proteins held out
  condition_split        same niche in two brains; difference = tissue-wide shift + niche-specific remainder (toy bars)
  dose_series        vehicle / low / high; a change counts only if it grows with dose (Fig. 3a)
  reconstruction  serial sections -> common frame -> 3D smoothing; one section withheld and predicted
  niches_3d_vs_section     3D niches from the pooled stack vs niches from one section; H&E annotation as independent check
Niche names are generic for now ("niches"); the toy bars are illustrative, not data.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import ndimage

from vimet.data import load_sample
from vimet.data.volume import load_volume
from vimet.utils.config import paths
from vimet.viz import schematic as S
from vimet.viz.images import excluded_niches, drop_excluded, he_rgb, if_rgb, msi_range, msi_rgb, niche_rgb
from matplotlib.patches import Rectangle

from vimet.viz.style import NEUTRAL as NEUTRAL_C, NICHE_PALETTE, PALETTE, save_figure, use_style

R = paths()["outputs"] / "runs"
use_style()
crun = sorted((R / "niches_condition").glob("*_centred"))[-1]
nrun = sorted((R / "niches_3d").glob("*_corrected"))[-1]


def niche_map(L, sid, ds_):
    h, w = L[f"shape_{sid}"]
    g = -np.ones((h, w), int)
    rc = L[f"rc_{sid}"]
    g[rc[:, 0], rc[:, 1]] = drop_excluded(L[f"L_{sid}"], excluded_niches(crun, ds_))
    return g


def msi_thumb(img, mask):
    lo, hi = msi_range(img, mask, percentile=(2, 98))
    rgb = msi_rgb(img, lo, hi, mask)
    rgb[~mask] = 1.0                                               # white background in schematics
    return S.crop(rgb)


# ---------- shared mouse thumbnails (Alzheimer's series, first brain) ----------
ds, sid = "mouse_brain_ad_triomic", "ad1"
s = load_sample(ds, sid)
L = np.load(crun / f"labels_{ds}.npz")
g = niche_map(L, sid, ds)
tis = g >= 0
lip = [i for i, m in enumerate(s.channels.modality) if m == "lipid"]
prot = [i for i, m in enumerate(s.channels.modality) if m == "protein"]
msi = np.asarray(s.msi, np.float32)
names = list(s.channels.name)
tic = msi[lip].sum(0)
lipid_imgs = [msi_thumb(np.log1p(msi[names.index(n)] / np.maximum(tic, 1e-6)), tis)
              for n in ("PE 38:6", "SHexCer 36:1;O2", "PE O-38:5")]          # grey matter, white matter, tracts
prot_img = msi_thumb(msi[prot[18]], tis)                            # NeuN
nich = niche_rgb(g)
nich[~tis] = 1.0
nich = S.crop(nich)
gu = np.asarray(s.guide[:, ::6, ::6], np.float32)
gm = s.tissue_mask(gu.shape[1:])
ifim = if_rgb(gu, gm)
ifim[~gm] = 1.0
ifim[ifim.sum(-1) < 0.06] = 1.0
ifim = S.crop(ifim)

# ---------- Fig. 1a: pipeline ----------
fig, ax = S.canvas(16, 4.6)
S.stack(ax, lipid_imgs, 0.2, 2.6, 1.8, dx=0.25, dy=0.25, label="Lipid images (MALDI)")
steps = ["Normalise\nper pixel", "Smooth\nin plane", "Compress\n(PCA)", "Cluster\n(k-means)"]
x = 2.9
for i, t in enumerate(steps):
    S.step(ax, x, 3.0, 1.7, 1.1, t)
    S.arrow(ax, (x - 0.55 if i == 0 else x - 0.45, 3.55), (x - 0.05, 3.55))
    x += 2.15
S.arrow(ax, (x - 0.4, 3.55), (x + 0.0, 3.55))
S.thumb(ax, nich, x + 0.05, 2.75, 2.4, label="Lipid niches", label_pos="above")
S.note(ax, x + 2.6, 3.6, "number of niches\nchosen by stability", fontsize=10)
S.thumb(ax, ifim, 2.9, 0.15, 1.6, label=None)
S.note(ax, 4.65, 0.95, "Immunofluorescence\nand nuclei (2.6 µm)", fontsize=10)
S.thumb(ax, prot_img, 7.4, 0.15, 1.6)
S.note(ax, 9.15, 0.95, "Proteins\n(MALDI-IHC)", fontsize=10)
S.arrow(ax, (10.9, 1.0), (x + 0.6, 2.35), dashed=True, rad=0.15)
S.note(ax, 11.6, 0.55, "held out: used only\nto describe niches", fontsize=10, style="italic")
S.save(fig, "schematics/pipeline")

# ---------- Fig. 4a: expected image from the 2D model, residual, tissue-wide vs niche-specific split ----------
sid2 = "wt1"
g2 = niche_map(L, sid2, ds)
n2 = niche_rgb(g2)
n2[g2 < 0] = 1.0
pz = np.load(R / "niches_predicted/20261114_185229_predict_ad_triomic/preds" / f"{ds}__{sid}__s0.npz")
prc, psh = pz["rc"], tuple(pz["shape"])
li = lip.index(names.index("PE 38:6"))
X = msi[lip][:, prc[:, 0], prc[:, 1]].T
tic_ = X.sum(1); med_ = np.median(tic_[tic_ > 0])
Z = np.log1p(X[:, li] * med_ / np.maximum(tic_, 0.1 * med_)); Z = (Z - Z.mean()) / (Z.std() + 1e-6)
pm = np.zeros(psh, bool); pm[prc[:, 0], prc[:, 1]] = True
def _img(v):
    o = np.zeros(psh, np.float32); o[prc[:, 0], prc[:, 1]] = v
    return o
A_, AL_, G_ = S.ACCENT, S.ACCENT_LIGHT, "#5f5d57"
import matplotlib.pyplot as plt
plt.rcParams["savefig.pad_inches"] = 0.03
fig, ax = S.tight_canvas(16.0, 4.0)
S.card(ax, 0.05, 0.05, 8.2, 3.9, None, color="#262624")
for k, (im, t_) in enumerate([(_img(Z), "Measured lipid"), (_img(pz["lipid"][:, li]), "Expected from IF"),
                              (_img(Z - pz["lipid"][:, li]), "Residual")]):
    x0 = 0.3 + k * 2.75
    S.thumb(ax, msi_thumb(im, pm), x0, 1.15, 2.2, frame=False)
    ax.text(x0 + 1.1, 1.0, t_, ha="center", va="top", fontsize=11, fontweight="bold", color="#262624")
    if k < 2:
        ax.text(x0 + 2.47, 1.85, "−" if k == 0 else "=", ha="center", va="center", fontsize=26, color=G_)
S.flow(ax, (8.35, 2.0), (8.95, 2.0), color="#262624")
S.card(ax, 9.05, 0.05, 6.9, 3.9, None, color="#262624")
S.thumb(ax, nich, 9.3, 2.05, 1.75, frame=False)
S.thumb(ax, S.crop(n2), 9.3, 0.5, 1.75, frame=False)
ax.text(10.18, 1.88, "Disease", ha="center", va="top", fontsize=10.5, color="#262624")
ax.text(10.18, 0.33, "Reference", ha="center", va="top", fontsize=10.5, color="#262624")
ids_ = sorted(int(k) for k in np.unique(g2) if k >= 0)            # one bar per niche shown in the maps (same colours)
cols = [NICHE_PALETTE[k] for k in ids_]
vals = [0.62, 0.70, 1.22, 0.58, 0.66, 0.6][:len(ids_)]               # drawn: change vs reference; one niche-specific
S.flow(ax, (11.15, 2.0), (11.55, 2.0), color="#262624", lw=1.6)
from matplotlib.patches import FancyBboxPatch as _FB
x0b, yb0, sc_, bw_, gp_ = 12.4, 0.95, 1.55, 0.42, 0.18
ax.plot([x0b - 0.15, x0b - 0.15], [yb0, yb0 + sc_ * max(vals) + 0.15], color="#262624", lw=0.9, zorder=3)          # y axis
ax.text(x0b - 0.25, yb0 + sc_ * max(vals) / 2, "Change", rotation=90, ha="right", va="center", fontsize=10.5, color="#262624")
for i, (v, c) in enumerate(zip(vals, cols)):
    ax.add_patch(_FB((x0b + i * (bw_ + gp_), yb0), bw_, v * sc_, boxstyle="round,pad=0,rounding_size=0.06",
                     fc=c, ec="none", zorder=3))
xe = x0b + len(vals) * (bw_ + gp_) - gp_
ax.plot([x0b - 0.15, xe + 0.1], [yb0, yb0], color="#262624", lw=0.9, zorder=3)                    # x axis
base = float(np.median(vals)); mb = yb0 + sc_ * base
ax.plot([x0b - 0.15, xe + 0.15], [mb, mb], color="#8a8880", lw=1.3, ls=(0, (4, 3)), zorder=4)
ax.text(xe + 0.25, mb, "Tissue-wide", va="center", fontsize=10.5, color="#5f5d57")
ks = int(np.argmax(vals)); xk = x0b + ks * (bw_ + gp_) + bw_ + 0.1; top = yb0 + sc_ * vals[ks]
red = PALETTE[7]
ax.plot([xk, xk + 0.08, xk + 0.08, xk], [mb, mb, top, top], color=red, lw=1.6, zorder=5)     # bracket
ax.text(xk + 0.2, (mb + top) / 2, "Niche-" + chr(10) + "specific", va="center", fontsize=10.5, color=red,
        fontweight="bold")
S.save(fig, "schematics/condition_split")

# ---------- Fig. 3a: dose series ----------
dsc = "mouse_brain_clozapine"
Lc = np.load(crun / f"labels_{dsc}.npz")
fig, ax = S.canvas(15, 4.8)
for i, (sc, nm) in enumerate([("dose0", "Vehicle"), ("dose_low", "Low dose"), ("dose_high", "High dose")]):
    gc = niche_map(Lc, sc, dsc)
    nc = niche_rgb(gc)
    nc[gc < 0] = 1.0
    S.thumb(ax, S.crop(nc), 0.2 + i * 2.25, 2.3, 2.0, label=nm)
S.note(ax, 3.45, 1.45, "same niches in every brain", ha="center", fontsize=10)
S.arrow(ax, (7.0, 3.1), (7.9, 3.1))
S.note(ax, 7.45, 3.75, "change vs vehicle,\nbeyond the tissue-wide level", ha="center", fontsize=10)
x0, y0, sc_ = 8.6, 1.9, 2.0
groups = [("Niche A", [0.04, 0.06]), ("Niche B", [0.30, 0.70]), ("Niche C", [0.30, -0.15])]
dose_cols = ["#a8a59c", "#3b3a37"]                                # greys: not confused with niche colours
for gi, (gname, v) in enumerate(groups):
    S.bars(ax, x0 + gi * 1.6, y0, v, width=0.45, gap=0.08, scale=sc_, colors=dose_cols)
    S.note(ax, x0 + gi * 1.6 + 0.49, y0 - 0.55, gname, ha="center", fontsize=10)
S.note(ax, x0 + 1.6 + 0.49, y0 + 0.7 * sc_ + 0.35, "grows with dose:\ncounted", ha="center", fontsize=10,
       color=PALETTE[7])
S.note(ax, x0 + 3.2 + 0.49, y0 + 0.3 * sc_ + 0.45, "reverses:\nnot counted", ha="center", fontsize=10)
for i, (c, nm) in enumerate(zip(dose_cols, ["low dose", "high dose"])):
    ax.add_patch(Rectangle((x0 + i * 1.8, 0.35), 0.25, 0.25, fc=c, ec="k", lw=0.5))
    S.note(ax, x0 + i * 1.8 + 0.35, 0.47, nm, fontsize=10)
S.note(ax, x0 + 3.9, 0.47, "illustration", fontsize=9, style="italic")
S.save(fig, "schematics/dose_series")

# ---------- 3D thumbnails (liver metastasis) ----------
ds3 = "human_livermet_desi3d"
vol = load_volume(ds3)
L3 = np.load(nrun / f"labels_{ds3}.npz")
idx = np.linspace(4, len(vol.sections) - 5, 4).astype(int)
mz = vol.sections[0].channels.name.str.replace("m/z ", "").astype(float).to_numpy()
ION = int(np.argmin(np.abs(mz - 744.55)))                         # PE 36:1, tracked in Fig. 4
he_imgs, niche_imgs, ion_imgs = [], [], []
for t in idx:
    sec = vol.sections[t]
    h, w = sec.msi.shape[1:]
    he = he_rgb(np.moveaxis(np.asarray(sec.guide), 0, -1))
    he_imgs.append(S.crop(ndimage.zoom(he, (0.15, 0.15, 1), order=1)))
    lab = -np.ones((h, w), int)
    rc = L3[f"rc_{t}"]
    lab[rc[:, 0], rc[:, 1]] = L3[f"3d_{t}"]
    nr = niche_rgb(lab)
    nr[lab < 0] = 1.0
    niche_imgs.append(S.crop(nr))
    X = np.asarray(sec.msi, np.float32)
    tic = X.sum(0)
    m = lab >= 0
    ion_imgs.append(msi_thumb(np.log1p(X[ION] / np.maximum(tic, 1e-6) * np.median(tic[m])), m))

# ---------- Fig. 4a: reconstruction and withheld-section test ----------
fig, ax = S.canvas(15, 4.4)
S.stack(ax, ion_imgs, 0.2, 1.0, 1.9, dx=0.32, dy=0.28, highlight=1, label="Serial sections (DESI)")
S.arrow(ax, (3.9, 2.6), (4.9, 2.6))
S.step(ax, 5.0, 2.05, 2.1, 1.1, "Register to\ncommon frame")
S.arrow(ax, (7.2, 2.6), (8.0, 2.6))
S.step(ax, 8.1, 2.05, 2.3, 1.1, "Gaussian kernel\nin plane and depth")
S.arrow(ax, (10.5, 2.6), (11.3, 2.6))
S.thumb(ax, ion_imgs[1], 11.4, 1.6, 1.7, dashed=True, label="Withheld section,\nvirtual")
S.note(ax, 13.3, 2.9, "compare with\nmeasured section", fontsize=10)
S.note(ax, 13.3, 2.0, "vs linear interpolation\nand nearest section", fontsize=10, style="italic")
S.note(ax, 5.0, 0.6, "each section withheld in turn; stack thinned to test section spacing", fontsize=10,
       style="italic")
S.save(fig, "schematics/reconstruction")

# ---------- Fig. 5a: 3D niches from the pooled stack, checked against H&E ----------
fig, ax = S.canvas(16, 5.6)
S.stack(ax, ion_imgs, 0.2, 3.0, 1.6, dx=0.3, dy=0.25, label="All sections")
S.arrow(ax, (3.3, 3.9), (4.1, 3.9))
S.step(ax, 4.2, 3.35, 2.4, 1.1, "Pool, smooth in 3D,\ncluster once")
S.arrow(ax, (6.7, 3.9), (7.5, 3.9))
S.stack(ax, niche_imgs, 7.6, 3.0, 1.6, dx=0.3, dy=0.25, label="3D niches")
S.note(ax, 7.6, 2.3, "continuity: same niche on\nneighbouring sections?", fontsize=10)
S.arrow(ax, (10.3, 3.9), (11.3, 3.9))
S.step(ax, 11.4, 3.35, 2.3, 1.1, "Compare per\nsection")
S.thumb(ax, he_imgs[1], 14.2, 3.0, 1.6, label="Manual H&E\nannotation")
S.arrow(ax, (14.15, 3.9), (13.75, 3.9))
S.note(ax, 11.4, 2.6, "independent of the\nmass spectrometry", fontsize=10, style="italic")
ax.set_ylim(1.7, 5.0)                                             # trim empty space below
fig.set_size_inches(16 * 0.9, 3.3 * 0.9)
S.save(fig, "schematics/niches_3d_pooled")

# ---------- Fig. 6a: one section vs the 3D niches ----------
fig, ax = S.canvas(16, 5.0)
S.thumb(ax, ion_imgs[1], 0.3, 2.6, 1.7, label="One section")
S.arrow(ax, (2.2, 3.4), (3.0, 3.4))
S.step(ax, 3.1, 2.85, 2.4, 1.1, "Smooth in plane,\ncluster alone")
S.arrow(ax, (5.6, 3.4), (6.4, 3.4))
S.note(ax, 6.5, 3.4, "single-section\nniches", fontsize=10)
S.thumb(ax, niche_imgs[1], 0.3, 0.2, 1.7, label=None)
S.note(ax, 2.2, 1.0, "3D niches on the\nsame section", fontsize=10)
S.arrow(ax, (8.2, 3.4), (9.2, 2.6))
S.arrow(ax, (4.3, 1.0), (9.2, 2.2))
S.step(ax, 9.3, 1.85, 2.4, 1.1, "Agreement (ARI),\nniches missed")
S.stack(ax, niche_imgs[:3], 12.4, 2.4, 1.2, dx=0.25, dy=0.2)
S.note(ax, 12.4, 1.9, "fit on 1, 2, 4, 8 sections:\nhow many recover the\nall-section niches?", fontsize=10,
       va="top")
S.save(fig, "schematics/single_section")
print("done")
