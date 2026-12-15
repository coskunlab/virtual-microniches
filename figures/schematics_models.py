"""Figure 1a-c schematics (concept, 2D model, 3D model), drawn from real thumbnails cached by figures/overview.py.

    python figures/schematics_models.py

All images are real data (mouse brain triomic wt1; liver metastasis sections around the Fig. 1d section); the glyphs
(U-Net, Gaussian, blend) are illustrations.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from vimet.viz.style import ENTITY_COLORS
from matplotlib.patches import FancyBboxPatch, Rectangle

from vimet.utils.config import paths
from vimet.viz import schematic as S
from vimet.viz.plots import NONMEMBER
from vimet.viz.style import INK, INK_SECONDARY, NEUTRAL, PALETTE, save_figure, use_style

use_style()
import matplotlib.pyplot as plt
plt.rcParams["savefig.pad_inches"] = 0.03
Z = np.load(paths()["outputs"] / "figures" / "_cache" / "schematic_thumbs.npz")
T = {k: Z[k] for k in Z.files}
n_sec = len(T["seq_filled"])
SEC_MSI = [T[f"sec_msi_{k}"] for k in range(n_sec)]
SEC_HE = [T[f"sec_he_{k}"] for k in range(n_sec)]
A, AL = S.ACCENT, S.ACCENT_LIGHT
GREY = INK_SECONDARY


def lbl(ax, x, y, text, size=11, color=INK, weight="normal", ha="left", va="center"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, fontweight=weight, zorder=7, linespacing=1.15)


# ======================================================================= 1a: concept
# Two independent lanes, each read left to right: inputs -> learned model -> predicted MSI -> niches.
# 2D: IF + nuclei of one section (measured MSI of other brains trains the model). 3D: serial sections, H&E on every
# section, MSI on some; the model blends an H&E network with a Gaussian of the measured neighbours. Drawn, not data.
fig, ax = S.tight_canvas(26.6, 6.8, scale=0.9 * 16 / 24.4)   # wider for the icon key; text size unchanged   # same print text size as the other schematics
SK, SW = 0.6, 2.3
ax.plot([0.0, 24.3], [3.98, 3.98], color="#d9d7d0", lw=0.8, ls=(0, (3, 3)), zorder=1)
ax.text(-0.3, 5.1, "2D", rotation=90, ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
ax.text(-0.3, 1.9, "3D", rotation=90, ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
T2, T3 = 11, 23

# Synthetic world: one ground-truth niche field drives every element; the niches are k-means on the drawn MSI
# pixels and the icons are those niches' shapes and mean z, so the drawing follows the pipeline.
from vimet.viz import synthetic as SY
from vimet.viz.plots import _glyph
from vimet.viz.style import DIV_CMAP, NICHE_PALETTE
H2, H3s = 0.95, 0.55


def gdims(kind, w, h):
    g = max(2, int(round(S.GRID_DENSITY[kind] * w)))
    return g, max(2, int(round(g * h / w * 1.6)))


W2 = SY.World(*gdims("msi2d", SW, H2), seed=1)
W2t = SY.World(*gdims("msi2d", SW, H2), seed=9, noise=0.45)           # another brain (training)
NS3, DY3 = 5, 0.66                   # one section in four with MSI, as the data (Fig. 1e, Fig. 6)
W3 = SY.World(*gdims("msi3d", SW, H3s), n_sections=NS3, drift=0.75, seed=3)
CH2 = (0, 4, 6)                      # channels drawn in the stack: a lipid, a protein, a transcript
CH3 = 1

# ---- 2D lane
S.vsection(ax, "if", 0.15, 4.55, SW, H2, skew=SK, grid="if", seed=T2, lab=W2.labs[0], arc=SY.arc)
lbl(ax, 0.15 + SW / 2 + 0.3, 4.3, "IF + nuclei", 11, ha="center", weight="bold")
S.flow(ax, (3.65, 5.1), (4.85, 5.1), color=INK)
S.unet(ax, 5.0, 4.45, 1.45, 1.25, label=None)
lbl(ax, 5.72, 4.2, "2D model", 11, ha="center", weight="bold")
# training signal: measured MSI of other brains
S.vsection(ax, "msi", 6.9, 4.75, 1.35, 1.35 * H2 / SW, skew=SK * 0.6, values=W2t.channel01(0, CH2[0]))
lbl(ax, 7.75, 5.6, "Measured MSI," + chr(10) + "training brains", 9.5, ha="center")
S.flow(ax, (6.95, 4.95), (6.55, 4.95), color=INK, lw=1.4, dashed=True)
S.flow(ax, (8.75, 5.1), (9.95, 5.1), color=INK)
for k, c in enumerate(CH2[::-1]):
    S.vsection(ax, "msi", 10.15, 4.45 + k * 0.3, SW, H2, skew=SK, values=W2.channel01(0, c), zorder=2 + (2 - k) * 0.1)
lbl(ax, 10.15 + SW / 2 + 0.25, 4.2, "Virtual MSI", 11, ha="center", weight="bold")
S.flow(ax, (13.45, 5.1), (14.55, 5.1), color=INK)
SM2 = SY.smooth_cells(W2.cells[0], W2.labs[0], sigma=1.0)      # icon shapes: smoothed outline of the niche pixels
S.vsection(ax, "niches", 14.65, 4.55, SW, H2, skew=SK, cells=W2.cells[0])
lbl(ax, 14.65 + SW / 2 + 0.35, 4.2, "2D virtual microniches", 11, ha="center", weight="bold")

# ---- 3D lane
for k in range(NS3):
    msi_ = k % 4 == 0
    if msi_:
        S.vsection(ax, "msi", 0.15, 0.5 + k * DY3, SW, H3s, skew=SK, values=W3.channel01(k, CH3), zorder=2 + (NS3 - k) * 0.1)
    else:
        S.vsection(ax, "he", 0.15, 0.5 + k * DY3, SW, H3s, skew=SK, seed=T3 + k, dashed=True, lab=W3.labs[k],
                   zorder=2 + (NS3 - k) * 0.1)
S.flow(ax, (3.45, 0.75), (3.45, 3.35), color=INK, lw=1.2); lbl(ax, 3.55, 3.25, "Depth", 10)
ax.plot([0.25, 0.6], [0.2, 0.2], color=INK, lw=1.2); lbl(ax, 0.66, 0.2, "MSI + H&E", 10)
ax.plot([2.25, 2.6], [0.2, 0.2], color=INK, lw=1.2, ls=(0, (3, 2))); lbl(ax, 2.66, 0.2, "H&E only", 10)
S.flow(ax, (3.65, 2.65), (4.85, 2.65), color=INK)                     # H&E of the section without MSI
S.flow(ax, (3.65, 1.4), (4.85, 1.4), color=INK)                       # measured neighbours
S.unet(ax, 5.0, 2.15, 1.0, 0.9, label=None)
S.bell(ax, 5.0, 1.05, 1.0, 0.75)
lbl(ax, 6.15, 2.6, "H&E network", 10); lbl(ax, 6.15, 1.35, "Gaussian of" + chr(10) + "neighbours", 10)
S.flow(ax, (7.65, 2.45), (8.15, 2.1), color=INK, lw=1.6)
S.flow(ax, (7.65, 1.45), (8.15, 1.8), color=INK, lw=1.6)
S.circle_op(ax, 8.4, 1.95, 0.28, "w", color=INK)
lbl(ax, 6.7, 0.72, "3D model", 11, ha="center", weight="bold")
S.flow(ax, (8.75, 1.95), (9.95, 1.95), color=INK)
for k in range(NS3):
    S.vsection(ax, "msi", 10.15, 0.5 + k * DY3, SW, H3s, skew=SK, values=W3.channel01(k, CH3), dashed=k % 4 != 0,
               zorder=2 + (NS3 - k) * 0.1)
lbl(ax, 10.15 + SW / 2 + 0.25, 0.2, "Virtual sections", 11, ha="center", weight="bold")
S.flow(ax, (13.45, 1.95), (14.55, 1.95), color=INK)
SM3 = [SY.smooth_cells(W3.cells[k], W3.labs[k], sigma=1.0) for k in range(NS3)]
for k in range(NS3):
    S.vsection(ax, "niches", 14.65, 0.5 + k * DY3, SW, H3s, skew=SK, cells=W3.cells[k], dashed=k % 4 != 0,
               zorder=2 + (NS3 - k) * 0.1, lw=2.2 if k == NS3 // 2 else 0.9)   # middle section: icon shapes
lbl(ax, 14.65 + SW / 2 + 0.35, 0.2, "3D virtual microniches", 11, ha="center", weight="bold")


# ---- niche signatures (icon style), computed from the clustered niches of this world
def sig_icon(x0, y0, world, k, slots, sec=0, gauge=False, wmax=1.25, hmax=0.6, t=0.2):
    from matplotlib.patches import FancyBboxPatch, Rectangle as Rect
    from matplotlib.patches import Polygon as Poly
    from skimage import measure
    from scipy import ndimage
    if world is not W2:                                                 # 3D: the middle section, as the real icons (Fig. 6d)
        sec = NS3 // 2
    sm = (SM2 if world is W2 else SM3[sec]) == k                       # the same smoothed niche as drawn on the left
    sc = wmax / SY.R                                                    # one scale for every icon (as Fig. 2b)
    rows, cols = np.nonzero(sm)
    ys = 0.8                                   # 3D: flatter, like a tilted section
    ox, oy = x0 - (cols.min() + cols.max()) / 2 * sc , y0 + t + 0.70 - rows.min() * sc * ys   # room for the strip
    layers = [(sm, 0.0, 1.0, 0.0)]                                      # solid: middle section (as Fig. 6d)
    for z_, (m_, dy_, al, dx_) in enumerate(layers):
        for c in measure.find_contours(np.pad(m_.astype(float), 1), 0.5):
            xy = np.c_[ox + (c[:, 1] - 1 + dx_) * sc + dy_ * 0.6, oy + dy_ + (c[:, 0] - 1) * sc * ys]
            ax.add_patch(Poly(xy, closed=True, fc="white" if al is None else NICHE_PALETTE[k], ec=NICHE_PALETTE[k],
                              lw=0.8 if al is None else 0, zorder=3 + z_ * 0.01))
    tiles = world.signature(k, slots)
    n = len(tiles) + (1 if gauge else 0)
    xs = x0 - (n * t + (n - 1) * 0.04) / 2
    ty = y0
    prev = None
    for j, (nm, v, mod) in enumerate(tiles):
        xj = xs + j * (t + 0.04)
        ax.add_patch(FancyBboxPatch((xj, ty), t, t, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=DIV_CMAP(np.clip(0.5 + v / 3, 0, 1)), ec="none", zorder=3))
    if gauge:
        xj = xs + len(tiles) * (t + 0.04); sh = world.he_share(k)
        ax.add_patch(FancyBboxPatch((xj, ty), t, t, boxstyle="round,pad=0,rounding_size=0.03", fc="white",
                                    ec="#d48aad", lw=0.8, zorder=3))
        if sh > 0.03:
            ax.add_patch(Rect((xj, ty), t, t * sh, fc="#eeb3cd", ec="none", zorder=3.1))
    # full barcode strip (every channel, mean z, grouped by modality; as the icons of Figs. 2-6)
    mz = np.nanmean(world.z[world.cells == k], 0)
    ordc = [c for m in ("lipid", "protein", "transcript") for c in range(len(SY.MODS)) if SY.MODS[c] == m]
    # strip laid out by tile column: each modality's segment spans its tile group (to the middle of the
    # gaps), so segment, ticks, glyph and tiles stack; 3D: one segment over the ion tiles, not over the H&E gauge
    nt = len(tiles); p_ = t + 0.04; sy_ = ty + t + 0.40; sw_ = nt * t + (nt - 1) * 0.04
    shown = {nm for nm, _, _ in tiles}
    cols_ = {}
    for j_, (_, _, mod) in enumerate(tiles):
        cols_.setdefault(mod, []).append(j_)
    if gauge:
        segs = [(list(ordc), 0, nt - 1)]
    else:
        segs = [([c for c in ordc if SY.MODS[c] == m], js[0], js[-1]) for m, js in cols_.items()]
    for chans_, j0, j1 in segs:
        a0 = xs + j0 * p_ - (0.02 if j0 > 0 else 0); a1 = xs + j1 * p_ + t + (0.02 if j1 < nt - 1 else 0)
        bw = (a1 - a0) / len(chans_)
        for i_, c in enumerate(chans_):
            x_ = a0 + i_ * bw
            ax.add_patch(Rect((x_, sy_), bw, 0.16, ec="none", zorder=3,     # weak channels grey, as non-members; tiles are members
                              fc=DIV_CMAP(np.clip(0.5 + mz[c] / 3, 0, 1)) if abs(mz[c]) >= 0.6 or SY.NAMES[c] in shown else NONMEMBER))
            ax.add_patch(Rect((x_, sy_ - 0.05), bw, 0.04, ec="none", zorder=3,   # modality bar, thicker to read
                              fc="0.45" if gauge else ENTITY_COLORS[SY.MODS[c]]))
            if SY.NAMES[c] in shown:                                      # channel shown as a tile: tick below (as Figs. 2-6)
                ax.plot([x_ + bw / 2] * 2, [sy_ - 0.06, sy_ - 0.115], color=INK, lw=0.8, solid_capstyle="butt", zorder=3)
    # modality glyphs above each tile group
    groups = {}
    for j, (_, _, mod) in enumerate(tiles):
        groups.setdefault(mod, []).append(j)
    if gauge:
        groups["he"] = [len(tiles)]
    for mod, js in groups.items():
        cx = xs + (js[0] + js[-1]) / 2 * (t + 0.04) + t / 2
        _glyph(ax, "ion" if (gauge and mod != "he") else mod, cx, ty + t + 0.19, 0.18,
               color=INK if gauge else ENTITY_COLORS[mod])   # modality colour, as Figs. 2-6;                          # glyph narrower than a tile
    # exact positions of the icon's parts, for the key
    return dict(shape=(ox + cols.max() * sc, oy + (rows.min() + rows.max()) / 2 * sc * ys),
                strip=(xs + sw_, sy_ + 0.08), modality=(xs + sw_, sy_ - 0.03), tiles=(xs + sw_, ty + t / 2),
                gauge=(xs + len(tiles) * (t + 0.04) + t, ty + t / 2) if gauge else None)


S.flow(ax, (17.75, 5.1), (18.55, 5.1), color=INK)
S2D = (("lipid", 2), ("protein", 1), ("transcript", 1))
for k in range(SY.K):
    geo = sig_icon(19.3 + k * 1.3, 4.55, W2, k, S2D)                  # geometry of the last icon, for the key
lbl(ax, 21.2, 4.2, "Niche barcodes", 11, ha="center", weight="bold")
# key: how to read an icon, on the last 2D icon; leaders start at each part
kx = max(v[0] for v in geo.values() if v) + 0.12                          # elbow column, right of the icon
for part, yl, t_ in (("shape", None, "Niche shape"), ("strip", 0.14, "Barcode"),
                     ("modality", -0.1, "Modality"), ("tiles", None, "Strongest molecules")):
    xf, yf = geo[part]; yl = yf + (yl or 0)
    ax.plot([xf + 0.04, kx, kx + 0.18], [yf, yf, yl] if False else [yf, yl, yl], color=INK, lw=0.8)
    lbl(ax, kx + 0.24, yl, t_, 9, va="center")
S.flow(ax, (17.75, 1.95), (18.55, 1.95), color=INK)
lbl(ax, 18.15, 2.2, "Middle section", 9, ha="center")
S3D = (("lipid", 3),)
for k in range(SY.K):
    geo3 = sig_icon(19.3 + k * 1.3, 1.2, W3, k, S3D, sec=2, gauge=True)
xf, yf = geo3["gauge"]                                                 # the one 3D-only part of the icon
ax.plot([xf + 0.04, kx + 0.18], [yf, yf], color=INK, lw=0.8)
lbl(ax, kx + 0.24, yf, "Share in annotation", 9, va="center")
lbl(ax, 21.2, 0.85, "Niche barcodes", 11, ha="center", weight="bold")
S.save(fig, "schematics/overview")

# ======================================================================= 1b: 2D model
fig, ax = S.tight_canvas(17.0, 4.3)
# input brain with the zoom box
w_in = 3.0
_, h_in = S.thumb(ax, T["ifim"], 0.1, 1.15, w_in, frame=False)
bx, by, bs = 0.1 + 0.55 * w_in, 1.15 + 0.55 * h_in, 0.22
ax.add_patch(Rectangle((bx, by), bs, bs, fill=False, ec="white", lw=1.6, zorder=4))
lbl(ax, 0.1 + w_in / 2, 0.85, "IF + nuclei", 11, ha="center", weight="bold")
# zoom: 3 x 3 MSI pixels, each R x R IF pixels
zx, zy, zs = 3.75, 1.2, 2.3
S.lattice(ax, T["patch"], zx, zy, zs, 3, color="white", lw=2.2)
for k in range(1, 3 * int(T["R"])):
    if k % int(T["R"]):
        ax.plot([zx + k * zs / (3 * T["R"])] * 2, [zy, zy + zs], color="white", lw=0.25, alpha=0.5, zorder=2.6)
        ax.plot([zx, zx + zs], [zy + k * zs / (3 * T["R"])] * 2, color="white", lw=0.25, alpha=0.5, zorder=2.6)
ax.plot([bx + bs, zx], [by + bs, zy + zs], color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.plot([bx + bs, zx], [by, zy], color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
lbl(ax, zx + zs / 2, 0.85, f"1 MSI pixel = {int(T['R'])} × {int(T['R'])} IF pixels", 11, ha="center", weight="bold")
# packed channels: space-to-depth, each slice = one IF sub-pixel position of every MSI pixel (3 x 3 MSI pixels), one
# IF channel per slice (red = NF-L, green = nuclear stain); the real patch of the zoom, a few of the slices drawn
cx, cy = 6.55, 1.45
_P = T["patch"].astype(np.float32); _R = int(T["R"])
for k, (a_, b_) in enumerate([(0, 0), (2, 5), (4, 1), (6, 6), (1, 3), (5, 4)]):
    ch_ = k % 2                                                     # 0 red, 1 green
    sl = np.zeros((3, 3, 3), np.float32); sl[..., ch_] = _P[a_::_R, b_::_R, ch_][:3, :3]
    sl = np.clip(sl / max(sl.max(), 1e-6), 0, 1)
    S.lattice(ax, sl, cx + k * 0.11, cy + k * 0.11, 0.75, 3, color="white", lw=0.8)
lbl(ax, cx + 0.55, 0.85, "Packed", 11, ha="center", weight="bold")
S.flow(ax, (6.15, 2.35), (6.5, 2.35), color=INK, lw=1.6)
S.flow(ax, (7.95, 2.35), (8.45, 2.35), color=INK)
S.card(ax, 8.5, 1.2, 2.3, 1.6, None)
S.unet(ax, 8.9, 1.35, 1.5, 1.1, label=None)
lbl(ax, 9.65, 0.85, "2D model", 11, ha="center", weight="bold")
S.flow(ax, (10.85, 2.35), (11.3, 2.35), color=INK)
# outputs: lipid / protein / transcript channels
# real predictions of the held-out brain, one channel per modality (median-accuracy channel, as Fig. 2b)
from vimet.viz.images import msi_rgb
Mz = np.load(ROOT / "outputs/runs/niches_predicted/20261116_134550_maps_ad_triomic/preds/maps__mouse_brain_ad_triomic__wt1__s0.npz")
Pm, Ym, mods, rc_ = Mz["model"].astype(np.float32), Mz["measured"].astype(np.float32), Mz["modality"], Mz["rc"]
tis_ = np.zeros(tuple(Mz["shape"]), bool); tis_[rc_[:, 0], rc_[:, 1]] = True
rr_ = np.array([np.corrcoef(Pm[:, j], Ym[:, j])[0, 1] for j in range(Pm.shape[1])])
outs = []
for mod in ["transcript", "protein", "lipid"]:                      # drawn bottom to top
    idx = np.where(mods == mod)[0]
    j = idx[np.argsort(rr_[idx])[len(idx) // 2]]
    im = np.zeros(tis_.shape, np.float32); im[rc_[:, 0], rc_[:, 1]] = Pm[:, j]
    lo, hi = np.percentile(Ym[:, j], [5, 99])
    rgb = msi_rgb(im, lo, hi, tis_); rgb[~tis_] = 1.0
    outs.append((mod, S.crop(rgb)))
for k, (mod, im) in enumerate(outs):
    y0 = 1.2 + k * 0.62
    S.slab(ax, im, 11.35, y0, 2.2, skew=0.6, h=0.95, zorder=2 + (3 - k) * 0.1)
    lbl(ax, 11.35 + 2.2 + 0.6 * 0.95 + 0.08, y0 + 0.8, mod.capitalize() + "s", 10)
# training signal: measured MSI of the other brains trains the model (as in 1a)
_, h_t = S.thumb(ax, T["t_meas"], 9.05, 3.05, 1.2, frame=False)
lbl(ax, 10.38, 3.05 + h_t / 2, "Measured MSI," + chr(10) + "training brains", 10, va="center")
S.flow(ax, (9.65, 3.0), (9.65, 2.62), color=INK, lw=1.4, dashed=True)
lbl(ax, 12.75, 0.85, "Virtual MSI", 11, ha="center", weight="bold")
S.save(fig, "schematics/model_2d")

# ======================================================================= 1c: 3D model
fig, ax = S.tight_canvas(16.0, 5.75)
ti = int(T["t_index"])
for k in reversed(range(n_sec)):                                   # serial sections, top to bottom
    y0 = 0.35 + k * 0.82                                          # section without MSI second from the bottom
    target = k == ti
    filled = bool(T["seq_filled"][k])
    im = SEC_HE[k] if (target or filled) else SEC_MSI[k]
    S.slab(ax, im, 0.2, y0, 2.4, skew=0.9, h=0.62, dashed=filled, lw=2.2 if target else 0.8,
           edge=INK, zorder=2 + (n_sec - k) * 0.1)
    if target:
        lbl(ax, 3.35, y0 + 0.72, "Section" + chr(10) + "without MSI", 10.5, INK, "bold", va="center")
ax.plot([0.25, 0.65], [0.12, 0.12], color=INK, lw=1.0); lbl(ax, 0.72, 0.12, "MSI + H&E", 10)
ax.plot([2.05, 2.45], [0.12, 0.12], color=INK, lw=1.0, ls=(0, (3, 2))); lbl(ax, 2.52, 0.12, "H&E only", 10)
# branch 1: Gaussian of measured neighbours
S.flow(ax, (3.6, 3.7), (5.0, 3.7), color=INK, lw=1.8)
S.card(ax, 5.05, 2.75, 3.6, 2.3, None)
S.bell(ax, 5.3, 3.3, 1.2, 1.2)
lbl(ax, 5.9, 3.05, "Gaussian of neighbours", 11, ha="center", weight="bold")
S.thumb(ax, T["t_gauss"], 6.85, 3.0, 1.6, frame=False)
# branch 2: H&E network
S.flow(ax, (3.6, 1.5), (5.0, 1.2), color=INK, lw=1.8)            # H&E of the section without MSI
S.card(ax, 5.05, 0.15, 3.6, 2.3, None)
S.unet(ax, 5.25, 0.95, 1.35, 1.0, label="H&E network")
S.thumb(ax, T["t_lpred"], 6.85, 0.45, 1.6, frame=False)
# blend
S.flow(ax, (8.7, 3.9), (9.65, 2.75), color=INK, lw=1.8, rad=-0.15)
S.flow(ax, (8.7, 1.3), (9.65, 2.25), color=INK, lw=1.8, rad=0.15)
S.circle_op(ax, 9.95, 2.5, 0.32, "w", color=INK)
lbl(ax, 9.95, 1.85, "Blend\nper ion", 10.5, ha="center", va="top")
S.flow(ax, (10.35, 2.5), (11.0, 2.5), color=INK)
S.thumb(ax, T["t_lpred"], 11.05, 1.65, 2.0, frame=False)
lbl(ax, 12.05, 1.35, "Virtual section", 11, ha="center", weight="bold")
S.flow(ax, (13.15, 2.5), (13.7, 2.5), color=INK)
S.thumb(ax, T["t_nich_l"], 13.75, 1.65, 2.0, frame=False)
lbl(ax, 14.75, 1.35, "3D virtual microniches", 11, ha="center", weight="bold")
S.save(fig, "schematics/model_3d")

# ======================================================================= 3a: test design
# Real IF of the three triomic brains (cache: figures/schematic_brains.py). Folds: each brain held out once (bold
# outline), the other two train. Baselines as their 3 x 2 design (image summary x predictor). Then frozen, scored once.
BR = np.load(paths()["outputs"] / "figures" / "_cache" / "schematic_brains.npz")
BRN = [("ad1", "AD 1"), ("ad2", "AD 2"), ("wt1", "Wild type")]
fig, ax = S.tight_canvas(18.1, 5.0)
TW = 1.45
for c, (sid, nm) in enumerate(BRN):
    lbl(ax, 0.75 + c * 1.65 + TW / 2, 4.3, nm, 10.5, ha="center")
for f in range(3):                                            # fold f holds out brain f
    yf = 3.25 - f * 1.2
    lbl(ax, 0.55, yf + 0.4, f"Fold {f + 1}", 10.5, ha="right")
    for c, (sid, nm) in enumerate(BRN):
        held = c == f
        _, hh = S.thumb(ax, BR[sid], 0.75 + c * 1.65, yf, TW, frame=False)
        ax.add_patch(Rectangle((0.75 + c * 1.65 - 0.05, yf - 0.05), TW + 0.1, hh + 0.1, fill=False, ec=INK,
                               lw=2.4 if held else 0.6, zorder=4))
ax.plot([0.8, 1.15], [0.35, 0.35], color=INK, lw=0.6); lbl(ax, 1.22, 0.35, "Training", 10)
ax.plot([2.35, 2.7], [0.35, 0.35], color=INK, lw=2.4); lbl(ax, 2.77, 0.35, "Held out", 10)
# ---- Train: the model (top) and the baselines (bottom) drawn as what they use x how they predict
from scipy import ndimage as _nd
PT = T["patch"].astype(np.float32)                              # 3 x 3 MSI pixels of IF, 8 x 8 IF pixels each
RR = int(T["R"])
P_pix = PT.reshape(3, RR, 3, RR, 3).mean((1, 3)).repeat(RR, 0).repeat(RR, 1)
blk = lambda im: im.reshape(3, RR, 3, RR, 3).mean((1, 3)).repeat(RR, 0).repeat(RR, 1)   # area mean per MSI pixel
P_ms = [blk(_nd.gaussian_filter(PT, (s_, s_, 0))) for s_ in (2, 5)]   # IF blurred at growing widths, then averaged
PANEL = "#f3f2ee"                                               # soft panel behind each trained thing (no box lines)
def soft(x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=PANEL, ec="none", zorder=0.5))
S.flow(ax, (5.65, 3.6), (6.55, 3.9), color=INK, rad=-0.1)
S.flow(ax, (5.65, 1.9), (6.55, 1.6), color=INK, rad=0.1)
# the model
lbl(ax, 6.85, 4.25, "2D model", 11, weight="bold")               # same layout as a table row: input -> predictor -> output
S.lattice(ax, np.clip(PT, 0, 1), 6.95, 3.42, 0.62, 3, color="white", lw=0.6)
for k_ in range(1, 3 * RR):
    if k_ % RR:
        ax.plot([6.95 + k_ * 0.62 / (3 * RR)] * 2, [3.42, 4.04], color="white", lw=0.15, alpha=0.6, zorder=2.6)
        ax.plot([6.95, 7.57], [3.42 + k_ * 0.62 / (3 * RR)] * 2, color="white", lw=0.15, alpha=0.6, zorder=2.6)
S.flow(ax, (7.75, 3.73), (8.25, 3.73), color=INK, lw=1.4, head=10)
S.unet(ax, 8.4, 3.38, 1.0, 0.72, label=None)
S.flow(ax, (9.6, 3.73), (10.1, 3.73), color=INK, lw=1.4, head=10)
for k_, (_, im_) in enumerate(outs):                            # predicted MSI pixels, one layer per modality
    hh_, ww_ = im_.shape[:2]
    cut_ = im_[int(hh_ * 0.3):int(hh_ * 0.3) + 12:4, int(ww_ * 0.35):int(ww_ * 0.35) + 12:4].repeat(RR, 0).repeat(RR, 1)   # 3 x 3 pixels, 4 apart
    S.lattice(ax, np.clip(cut_, 0, 1), 10.3 + k_ * 0.1, 3.36 + k_ * 0.1, 0.6, 3, color="white", lw=0.6)
# the six baselines as a 3 x 2 table: rows = image summary, columns = predictor, one dot per baseline
lbl(ax, 6.85, 2.3, "6 baselines", 11, weight="bold")
IW = 0.55
rows_ = [("Pixel", None), ("Multi-scale", None), ("Sub-pixel", None)]
cx_ = [9.75, 11.0]
S.ridge_icon(ax, cx_[0] - 0.3, 2.2, 0.6, 0.5); lbl(ax, cx_[0], 2.03, "Ridge", 10, ha="center")
S.mlp_icon(ax, cx_[1] - 0.3, 2.2, 0.6, 0.5); lbl(ax, cx_[1], 2.03, "MLP", 10, ha="center")
for r_, nm_ in enumerate(["Pixel", "Multi-scale", "Sub-pixel"]):
    yr = 1.5 - r_ * 0.58                                        # row centre
    x0 = 6.85
    if r_ == 0:
        S.lattice(ax, np.clip(P_pix, 0, 1), x0, yr - IW * 0.4, IW * 0.8, 3, color="white", lw=0.6)
    elif r_ == 1:
        for k_, im_ in enumerate([P_pix] + P_ms):
            S.lattice(ax, np.clip(im_, 0, 1), x0 + k_ * 0.07, yr - IW * 0.4 + 0.07 - k_ * 0.07, IW * 0.8 - 0.07, 3,
                      color="white", lw=0.5)
    else:
        S.lattice(ax, np.clip(PT, 0, 1), x0, yr - IW * 0.4, IW * 0.8, 3, color="white", lw=0.6)
    lbl(ax, 7.55, yr, nm_, 10)
    for cxx in cx_:
        ax.scatter([cxx], [yr], s=110, color=NEUTRAL, edgecolors=INK, linewidths=0.7, zorder=4)
    if r_:
        ax.plot([6.85, 11.55], [yr + 0.29] * 2, color="#e4e2dc", lw=0.8, zorder=0.6)
S.flow(ax, (11.85, 3.9), (12.75, 2.75), color=INK, rad=-0.1)
S.flow(ax, (11.85, 1.6), (12.75, 2.25), color=INK, rad=0.1)

S.unet(ax, 12.9, 1.9, 1.35, 1.2, label=None)
lbl(ax, 13.58, 1.6, "Frozen", 11, ha="center", weight="bold")
S.flow(ax, (14.4, 2.45), (15.05, 2.45), color=INK)
S.boxplot_icon(ax, 15.3, 1.7, 1.4, 1.8)
lbl(ax, 16.0, 1.3, "Virtual vs best baseline," + chr(10) + "held-out brain", 10.5, ha="center")
S.save(fig, "schematics/test_design")

# ======================================================================= 5a: 3D test design
# Real liver sections around the Fig. 1d section. One measured section is withheld (bold), its MSI predicted from
# the H&E of that section and the measured neighbours at a set spacing, by the frozen 3D model and by the Gaussian of
# neighbours, and scored once against the withheld measurement.
SEC_TRUE = [T[f"sec_true_{k}"] for k in range(n_sec)]
fig, ax = S.tight_canvas(16.0, 5.75)
ys = {}
for k in reversed(range(n_sec)):
    y0 = 0.35 + k * 0.82                                          # section without MSI second from the bottom
    ys[k] = y0
    target, meas = k == ti, k in (0, n_sec - 1)                  # measured neighbours at the ends, H&E only between
    im = SEC_HE[k] if not meas else SEC_TRUE[k]
    S.slab(ax, im, 0.2, y0, 2.4, skew=0.9, h=0.62, dashed=not (meas or target), lw=2.2 if target else 0.8,
           edge=INK, zorder=2 + k * 0.1)
xb = 3.55                                                         # spacing bracket: withheld -> nearest measured
y_a, y_b = ys[ti] + 0.3, ys[0] + 0.3
ax.plot([xb, xb + 0.1, xb + 0.1, xb], [y_a, y_a, y_b, y_b], color=INK, lw=1.0, zorder=3)
lbl(ax, xb + 0.22, y_a, "Withheld", 10.5, INK, "bold")       # level with the withheld section
lbl(ax, xb + 0.22, (y_a + y_b) / 2 - 0.12, "Spacing", 10.5)
ax.plot([0.25, 0.65], [0.12, 0.12], color=INK, lw=1.0); lbl(ax, 0.72, 0.12, "MSI + H&E", 10)
ax.plot([2.05, 2.45], [0.12, 0.12], color=INK, lw=1.0, ls=(0, (3, 2))); lbl(ax, 2.52, 0.12, "H&E only", 10)
# two predictions of the withheld section
S.flow(ax, (4.45, 2.55), (5.0, 3.7), color=INK, lw=1.8, rad=-0.1)
S.flow(ax, (4.45, 2.15), (5.0, 1.2), color=INK, lw=1.8, rad=0.1)
S.card(ax, 5.05, 2.75, 3.6, 2.3, None)
S.unet(ax, 5.25, 3.45, 1.35, 1.0, label=None)
lbl(ax, 5.92, 3.1, "3D model," + chr(10) + "frozen", 10.5, ha="center", va="top", weight="bold")
S.thumb(ax, T["t_lpred"], 6.85, 3.0, 1.6, frame=False)
S.card(ax, 5.05, 0.15, 3.6, 2.3, None)
S.bell(ax, 5.3, 0.75, 1.2, 1.2)
lbl(ax, 5.9, 0.5, "Gaussian of" + chr(10) + "neighbours", 10.5, ha="center", va="top", weight="bold")
S.thumb(ax, T["t_gauss"], 6.85, 0.45, 1.6, frame=False)
# score against the withheld measurement
S.flow(ax, (8.7, 3.9), (9.95, 2.95), color=INK, lw=1.8, rad=-0.15)
S.flow(ax, (8.7, 1.3), (9.95, 2.05), color=INK, lw=1.8, rad=0.15)
S.thumb(ax, SEC_TRUE[ti], 10.05, 1.5, 2.0, frame=False)
lbl(ax, 11.05, 1.2, "Measured," + chr(10) + "withheld", 10.5, ha="center", va="top", weight="bold")
S.flow(ax, (12.2, 2.5), (12.85, 2.5), color=INK)
S.scatter_icon(ax, 13.25, 1.95, 1.4, 1.4, xlabel="Gaussian", ylabel="Virtual")
lbl(ax, 13.75, 1.2, "Virtual vs Gaussian," + chr(10) + "every section", 10.5, ha="center", va="top")
S.save(fig, "schematics/test_design_3d")

# ======================================================================= Supp. Fig. 13a: noise ceiling
# Real measured lipid image of wt1 (the median-accuracy lipid of 1b). Reliability rho = correlation between each
# tissue pixel and its right-hand neighbour; ceiling = sqrt(rho). Bars: AD triomic lipid medians.
il_ = np.where(mods == "lipid")[0]
jl = il_[np.argsort(rr_[il_])[len(il_) // 2]]
imm = np.full(tis_.shape, np.nan, np.float32); imm[rc_[:, 0], rc_[:, 1]] = Ym[:, jl]
lo_, hi_ = np.percentile(Ym[:, jl], [5, 99])
rgbm = msi_rgb(np.nan_to_num(imm), lo_, hi_, tis_); rgbm[~tis_] = 1.0
pa, pb = imm[:, :-1].ravel(), imm[:, 1:].ravel()
ok_ = np.isfinite(pa) & np.isfinite(pb)
pa, pb = pa[ok_], pb[ok_]
fig, ax = S.tight_canvas(16.0, 3.6)
crop_ = S.crop(rgbm)
_, hm = S.thumb(ax, crop_, 0.1, 0.55, 3.2, frame=False)
lbl(ax, 1.7, 0.3, "Measured MSI", 11, ha="center", weight="bold")
# zoom: 6 x 6 measured pixels from inside the tissue (taken from the drawn crop, so the box is exact)
Hc, Wc = crop_.shape[:2]
_br = crop_.mean(2)                                          # zoom window: every pixel inside tissue and above the
_best, r0, c0 = -1, int(Hc * 0.4), int(Wc * 0.6)               # lowest colours, most varied (a structured patch)
for _r in range(Hc // 5, Hc - 6 - Hc // 5, 2):
    for _c in range(Wc // 5, Wc - 6 - Wc // 5, 2):
        w_ = _br[_r:_r + 6, _c:_c + 6]
        if w_.min() > 0.3 and w_.max() < 0.97 and w_.std() > _best:
            _best, r0, c0 = w_.std(), _r, _c
zz = crop_[r0:r0 + 6, c0:c0 + 6].repeat(8, 0).repeat(8, 1)
bx0, by0 = 0.1 + c0 / Wc * 3.2, 0.55 + (1 - (r0 + 6) / Hc) * hm
bw0 = 6 / Wc * 3.2
ax.add_patch(Rectangle((bx0, by0), bw0, bw0, fill=False, ec=INK, lw=1.2, zorder=4))
ax.plot([bx0 + bw0, 4.2], [by0 + bw0, 2.95], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=4.5)   # over the image,
ax.plot([bx0 + bw0, 4.2], [by0, 0.55], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=4.5)          # from the box
S.lattice(ax, np.clip(zz, 0, 1), 4.2, 0.55, 2.4, 6, color="white", lw=1.0)
cs = 2.4 / 6
for k_ in range(2):                                           # one pair of horizontal neighbours, outlined
    ax.add_patch(Rectangle((4.2 + (2 + k_) * cs, 0.55 + 3 * cs), cs, cs, fill=False, ec=INK, lw=2.0, zorder=5))
lbl(ax, 5.4, 0.3, "Neighbouring pixels", 11, ha="center", weight="bold")
S.flow(ax, (6.8, 1.75), (7.2, 1.75), color=INK)
# scatter of every pixel against its right-hand neighbour (real values)
rho = float(np.corrcoef(pa, pb)[0, 1])
qa = qb = np.percentile(pa[pa > np.percentile(pa, 2)], [1, 99.5])
in_ = (pa >= qa[0]) & (pa <= qa[1]) & (pb >= qa[0]) & (pb <= qa[1])
sel = np.random.default_rng(0).choice(np.where(in_)[0], 500, replace=False)
sx = 7.8 + 2.2 * (pa[sel] - qa[0]) / (qa[1] - qa[0])
sy = 0.6 + 2.2 * (pb[sel] - qb[0]) / (qb[1] - qb[0])
ax.scatter(sx, sy, s=6, color=A, alpha=0.35, lw=0, zorder=3)
ax.plot([7.75, 10.1], [0.55, 0.55], color=INK, lw=0.8); ax.plot([7.75, 7.75], [0.55, 2.9], color=INK, lw=0.8)
lbl(ax, 8.9, 0.3, "Pixel", 10, ha="center")
ax.text(7.55, 1.72, "Neighbour", rotation=90, ha="center", va="center", fontsize=10, color=INK)
lbl(ax, 8.0, 2.75, "ρ", 13, weight="bold")
S.flow(ax, (10.35, 1.75), (10.95, 1.75), color=INK)
# ceiling vs model vs baseline: rounded bars, the ceiling as a dashed limit across both (AD triomic lipid medians)
from matplotlib.patches import FancyBboxPatch as _FB
xb0, wsc = 12.25, 3.2
for k_, (nm_, v_, c_) in enumerate([("Virtual", 0.472, A), ("Best baseline", 0.441, NEUTRAL)]):
    yb = 1.75 - k_ * 0.75
    ax.add_patch(_FB((xb0, yb), wsc * v_, 0.42, boxstyle="round,pad=0,rounding_size=0.06", fc=c_, ec="none", zorder=3))
    lbl(ax, xb0 - 0.12, yb + 0.21, nm_, 10, ha="right")
xc = xb0 + wsc * 0.764
ax.plot([xc, xc], [0.7, 2.45], color=INK, lw=1.4, ls=(0, (4, 3)), zorder=4)
lbl(ax, xc, 2.62, "Noise ceiling (√ρ)", 10, ha="center")
ax.plot([xb0, xb0 + wsc], [0.62, 0.62], color=INK, lw=0.8)
ax.plot([xb0, xb0], [0.62, 2.35], color=INK, lw=0.8)
lbl(ax, xb0 + wsc / 2, 0.3, "Correlation with measurement", 10, ha="center")
S.save(fig, "schematics/noise_ceiling")
print("rho example", round(rho, 3))
