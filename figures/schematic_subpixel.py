"""Supplementary Fig. 14a: sub-pixel output, training one scale up and the dual-label test.

    python figures/schematic_subpixel.py [--display_run ...]

Real thumbnails from one gallery region (wild-type brain, region 2 of Supplementary Fig. 13), drawn for illustration.
Two lanes: Training (measured image averaged 8 x 8, the network learns the way back to the measured pixels) and
Test (frozen network, input = IF of the other protein, scored against the IF of the protein itself, never an input).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

from vimet.utils.config import paths
from vimet.viz import schematic as S
from vimet.viz.images import if_rgb, msi_rgb
from vimet.viz.style import INK, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--display_run")
args = ap.parse_args()
R = paths()["outputs"] / "runs" / "subpixel_2d"
run = Path(args.display_run) if args.display_run else sorted(R.glob("*_display"))[-1]
use_style()

M = np.load(run / "sections" / "wt_MBP.npz")
G = np.load(run / "sections" / "wt_Histone_H2A.X.npz")
nu, gu = float(M["native_um"]), float(M["guide_um"])
k = nu / gu
r_um, c_um, s_um = 7337.764, 3787.233, 394.503            # region 2, wild type (Supplementary Fig. 13)
r, c, n = round(r_um / nu), round(c_um / nu), round(s_um / nu)
R0, C0, N = round(r * k), round(c * k), round(n * k)
nat = M["native"][r:r + n, c:c + n]
sub = M["subpixel"][R0:R0 + N, C0:C0 + N].astype(np.float32)
lo, hi = np.percentile(np.concatenate([nat.ravel(), sub.ravel()]), [1, 99.5])
nT = 128                                                    # training lane: 2.5 mm window around the same border
H_, W_ = M["native"].shape
rT = min(max(r + n // 2 - nT // 2, 0), H_ - nT); cT = min(max(c + n // 2 - nT // 2, 0), W_ - nT)
natT = M["native"][rT:rT + nT, cT:cT + nT]
tisT = M["native_tissue"][rT:rT + nT, cT:cT + nT]
loT, hiT = np.percentile(natT[M["native_tissue"][rT:rT + nT, cT:cT + nT]], [1, 99.5])
small = cv2.resize(natT, (nT // 8, nT // 8), interpolation=cv2.INTER_AREA)
coarse = cv2.resize(small, (nT, nT), interpolation=cv2.INTER_NEAREST)
bic_coarse = cv2.resize(small, (nT, nT), interpolation=cv2.INTER_CUBIC)


def ifc(img, red):
    a = np.nan_to_num(np.asarray(img, np.float32), posinf=np.finfo(np.float16).max)
    z = np.zeros_like(a)
    return if_rgb(np.stack([a, z] if red else [z, a]))


def big(rgb, m=8):
    return np.kron(rgb, np.ones((m, m, 1)))                   # nearest upsampling: pixels stay square


def white(rgb, mask):
    rgb = rgb.copy()
    rgb[~mask] = 1.0                                          # outside the tissue: white, as in other schematics
    return rgb


th = dict(
    measured=big(msi_rgb(nat, lo, hi)),
    measuredT=big(white(msi_rgb(natT, loT, hiT), tisT), 2),
    coarse=big(white(msi_rgb(coarse, loT, hiT), tisT), 2),
    bic_coarse=big(white(msi_rgb(bic_coarse, loT, hiT), tisT), 2),
    guide=ifc(G["IF"][R0:R0 + N, C0:C0 + N], red=False),
    sub=msi_rgb(sub, lo, hi),
    target=ifc(M["IF"][R0:R0 + N, C0:C0 + N], red=True),
)
NL = chr(10)

fig, ax = S.tight_canvas(14.6, 6.6, scale=0.82)
w = 1.45
FS = 11
STEP = 2.35                                                 # thumbnail pitch (room for arrow labels)
X = [0.55 + i * STEP for i in range(6)]


def lane_label(y, text, x=0.15):
    ax.text(x, y, text, rotation=90, ha="center", va="center", fontsize=13, fontweight="bold", color=INK)


def arr(x0, x1, y, text=None):
    S.flow(ax, (x0, y), (x1, y), lw=1.6, head=12)
    if text:
        ax.text((x0 + x1) / 2, y + 0.15, text, ha="center", va="bottom", fontsize=FS - 1, color=INK)


# ---- training lane (top) ----
yT = 3.9
XT = [x + STEP / 2 for x in X]
lane_label(yT + w / 2, "Training", x=XT[0] - 0.4)
S.thumb(ax, th["measuredT"], XT[0], yT, w, label="MBP measured", fontsize=FS)
arr(XT[0] + w + 0.08, XT[1] - 0.08, yT + w / 2, None)
S.thumb(ax, th["coarse"], XT[1], yT, w, label="Average 8 × 8", fontsize=FS)
arr(XT[1] + w + 0.08, XT[2] - 0.08, yT + w / 2)
S.thumb(ax, th["bic_coarse"], XT[2], yT, w, label="Bicubic", fontsize=FS)
arr(XT[2] + w + 0.08, XT[3] - 0.08, yT + w / 2)
S.conv_stack(ax, XT[3], yT + 0.15, 1.6, w - 0.3, label="Sub-pixel network", fontsize=FS)
ax.text(XT[3] + 0.8, yT + w + 0.35, "H2A.X IF + nuclei", ha="center", va="bottom", fontsize=FS - 1,
        color=INK)
S.flow(ax, (XT[3] + 0.8, yT + w + 0.3), (XT[3] + 0.8, yT + w - 0.1), lw=1.4, head=10)
arr(XT[3] + 1.68, XT[4] - 0.08, yT + w / 2, "Loss")
S.thumb(ax, th["measuredT"], XT[4], yT, w, label="MBP measured", fontsize=FS)

# ---- test lane (bottom) ----
yB = 0.75
lane_label(yB + w / 2, "Test")
S.thumb(ax, th["measured"], X[0], yB, w, label="MBP measured", fontsize=FS)
S.thumb(ax, th["guide"], X[1], yB, w, label="H2A.X IF + nuclei", fontsize=FS)
S.flow(ax, (X[0] + w / 2, yB + w + 0.08), (X[2] + 0.3, yB + w - 0.05), lw=1.6, head=12, rad=-0.3)
ax.text(X[1] + w / 2, yB + w + 0.72, "Bicubic", ha="center", va="bottom", fontsize=FS - 1, color=INK)
arr(X[1] + w + 0.08, X[2] - 0.08, yB + w / 2)
S.conv_stack(ax, X[2], yB + 0.15, 1.6, w - 0.3, label="Sub-pixel network", fontsize=FS)
arr(X[2] + 1.68, X[3] - 0.08, yB + w / 2)
S.thumb(ax, th["sub"], X[3], yB, w, label="Sub-pixel" + NL + "(8 × 8 mean = measured)", fontsize=FS)
arr(X[3] + w + 0.08, X[4] - 0.08, yB + w / 2, "vs")
S.thumb(ax, th["target"], X[4], yB, w, label="MBP IF", fontsize=FS)
arr(X[4] + w + 0.08, X[5] - 0.08, yB + w / 2, "Score")
S.boxplot_icon(ax, X[5], yB + 0.1, 1.1, w - 0.2)
ax.text(X[5] + 0.55, yB - 0.12, "Sub-pixel" + NL + "vs bicubic", ha="center", va="top", fontsize=FS, color=INK)
S.flow(ax, (XT[3] + 0.8, yT - 0.55), (X[2] + 0.9, yB + w + 0.25), lw=1.4, head=10, dashed=True)
ax.text(XT[3] + 0.95, yT - 0.62, "Frozen", ha="left", va="center", fontsize=FS - 1, color=INK)
ax.set_xlim(0, X[5] + 1.3)
S.save(fig, "subpixel_2d/schematic")
