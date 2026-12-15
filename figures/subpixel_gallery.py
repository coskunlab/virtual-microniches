"""Sub-pixel images in whole test sections (display only).

    python figures/subpixel_gallery.py [--display_run ...]   (default: latest subpixel_2d *_display)

Panels (outputs/figures/subpixel_gallery/):
  overview_<brain>  measured MBP (20 µm) of the whole section with the numbered regions
  regions_<brain>   one row per region: MBP measured | MBP sub-pixel | MBP immunofluorescence |
                    H2A.X measured | H2A.X sub-pixel | H2A.X immunofluorescence; niche borders on the MSI panels
Region rule (fixed before looking at the sub-pixel images): 400 µm windows at least 95 % inside the tissue (both grids) with < 10 % dark IF, ranked by
the share of 20 µm pixels on a border between two niches; the top three that do not overlap.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from vimet.utils.config import paths
from vimet.viz import plots
from vimet.viz.style import use_style

ap = argparse.ArgumentParser()
ap.add_argument("--display_run")
args = ap.parse_args()
R = paths()["outputs"] / "runs" / "subpixel_2d"
run = Path(args.display_run) if args.display_run else sorted(R.glob("*_display"))[-1]
use_style()
BRAIN = {"ad": "AD", "wt": "Wild type"}
TG = {"MBP": "MBP", "Histone_H2A.X": "H2A.X"}
SIZE_UM, N_REG, MIN_TIS = 400.0, 3, 0.95


def if_one(img, protein):
    """Single IF channel in the series colour (MBP red, H2A.X green)."""
    img = np.asarray(img, np.float32)
    img = np.nan_to_num(img, posinf=np.finfo(np.float16).max)   # display run stored IF as float16; a few pixels saturate
    z = np.zeros_like(img)
    return np.stack([img, z] if protein == "MBP" else [z, img])


def smooth_labels(lab, size=7):
    """Majority filter (display): pixel-level k-means on proteins is speckled; borders are drawn between regions."""
    from scipy.ndimage import uniform_filter
    ks = [k for k in np.unique(lab) if k >= 0]
    votes = np.stack([uniform_filter((lab == k).astype(float), size) for k in ks])
    out = np.array(ks, np.int16)[votes.argmax(0)]
    out[lab < 0] = -1
    return out


def border(lab):
    b = np.zeros(lab.shape, bool)
    v = (lab[1:] != lab[:-1]) & (lab[1:] >= 0) & (lab[:-1] >= 0)
    h = (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)
    b[1:] |= v
    b[:, 1:] |= h
    return b


def pick(lab, tis, n, gtis, IF, k):
    """Also required on the guide grid: >= 95 % tissue and < 10 % dark IF (tile seams, edges)."""
    b = border(lab).astype(float)
    dark = IF < np.percentile(IF[gtis], 5)
    cand = []
    for r in range(0, lab.shape[0] - n, 2):
        for c in range(0, lab.shape[1] - n, 2):
            R0, C0, N = int(r * k), int(c * k), int(n * k)
            if (tis[r:r + n, c:c + n].mean() >= MIN_TIS and gtis[R0:R0 + N, C0:C0 + N].mean() >= MIN_TIS
                    and dark[R0:R0 + N, C0:C0 + N].mean() < 0.10):
                cand.append((b[r:r + n, c:c + n].mean(), r, c))
    out = []
    for s, r, c in sorted(cand, reverse=True):
        if all(abs(r - r2) >= n or abs(c - c2) >= n for _, r2, c2 in out):
            out.append((s, r, c))
        if len(out) == N_REG:
            break
    return out


rows_src = []
for sid in BRAIN:
    S = {g: np.load(run / "sections" / f"{sid}_{g}.npz") for g in TG}
    m = S["MBP"]
    nu, gu = float(m["native_um"]), float(m["guide_um"])
    k = nu / gu
    n = int(round(SIZE_UM / nu))
    lab = smooth_labels(m["niches"])
    regs = pick(lab, m["native_tissue"], n, m["tissue"], m["IF"].astype(np.float32), k)
    regions = [dict(row_um=r * nu, col_um=c * nu, size_um=n * nu) for _, r, c in regs]
    ov_lo, ov_hi = np.percentile(m["native"][m["native_tissue"]], [2, 99.5])
    plots.spatial_zoom([dict(image=m["native"], kind="msi", mask=m["native_tissue"], um_per_px=nu, vmin=ov_lo, vmax=ov_hi,
                             cbar_label="Intensity (scaled)", name=f"{sid}_MBP_measured")],
                       [dict(x) for x in regions], f"subpixel_gallery/overview_{sid}", panel_size=3.0)
    panels, labels = [], []
    for j, (s, r, c) in enumerate(regs):
        labels.append(f"Region {j + 1}")
        rows_src.append(dict(brain=sid, region=j + 1, row_um=r * nu, col_um=c * nu, size_um=n * nu, border_share=s))
        nl = lab[r:r + n, c:c + n]
        R0, C0, N = int(round(r * k)), int(round(c * k)), int(round(n * k))
        for g, X in S.items():
            nat = X["native"][r:r + n, c:c + n]
            sub = X["subpixel"][R0:R0 + N, C0:C0 + N].astype(np.float32)
            lo, hi = np.percentile(np.concatenate([nat.ravel(), sub.ravel()]), [1, 99.5])
            panels.append(dict(image=nat, kind="msi", um_per_px=nu, vmin=lo, vmax=hi, cbar=False, boundaries=nl,
                               boundary_px=1.0, name=f"{sid}_r{j + 1}_{g}_measured"))
            panels.append(dict(image=sub, kind="msi", um_per_px=gu, vmin=lo, vmax=hi, cbar=g == "Histone_H2A.X",
                               cbar_label="Intensity (scaled)", boundaries=nl, boundary_px=k,
                               name=f"{sid}_r{j + 1}_{g}_subpixel"))
            panels.append(dict(image=if_one(X["IF"][R0:R0 + N, C0:C0 + N], TG[g]), kind="if", channels=["MBP", "H2A.X"], um_per_px=gu,
                               name=f"{sid}_r{j + 1}_{g}_if"))
    cols = [f"{TG[g]}" + chr(10) + t for g in TG for t in ["Measured", "Sub-pixel", "IF"]]
    plots.spatial_panels(panels, f"subpixel_gallery/regions_{sid}", ncols=6, panel_size=2.4, row_labels=labels,
                         col_labels=cols, wspace=0.7, source_data=pd.DataFrame([x for x in rows_src if x["brain"] == sid]))
print(pd.DataFrame(rows_src).round(3).to_string())
