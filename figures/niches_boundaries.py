"""Cell-level profiles across lipid-niche boundaries (mouse brains).

    python figures/niches_boundaries.py [--run outputs/runs/niche_boundaries/<run>]   (default: latest)

Panels (outputs/figures/niches_boundaries/):
  profiles_<dataset>  nuclear density and NF-L on one axis per boundary, each min-max scaled within the boundary
  density_<dataset>, nfl_<dataset>  nuclear density (absolute) / NF-L (scaled per brain, 1st-99th percentile) vs signed distance to the boundary
                      (negative = first niche), pooled over tissues, one column per niche pair with >= 5 mm shared boundary,
                      coloured strip = niche on each side; shaded = one MSI pixel
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from vimet.viz.style import sample_label
from vimet.viz.images import excluded_niches, drop_excluded, niche_names_for, niche_numbers
import pandas as pd
from skimage.segmentation import find_boundaries

from vimet.data import load_sample
from vimet.utils.config import load_yaml

from vimet.utils.config import paths
from vimet.viz import plots
from vimet.viz.style import INK, save_figure, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((paths()["outputs"] / "runs" / "niche_boundaries").glob("*"))[-1]
SRC = Path(__file__).resolve().parents[1] / load_yaml(run / "config.yaml")["condition_run"]   # niche numbering
use_style()
P = pd.read_csv(run / "tables/profiles.csv")
Wd = pd.read_csv(run / "tables/widths.csv")
MIN_BOUNDARY_MM, MIN_EXP_NUCLEI, MIN_REL_STEP = 5.0, 10, 0.2
COL_W = 3.2                                                        # fixed column width: d and e stack exactly
from vimet.viz.style import NICHE_PALETTE  # noqa: E402
reported = []
for ds, g in P.groupby("dataset"):
    pooled = g.groupby(["pair", "dist_um"]).sum(numeric_only=True).reset_index()
    length = pooled.groupby("pair").area_mm2.median() / 0.005      # shared boundary (mm) = bin area / 5 µm
    shown = niche_numbers(SRC, ds)                                   # display-excluded niches left out
    pairs = sorted(p for p in length.index if length[p] >= MIN_BOUNDARY_MM
                   and all(int(v) in shown for v in p.split("|")))
    pooled = pooled[pooled.pair.isin(pairs)].copy()
    mean_dens = pooled.groupby("pair").n_nuclei.sum() / pooled.groupby("pair").area_mm2.sum()
    pooled["Nuclei per mm²"] = (pooled.n_nuclei / pooled.area_mm2).where(
        pooled.area_mm2 * pooled.pair.map(mean_dens) >= MIN_EXP_NUCLEI)
    pooled["NF-L (scaled)"] = pooled.nfl_sum / pooled.n_px
    pooled["boundary_mm"] = pooled.pair.map(length)
    w = Wd[(Wd.dataset == ds) & (Wd.scope == "pooled") & Wd.pair.isin(pairs)]
    reported.append(w.assign(clear_step=w.rel_step.abs() >= MIN_REL_STEP, boundary_mm=w.pair.map(length)))
    for y, stem, first in [("Nuclei per mm²", "density", True), ("NF-L (scaled)", "nfl", False)]:
        fig, axes = plt.subplots(1, len(pairs), figsize=(COL_W * len(pairs), 2.9), squeeze=False)
        for ax, pr in zip(axes[0], pairs):
            a, b = (int(v) for v in pr.split("|"))
            d = pooled[pooled.pair == pr].dropna(subset=[y])
            plots.line(ax, d, "dist_um", y, title=None)
            # same text in d and e (hidden where not wanted) so both files get identical layout and stack exactly
            nn = niche_numbers(SRC, ds)
            ax.set_title(f"Niche {nn[a]} | Niche {nn[b]}", color=INK if first else "none")
            ax.axvspan(-10, 10, color="0.88", zorder=0)
            ax.axvline(0, color="0.4", lw=0.8, ls="--")
            ax.set_xlim(-100, 100)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.1 * (hi - lo), hi)                      # room for the niche strip under the data
            for lo, hi, k in [(-100, 0, a), (0, 100, b)]:              # niche on each side, in its map colour
                ax.axvspan(lo, hi, ymin=0, ymax=0.045, color=NICHE_PALETTE[k % len(NICHE_PALETTE)], lw=0, zorder=3)
            ax.set_xlabel("Distance to boundary (µm)", color="none" if first else INK)
            ax.set_ylabel(y if ax is axes[0][0] else "")
            ax.yaxis.set_label_coords(-0.3, 0.5)
            if d[y].max() < 0.05:                                      # short tick labels, clear of the axis label
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, steps=[1, 5, 10]))
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:.3f}".rstrip("0"))
        fig.subplots_adjust(left=0.1, right=0.98, bottom=0.25, top=0.85, wspace=0.4)
        save_figure(fig, f"niches_boundaries/{stem}_{ds}", source_data=pooled)
    # combined panel: both readouts on one axis per boundary, each min-max scaled within the boundary
    rows = []
    for col, nm in [("Nuclei per mm²", "Nuclear density"), ("NF-L (scaled)", "NF-L")]:
        d = pooled[["pair", "dist_um", col]].dropna().rename(columns={col: "raw"})
        g2 = d.groupby("pair").raw
        d["Relative level"] = (d.raw - g2.transform("min")) / (g2.transform("max") - g2.transform("min"))
        rows.append(d.assign(Readout=nm))
    prof = pd.concat(rows)
    fig, axes = plt.subplots(1, len(pairs), figsize=(COL_W * len(pairs) + 1.6, 3.0), squeeze=False)
    for ax, pr in zip(axes[0], pairs):
        a, b = (int(v) for v in pr.split("|"))
        plots.line(ax, prof[prof.pair == pr], "dist_um", "Relative level", hue="Readout",
                   title=f"Niche {niche_numbers(SRC, ds)[a]} | Niche {niche_numbers(SRC, ds)[b]}")
        if ax is not axes[0][-1] and ax.get_legend():
            ax.get_legend().remove()
        ax.axvspan(-10, 10, color="0.88", zorder=0)
        ax.axvline(0, color="0.4", lw=0.8, ls="--")
        ax.set_xlim(-100, 100)
        ax.set_ylim(-0.14, 1.05)
        for lo, hi, k in [(-100, 0, a), (0, 100, b)]:
            ax.axvspan(lo, hi, ymin=0, ymax=0.045, color=NICHE_PALETTE[k % len(NICHE_PALETTE)], lw=0, zorder=3)
        ax.set_xlabel("Distance to boundary (µm)")
        ax.set_ylabel("Relative level" if ax is axes[0][0] else "")
    fig.tight_layout()
    save_figure(fig, f"niches_boundaries/profiles_{ds}", source_data=prof)
R = pd.concat(reported)
R.to_csv(paths()["outputs"] / "figures" / "niches_boundaries" / "widths_reported.csv", index=False)
c = R[R.clear_step]
print(c[["dataset", "pair", "readout", "boundary_mm", "width_10_90_um", "rel_step"]].round(2).to_string())
print("clear-step widths: median %.0f, IQR %.0f-%.0f, min %.0f µm" % (c.width_10_90_um.median(),
      *c.width_10_90_um.quantile([.25, .75]), c.width_10_90_um.min()))

# spatial: IF + nucleus outlines with the lipid-niche outlines (niche colours), in the artefact-free zoom windows
cells_run = sorted((paths()["outputs"] / "runs" / "niche_cells").glob("*_split"))[-1]
wins = pd.read_csv(cells_run / "tables/zoom_windows.csv")
src = Path(__file__).resolve().parents[1] / load_yaml(run / "config.yaml")["condition_run"]
ccfg = load_yaml(src / "config.yaml")
for ds, dc in ccfg["datasets"].items():
    L = np.load(src / f"labels_{ds}.npz")
    panels, over = [], []
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        w = wins[(wins.dataset == ds) & (wins["sample"] == sid)].iloc[0]
        h0, w0 = L[f"shape_{sid}"]
        g0 = -np.ones((h0, w0), int); r0_ = L[f"rc_{sid}"]
        g0[r0_[:, 0], r0_[:, 1]] = drop_excluded(L[f"L_{sid}"], excluded_niches(src, ds))
        DS_ = 4                                                       # whole-section IF shown at 1/4 guide resolution
        gimg = np.asarray(s.guide, np.float32)[:, ::DS_, ::DS_]
        gu_ = s.cfg["guide"]["um_per_px"]
        over.append(dict(image=gimg, kind="if", mask=s.tissue_mask(gimg.shape[1:], scale=1 / DS_),
                         channels=s.cfg["guide"]["channels"], um_per_px=gu_ * DS_, title=sample_label(sid), name=f"overview_{sid}",
                         boundaries=g0[(np.arange(gimg.shape[1]) * h0 // gimg.shape[1])[:, None], (np.arange(gimg.shape[2]) * w0 // gimg.shape[2])[None, :]],
                         boundary_px=gimg.shape[2] / w0, boundary_lw=1.0, niche_names=niche_names_for(src, ds),
                         box=(w.row_um / gu_ / DS_, w.col_um / gu_ / DS_, w.size_um / gu_ / DS_)))
        gu = s.cfg["guide"]["um_per_px"]
        H, W = s.nuclei.shape
        h, wd = L[f"shape_{sid}"]
        r0, c0, n = int(w.row_um / gu), int(w.col_um / gu), int(w.size_um / gu)
        grid = -np.ones((h, wd), int)
        rc = L[f"rc_{sid}"]
        grid[rc[:, 0], rc[:, 1]] = drop_excluded(L[f"L_{sid}"], excluded_niches(src, ds))
        rr, cc = np.arange(r0, r0 + n), np.arange(c0, c0 + n)
        lab = grid[(rr * h // H)[:, None], (cc * wd // W)[None, :]]     # niche labels on the guide grid (nearest)
        nuc = np.asarray(s.nuclei[r0:r0 + n, c0:c0 + n])
        panels.append(dict(image=np.asarray(s.guide[:, r0:r0 + n, c0:c0 + n]), kind="if", um_per_px=gu,
                           channels=s.cfg["guide"]["channels"], outline=find_boundaries(nuc, mode="inner"),
                           boundaries=lab, boundary_px=H / h, name=f"boundary_{sid}", niche_names=niche_names_for(src, ds)))
    for q in over:
        q.pop("title", None)
    # horizontal: one column per brain, whole sections (top row) above their zooms (bottom row)
    plots.spatial_panels(over + panels, f"niches_boundaries/zoom_{ds}", ncols=len(over), panel_size=3.2,
                         row_labels=["IF and niche borders", "Zoom (600 µm)"], col_labels=[sample_label(x) for x in dc["samples"]], wspace=0.04,
                         equal_row_width=True)   # zoom row as wide as the section row (larger zooms)
