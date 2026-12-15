"""Named ions followed through the virtual stack (one section in four measured, the others filled by the 3D model).

    python figures/tracked_ions_3d.py

Panels: outputs/figures/tracked_ions_3d/<dataset>: one row per ion; measured and virtual stack in plane (the filled
section nearest mid-depth) and in two vertical cuts through the centre of the volume. One image row per section in the
vertical cuts. Each section is sampled through its affine for display only; nothing is interpolated along depth.
Ions: the four named ions most consistent between neighbouring measured sections, niche markers left out (measured data
only, scripts/15 channels.csv). consistency.csv: correlation between neighbouring sections and, for filled sections,
with the withheld measurement, per ion and stack.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage

from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.style import molecule_label, use_style

use_style()
R = paths()["outputs"] / "runs"
OUT = paths()["outputs"] / "figures" / "tracked_ions_3d"
rrun = sorted((R / "reconstruct_3d").glob("*_annotated"))[-1]
ch = pd.read_csv(rrun / "tables/channels.csv")
ann = pd.read_csv(Path(load_yaml(rrun / "config.yaml")["annotate_run"]) / "tables/annotations.csv")
named = {(d, c) for d, c, p in zip(ann.dataset, ann.channel, ann.top_plausible) if p}
G, N_IONS, MIN_SUPPORT = 100.0, 4, 0.5                             # display pixel (um) = MSI pixel
rows = []
for ds in ["human_livermet_desi3d", "human_crc_desi3d"]:
    run = sorted((R / "half_acquisition_3d").glob(f"*_{ds.replace('human_', '')}_every4"))[-1]
    cfg = load_yaml(run / "config.yaml")
    S = np.load(run / "volumes" / f"{ds}_s0.npz")
    filled = [int(t) for t in S["filled"]]
    H = HeldOut3D(ds, cfg["tic_floor"], cfg["min_weight"], cfg["gauss3d"], cfg["max_inner"])
    assert np.allclose(np.diff(H.z), 100, atol=11), np.diff(H.z)   # one image row per section, about 100 um
    names = list(H.vol.sections[0].channels.name)
    c_ = ch[(ch.dataset == ds) & (ch.why == "z-smooth")].copy()
    c_["parts"] = [["m/z " + x for x in c.replace("m/z ", "").split("/")] for c in c_.channel]
    c_ = c_[[(ds, p[0]) in named for p in c_.parts]].sort_values("z_smoothness_r", ascending=False).head(N_IONS)
    pts = np.concatenate([H.yx_um(i) for i in range(H.n)])
    ys, xs = (np.arange(pts[:, a].min(), pts[:, a].max() + G, G) for a in (0, 1))
    YX = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)

    def stack(idx, virtual):
        """(Z, Y, X) of one ion (close peaks summed), log1p, centred on each section's median."""
        V = np.full((H.n, len(ys), len(xs)), np.nan, np.float32)
        for i in range(H.n):
            m = H.data[i][1]
            val = S[f"pred_{i}"].astype(np.float32) if virtual and i in filled else H.truth(i)
            v = np.log1p(np.expm1(np.clip(val[:, idx], 0, None)).sum(1))
            img = np.zeros(m.shape, np.float32)
            img[m] = v - np.median(v)
            p = H.vol.to_pixel(i, YX).T
            w = ndimage.map_coordinates(m.astype(np.float32), p, order=1, cval=0)
            u = ndimage.map_coordinates(img, p, order=1, cval=0) / np.maximum(w, 1e-6)
            V[i] = np.where(w >= MIN_SUPPORT, u, np.nan).reshape(len(ys), len(xs))
        return V

    def corr(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return np.corrcoef(a[ok], b[ok])[0, 1]

    mid = min(filled, key=lambda t: abs(t - (H.n - 1) / 2))
    cy, cx = len(ys) // 2, len(xs) // 2
    panels, labs = [], []
    for parts, lab in zip(c_.parts, c_.label):
        idx = [names.index(p) for p in parts]
        V = {"Measured": stack(idx, False), "Virtual": stack(idx, True)}
        lo, hi = np.nanpercentile(V["Measured"], [1, 99])
        name = molecule_label(lab)
        labs.append(name.replace(" (", "\n(").replace("–", "–\n"))
        rows.append(dict(dataset=ds, ion=name, r_filled=np.median([corr(V["Virtual"][t], V["Measured"][t]) for t in filled]),
                         **{f"r_neighbours_{k.lower()}": np.mean([corr(v[i], v[i + 1]) for i in range(H.n - 1)]) for k, v in V.items()}))
        for view, cut, marks in [("In plane", lambda v: v[mid], dict(cut_rows=[cy], cut_cols=[cx], axis_arrows=("x", "y"))),
                                 ("xz", lambda v: v[:, cy], dict(cut_rows=[mid], axis_arrows=("x", "z (depth)"))),
                                 ("yz", lambda v: v[:, :, cx], dict(cut_rows=[mid], axis_arrows=("y", "z (depth)")))]:
            for k, v in V.items():
                img = cut(v)
                panels.append(dict(image=np.nan_to_num(img, nan=lo), mask=np.isfinite(img), kind="msi", um_per_px=G, vmin=lo,
                                   vmax=hi, cbar_label="Log intensity", name=f"{parts[0]}_{view}_{k}", **marks))
    cols = [f"{k}\n{v}" for v in ("In plane", "xz cut", "yz cut") for k in ("Measured", "Virtual")]
    plots.spatial_panels(panels, f"tracked_ions_3d/{ds}", ncols=6, panel_size=3.0, row_labels=labs, col_labels=cols,
                         source_data=pd.DataFrame([r for r in rows if r["dataset"] == ds]))
    print(ds, "depth", H.z[-1] - H.z[0], "in-plane section at", H.z[mid] - H.z[0], "measured", len(S["measured"]))
df = pd.DataFrame(rows)
df.to_csv(OUT / "consistency.csv", index=False)
print(df.round(3).to_string())
