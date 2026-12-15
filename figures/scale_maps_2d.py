"""Supplementary Fig. 10: one lipid split into broad pattern and fine detail (display only, no test).

    python figures/scale_maps_2d.py

Held-out wild-type brain of the triomic series, seed 0 (saved maps of Fig. 3b). Lipid shown: chosen from the measured
images only, the one whose measured fine detail has the strongest spatial structure (correlation of each tissue pixel more
than 3 px from the edge with the mean of its 4 neighbours). Rows: broad
pattern and fine detail (split exactly as scripts/54_scale_2d.py: Gaussian of 4 MSI pixels normalised by tissue support,
and the remainder); columns: measured, virtual, best baseline. Titles: Pearson r with the measured part. Each image on
its own colour scale (median +/- 2.5 robust SD, as Fig. 3b).                             crossmodal_2d/scale_maps
scale_channels: r of model against best baseline, one point per lipid and held-out brain, broad and fine (run scale_2d,
seed 0).                                                                                 crossmodal_2d/scale_channels
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter

from vimet.viz.plots import scatter, spatial_panels
from vimet.viz.style import molecule_label, sample_label, save_figure, use_style

use_style()
SIGMA, UM = 4.0, 20.0
DS = "mouse_brain_ad_triomic"
z = np.load(ROOT / "outputs/runs/niches_predicted/20261116_134550_maps_ad_triomic/preds" / f"maps__{DS}__wt1__s0.npz",
            allow_pickle=True)
rc, shp = z["rc"], tuple(z["shape"])
tis = np.zeros(shp, bool); tis[rc[:, 0], rc[:, 1]] = True
tis_rc = (rc[:, 0], rc[:, 1])
den = gaussian_filter(tis.astype(np.float32), SIGMA)[tis_rc]


def img(v, fill=np.nan):
    out = np.full(shp, fill, np.float32); out[tis_rc] = v
    return out


def split(v):
    c = gaussian_filter(img(v, 0), SIGMA)[tis_rc] / np.maximum(den, 1e-6)
    return c, v - c


def rng(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75]); sd = (q3 - q1) / 1.35
    p1, p99 = np.percentile(v, [1, 99])
    return dict(vmin=max(med - 2.5 * sd, p1), vmax=min(med + 2.5 * sd, p99))


lip = np.where(z["modality"] == "lipid")[0]
P = {k: z[k].astype(np.float32) for k in ("measured", "model", "baseline")}
S = {k: [split(P[k][:, j]) for j in lip] for k in P}                 # per lipid: (broad, fine)
R = pd.DataFrame([dict(channel=str(z["names"][j]), scale=sc, method=m, r=np.corrcoef(S[m][i][s], S["measured"][i][s])[0, 1])
                  for i, j in enumerate(lip) for s, sc in enumerate(("broad", "fine")) for m in ("model", "baseline")])
print(R.groupby(["scale", "method"]).r.median().round(3).to_dict())      # check against scripts/54 (wt1)
inner = distance_transform_edt(np.pad(tis, 1))[1:-1, 1:-1] > 3            # the image edge counts as tissue edge


def neighbours(v):
    """(image, mean of the 4 neighbours) of a tissue vector."""
    a = np.pad(img(v), 1, constant_values=np.nan)
    return a[1:-1, 1:-1], (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4


def structure(v):
    a, nb = neighbours(v)
    return np.corrcoef(a[inner], nb[inner])[0, 1]


T = pd.Series([structure(S["measured"][k][1]) for k in range(len(lip))]).sort_values(ascending=False)   # measured only
print("structure of measured fine detail:", [(str(z["names"][lip[k]]), round(v, 3)) for k, v in T.head(5).items()])
assert T.notna().all()
i = int(T.index[0])
LIPID = str(z["names"][lip[i]]).split(" (")[0]
nm = molecule_label(LIPID, DS)
r = R[R.channel == str(z["names"][lip[i]])].set_index(["scale", "method"]).r
W = R.pivot(index=["scale", "channel"], columns="method", values="r")
print(r.round(3).to_dict(), (W.model > W.baseline).groupby("scale").mean().round(2).to_dict())
panels = []
for s, sc in enumerate(("broad", "fine")):
    for m in ("measured", "model", "baseline"):
        v = S[m][i][s]
        panels.append(dict(image=img(v), kind="msi", mask=tis, um_per_px=UM, name=f"{sc}_{m}", cbar=True,
                           cbar_label="Abundance (z)", title=nm if m == "measured" else f"r = {r[sc, m]:.2f}", **rng(v)))
spatial_panels(panels, "crossmodal_2d/scale_maps", ncols=3, panel_size=3.2, wspace=0.45,
               row_labels=["Broad pattern", "Fine detail"], col_labels=["Measured", "Virtual", "Best baseline"],
               source_data=R[R.channel == str(z["names"][lip[i]])])

# ---------------- every lipid and held-out brain ----------------
d = pd.read_csv(ROOT / "outputs/runs/scale_2d/20261115_002615_y1/tables/channels.csv")
w = d[d.scale != "whole"].pivot_table(index=["dataset", "held_out", "scale", "channel"], columns="role",
                                      values="pearson_r").reset_index()
X, Y = "Best baseline (r)", "Virtual (r)"
w = w.rename(columns={"best_baseline": X, "model": Y}).assign(Brain=lambda t: t.held_out.map(sample_label))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.0))
for ax, (sc, name) in zip(axs, (("coarse", "Broad pattern"), ("fine", "Fine detail"))):
    g = w[w.scale == sc]
    up = int((g[Y] > g[X]).sum())
    scatter(ax, g, X, Y, hue="Brain", identity_line=True)
    if ax is axs[1]:
        ax.get_legend().remove()
    lo, hi = np.nanmin(g[[X, Y]]), np.nanmax(g[[X, Y]]); pad = 0.04 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + 0.22 * (hi - lo))          # room for the count
    ax.text(0.03, 0.98, f"{name}: virtual higher for" + chr(10) + f"{up} of {len(g)} ({100 * up / len(g):.0f}%)", transform=ax.transAxes,
            ha="left", va="top")
    print(name, up, len(g))
save_figure(fig, "crossmodal_2d/scale_channels", source_data=w)
