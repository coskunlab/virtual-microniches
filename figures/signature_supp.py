"""Supp. Fig. S2: niche signatures, construction and reproducibility (descriptive, no test).

    python figures/signature_supp.py      (after niche_signature.py and niche_identity_3d.py)

  shifts       a: wild-type niche map (wt1) and two of its circular shifts (>= 20 % of each axis), as used for the null
  example      b: niche 3, PE 42:7 (fixed in advance): observed mean in the niche vs its 200 shifted values, per brain
  counts_2d    c: signature members per niche and modality (2D)      counts_3d  c: members per 3D niche, both datasets
  per_brain    d: the icon features (Fig. 2a), value in each brain    halves_3d  d: the 6c icon ions, odd / even halves
  split_half   e: Spearman of full 3D signatures between the halves, per niche, both datasets [box]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vimet.viz.style import molecule_label
from vimet.data import load_sample
from vimet.utils.config import paths
from vimet.viz.images import excluded_niches, niche_names_for
from vimet.viz.plots import box, dots, heatmap, legend_above, spatial_panels
from vimet.viz.style import INK, save_figure, use_style

use_style()
F = paths()["outputs"] / "figures"
RUN = paths()["outputs"] / "runs" / "niches_condition/20261111_194305_centred"
DS = "mouse_brain_ad_triomic"
BR = {"ad1": "AD 1", "ad2": "AD 2", "wt1": "Wild type"}
S2, S3 = F / "niche_signature", F / "niche_identity_3d"
T = pd.read_csv(S2 / "signature_members.csv")
NAMES = niche_names_for(RUN, DS)
num = lambda n: n.split(" ")[0]

# ---- a: the niche map and two circular shifts
L = np.load(RUN / f"labels_{DS}.npz"); excl = excluded_niches(RUN, DS)
rc, shp = L["rc_wt1"], tuple(L["shape_wt1"])
g = -np.ones(shp, int); lab = np.asarray(L["L_wt1"]).copy(); lab[np.isin(lab, list(excl))] = -1; g[rc[:, 0], rc[:, 1]] = lab
um = load_sample(DS, "wt1").msi_um_per_px
panels = [dict(image=g, kind="niche", um_per_px=um, niche_names=NAMES, title="Niche map", name="map")]
for i, (fy, fx) in enumerate(((0.3, 0.55), (0.62, 0.25))):     # two illustrative shifts inside the allowed range
    panels.append(dict(image=np.roll(g, (int(fy * shp[0]), int(fx * shp[1])), (0, 1)), kind="niche", um_per_px=um,
                       niche_names=NAMES, title=f"Shifted map {i + 1}", name=f"shift{i + 1}"))
spatial_panels(panels, "signature_supp/shifts", ncols=3, panel_size=3.0)

# ---- b: worked example
E = pd.read_csv(S2 / "example_null.csv")
k3 = [k for k, v in NAMES.items() if v.startswith("3 ")][0]
E = E[E.cluster == k3].assign(Brain=lambda d: d.brain.map(BR))
YL = f"Mean {molecule_label(E.channel.iloc[0].split(' (')[0], "mouse_brain_ad_triomic")} in niche 3 (z)"
fig, ax = plt.subplots(figsize=(5.2, 4.4))
box(ax, E[E["shift"] >= 0].assign(Map="Shifted maps").rename(columns={"value": YL}), "Brain", YL, hue="Map",
    order=list(BR.values()))
obs = E[E["shift"] < 0].set_index("Brain").value
for j, b_ in enumerate(BR.values()):
    ax.scatter([j], [obs[b_]], s=70, marker="D", color=INK, zorder=5)
ax.axhline(0, color="0.6", lw=0.8, zorder=0); ax.set_xlabel("")
h_, l_ = ax.get_legend_handles_labels()
if ax.get_legend():
    ax.get_legend().remove()
legend_above(ax, h_ + [Line2D([], [], ls="", marker="D", color=INK, markersize=7)], l_ + ["Niche map"])
q = T[(T.cluster == k3) & (T.channel == E.channel.iloc[0])].iloc[0]
save_figure(fig, "signature_supp/example", source_data=E.assign(**{f"q_{b}": q[f"q_{b}"] for b in BR}))

# ---- c: member counts
C2 = T[T.member].groupby(["niche", "modality"]).size().unstack(fill_value=0).reindex(
    columns=["lipid", "protein", "transcript"], fill_value=0)
C2.index = [num(n) for n in C2.index]
C2 = C2.rename(columns={"lipid": "Lipids", "protein": "Proteins", "transcript": "Transcripts"})
fig, ax = plt.subplots(figsize=(3.8, 3.4))
heatmap(ax, np.log10(C2 + 1).set_axis(C2.columns, axis=1), annot=C2.to_numpy(), fmt="d",
        cbar_label="Members (log10 scale)")
ax.set_ylabel("Niche"); save_figure(fig, "signature_supp/counts_2d", source_data=C2.reset_index(names="niche"))
SP = pd.read_csv(S3 / "split_half.csv")
for dset, d in SP.groupby("Dataset", sort=False):
    M = d.set_index("Niche")[["members"]].rename(columns={"members": "Ions"})
    fig, ax = plt.subplots(figsize=(2.6, 0.5 * len(M) + 1.3))
    heatmap(ax, M, annot=True, fmt="d", cbar_label="Members"); ax.set_title(dset, pad=10)
    save_figure(fig, f"signature_supp/counts_3d_{'liver' if 'Liver' in dset else 'colorectal'}",
                source_data=M.reset_index())

# ---- d: per-brain values of the icon features (2D) and per-half values (3D)
K = pd.read_csv(S2 / "key_2d_features.csv")
rows = []
for r in K.itertuples():
    t = T[(T.niche == r.niche) & (T.channel == r.channel)].iloc[0]
    for b, bn in BR.items():
        rows.append(dict(Feature=f"{num(r.niche)}: {molecule_label(r.channel.split(' (')[0], "mouse_brain_ad_triomic")}", Brain=bn, value=t[f"z_{b}"]))
D = pd.DataFrame(rows)
XL = "Mean in niche (SD from tissue mean)"
fig, ax = plt.subplots(figsize=(5.2, 0.36 * D.Feature.nunique() + 1.4))
dots(ax, D.rename(columns={"value": XL}), XL, "Feature", hue="Brain")
save_figure(fig, "signature_supp/per_brain", source_data=D)
M3 = pd.read_csv(S3 / "signature_members_3d.csv")
for ds, tag in (("human_livermet_desi3d", "liver"), ("human_crc_desi3d", "colorectal")):
    I = pd.read_csv(S3 / f"icons_{ds}_source_data.csv")
    rows = []
    for r in I.itertuples():
        t = M3[(M3.dataset == ds) & (M3.Niche == r.niche) & (M3.ion == r.ion)].iloc[0]
        for h, hn in (("z_even", "Even sections"), ("z_odd", "Odd sections")):
            rows.append(dict(Feature=f"{r.niche}: {molecule_label(r.ion)}", Half=hn, value=t[h]))
    D3 = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.2, 0.36 * D3.Feature.nunique() + 1.4))
    X3 = "Mean in niche (SD from stack mean)"
    dots(ax, D3.rename(columns={"value": X3}), X3, "Feature", hue="Half")
    ax.set_title(M3[M3.dataset == ds].Dataset.iloc[0], pad=34)
    save_figure(fig, f"signature_supp/halves_3d_{tag}", source_data=D3)

# ---- e: split-half agreement of full 3D signatures
fig, ax = plt.subplots(figsize=(4.4, 4.2))
YR = "Agreement between halves (ρ)"
box(ax, SP.rename(columns={"rho": YR}), "Dataset", YR)
ax.set_xlabel("")
save_figure(fig, "signature_supp/split_half", source_data=SP)
print(C2.to_string(), "\n", SP.groupby("Dataset").rho.agg(["min", "max"]).round(3).to_string())
