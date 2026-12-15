"""Figure 6 (+ S11): sparse acquisition, 3D niches from the model (descriptive, no pass rule).

    python figures/sparse_3d.py

a  liver, every section as a plane in perspective (niche colours), three stacks with the same view: all sections
   measured (reference); one in four measured, rest filled by the model; same, filled by the Gaussian.
   Niche labels of the filled stacks matched to the reference by maximum pixel overlap (Hungarian, pooled).
                                                                      half_acquisition_3d/stacks
c  image grid, middle filled section: H&E, hand-drawn tumour annotation, niches (all measured), niches (model-filled),
   niches (Gaussian-filled)                                           niches_he/sparse_maps
d  accuracy (median r of filled sections) and niche agreement (median ARI to the all-measured niches, filled
   sections) vs sparsity, model vs Gaussian, both datasets, seed 0 [line]   half_acquisition_3d/sparsity
e  annotated fraction (liver: tumour; colorectal: stroma) per niche, per section, all-measured vs model-filled
   (one in four) [box]                                                niches_he/sparse_annotation
S11 per filled section, model vs Gaussian r, both datasets, one in 2 / 3 / 4 [scatter]   half_acquisition_3d/sections
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import linear_sum_assignment

from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.config import paths
from vimet.viz.images import he_on_msi_aspect, he_rgb, stack_niches
from vimet.viz.plots import box, line, scatter, section_planes, spatial_panels, legend_above
from vimet.viz.style import save_figure, use_style

use_style()
R = paths()["outputs"] / "runs"
HA = R / "half_acquisition_3d"
RUNS = {("human_livermet_desi3d", 2): "20261114_232844_livermet_desi3d",
        ("human_livermet_desi3d", 3): "20261114_234709_livermet_desi3d_every3",
        ("human_livermet_desi3d", 4): "20261114_235804_livermet_desi3d_every4",
        ("human_crc_desi3d", 2): "20261114_233508_crc_desi3d",
        ("human_crc_desi3d", 3): "20261114_235322_crc_desi3d_every3",
        ("human_crc_desi3d", 4): "20261115_000338_crc_desi3d_every4"}
DSN = {"human_livermet_desi3d": "Liver metastasis", "human_crc_desi3d": "Colorectal adenocarcinoma"}
ANNOT = {"human_livermet_desi3d": "Tumour", "human_crc_desi3d": "Stroma"}
PIX = pd.read_csv(R / "niches_he/20261112_141812_full/tables/pixels.csv")

# ---------------- d + S11: sparsity ----------------
rows, sec_rows = [], []
for (ds, m), run in RUNS.items():
    s = pd.read_csv(HA / run / "tables" / "sections.csv")
    s = s[s.seed == 0]
    for meth, lab in [("he_fine", "Virtual"), ("gauss3d", "Gaussian")]:
        for _, q in s[s.method == meth].iterrows():                 # one row per filled section
            rows.append(dict(Dataset=DSN[ds], Method=lab, every=m, section=q.section, r=q.r, ari=np.nan))
        hm = s[(s.method == ("half_model" if meth == "he_fine" else "half_gauss")) & s.filled.fillna(False).astype(bool)]
        for _, q in hm.iterrows():
            rows.append(dict(Dataset=DSN[ds], Method=lab, every=m, section=q.section, r=np.nan, ari=q.ari_to_full))
    w = s[s.method.isin(["he_fine", "gauss3d"])].pivot_table(index="section", columns="method", values="r").reset_index()
    sec_rows.append(w.assign(Dataset=DSN[ds], Measured=f"1 in {m}"))
d = pd.DataFrame(rows)
d["Sections measured"] = d.every.map(lambda m: f"1 in {m}")
fig, axs = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw=dict(wspace=0.35, hspace=0.45))
for i, (col, lab) in enumerate([("r", "Virtual sections, r"), ("ari", "Niche agreement (ARI)")]):
    for j, nm in enumerate(DSN.values()):
        ax = axs[i, j]
        line(ax, d[(d.Dataset == nm)].dropna(subset=[col]).rename(columns={col: lab}), "every", lab, hue="Method")
        ax.set_xticks([2, 3, 4]); ax.set_xticklabels(["1 in 2", "1 in 3", "1 in 4"]); ax.set_xlabel("Sections measured")
        ax.set_title(nm if i == 0 else "")
        h_, l_ = ax.get_legend_handles_labels()
        ax.get_legend().remove()
fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)   # one legend above
save_figure(fig, "half_acquisition_3d/sparsity", source_data=d)
print(d.groupby(['Dataset','Method','every'])[['r','ari']].median().round(3).to_string())

S = pd.concat(sec_rows).rename(columns={"gauss3d": "Gaussian, r", "he_fine": "Virtual, r"})
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, (nm, g) in zip(axs, S.groupby("Dataset", sort=False)):
    scatter(ax, g, "Gaussian, r", "Virtual, r", hue="Measured", identity_line=True, title=nm)
save_figure(fig, "half_acquisition_3d/sections", source_data=S)


# ---------------- a, c, e: liver (a, c) and both datasets (e), one in four ----------------
ann_rows, ORD = [], {}
acc_rows, dist_rows = [], []
vol_sid = lambda H_, i_: H_.vol.sections[i_].sample_id
grid_c, src_c = [], []
for ds in DSN:
    V = np.load(HA / RUNS[(ds, 4)] / "volumes" / f"{ds}_s0.npz")
    H = HeldOut3D(ds)
    fill = set(V["filled"].tolist())
    SN = stack_niches(V, [H.data[i][1] for i in range(H.n)], ds)      # edge niches hidden, numbering shared
    Lf, Lm, Lg, NN = SN["full"], SN["model"], SN["gauss"], SN["names"]
    ORD.update({NN[k]: n for k, n in SN["number"].items()})
    print(DSN[ds], "hidden niches", SN["hidden"], "numbers", SN["number"], flush=True)
    px = PIX[PIX.dataset == ds]
    for i in range(H.n):
        sid = H.vol.sections[i].sample_id
        m = H.data[i][1]
        rc = np.argwhere(m)
        p = px[px.section == sid]
        an = np.full(m.shape, np.nan); an[p.r.to_numpy(), p.c.to_numpy()] = p.annotation.to_numpy()
        a = an[rc[:, 0], rc[:, 1]]
        for name, L in [("All measured", Lf[i]), ("1 in 4 measured, virtual", Lm[i])]:
            df = pd.DataFrame(dict(niche=L, a=a)).dropna()
            for k, g in df.groupby("niche"):
                if k >= 0 and len(g) >= 20:
                    ann_rows.append(dict(Dataset=DSN[ds], section=sid, filled=i in fill, Stack=name, Niche=NN[int(k)],
                                         value=g.a.mean()))
    # h: accuracy within each niche on the filled sections, model vs Gaussian (median over ions of r within niche)
    for i in sorted(fill):
        Y = H.truth(i)
        for meth, X in [("Virtual", V[f"pred_{i}"].astype(np.float32)), ("Gaussian", V[f"gauss_{i}"].astype(np.float32))]:
            for k in np.unique(Lf[i]):
                sel = Lf[i] == k
                if k < 0 or sel.sum() < 30:
                    continue
                a_, b_ = X[sel] - X[sel].mean(0), Y[sel] - Y[sel].mean(0)
                r_ = (a_ * b_).sum(0) / np.sqrt((a_ ** 2).sum(0) * (b_ ** 2).sum(0) + 1e-12)
                acc_rows.append(dict(Dataset=DSN[ds], section=vol_sid(H, i), Niche=NN[int(k)], Method=meth,
                                     r=float(np.median(r_))))
    # i: accuracy against distance to the nearest niche border, filled sections, model vs Gaussian
    from scipy import ndimage as _nd
    for i in sorted(fill):
        mi_ = H.data[i][1]; rc_ = np.argwhere(mi_)
        gl = -np.ones(mi_.shape, int); gl[rc_[:, 0], rc_[:, 1]] = V[f"L_full_{i}"]
        bd = np.zeros(mi_.shape, bool)
        for dy, dx in ((0, 1), (1, 0)):
            a1, a2 = gl[:gl.shape[0] - dy, :gl.shape[1] - dx], gl[dy:, dx:]
            e = (a1 >= 0) & (a2 >= 0) & (a1 != a2)
            bd[:gl.shape[0] - dy, :gl.shape[1] - dx] |= e; bd[dy:, dx:] |= e
        dist = _nd.distance_transform_edt(~bd)[rc_[:, 0], rc_[:, 1]]
        bins = np.minimum(np.floor(dist + 0.5), 5).astype(int)
        Y = H.truth(i)
        for meth, X in [("Virtual", V[f"pred_{i}"].astype(np.float32)), ("Gaussian", V[f"gauss_{i}"].astype(np.float32))]:
            for d_ in range(6):
                sel = bins == d_
                if sel.sum() < 30:
                    continue
                a_, b_ = X[sel] - X[sel].mean(0), Y[sel] - Y[sel].mean(0)
                r_ = (a_ * b_).sum(0) / np.sqrt((a_ ** 2).sum(0) * (b_ ** 2).sum(0) + 1e-12)
                dist_rows.append(dict(Dataset=DSN[ds], section=vol_sid(H, i), distance=d_, Method=meth,
                                      r=float(np.median(r_))))
    # a (liver) / b (colorectal): stacks. Window = 9 consecutive sections around the filled section with the median
    # gain over the Gaussian (seed 0), view as Fig. 1e (same rule, so the liver window is the one of Fig. 1e).
    vol, G = H.vol, H.um
    pts = np.concatenate([vol.coords_um(i, np.argwhere(H.data[i][1]).astype(float)) for i in range(H.n)])
    ys = np.arange(pts[:, 0].min(), pts[:, 0].max() + G, G)
    xs = np.arange(pts[:, 1].min(), pts[:, 1].max() + G, G)
    YX = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)

    def grid(Ls):
        out = -np.ones((H.n, len(ys), len(xs)), int)
        for i in range(H.n):
            mi = H.data[i][1]
            g = -np.ones(mi.shape, int); r_ = np.argwhere(mi); g[r_[:, 0], r_[:, 1]] = Ls[i]
            q = np.rint(vol.to_pixel(i, YX)).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < mi.shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < mi.shape[1])
            v = -np.ones(len(YX), int); v[ok] = g[q[ok, 0], q[ok, 1]]
            out[i] = v.reshape(len(ys), len(xs))
        return out
    stacks = [("All sections measured", grid(Lf), []),
              ("1 in 4 measured, rest virtual", grid(Lm), sorted(fill))]
    sec_ = pd.read_csv(HA / RUNS[(ds, 4)] / "tables" / "sections.csv")
    a_g = sec_[(sec_.method == "he_fine") & (sec_.seed == 0)].set_index("section").r
    gain_ = (a_g - sec_[sec_.method == "gauss3d"].set_index("section").r.loc[a_g.index]).sort_values()
    t_mid = [i for i in range(H.n) if vol.sections[i].sample_id == gain_.index[len(gain_) // 2]][0]
    win = list(range(max(0, t_mid - 4), min(H.n, t_mid + 5)))       # 9 consecutive sections (as Fig. 1e)
    stacks = [(a_, S_[win], [k for k, i in enumerate(win) if i in fill] if f_ else []) for a_, S_, f_ in stacks]
    nz = np.argwhere((stacks[0][1] >= 0).any(0))
    (y0, x0), (y1, x1) = nz.min(0), nz.max(0) + 1
    zz = H.z[win] - H.z[win[0]]
    fig = plt.figure(figsize=(10.5, 6.8))
    for q_, (title, SL, fl) in enumerate(stacks):
        ax = fig.add_axes([-0.02 + 0.45 * q_, 0.14, 0.53, 0.80], projection="3d")
        section_planes(ax, SL[:, y0:y1, x0:x1], zz, G, filled=fl, highlight=win.index(t_mid), z_exaggeration=16,
                       elev=30, title=title)
    from matplotlib.patches import Patch
    from vimet.viz.style import NICHE_PALETTE, INK, niche_color
    ids_ = sorted(set(np.unique(np.concatenate([S_[:, y0:y1, x0:x1].ravel() for _, S_, _ in stacks]))) - {-1},
                  key=lambda k: SN["number"][int(k)])
    fig.legend(handles=[Patch(facecolor=niche_color(k), edgecolor=INK, lw=0.5,
                              label=NN[int(k)]) for k in ids_],
               loc="upper center", bbox_to_anchor=(0.5, 0.055), ncol=min(len(ids_), 3), frameon=False)   # 3 columns: no wider than the stacks
    fig.legend(handles=[Line2D([], [], color="k", lw=0.8, label="MSI measured"),
                                Line2D([], [], color="k", lw=0.8, ls=(0, (3, 2)), label="Virtual"),
                                Line2D([], [], color="k", lw=2.0, label="Median-gain section" if ds != "human_livermet_desi3d" else "Withheld section")],
                       loc="upper center", bbox_to_anchor=(0.5, 0.11), ncol=3, frameon=False)  # key below the stacks (legend convention)
    plt.rcParams["savefig.pad_inches"] = 0.35
    save_figure(fig, crop_to_content=True, rel_stem=f"half_acquisition_3d/stacks_{ds}",
                source_data=pd.DataFrame(dict(section=[s.sample_id for s in vol.sections], z_um=H.z,
                                              filled=[i in fill for i in range(H.n)])))
    # c: middle filled section
    t = sorted(fill)[len(fill) // 2]                                # rule: middle filled section
    mi = H.data[t][1]; r_ = np.argwhere(mi)
    sid = vol.sections[t].sample_id
    p = px[px.section == sid]
    an = np.full(mi.shape, np.nan, np.float32); an[p.r.to_numpy(), p.c.to_numpy()] = p.annotation.to_numpy()

    def lab(L):                                                      # hidden edge niches: light grey, so the tissue
        g = -np.ones(mi.shape, int); g[r_[:, 0], r_[:, 1]] = np.where(L >= 0, L, -3)   # border stays visible
        return g
    he, _ = he_on_msi_aspect(he_rgb(vol.sections[t].guide), mi.shape)   # square pixels (colorectal H&E is not)
    from sklearn.metrics import adjusted_rand_score as _ari
    ok_ = (Lf[t] >= 0)
    ari_ = lambda L: _ari(Lf[t][ok_ & (L >= 0)], L[ok_ & (L >= 0)])
    tum = np.where((np.nan_to_num(an) >= 0.5) & mi, 0, -1)          # hand-drawn region inside the tissue border, outlined on the niche maps
    TB = dict(boundaries=tum, boundary_px=1.0, boundary_color="white", boundary_label=f"{ANNOT[ds]} (H&E annotation)")
    panels = [dict(image=he, kind="he", name=f"HE_{ds}", title=None, um_per_px=G * mi.shape[1] / he.shape[1]),
              dict(image=an, kind="msi", mask=mi, name=f"annotation_{ds}", title=None, um_per_px=G,
                   vmin=0, vmax=1, cbar_label=f"{ANNOT[ds]} fraction"),
              dict(image=lab(Lf[t]), kind="niche", name=f"niches_full_{ds}", title=None, um_per_px=G, niche_names=NN, light_label="Tissue edge (not shown as a niche)", legend_niches=False, **TB),
              dict(image=lab(Lm[t]), kind="niche", name=f"niches_model_{ds}", title=f"ARI = {ari_(Lm[t]):.2f}", um_per_px=G, niche_names=NN, light_label="Tissue edge (not shown as a niche)", legend_niches=False, **TB),
              dict(image=lab(Lg[t]), kind="niche", name=f"niches_gauss_{ds}", title=f"ARI = {ari_(Lg[t]):.2f}", um_per_px=G, niche_names=NN, light_label="Tissue edge (not shown as a niche)", legend_niches=False, **TB)]
    grid_c += panels
    src_c.append(dict(dataset=ds, section=sid, z_um=H.z[t]))
spatial_panels(grid_c, "niches_he/sparse_maps", ncols=5, panel_size=3.0, wspace=0.45,
               row_labels=[DSN[d].replace(" ", chr(10), 1) for d in DSN],   # two lines: long names overlap
               col_labels=["H&E", "H&E annotation", "All measured", "Virtual", "Gaussian-filled"],
               source_data=pd.DataFrame(src_c))

# ---------------- e ----------------
A = pd.DataFrame(ann_rows)
A = A[A.filled]                                                    # filled sections: where the stacks differ
fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw=dict(wspace=0.22))
for ax, (nm, g) in zip(axs, A.groupby("Dataset", sort=False)):
    ds = [k for k, v in DSN.items() if v == nm][0]
    order = sorted(g.Niche.unique(), key=lambda s: ORD[s])
    box(ax, g.rename(columns={"value": f"{ANNOT[ds]} fraction (annotation)"}), "Niche",
        f"{ANNOT[ds]} fraction (annotation)", hue="Stack", order=order, title=nm, rotate=30)
    ax.set_xlabel("")
    if ax is axs[0]:
        ax.get_legend().remove()
save_figure(fig, "niches_he/sparse_annotation", source_data=A)

# ---------------- h: accuracy within each niche, filled sections, model vs Gaussian ----------------
from scipy.stats import wilcoxon
from vimet.viz.plots import format_p
C = pd.DataFrame(acc_rows)
fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw=dict(wspace=0.22))
for ax, (nm, g) in zip(axs, C.groupby("Dataset", sort=False)):
    order = sorted(g.Niche.unique(), key=lambda s: ORD[s])
    br = []
    for n_ in order:
        w_ = g[g.Niche == n_].pivot_table(index="section", columns="Method", values="r").dropna()
        if len(w_) >= 6:
            br.append(((n_, "Virtual"), (n_, "Gaussian"), float(wilcoxon(w_.Virtual, w_.Gaussian).pvalue)))
    box(ax, g.rename(columns={"r": "Accuracy within niche (median r)"}), "Niche", "Accuracy within niche (median r)",
        hue="Method", order=order, title=nm, rotate=30, brackets=br)
    ax.set_xlabel("")
    if ax is axs[0] and ax.get_legend():
        ax.get_legend().remove()
save_figure(fig, "half_acquisition_3d/accuracy_per_niche", source_data=C)
print(C.groupby(["Dataset", "Niche", "Method"]).r.median().unstack().round(3).to_string())

from scipy.stats import wilcoxon
from vimet.viz.plots import format_p
from vimet.viz.style import INK as INK_
# ---------------- i: accuracy against distance to the nearest niche border ----------------
D = pd.DataFrame(dist_rows)
nsec = D.groupby(["Dataset", "distance"]).section.transform("nunique")
D = D[nsec >= 10]                                                  # display: bins present in >= 10 sections
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(wspace=0.3))
for ax, (nm, g) in zip(axs, D.groupby("Dataset", sort=False)):
    line(ax, g.rename(columns={"r": "Accuracy (median r)"}), "distance", "Accuracy (median r)", hue="Method", title=nm)
    dd_ = sorted(g.distance.unique())                                 # only the bins drawn
    ax.set_xticks(dd_); ax.set_xticklabels([["0", "100", "200", "300", "400", "≥ 500"][d] for d in dd_])
    ax.set_xlabel("Distance to nearest niche border (µm)")
    h_, l_ = ax.get_legend_handles_labels()
    if ax.get_legend():
        ax.get_legend().remove()
fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
# near (0-100 um) vs far (>= 300 um) gain per section, paired Wilcoxon (two-sided), written on each panel
for ax, (nm, g) in zip(axs, D.groupby("Dataset", sort=False)):
    w_ = g.pivot_table(index=["section", "distance"], columns="Method", values="r").dropna()
    w_ = (w_.Virtual - w_.Gaussian).rename("gain").reset_index()
    nf = w_.assign(z=np.where(w_.distance <= 1, "near", np.where(w_.distance >= 3, "far", None))).dropna(subset=["z"])
    pv = nf.pivot_table(index="section", columns="z", values="gain").dropna()
    p_ = float(wilcoxon(pv.near, pv.far).pvalue)
    ax.text(0.03, 0.04, f"Gain near vs far: {format_p(p_)} (n = {len(pv)})", transform=ax.transAxes, fontsize=10,
            color=INK_, ha="left", va="bottom")
    print(nm, "near", round(pv.near.mean(), 3), "far", round(pv.far.mean(), 3), "P", p_, "n", len(pv))
save_figure(fig, "half_acquisition_3d/border_distance", source_data=D)
G_ = D.pivot_table(index=["Dataset", "section", "distance"], columns="Method", values="r").dropna()
G_["gain"] = G_.Virtual - G_.Gaussian
print(G_.groupby(["Dataset", "distance"]).gain.agg(["mean", "median", "count"]).round(3).to_string())

