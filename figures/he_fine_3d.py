"""Figure 5: the 3D model reconstructs withheld sections from histology (tests A, B).

    python figures/he_fine_3d.py

a  image grid, liver section filled from its H&E (one section in four measured = the test B setting; section with the
   median gain over the Gaussian, seed 0, as Fig. 1). Rows: the two most spatially structured ions (rule as Fig. 1).
   Columns: H&E, measured (withheld), Gaussian of measured neighbours, model.      he_fine_3d/maps_human_livermet_desi3d
b  correlation per withheld section, model vs Gaussian, 100 and 200 um (tests A, B; seed 0) [scatter]
                                                                                   he_fine_3d/sections
c  gain over the Gaussian (model - Gaussian median r per section) vs spacing: colorectal development (frozen
   variant, 100 / 200 / 500 um) and liver test (100 / 200 um) [line, mean and 95% CI over sections]
                                                                                   he_fine_3d/spacing
d  fine detail and niche agreement at 100 and 200 um: model, Gaussian, model without H&E; P = the one-sided
   Wilcoxon of the test run (model vs Gaussian) [box]                              he_fine_3d/detail_niches
Ion names: putative annotation by accurate mass (annotate_mz run), m/z kept in the label.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vimet.eval.heldout3d import HeldOut3D
from vimet.viz.images import he_rgb
from vimet.viz.plots import box, line, scatter, spatial_panels
from vimet.viz.style import save_figure, use_style

use_style()
RUNS = ROOT / "outputs/runs"
H3 = RUNS / "he_fine_3d"
TEST = {1: H3 / "20261114_150531_test_livermet_k1_s0", 2: H3 / "20261114_145405_test_livermet_k2",
        5: H3 / "20261117_004923_test_livermet_k5_s0"}                     # 5 = 500 um spacing
CTRL = {5: H3 / "20261117_014404_test_livermet_k5_s12"}                  # test C no-H&E control (seed 0)
TESTNAME = {1: "A", 2: "B", 5: "F"}
DEV = {1: H3 / "20261114_135323_dev_v6_k1", 2: H3 / "20261114_135441_dev_v6_k2", 5: H3 / "20261114_135430_dev_v6_k5"}
SPARSE = RUNS / "half_acquisition_3d/20261114_235804_livermet_desi3d_every4"
ANN = pd.read_csv(RUNS / "annotate_mz/20261111_194150_full/tables/annotations.csv")
METH = {"he_fine": "Virtual", "gauss3d": "Gaussian", "no_he": "Virtual without H&E"}


def ion_label(ds, ch):
    a = ANN[(ANN.dataset == ds) & (ANN.channel == ch)]
    if len(a) and bool(a.top_plausible.iloc[0]) and isinstance(a.top.iloc[0], str):
        return f"{a.top.iloc[0].split(' [')[0]} (m/z {a.mz.iloc[0]:.2f})"
    return f"m/z {float(ch.split()[-1]):.2f}"


def sec(run, k=None):
    d = pd.read_csv(run / "tables" / "sections.csv")
    if k in CTRL:
        c_ = pd.read_csv(CTRL[k] / "tables" / "sections.csv")
        d = pd.concat([d, c_[c_.method == "no_he"]])
    return d[(d.seed == 0) & d.method.isin(METH)]


# ---------------- b: per section, model vs Gaussian [scatter] ----------------
rows = []
for k, run in TEST.items():
    d = sec(run).pivot_table(index="held_out", columns="method", values="r").reset_index()
    d["Spacing"] = f"{100 * k} µm"
    rows.append(d)
b = pd.concat(rows).rename(columns={"gauss3d": "Gaussian, median r", "he_fine": "Virtual, median r"})
fig, ax = plt.subplots(figsize=(5.6, 5.0))
scatter(ax, b, "Gaussian, median r", "Virtual, median r", hue="Spacing", identity_line=True)
save_figure(fig, "he_fine_3d/sections", source_data=b)

# ---------------- c: gain vs spacing [line] ----------------
rows = []
for name, runs in [("Colorectal adenocarcinoma (development)", DEV), ("Liver metastasis (test)", TEST)]:
    for k, run in runs.items():
        d = sec(run)
        d = d[d.variant.isin([-1, 6]) | (d.method == "gauss3d")]
        w = d.pivot_table(index="held_out", columns="method", values="r")
        rows.append(pd.DataFrame({"Spacing (µm)": 100 * k, "Gain over Gaussian (r)": w.he_fine - w.gauss3d,
                                  "Dataset": name, "section": w.index}))
c = pd.concat(rows)
fig, ax = plt.subplots(figsize=(5.8, 4.6))
line(ax, c, "Spacing (µm)", "Gain over Gaussian (r)", hue="Dataset")
ax.axhline(0, color="0.6", lw=0.8, zorder=0)
ax.set_xticks([100, 200, 500])
save_figure(fig, "he_fine_3d/spacing", source_data=c)

# ---------------- d: fine detail and niche agreement [box] ----------------
rows, pairs = [], []
for k, run in TEST.items():
    d = sec(run, k)
    te = pd.read_csv(run / "tables" / "tests.csv").query("seed == 0").set_index("metric").p_greater
    for metric, lab in [("detail_r", "Fine detail (r)"), ("ari", "Niche agreement (ARI)")]:
        g = f"{lab}\n{100 * k} µm"
        rows.append(d.assign(group=g, value=d[metric], Method=d.method.map(METH))[["group", "held_out", "Method", "value"]])
        pairs.append(((g, "Virtual"), (g, "Gaussian"), te[metric]))
dd = pd.concat(rows).dropna()
dd["Method"] = pd.Categorical(dd.Method, list(METH.values()))
dd = dd.sort_values("Method")
# two panels with their own axes: fine detail (r) and niche agreement (ARI); 100 um ARI = pre-registered test C
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(wspace=0.18))
for ax, (lab, ylab) in zip(axs, [("Fine detail (r)", "Fine detail (r)"), ("Niche agreement (ARI)", "Niche agreement (ARI)")]):
    sub = dd[dd.group.str.startswith(lab)].copy()
    ren = {g: g.split("\n")[1]
           for g in sub.group.unique()}
    sub["group"] = sub.group.map(ren)
    order = sorted(sub.group.unique(), key=lambda g: int(g.split()[0]))
    pr = [((ren[a[0]], a[1]), (ren[b_[0]], b_[1]), p_) for a, b_, p_ in pairs if a[0] in ren]
    box(ax, sub.rename(columns={"value": ylab}), "group", ylab, hue="Method", order=order, brackets=pr)
    ax.set_xlabel("Distance to nearest measured section")
if axs[1].get_legend():
    axs[1].get_legend().remove()
save_figure(fig, "he_fine_3d/detail_niches", source_data=dd)

# ---------------- a: image grid of a filled section ----------------
ds = "human_livermet_desi3d"
s = pd.read_csv(SPARSE / "tables" / "sections.csv")
gain = (s[(s.method == "he_fine") & (s.seed == 0)].set_index("section").r
        - s[s.method == "gauss3d"].set_index("section").r).dropna().sort_values()
pick = gain.index[len(gain) // 2]                                  # rule: median gain (as Fig. 1)
H = HeldOut3D(ds)
t = [i for i in range(H.n) if H.vol.sections[i].sample_id == pick][0]
m = H.data[t][1]
rc = np.argwhere(m)
V = np.load(SPARSE / "volumes" / f"{ds}_s0.npz")
Y, P, G = H.truth(t), V[f"pred_{t}"].astype(np.float32), V[f"gauss_{t}"].astype(np.float32)
sys.argv = sys.argv[:1]
from importlib import util as _u                                    # the structure rule of Fig. 1
spec = _u.spec_from_file_location("_ov", ROOT / "figures" / "overview.py")
src_ = (ROOT / "figures" / "overview.py").read_text(encoding="utf-8")
ns = {}
exec(src_[src_.index("def structure"):src_.index("def raster")], {"np": np}, ns)
named = np.array([not ion_label(ds, c).startswith("m/z") for c in H.vol.sections[t].channels.name])
order_ions = [c for c in np.argsort(-ns["structure"](Y, rc, m.shape)) if named[c]][:2]   # annotated ions first (rule)
he = he_rgb(H.vol.sections[t].guide)
he_um = H.um * m.shape[1] / he.shape[1]


def img(v):
    o = np.full(m.shape, np.nan, np.float32); o[rc[:, 0], rc[:, 1]] = v
    return o


def r(a, b_):
    return np.corrcoef(a, b_)[0, 1]


panels, rlab, src = [], [], []
for c_ in order_ions:
    name = ion_label(ds, H.vol.sections[t].channels.name.iloc[c_])
    lo, hi = np.percentile(np.concatenate([Y[:, c_], P[:, c_], G[:, c_]]), [1, 99])
    kw = dict(kind="msi", mask=m, um_per_px=H.um, vmin=lo, vmax=hi, cbar_label="Abundance (log)")
    panels += [dict(image=he, kind="he", name=f"{c_}_HE", um_per_px=he_um),
               dict(image=img(Y[:, c_]), name=f"{c_}_measured", **kw),
               dict(image=img(G[:, c_]), name=f"{c_}_gauss", title=f"r = {r(G[:, c_], Y[:, c_]):.2f}", **kw),
               dict(image=img(P[:, c_]), name=f"{c_}_model", title=f"r = {r(P[:, c_], Y[:, c_]):.2f}", **kw)]
    rlab.append(name.replace(" (m/z", "\n(m/z"))                 # two lines: long ion names overlap
    src.append(dict(section=pick, ion=name, r_gauss=r(G[:, c_], Y[:, c_]), r_model=r(P[:, c_], Y[:, c_])))
# niche row: niches of the withheld section as scored by the tests (KMeans, K = 8 of the frozen config, on the ions
# standardised by the measured section), measured / Gaussian / model; predicted labels matched to the measured ones
# by overlap (Hungarian). First column: the measured niche outlines on the section's own H&E.
from scipy.optimize import linear_sum_assignment
from scipy import ndimage as _ndi
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import yaml
KN = yaml.safe_load(open(ROOT / "config/experiments/he_fine_3d.yaml"))["K_niches"]
mu_, sd_ = Y.mean(0), Y.std(0) + 1e-6
km = lambda X: KMeans(KN, n_init=4, random_state=0).fit_predict((X - mu_) / sd_)
lab_m, lab_g, lab_p = km(Y), km(G), km(P)


def match(lab):
    C = np.zeros((KN, KN)); np.add.at(C, (lab, lab_m), 1)
    rr_, cc_ = linear_sum_assignment(-C)
    mp = dict(zip(rr_, cc_)); return np.array([mp[v] for v in lab])


def limg(lab):
    o = np.full(m.shape, -1, int); o[rc[:, 0], rc[:, 1]] = lab
    return o


lab_g, lab_p = match(lab_g), match(lab_p)
# Display names: each test niche takes the name and colour of the Fig. 6 stack niche holding at
# least half of its pixels on this section; several test niches of one stack niche are numbered and shaded; no
# majority = "Mixed" (grey). Labels and ARI above are unchanged.
from vimet.viz.images import stack_niches
from vimet.viz.style import register_subniche
SNt = stack_niches(V, [H.data[i][1] for i in range(H.n)], ds)
St = SNt["full"][t]
par = {}
for j in range(KN):
    v, c_ = np.unique(St[lab_m == j], return_counts=True)
    ok_ = v >= 0
    par[j] = int(v[ok_][np.argmax(c_[ok_])]) if ok_.any() and c_[ok_].max() >= 0.5 * (lab_m == j).sum() else None
lut, NAMES5 = {}, {}
for q in sorted({x for x in par.values() if x is not None}, key=lambda q: SNt["number"].get(q, 99)):
    ch_ = sorted([j for j in par if par[j] == q], key=lambda j: -(lab_m == j).sum())
    for n_, j in enumerate(ch_):
        lut[j] = q if len(ch_) == 1 else register_subniche(q, n_, len(ch_))
        NAMES5[lut[j]] = SNt["names"][q] + ("" if len(ch_) == 1 else f" {n_ + 1}")
for j in range(KN):
    lut.setdefault(j, -2)
dsp = lambda lab: np.array([lut[v] for v in lab])
L_he = _ndi.zoom(limg(dsp(lab_m)), (he.shape[0] / m.shape[0], he.shape[1] / m.shape[1]), order=0)
panels += [dict(image=he, kind="he", name="niches_HE", um_per_px=he_um, boundaries=L_he,
                boundary_px=he.shape[1] / m.shape[1], niche_names=NAMES5, excluded_label="No majority niche", boundary_lw=1.0),
           dict(image=limg(dsp(lab_m)), kind="niche", name="niches_measured", um_per_px=H.um, niche_names=NAMES5, excluded_label="No majority niche"),
           dict(image=limg(dsp(lab_g)), kind="niche", name="niches_gauss", um_per_px=H.um, niche_names=NAMES5, excluded_label="No majority niche",
                title=f"ARI = {adjusted_rand_score(lab_m, lab_g):.2f}"),
           dict(image=limg(dsp(lab_p)), kind="niche", name="niches_model", um_per_px=H.um, niche_names=NAMES5, excluded_label="No majority niche",
                title=f"ARI = {adjusted_rand_score(lab_m, lab_p):.2f}")]
rlab.append("Niches")
src.append(dict(section=pick, ion="niches (ARI)", r_gauss=adjusted_rand_score(lab_m, lab_g),
                r_model=adjusted_rand_score(lab_m, lab_p)))
spatial_panels(panels, f"he_fine_3d/maps_{ds}", ncols=4, panel_size=3.2, row_labels=rlab,
               col_labels=["H&E", "Measured (withheld)", "Gaussian", "Virtual"], source_data=pd.DataFrame(src))
print(pd.DataFrame(src))

# ---- b: the reconstruction in 3D: one stack per row (as Fig. 1e) + the withheld section face on, 2 x 2. One row per volume: liver (independent test, 100 um) and colorectal
# (used to design the model, 500 um). Section = median gain over the Gaussian (seed 0, rule as a); the five planes are
# that section and the measured sections it was filled from (two on each side, spacing apart), on a common 100 um grid
# through each section's affine (nearest pixel). Ion = the most spatially structured ion of that section (rule as a).
# Maps saved by scripts/50 --save_maps (same frozen settings, rerun for these sections only; r checked against the run).
import cv2
from matplotlib.lines import Line2D
from vimet.viz.images import he_on_msi_aspect, msi_rgb
from vimet.viz.plots import section_planes, spatial
MAPS = [("Liver metastasis, 100 µm", "human_livermet_desi3d", sorted(H3.glob("*_maps_livermet_k1"))[-1]),
        ("Liver metastasis, 500 µm", "human_livermet_desi3d", sorted(H3.glob("*_maps_livermet_k5"))[-1]),
        ("Colorectal adenocarcinoma, 100 µm", "human_crc_desi3d", sorted(H3.glob("*_maps_crc_k1"))[-1])]
fig = plt.figure(figsize=(11, 15.5))
bsrc = []
for row_, (rlab_, ds_, mrun) in enumerate(MAPS):
    f_ = sorted((mrun / "maps").glob("*.npz"))[0]
    M = np.load(f_)
    Hd = H if ds_ == ds else HeldOut3D(ds_)
    tt, J = int(M["t"]), [int(j) for j in M["J"]]
    gap = min(abs(j - tt) for j in J)
    win = sorted([j for j in J if abs(j - tt) <= 2 * gap] + [tt])
    mt = Hd.data[tt][1]; rct = np.argwhere(mt)
    named_ = np.array([not ion_label(ds_, c).startswith("m/z") for c in Hd.vol.sections[tt].channels.name])
    cc = int(max(np.flatnonzero(named_), key=lambda c: np.corrcoef(M["P"][:, c], M["Y"][:, c])[0, 1]))   # best-predicted named ion
    vol_, Gu = Hd.vol, Hd.um
    pts = np.concatenate([vol_.coords_um(i, np.argwhere(Hd.data[i][1]).astype(float)) for i in win])
    ys = np.arange(pts[:, 0].min(), pts[:, 0].max() + Gu, Gu); xs = np.arange(pts[:, 1].min(), pts[:, 1].max() + Gu, Gu)
    YX = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
    SV = {k: np.full((len(win), len(ys), len(xs)), np.nan, np.float32) for k in ("meas", "model")}
    for w, i in enumerate(win):
        mi = Hd.data[i][1]; rci = np.argwhere(mi)
        q = np.rint(vol_.to_pixel(i, YX)).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < mi.shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < mi.shape[1])
        tr = Hd.truth(i)[:, cc]
        vals = {"meas": tr, "model": M["P"][:, cc] if i == tt else tr}
        for k, v_ in vals.items():
            a_ = np.full(mi.shape, np.nan, np.float32); a_[rci[:, 0], rci[:, 1]] = v_
            w_ = np.full(len(YX), np.nan, np.float32); w_[ok] = a_[q[ok, 0], q[ok, 1]]
            w_ = w_ - np.nanmedian(w_)                                # centred on each section's median (offsets between sections; as Supp. Fig. 24)
            SV[k][w] = w_.reshape(len(ys), len(xs))
    tis = np.isfinite(SV["meas"])
    nz = np.argwhere(tis.any(0)); (y0, x0), (y1, x1) = nz.min(0), nz.max(0) + 1
    tis = tis[:, y0:y1, x0:x1]; SL = np.where(tis, 0, -1)
    lo3, hi3 = np.nanpercentile(SV["meas"][:, y0:y1, x0:x1], [5, 99])      # as Fig. 2b: 5th-99th of measured
    zz = Hd.z[win] - Hd.z[win[0]]
    zex = 16 * 400 / max(zz[-1], 1)                                  # same drawn height in both rows (stated on axis)
    hl = win.index(tt)
    name_ = ion_label(ds_, Hd.vol.sections[tt].channels.name.iloc[cc])
    r_ = {k: float(np.corrcoef(M[k2][:, cc], M["Y"][:, cc])[0, 1]) for k, k2 in (("model", "P"), ("gauss", "Pg"))}
    # left: one stack, the withheld section in place as predicted (its four neighbours measured)
    S_ = SV["model"][:, y0:y1, x0:x1]
    tex = np.stack([msi_rgb(np.nan_to_num(S_[w], nan=lo3), lo3, hi3, tis[w]) for w in range(len(win))])
    ax = fig.add_axes([0.02, 0.655 - 0.31 * row_, 0.46, 0.34], projection="3d")
    section_planes(ax, SL, zz, Gu, rgb=tex, filled=[hl], highlight=hl, z_exaggeration=zex, elev=30)
    ax.text2D(0.13, 0.5, rlab_, transform=ax.transAxes, rotation=90, ha="center", va="center",
              fontsize=17, fontweight="bold")                         # row label as in the image grids
    ax.text2D(0.175, 0.5, name_, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=13)
    # right: the withheld section face on (2 x 2), on its own MSI grid: H&E, measured, Gaussian, virtual; colours as the stack
    def flat(v_):
        o = np.full(mt.shape, np.nan, np.float32); o[rct[:, 0], rct[:, 1]] = v_ - np.median(v_)
        return o
    crop = (slice(rct[:, 0].min(), rct[:, 0].max() + 1), slice(rct[:, 1].min(), rct[:, 1].max() + 1))
    he_, hs_ = he_on_msi_aspect(he_rgb(Hd.vol.sections[tt].guide), mt.shape)
    he_c = he_[int(crop[0].start * hs_):int(crop[0].stop * hs_), int(crop[1].start * hs_):int(crop[1].stop * hs_)]
    cells = [("H&E", dict(image=he_c, kind="he", um_per_px=Gu / hs_))] + [
        (t_, dict(image=flat(M[k2][:, cc])[crop], kind="msi", mask=mt[crop], um_per_px=Gu, vmin=lo3, vmax=hi3, cbar=False))
        for t_, k2 in (("Measured", "Y"), (f"Gaussian, r = {r_['gauss']:.2f}", "Pg"), (f"Virtual, r = {r_['model']:.2f}", "P"))]
    CW, CH = 0.185, 0.185 * 11 / 15.5
    for q_, (title_, kw_) in enumerate(cells):
        axf = fig.add_axes([0.50 + (CW + 0.02) * (q_ % 2), 0.83 - 0.31 * row_ - (CH + 0.022) * (q_ // 2), CW, CH])
        spatial(axf, title=title_, **kw_)
        axf.set_title(title_, fontsize=14, pad=4)
        if title_.startswith("Virtual"):                              # dashed frame = the dashed section of the stack
            axf.add_patch(plt.Rectangle((0, 0), 1, 1, transform=axf.transAxes, fill=False, lw=2.2, ls=(0, (3, 2)),
                                        ec="k", clip_on=False, zorder=8))
    if row_ == 0:
        fig.legend(handles=[Line2D([], [], color="k", lw=0.8, label="Measured section"),
                            Line2D([], [], color="k", lw=2.0, ls=(0, (3, 2)), label="Withheld section, virtual")],
                   loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)  # key below (legend convention)
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("viridis"), norm=plt.Normalize(lo3, hi3))
    fig.colorbar(sm, cax=fig.add_axes([0.905, 0.83 - 0.31 * row_ - (CH + 0.022) + 0.25 * CH, 0.008, 1.5 * CH]),
                 label="Abundance (log, centred)")
    bsrc.append(dict(volume=rlab_, section=Hd.vol.sections[tt].sample_id, ion=name_, r_model=r_["model"],
                     r_gauss=r_["gauss"], planes=";".join(Hd.vol.sections[i].sample_id for i in win), maps_run=mrun.name))
for a_ in fig.axes:
    a_.patch.set_visible(False)
plt.rcParams["savefig.pad_inches"] = 0.35
save_figure(fig, crop_to_content=True, rel_stem="he_fine_3d/stacks", source_data=pd.DataFrame(bsrc))
print("stacks", bsrc)

print(c.groupby(["Dataset", "Spacing (µm)"])["Gain over Gaussian (r)"].median().round(3))
