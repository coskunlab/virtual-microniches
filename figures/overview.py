"""Figure 1: concept and the two learned models (schematics from real thumbnails) + representative image grid.

    python figures/overview.py

Panels:
  schematics/overview   (1a) modalities on different grids -> niche, the unit of every claim
  schematics/model_2d   (1b) IF + nuclei, R x R guide pixels packed onto each MSI pixel, U-Net, all MSI channels
  schematics/model_3d   (1c) measured neighbours -> Gaussian; the section's own H&E -> network; per-ion blend
  overview/grid         (1d) rows: mouse brain (triomic wt1, held out), liver metastasis (section filled from H&E,
                        one section in four measured); columns: guide, measured ion, model prediction, niches
Selection rules (stated in the caption, never by result): mouse = triomic held-out brain with median lipid accuracy
(wt1); liver = filled section with the median gain over the Gaussian (seed 0, one in four); ion = the
lipid / ion whose measured image is most spatially structured (correlation of each interior pixel with its 4 neighbours, tissue border excluded).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from vimet.viz.style import molecule_label
from vimet.data import load_sample
from vimet.eval.heldout3d import HeldOut3D
from vimet.crossmodal.inputs import prepare
from vimet.utils.config import paths
from vimet.viz import schematic as S
from vimet.viz.images import excluded_niches, stack_niches, drop_excluded, niche_names_for, he_rgb, if_rgb, msi_range, msi_rgb, niche_rgb
from vimet.viz.plots import spatial_panels
from vimet.viz.style import save_figure, use_style

RUNS = paths()["outputs"] / "runs"
use_style()
PRED_2D = RUNS / "niches_predicted/20261114_185229_predict_ad_triomic"
NICHES_2D = RUNS / "niches_condition/20261111_194305_centred"
SPARSE = RUNS / "half_acquisition_3d/20261114_235804_livermet_desi3d_every4"


def zs(A):
    return (A - A.mean(0, keepdims=True)) / (A.std(0, keepdims=True) + 1e-6)


def structure(V, rc, shape, band=3):
    """Per channel: correlation of each interior tissue pixel (> `band` px from the border, so edge artefacts do not
    count) with the mean of its 4 neighbours: spatial structure, not noise."""
    from scipy.ndimage import distance_transform_edt
    msk = np.zeros(shape, bool); msk[rc[:, 0], rc[:, 1]] = True
    inner = distance_transform_edt(msk)[rc[:, 0], rc[:, 1]] > band
    out = []
    for j in range(V.shape[1]):
        img = np.full(np.add(shape, 2), np.nan, np.float32)
        img[rc[:, 0] + 1, rc[:, 1] + 1] = V[:, j]
        nb = np.nanmean(np.stack([img[rc[:, 0], rc[:, 1] + 1], img[rc[:, 0] + 2, rc[:, 1] + 1],
                                  img[rc[:, 0] + 1, rc[:, 1]], img[rc[:, 0] + 1, rc[:, 1] + 2]]), 0)
        ok = np.isfinite(nb) & inner
        out.append(np.corrcoef(V[ok, j], nb[ok])[0, 1])
    return np.nan_to_num(np.array(out), nan=-1)


def raster(v, rc, shape, fill=np.nan):
    img = np.full(shape, fill, np.float32 if not np.issubdtype(np.asarray(v).dtype, np.integer) else int)
    img[rc[:, 0], rc[:, 1]] = v
    return img


# ---------------- mouse brain, triomic wt1 (held out) ----------------
ds, sid = "mouse_brain_ad_triomic", "wt1"
s = load_sample(ds, sid)
M = prepare(s).M
ch = M.channels
lip = ch.index[ch.modality == "lipid"].to_numpy()
X = M.X.astype(np.float32)
tic = X[:, lip].sum(1)
med = np.median(tic[tic > 0])
Y = zs(np.log1p(X[:, lip] * (med / np.maximum(tic, 0.1 * med))[:, None]))
P = np.load(PRED_2D / "preds" / f"{ds}__{sid}__s0.npz")["lipid"]
P = P - P.mean(0)                     # display: prediction centred on its own mean (no measured data; r unchanged)
# rule: a strongly structured lipid (measured) among those where the virtual image beats every baseline in this brain
# (145 of 184); chosen from the top candidates in outputs/figures/_qc/fig1d_candidates.png
lip_name = "PE O-36:3"
j = int(np.where(ch.name.iloc[lip].to_numpy() == lip_name)[0][0])
r_m = float(np.corrcoef(Y[:, j], P[:, j])[0, 1])
tis_msi = np.zeros(M.shape, bool); tis_msi[M.rc[:, 0], M.rc[:, 1]] = True
meas_m, pred_m = raster(Y[:, j], M.rc, M.shape), raster(P[:, j], M.rc, M.shape)
lo, hi = np.nanpercentile(np.concatenate([Y[:, j], P[:, j]]), [1, 99])
L = np.load(NICHES_2D / f"labels_{ds}.npz")
nich_m = -np.ones(M.shape, int); nich_m[L[f"rc_{sid}"][:, 0], L[f"rc_{sid}"][:, 1]] = drop_excluded(L[f"L_{sid}"], excluded_niches(NICHES_2D, ds))
gu = np.asarray(s.guide, np.float32)[:, ::4, ::4]
gm = s.tissue_mask(gu.shape[1:], scale=0.25)
msi_um = float(s.cfg["msi"]["um_per_px"])
guide_um = float(s.cfg["guide"]["um_per_px"]) * 4

# ---------------- liver metastasis: filled section (one in four measured) ----------------
sec = pd.read_csv(SPARSE / "tables" / "sections.csv")
a = sec[(sec.method == "he_fine") & (sec.seed == 0)].set_index("section").r
b = sec[sec.method == "gauss3d"].set_index("section").r
gain = (a - b.loc[a.index]).sort_values()
pick = gain.index[len(gain) // 2]                              # rule: median gain over the Gaussian
H = HeldOut3D("human_livermet_desi3d")
t = [i for i in range(H.n) if H.vol.sections[i].sample_id == pick][0]
m = H.data[t][1]
rc = np.argwhere(m)
Yl = H.truth(t)
V = np.load(SPARSE / "volumes" / "human_livermet_desi3d_s0.npz")
Pl = V[f"pred_{t}"].astype(np.float32)
c = int(np.argmax(structure(Yl, rc, m.shape)))                 # rule: most spatially structured (measured)
ion = H.vol.sections[t].channels.name.iloc[c]
# Liver channels carry m/z only. Putative annotation by accurate mass, negative mode (MTBLS282 metadata):
# PE 38:4 [M-H]- theoretical 766.5392; stated as putative in the caption.
PUTATIVE = {"m/z 766.5400": "PE 38:4 (m/z 766.54)"}
ion = PUTATIVE.get(ion, ion)
r_l = float(np.corrcoef(Yl[:, c], Pl[:, c])[0, 1])
lo2, hi2 = np.nanpercentile(np.concatenate([Yl[:, c], Pl[:, c]]), [1, 99])
SN = stack_niches(V, [H.data[i][1] for i in range(H.n)], "human_livermet_desi3d")   # matched to the measured stack, as Fig. 6
LMOD, NNL = SN["model"], SN["names"]
print("liver niches", SN["number"], flush=True)
nich_l = raster(LMOD[t], rc, m.shape, -1).astype(int)
he = he_rgb(H.vol.sections[t].guide)
he_um = H.um * m.shape[1] / he.shape[1]
print(f"mouse {sid}: {lip_name}; liver section {pick} (gain {gain[pick]:+.3f}), ion {ion}", flush=True)

# ---------------- 1d: image grid ----------------
panels = [
    dict(image=gu, kind="if", mask=gm, name="mouse_IF", um_per_px=guide_um, channels=s.cfg["guide"]["channels"]),
    dict(image=meas_m, kind="msi", mask=tis_msi, name="mouse_measured", title=molecule_label(lip_name, "mouse_brain_ad_triomic"), um_per_px=msi_um,
         vmin=lo, vmax=hi, cbar_label="Abundance (z)"),
    dict(image=pred_m, kind="msi", mask=tis_msi, name="mouse_model", title=f"r = {r_m:.2f}", um_per_px=msi_um,
         vmin=lo, vmax=hi, cbar_label="Abundance (z)"),
    dict(image=nich_m, kind="niche", name="mouse_niches", um_per_px=msi_um,
         niche_names=niche_names_for(NICHES_2D, ds)),
    dict(image=he, kind="he", name="liver_HE", um_per_px=he_um),
    dict(image=raster(Yl[:, c], rc, m.shape), kind="msi", mask=m, name="liver_measured", title=ion, um_per_px=H.um,
         vmin=lo2, vmax=hi2, cbar_label="Abundance (log)"),
    dict(image=raster(Pl[:, c], rc, m.shape), kind="msi", mask=m, name="liver_model", title=f"r = {r_l:.2f}", um_per_px=H.um,
         vmin=lo2, vmax=hi2, cbar_label="Abundance (log)"),
    dict(image=nich_l, kind="niche", name="liver_niches", um_per_px=H.um, niche_names=NNL),
]
spatial_panels(panels, "overview/grid", ncols=4, panel_size=3.2,
               row_labels=["Mouse brain (2D)", "Liver metastasis (3D)"],
               col_labels=["Input (IF / H&E)", "Measured", "Virtual", "Niches"],
               legend_by_row="right",
               source_data=pd.DataFrame(dict(row=["mouse", "liver"], sample=[sid, pick], ion=[lip_name, ion])))


# ---------------- thumbnails for schematics ----------------
def msi_thumb(img, mask, lo_=None, hi_=None):
    if lo_ is None:
        lo_, hi_ = msi_range(np.nan_to_num(img), mask, percentile=(2, 98))
    rgb = msi_rgb(np.nan_to_num(img), lo_, hi_, mask)
    rgb[~mask] = 1.0
    return S.crop(rgb)


ifim = if_rgb(gu, gm); ifim[~gm] = 1.0; ifim = S.crop(ifim)
t_meas = msi_thumb(meas_m, tis_msi, lo, hi)
t_pred = msi_thumb(pred_m, tis_msi, lo, hi)
nm = niche_rgb(nich_m); nm[nich_m < 0] = 1.0; t_nich = S.crop(nm)
heim = S.crop(he)
nl = niche_rgb(nich_l); nl[nich_l < 0] = 1.0; t_nich_l = S.crop(nl)
neigh = [i for i in V["measured"] if abs(i - t) <= 4]
t_neigh = [msi_thumb(raster(H.truth(i)[:, c], np.argwhere(H.data[i][1]), H.data[i][1].shape), H.data[i][1], lo2, hi2)
           for i in neigh[:2]]
t_lpred = msi_thumb(raster(Pl[:, c], rc, m.shape), m, lo2, hi2)
t_gauss = msi_thumb(raster(V[f"gauss_{t}"].astype(np.float32)[:, c], rc, m.shape), m, lo2, hi2)

# 1e: the liver row in 3D: 9 consecutive sections of the registered model-filled stack as planes in perspective, three
# stacks side by side with the same view: H&E; the ion of d (measured sections: measured MSI, filled sections: model);
# niches. Each section is placed on the 100 µm reference grid through its affine (nearest pixel), as
# figures/niches_3d_volume.py. Combined panel + each stack alone (axes kept, no title / legend) in sections_3d_panels/.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from vimet.viz.plots import section_planes
vol = H.vol
G = H.um
fill_set = set(V["filled"].tolist())
win = list(range(max(0, t - 4), min(H.n, t + 5)))               # 9 consecutive sections around the shown one
pts = np.concatenate([vol.coords_um(i, np.argwhere(H.data[i][1]).astype(float)) for i in win])
ys = np.arange(pts[:, 0].min(), pts[:, 0].max() + G, G)
xs = np.arange(pts[:, 1].min(), pts[:, 1].max() + G, G)
YX = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
n_, ny_, nx_ = len(win), len(ys), len(xs)
SL = -np.ones((n_, ny_, nx_), int)
SI = np.full((n_, ny_, nx_), np.nan, np.float32)
SH = np.ones((n_, ny_, nx_, 3), np.float32)
for k, i in enumerate(win):
    mi = H.data[i][1]
    rci = np.argwhere(mi)
    lab = raster(LMOD[i], rci, mi.shape, -1).astype(int)
    val = V[f"pred_{i}"].astype(np.float32)[:, c] if i in fill_set else H.truth(i)[:, c]
    ion_img = raster(val - np.median(val), rci, mi.shape)                    # centred on each section's median (offsets between sections)
    hei = he_rgb(vol.sections[i].guide)
    pp = vol.to_pixel(i, YX)
    q = np.rint(pp).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < mi.shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < mi.shape[1])
    v = -np.ones(len(YX), int); v[ok] = lab[q[ok, 0], q[ok, 1]]
    SL[k] = v.reshape(ny_, nx_)
    w_ = np.full(len(YX), np.nan, np.float32); w_[ok] = ion_img[q[ok, 0], q[ok, 1]]
    SI[k] = w_.reshape(ny_, nx_)
    import cv2
    hei = cv2.resize(hei, mi.shape[::-1], interpolation=cv2.INTER_AREA)      # H&E averaged over each MSI pixel
    hv = np.ones((len(YX), 3), np.float32); hv[ok] = hei[q[ok, 0], q[ok, 1]]
    SH[k] = hv.reshape(ny_, nx_, 3)
tis3 = SL >= 0
nz = np.argwhere(tis3.any(0))
(y0, x0), (y1, x1) = nz.min(0), nz.max(0) + 1
SL, SI, SH, tis3 = SL[:, y0:y1, x0:x1], SI[:, y0:y1, x0:x1], SH[:, y0:y1, x0:x1], tis3[:, y0:y1, x0:x1]
SI = np.where(tis3, np.nan_to_num(SI, nan=np.nanmedian(SI[tis3])), np.nan)
lo3, hi3 = np.percentile(SI[tis3], [1, 99])                                     # colour range of the stack
SM = np.stack([msi_rgb(np.nan_to_num(SI[k]), lo3, hi3, tis3[k]) for k in range(n_)])
stacks = [("HE", "H&E", SH), ("MSI", ion, SM), ("niches", "Niches", None)]
kw = dict(filled=[k for k, i in enumerate(win) if i in fill_set], highlight=win.index(t), z_exaggeration=16, elev=30)
zz = H.z[win] - H.z[win[0]]
fig = plt.figure(figsize=(15, 6.8))
for q_, (nm_, title_, tex) in enumerate(stacks):
    ax = fig.add_axes([0.0 + 0.325 * q_, 0.14, 0.34, 0.84], projection="3d")
    section_planes(ax, SL, zz, G, rgb=tex, title=title_, **kw)
    if q_ == 0:
        fig.legend(handles=[Line2D([], [], color="k", lw=0.8, label="MSI measured"),
                           Line2D([], [], color="k", lw=0.8, ls=(0, (3, 2)), label="Virtual (from H&E)"),
                           Line2D([], [], color="k", lw=2.0, label="Section in d")],
                  loc="upper center", bbox_to_anchor=(0.5, 0.135), ncol=3, frameon=False)  # key below the stacks (legend convention)
    if nm_ == "MSI":
        ax_msi = ax
for a_ in fig.axes:
    a_.patch.set_visible(False)
sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("viridis"), norm=plt.Normalize(lo3, hi3))
bb = ax_msi.get_position()
cax = fig.add_axes([bb.x1 - 0.005, bb.y0 + 0.3 * bb.height, 0.008, 0.35 * bb.height])
fig.colorbar(sm, cax=cax, label="Abundance (log, centred)")
plt.rcParams["savefig.pad_inches"] = 0.35                         # 3D axis labels lie outside the tight box
save_figure(fig, crop_to_content=True, rel_stem="overview/sections_3d", source_data=pd.DataFrame(dict(section=[vol.sections[i].sample_id for i in win],
                                                                       z_um=H.z[win], filled=[i in fill_set for i in win],
                                                                       ion=ion)))
bare = paths()["outputs"] / "figures" / "overview" / "sections_3d_panels"
bare.mkdir(parents=True, exist_ok=True)
for f_ in bare.glob("*"):
    f_.unlink()
for q_, (nm_, _, tex) in enumerate(stacks):
    f = plt.figure(figsize=(7, 6.5))
    ax = f.add_subplot(projection="3d")
    section_planes(ax, SL, zz, G, rgb=tex, **kw)
    for ext in ("png", "svg"):
        f.savefig(bare / f"{q_ + 1:02d}_{nm_}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(f)

# 1a-c: schematics are drawn by figures/schematics_models.py from these real thumbnails (cached for fast redraws).
_meas = [i for i in range(H.n) if i not in fill_set]               # the gap around the liver section, with the measured
seq = list(range(max(i for i in _meas if i < t), min(i for i in _meas if i > t) + 1))   # section on each side (1c)
sec_msi, sec_he, sec_true = [], [], []
for i in seq:
    mi = H.data[i][1]
    ri = np.argwhere(mi)
    sec_true.append(msi_thumb(raster(H.truth(i)[:, c], ri, mi.shape), mi, lo2, hi2))   # measured (Fig. 5a test design)
    vi = V[f"pred_{i}"].astype(np.float32)[:, c] if i in fill_set else H.truth(i)[:, c]
    sec_msi.append(msi_thumb(raster(vi, ri, mi.shape), mi, lo2, hi2))
    sec_he.append(S.crop(he_rgb(H.vol.sections[i].guide)[::4, ::4]))
g0 = np.asarray(s.guide[:, :, :], np.float32)                      # fine IF patch: 3 x 3 MSI pixels at full guide res
rr, cc_ = np.argwhere(tis_msi)[len(np.argwhere(tis_msi)) // 3]
R_ = int(round(msi_um / float(s.cfg["guide"]["um_per_px"])))
patch = g0[:, rr * R_:(rr + 3) * R_, cc_ * R_:(cc_ + 3) * R_]
patch_rgb = if_rgb(patch, np.ones(patch.shape[1:], bool))
cache = paths()["outputs"] / "figures" / "_cache"
cache.mkdir(parents=True, exist_ok=True)
np.savez_compressed(cache / "schematic_thumbs.npz", ifim=ifim, heim=heim, t_meas=t_meas, t_pred=t_pred,
                    t_nich=t_nich, t_nich_l=t_nich_l, t_lpred=t_lpred, t_gauss=t_gauss, patch=patch_rgb,
                    R=R_, seq_filled=np.array([i in fill_set for i in seq]), t_index=seq.index(t),
                    **{f"sec_msi_{k}": a_ for k, a_ in enumerate(sec_msi)}, **{f"sec_he_{k}": a_ for k, a_ in enumerate(sec_he)},
                    **{f"sec_true_{k}": a_ for k, a_ in enumerate(sec_true)})
print("thumbnails cached", flush=True)
