"""Cell-scale and multimodal spatial panels for the 2D figures (Alzheimer's triomic series; display only, no test).

    python figures/spatial_2d.py

Data: leave-one-brain-out maps of the frozen 2D model (seed 0; measured, model, best baseline in the model's target
space: lipids TIC-normalised + log1p, proteins / transcripts log1p, z-scored within the brain), the reference lipid
niches (niches_condition run), IF at 2.6 um, Mesmer nuclei and the nuclear classes (niche_singlecell run).

Panels (outputs/figures/spatial_2d/), each with its selection rule:
  zoom        Fig. 2: one 600 um window of the held-out wild-type brain (wt1) at every scale. Top: IF + nucleus
              outlines, then measured lipid, protein, transcript; bottom: IF + niche borders, then the model. Ions =
              the median-accuracy channel per modality (as Fig. 2b). Window = the one with the median local accuracy
              (median over lipids of r inside the window) among windows >= 95 % inside the measured tissue.
  cells       Fig. 3: per displayed niche, a 200 um IF window (top: IF + nucleus outlines; bottom: nuclei coloured by
              class, large / small, validated against NeuN in Supp. Fig. 6). Window = the one most purely inside the
              niche (largest niche fraction, ties: nearest the niche centroid), wt1.
  signature_maps  Supp. Fig. 3 (Z20): per niche, the four icon features of Fig. 2a (2 lipids, protein, transcript;
              key_2d_features.csv), wt1, niche outlined; an empty icon slot stays empty.
  residual    Fig. 4: the niche-lipid pair with the clearest consistent residual change (largest min(|ad1|, |ad2|)
              of the test-E residual contrast with the same sign, displayed niches only); rows ad1, ad2, wt1;
              columns measured, expected from the IF (model), residual (measured - expected); niche outlined.
  protein_zoom Fig. 4: the niche-specific protein of Fig. 4b with the most coherent pattern, in ad1 and wt1: IF +
              nuclei and the protein (20 um pixels) in a 300 um window on that niche's border (niche fraction
              closest to one half, >= 95 % tissue, nearest the niche centroid); niche outlined.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from vimet.viz.style import ENTITY_COLORS
import pandas as pd
from skimage.segmentation import find_boundaries

from vimet.viz.style import molecule_label
from vimet.data import load_sample
from vimet.viz.images import drop_excluded, excluded_niches, niche_names_for, niche_numbers
from vimet.viz.plots import spatial_panels
from vimet.viz.style import use_style

use_style()
RUNS = ROOT / "outputs/runs"
DS = "mouse_brain_ad_triomic"
MAPS = {"ad1": RUNS / "niches_predicted/20261116_140111_maps_ad_triomic_rest",
        "ad2": RUNS / "niches_predicted/20261116_140111_maps_ad_triomic_rest",
        "wt1": RUNS / "niches_predicted/20261116_134550_maps_ad_triomic"}
NICH = RUNS / "niches_condition/20261111_194305_centred"
NUC = pd.read_csv(sorted((RUNS / "niche_singlecell").glob("*_amended"))[-1] / "tables" / "nuclei.csv")
NUC = NUC[NUC.dataset == DS]
RES = pd.read_csv(RUNS / "niche_residuals/20261114_231219_test/tables/contrasts.csv")
LIP3B = pd.read_csv(ROOT / "outputs/figures/niches_msi_maps/lipids_mouse_brain_ad_triomic_wt1_source_data.csv")
P4B = pd.read_csv(ROOT / "outputs/figures/niches_msi_maps/proteins_mouse_brain_ad_triomic_top_source_data.csv")
EXC = excluded_niches(NICH, DS)
NAMES = niche_names_for(NICH, DS)
NUM = niche_numbers(NICH, DS)
SHORT = {k: f"Niche {v}" for k, v in NUM.items()}
LAB = np.load(NICH / f"labels_{DS}.npz")
MOD = {"lipid": "Lipid", "protein": "Protein", "transcript": "Transcript"}

B = {}
for sid, run in MAPS.items():
    z = np.load(run / "preds" / f"maps__{DS}__{sid}__s0.npz")
    rc, shp = z["rc"], tuple(z["shape"])
    assert (LAB[f"rc_{sid}"] == rc).all()
    g = -np.ones(shp, int); g[rc[:, 0], rc[:, 1]] = drop_excluded(LAB[f"L_{sid}"], EXC)
    tis = np.zeros(shp, bool); tis[rc[:, 0], rc[:, 1]] = True
    _c = lambda X: X - X.mean(0)          # display: predictions centred on their own mean (no measured data; r unchanged)
    B[sid] = dict(Y=z["measured"].astype(np.float32), P=_c(z["model"].astype(np.float32)),
                  Pb=_c(z["baseline"].astype(np.float32)), rc=rc, shp=shp, nich=g,
                  tis=tis, mods=z["modality"], names=np.array([str(n) for n in z["names"]]))
names, mods = B["wt1"]["names"], B["wt1"]["mods"]


def img(b, v):
    out = np.full(b["shp"], np.nan, np.float32); out[b["rc"][:, 0], b["rc"][:, 1]] = v
    return out


def short(n):
    return n.split(" (")[0] if not n.startswith("NCAM1") else "NCAM1"


def disp(n):                                                       # shown name: molecule format
    return molecule_label(short(n), "mouse_brain_ad_triomic")


def rcols(A, Bm):
    A = A - A.mean(0); Bm = Bm - Bm.mean(0)
    return (A * Bm).sum(0) / np.sqrt((A * A).sum(0) * (Bm * Bm).sum(0) + 1e-12)


def windows(mask, n, step=2):
    """Top-left corners of n x n windows on the MSI grid, with the fraction of `mask` inside each."""
    S = np.pad(np.cumsum(np.cumsum(mask.astype(float), 0), 1), ((1, 0), (1, 0)))
    r = np.arange(0, mask.shape[0] - n + 1, step); c = np.arange(0, mask.shape[1] - n + 1, step)
    R, C = np.meshgrid(r, c, indexing="ij")
    f = (S[R + n, C + n] - S[R, C + n] - S[R + n, C] + S[R, C]) / (n * n)
    return R.ravel(), C.ravel(), f.ravel()


def guide_crop(s, b, r0, c0, n):
    """IF and nuclei of the MSI window (r0, c0, n MSI px) on the guide grid; labels mapped by nearest pixel."""
    H, W = s.nuclei.shape
    fy, fx = H / b["shp"][0], W / b["shp"][1]
    gr0, gc0, gn = int(r0 * fy), int(c0 * fx), int(n * fy)
    g = np.asarray(s.guide[:, gr0:gr0 + gn, gc0:gc0 + gn])
    nuc = np.asarray(s.nuclei[gr0:gr0 + gn, gc0:gc0 + gn]).astype(np.int64)
    rr = ((gr0 + np.arange(gn)) / fy).astype(int).clip(0, b["shp"][0] - 1)
    cc = ((gc0 + np.arange(gn)) / fx).astype(int).clip(0, b["shp"][1] - 1)
    return g, nuc, b["nich"][np.ix_(rr, cc)], fy, (gr0, gc0, gn)


def pure_window(b, k, n):
    R, C, f = windows(b["nich"] == k, n)
    _, _, t = windows(b["tis"], n)
    ok = t >= 0.95
    best = f[ok].max()
    cand = np.where(ok & (f >= best - 1e-9))[0]
    cy, cx = np.argwhere(b["nich"] == k).mean(0)
    i = cand[np.argmin((R[cand] + n / 2 - cy) ** 2 + (C[cand] + n / 2 - cx) ** 2)]
    return int(R[i]), int(C[i]), float(f[i])


def border_window(b, k, n):
    """Window on the niche border: niche fraction closest to one half, >= 95 % tissue, nearest the niche centroid."""
    R, C, f = windows(b["nich"] == k, n)
    _, _, t = windows(b["tis"], n)
    ok = np.where(t >= 0.95)[0]
    d = np.abs(f[ok] - 0.5)
    cand = ok[d <= d.min() + 0.02]
    cy, cx = np.argwhere(b["nich"] == k).mean(0)
    i = cand[np.argmin((R[cand] + n / 2 - cy) ** 2 + (C[cand] + n / 2 - cx) ** 2)]
    return int(R[i]), int(C[i]), float(f[i])


S = {sid: load_sample(DS, sid) for sid in ("ad1", "wt1")}
gum = S["wt1"].cfg["guide"]["um_per_px"]; msi_um = float(S["wt1"].cfg["msi"]["um_per_px"])
CH = S["wt1"].cfg["guide"]["channels"]

def chan_structure(Y, rc, shp):
    """Spatial structure of each measured channel: correlation of each pixel with the mean of its 4 neighbours."""
    out = []
    for j in range(Y.shape[1]):
        im = np.full((shp[0] + 2, shp[1] + 2), np.nan, np.float32); im[rc[:, 0] + 1, rc[:, 1] + 1] = Y[:, j]
        nb = np.stack([im[rc[:, 0], rc[:, 1] + 1], im[rc[:, 0] + 2, rc[:, 1] + 1],
                       im[rc[:, 0] + 1, rc[:, 1]], im[rc[:, 0] + 1, rc[:, 1] + 2]])
        k = np.isfinite(nb).sum(0); ok = k > 0
        m = np.where(ok, np.nansum(nb, 0) / np.maximum(k, 1), 0)
        out.append(np.corrcoef(Y[ok, j], m[ok])[0, 1])
    return np.array(out)


def pick_example(idx, gain, struct):
    """Rule: among the more spatially structured half of the channels, the one with the median gain over the best baseline."""
    top = idx[struct[idx] >= np.median(struct[idx])]
    return top[np.argsort(gain[top])[len(top) // 2]]


# ---------------- zoom (Fig. 3c) ----------------
# Channels: the same as Fig. 3b (per modality, among the more structured half of channels, the one with the median gain over the best baseline in wt1).
# Region: 1.5 mm, >= 95 % inside the tissue, with at least two analysed niches each covering >= 20 % of it (a niche
# border inside); among those, the region where these three channels' measured images are most spatially structured
# (mean over the three of the correlation of each pixel with the mean of its 4 neighbours). Context column: whole
# section with the region boxed, the region with niche borders, a 200 um cell-scale inset at the region centre.
b = B["wt1"]
lip = np.where(mods == "lipid")[0]
rm = rcols(b["P"], b["Y"])
gain = rm - rcols(b["Pb"], b["Y"])   # rule: median gain over the best baseline in wt1 (as Fig. 3b)
st_ = chan_structure(b["Y"], b["rc"], b["shp"])
pick = {m: int(pick_example(np.where(mods == m)[0], gain, st_)) for m in MOD}


def structure(a, m):
    nb = np.full_like(a, np.nan)
    nb[1:-1, 1:-1] = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4
    k = m & np.isfinite(nb) & np.isfinite(a)
    return np.corrcoef(a[k], nb[k])[0, 1] if k.sum() > 20 else -1


N = int(1500 / msi_um)
R, C, t = windows(b["tis"], N, step=3)
fr = np.stack([windows(b["nich"] == k, N, step=3)[2] for k in sorted(k for k in np.unique(b["nich"]) if k >= 0)])
ok = (t >= 0.95) & ((fr >= 0.2).sum(0) >= 2)
full = {m: img(b, b["Y"][:, j]) for m, j in pick.items()}
best_sc, zr, zc = -2, 0, 0
for r0, c0 in zip(R[ok], C[ok]):
    m_ = b["tis"][r0:r0 + N, c0:c0 + N]
    sc_ = np.mean([structure(full[m][r0:r0 + N, c0:c0 + N], m_) for m in MOD])
    if sc_ > best_sc:
        best_sc, zr, zc = sc_, int(r0), int(c0)
mk = b["tis"][zr:zr + N, zc:zc + N]
loc_r = best_sc
DSO = 4
ov = np.asarray(S["wt1"].guide, np.float32)[:, ::DSO, ::DSO]
fyo = S["wt1"].nuclei.shape[0] / b["shp"][0] / DSO
g, nuc, labg, fy, _ = guide_crop(S["wt1"], b, zr, zc, N)
NI = int(200 / msi_um)
ir, ic = zr + (N - NI) // 2, zc + (N - NI) // 2
gi, nuci, labi, _, _ = guide_crop(S["wt1"], b, ir, ic, NI)
ctx = [dict(image=ov, kind="if", channels=CH, um_per_px=gum * DSO, mask=S["wt1"].tissue_mask(ov.shape[1:], scale=1 / DSO),
            box=(zr * fyo, zc * fyo, N * fyo), title="Whole section", name="overview"),
       dict(image=g, kind="if", channels=CH, um_per_px=gum, boundaries=labg, boundary_px=fy,
            niche_names=NAMES, boundary_lw=2.4, box=((ir - zr) * fy, (ic - zc) * fy, NI * fy),
            title="Region", name="region"),
       dict(image=gi, kind="if", channels=CH, um_per_px=gum, outline=find_boundaries(nuci, mode="inner"),
            title="Cells", name="cells")]
panels, src = list(ctx), []
for m, j in pick.items():
    lo, hi = np.nanpercentile(img(b, b["Y"][:, j])[zr:zr + N, zc:zc + N], [2, 99])
    sub = np.where(b["tis"], b["nich"], -1)[zr:zr + N, zc:zc + N]
    Yr = img(b, b["Y"][:, j])[zr:zr + N, zc:zc + N]
    row = dict(modality=m, channel=names[j], region_row_px=zr, region_col_px=zc, region_um=1500,
               region_structure=loc_r, inset_row_px=ir, inset_col_px=ic, inset_um=200)
    for key, lab in (("Y", "Measured"), ("P", "Virtual"), ("Pb", "Best baseline")):
        A = img(b, b[key][:, j])[zr:zr + N, zc:zc + N]
        r_ = float(np.corrcoef(Yr[mk], A[mk])[0, 1])
        if key != "Y":
            row[f"r_{lab.lower().replace(' ', '_')}"] = r_
        v_ = A[mk][np.isfinite(A[mk])]; q1, md, q3 = np.percentile(v_, [25, 50, 75]); p1, p99 = np.percentile(v_, [1, 99])
        lo, hi = max(md - 2.5 * (q3 - q1) / 1.35, p1), min(md + 2.5 * (q3 - q1) / 1.35, p99)   # own range per image, as Fig. 3b
        panels.append(dict(image=A, kind="msi", mask=mk, um_per_px=msi_um, vmin=lo, vmax=hi, cbar=True, boundaries=sub,
                           boundary_px=1.0, niche_names=NAMES, name=f"{m}_{key}", cbar_label="",
                           title=f"{m.capitalize()}: {disp(names[j])}" if key == "Y" else f"{lab}, r = {r_:.2f}",
                           title_color=ENTITY_COLORS[m] if key == "Y" else None))
    src.append(row)
# two rows: IF | lipid, protein | transcript
spatial_panels(panels, "spatial_2d/zoom", ncols=6, panel_size=3.2, legend_rows=[0], pack=True, wspace=0.05, equal_row_width=True,
               source_data=pd.DataFrame(src))
print("zoom region", zr, zc, "structure", round(loc_r, 3), "of", int(ok.sum()), "regions;", {m: names[j] for m, j in pick.items()})


# ---------------- cells (Fig. 3) ----------------
shown = sorted(k for k in np.unique(b["nich"]) if k >= 0)
NW = int(200 / msi_um)
t_nuc = NUC[NUC["sample"] == "wt1"]
top, bot, src = [], [], []
for k in shown:
    r0, c0, f = pure_window(b, k, NW)
    g, nuc, labg, fy, _ = guide_crop(S["wt1"], b, r0, c0, NW)
    cls = np.full(int(nuc.max()) + 1, -1)
    ids = t_nuc.label.to_numpy(); keep = ids <= nuc.max()
    cls[ids[keep]] = t_nuc.large.to_numpy()[keep].astype(int)
    cimg = np.where(nuc > 0, cls[nuc], -1)
    top.append(dict(image=g, kind="if", channels=CH, um_per_px=gum, outline=find_boundaries(nuc, mode="inner"),
                    name=f"if_{k}"))
    bot.append(dict(image=cimg, kind="niche", um_per_px=gum, niche_names={0: "Small nucleus", 1: "Large nucleus"},
                    name=f"class_{k}"))
    sub = t_nuc[(t_nuc.niche == k)]
    src.append(dict(niche=k, name=NAMES.get(k), window_row_px=r0, window_col_px=c0, niche_fraction=f,
                    large_fraction_in_niche=float(sub.large.mean())))
spatial_panels(top + bot, "spatial_2d/cells", ncols=len(shown), panel_size=2.8,
               row_labels=["IF and nuclei", "Nuclear class"], col_labels=[SHORT[k] for k in shown], legend_rows=[0, 1],
               source_data=pd.DataFrame(src))

# ---------------- signature maps (Supp. Fig. 3): the icon features of each niche (Fig. 2a), wt1 ----------------
KEY = pd.read_csv(ROOT / "outputs/figures/niche_signature/key_2d_features.csv")
SLOTS = [("lipid", 0), ("lipid", 1), ("protein", 0)]   # transcripts: only niche 3 has one (SNCA); shown in its icon
panels, src = [], []
for k in shown:
    kk_ = KEY[KEY.niche == NAMES[k]]
    for m, i in SLOTS:
        got = kk_[kk_.modality == m].channel.tolist()
        ch = got[i] if i < len(got) and got[i] in set(names) else None
        if ch is None:                                            # empty icon slot stays empty
            panels.append(dict(image=np.full((2, 2), np.nan), kind="msi", um_per_px=msi_um, name=f"n{k}_{m}{i}_none",
                               cbar=False, blank=True))
            continue
        j = int(np.where(names == ch)[0][0])
        lo, hi = np.nanpercentile(img(b, b["Y"][:, j]), [5, 99])
        panels.append(dict(image=img(b, b["Y"][:, j]), kind="msi", mask=b["tis"], um_per_px=msi_um, vmin=lo, vmax=hi,
                           title=disp(ch), boundaries=np.where(b["nich"] == k, k, -1), boundary_px=1.0,
                           name=f"n{k}_{m}{i}", niche_names=NAMES, cbar_label="Abundance (z)"))
        src.append(dict(niche=NAMES[k], modality=m, channel=ch))
spatial_panels(panels, "spatial_2d/signature_maps", ncols=3, panel_size=3.0,
               row_labels=[SHORT[k] for k in shown], col_labels=["Lipid 1", "Lipid 2", "Protein"],
               source_data=pd.DataFrame(src))

# ---- Fig. 2: barcode in the tissue, compact; niches whose icons hold all three modalities, wt1 ----
SL3 = [("lipid", 0), ("protein", 0), ("transcript", 0)]
show3 = [k for k in shown if all((KEY[(KEY.niche == NAMES[k]) & (KEY.modality == m)].channel.isin(set(names))).any() for m, _ in SL3)]
panels, src = [], []
for k in show3:
    kk_ = KEY[KEY.niche == NAMES[k]]
    for m, i in SL3:
        ch = kk_[kk_.modality == m].channel.tolist()[i]
        j = int(np.where(names == ch)[0][0])
        lo, hi = np.nanpercentile(img(b, b["Y"][:, j]), [5, 99])
        panels.append(dict(image=img(b, b["Y"][:, j]), kind="msi", mask=b["tis"], um_per_px=msi_um, vmin=lo, vmax=hi,
                           title=disp(ch), boundaries=np.where(b["nich"] == k, k, -1), boundary_px=1.0,
                           name=f"n{k}_{m}", niche_names=NAMES, cbar_label="Abundance (z)"))
        src.append(dict(niche=NAMES[k], modality=m, channel=ch))
spatial_panels(panels, "spatial_2d/signature_maps_main", ncols=3, panel_size=2.6,
               row_labels=[SHORT[k] for k in show3], col_labels=["Lipid", "Protein", "Transcript"],
               source_data=pd.DataFrame(src))
print("barcode maps (main):", [NAMES[k] for k in show3])

# ---------------- residual maps (Fig. 4) ----------------
r = RES[(RES.dataset == DS) & (RES.seed == 0) & (RES.kind == "residual") & ~RES.niche.isin(EXC)]
w = r.pivot_table(index=["niche", "lipid"], columns="sample", values="value")
w["score"] = np.where(np.sign(w.ad1) == np.sign(w.ad2), np.minimum(w.ad1.abs(), w.ad2.abs()), 0)
(kk, jl), sc = w.score.idxmax(), w.score.max()
jl = int(lip[int(jl)])
lo, hi = np.nanpercentile(np.concatenate([B[s_]["Y"][:, jl] for s_ in B]), [5, 99])
panels, src = [], []
resid = {s_: B[s_]["Y"][:, jl] - B[s_]["P"][:, jl] for s_ in B}
v = float(np.percentile(np.abs(np.concatenate(list(resid.values()))), 99))
for s_ in ("ad1", "ad2", "wt1"):
    bb = B[s_]
    one = np.where(bb["nich"] == kk, kk, -1)
    for nm_, arr, kind in (("measured", bb["Y"][:, jl], "msi"), ("expected", bb["P"][:, jl], "msi"),
                           ("residual", resid[s_], "diff")):
        panels.append(dict(image=img(bb, arr), kind=kind, mask=bb["tis"], um_per_px=msi_um,
                           vmin=-v if kind == "diff" else lo, vmax=v if kind == "diff" else hi, boundaries=one,
                           boundary_px=1.0, name=f"{s_}_{nm_}", niche_names=NAMES,
                           cbar_label="Residual (z)" if kind == "diff" else "Abundance (z)"))
    lab_px = bb["nich"][bb["rc"][:, 0], bb["rc"][:, 1]]
    src.append(dict(brain=s_, niche=kk, lipid=names[jl], mean_residual_in_niche=float(resid[s_][lab_px == kk].mean())))
src = pd.DataFrame(src); src["contrast_score"] = sc
CL = [f"Measured {disp(names[jl])}", "Expected from IF", "Residual"]
spatial_panels(panels[:3] + panels[6:], "spatial_2d/residual", ncols=3, panel_size=3.0, row_labels=["AD 1", "Wild type"],
               col_labels=CL, source_data=src[src.brain != "ad2"])                     # main Fig. 4: AD 1 vs wild type
spatial_panels(panels, "spatial_2d/residual_all", ncols=3, panel_size=3.0, row_labels=["AD 1", "AD 2", "Wild type"],
               col_labels=CL, source_data=src)                                          # every brain (supplement)
print("residual pick: niche", kk, NAMES.get(kk), names[jl], "score", round(sc, 3))

# ---------------- protein zoom (Fig. 4) ----------------
ns = P4B[P4B.kind == "niche-specific"].sort_values("coherence").iloc[-1]
kp = int(ns.niche); prot = ns.readout.replace(" (protein)", "")
jp = int(np.where(names == prot)[0][0])
NZ = int(300 / msi_um)
panels, src = [], []
lo, hi = np.nanpercentile(np.concatenate([B[s_]["Y"][:, jp] for s_ in ("ad1", "wt1")]), [5, 99])
for s_ in ("ad1", "wt1"):
    bb = B[s_]
    r0, c0, f = border_window(bb, kp, NZ)
    g, nuc, labg, fy, _ = guide_crop(S[s_], bb, r0, c0, NZ)
    one_g = np.where(labg == kp, kp, -1); one_m = np.where(bb["nich"] == kp, kp, -1)[r0:r0 + NZ, c0:c0 + NZ]
    panels.append(dict(image=g, kind="if", channels=CH, um_per_px=gum, outline=find_boundaries(nuc, mode="inner"),
                       boundaries=one_g, boundary_px=fy, niche_names=NAMES, name=f"{s_}_if"))
    panels.append(dict(image=img(bb, bb["Y"][:, jp])[r0:r0 + NZ, c0:c0 + NZ], kind="msi",
                       mask=bb["tis"][r0:r0 + NZ, c0:c0 + NZ], um_per_px=msi_um, vmin=lo, vmax=hi,
                       boundaries=one_m, boundary_px=1.0, niche_names=NAMES,
                       name=f"{s_}_protein", cbar_label="Abundance (z)"))
    src.append(dict(brain=s_, niche=kp, protein=prot, window_row_px=r0, window_col_px=c0, niche_fraction=f))
spatial_panels(panels, "spatial_2d/protein_zoom", ncols=2, panel_size=3.0, row_labels=["AD 1", "Wild type"],
               col_labels=["IF and nuclei", short(prot)], source_data=pd.DataFrame(src))
print("protein zoom:", prot, "niche", kp, NAMES.get(kp))

# ---------------- few-cell view of the niche signature (Fig. 2) ----------------
# wt1, a 300 um window on the white-matter niche border (border_window: niche fraction closest to one half, >= 95 %
# tissue, nearest the niche centroid). Columns: IF with nuclei outlined; nuclei filled in the colour of the niche of
# their MSI pixel; a signature lipid and a signature protein of that niche (Fig. 2b), measured, drawn at their true
# 20 um pixels with the same nucleus outlines on top, so the few cells under each MSI pixel are visible.
b = B["wt1"]
k_wm = [k for k, v in NAMES.items() if "White matter" in v][0]
NF = int(300 / msi_um)
r0, c0, f = border_window(b, k_wm, NF)
g, nuc, labg, fy, (gr0, gc0, gn) = guide_crop(S["wt1"], b, r0, c0, NF)
outl = find_boundaries(nuc, mode="inner")
fill = np.where(nuc > 0, labg, -1)
FEW = ["SHexCer 42:2;O2", "Synaptophysin"]
panels = [dict(image=g, kind="if", channels=CH, um_per_px=gum, outline=outl, name="few_if", title="IF and nuclei"),
          dict(image=fill, kind="niche", um_per_px=gum, niche_names=NAMES, name="few_niche", title="Nuclei by niche")]
src = [dict(sample="wt1", window_row_px=r0, window_col_px=c0, niche_fraction=f, n_nuclei=int(len(np.unique(nuc)) - 1))]
for ch in FEW:
    j = list(names).index(ch)
    m = img(b, b["Y"][:, j])
    rr = ((gr0 + np.arange(gn)) / fy).astype(int).clip(0, b["shp"][0] - 1)
    cc = ((gc0 + np.arange(gn)) / (S["wt1"].nuclei.shape[1] / b["shp"][1])).astype(int).clip(0, b["shp"][1] - 1)
    up = m[np.ix_(rr, cc)]                                         # nearest: each 20 um pixel stays a block
    lo, hi = np.nanpercentile(m, [1, 99])
    panels.append(dict(image=up, kind="msi", um_per_px=gum, vmin=lo, vmax=hi, outline=outl, name=f"few_{short(ch)}",
                       title=f"{disp(ch)}, measured".replace(" (m/z", "\n(m/z"), cbar_label="Abundance (z)",
                       boundaries=np.where(labg == k_wm, k_wm, -1), boundary_px=fy, niche_names=NAMES))   # smoothed as Fig. 2e
spatial_panels(panels, "spatial_2d/few_cell", ncols=4, panel_size=3.0, wspace=0.55, source_data=pd.DataFrame(src))
print("few-cell window", src)

# ---------------- few-cell view for every niche (Supp. Fig. 4a) ----------------
# Same view and rule as Fig. 2d, one row per niche on that niche's border; columns 3-4 = the niche's signature lipid and
# protein with the largest |mean| (Fig. 2b members, channels present in the maps).
SIG = pd.read_csv(ROOT / "outputs/figures/niche_signature/signature_members.csv")
rows_, src = [], []
for k in sorted(k for k in np.unique(b["nich"]) if k >= 0):
    t = SIG[(SIG.cluster == k) & SIG.member & SIG.channel.isin(list(names))].copy(); t["a"] = t.mean_z.abs()
    chs = [t[t.modality == m].sort_values("a", ascending=False).channel.iloc[0] for m in ("lipid", "protein")
           if (t.modality == m).any()]
    r0, c0, f = border_window(b, k, NF)
    g, nuc, labg, fy, (gr0, gc0, gn) = guide_crop(S["wt1"], b, r0, c0, NF)
    outl = find_boundaries(nuc, mode="inner")
    row = [dict(image=g, kind="if", channels=CH, um_per_px=gum, outline=outl, name=f"n{k}_if"),
           dict(image=np.where(nuc > 0, labg, -1), kind="niche", um_per_px=gum, niche_names=NAMES, name=f"n{k}_niche")]
    rr = ((gr0 + np.arange(gn)) / fy).astype(int).clip(0, b["shp"][0] - 1)
    cc = ((gc0 + np.arange(gn)) / fy).astype(int).clip(0, b["shp"][1] - 1)
    for ch in chs:
        j = list(names).index(ch); m = img(b, b["Y"][:, j]); lo, hi = np.nanpercentile(m, [1, 99])
        row.append(dict(image=m[np.ix_(rr, cc)], kind="msi", um_per_px=gum, vmin=lo, vmax=hi, outline=outl,
                        title=disp(ch).replace(" (m/z", "\n(m/z"), cbar_label="Abundance (z)", name=f"n{k}_{short(ch)}",
                        boundaries=np.where(labg == k, k, -1), boundary_px=fy, niche_names=NAMES))
    while len(row) < 4:
        row.append(dict(image=np.full((2, 2), np.nan), kind="msi", um_per_px=gum, name=f"n{k}_none", blank=True, cbar=False))
    rows_ += row
    src.append(dict(niche=NAMES[k], window_row_px=r0, window_col_px=c0, niche_fraction=f, channels="; ".join(chs)))
spatial_panels(rows_, "spatial_2d/few_cell_all", ncols=4, panel_size=2.8, wspace=0.55,
               row_labels=[SHORT[k] for k in sorted(k for k in np.unique(b["nich"]) if k >= 0)],
               col_labels=["IF and nuclei", "Nuclei by niche", "Barcode lipid", "Barcode protein"],
               source_data=pd.DataFrame(src))
print(pd.DataFrame(src).to_string())

