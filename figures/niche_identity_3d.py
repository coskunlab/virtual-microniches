"""Fig. 6f, g: what each 3D niche is (measured sections only, no model output).

    python figures/niche_identity_3d.py

Niches = the all-measured stack niches of Fig. 6 (one in four run, seed 0; numbering and hidden edge niches by
stack_niches). Per dataset:
  profile_<ds>   ion profile per niche: mean abundance (z over all tissue pixels of the stack) of the ions most above
                 the other niches (top 3 per niche), clustered rows with niche colours; right strip: hand-drawn
                 annotation fraction (liver tumour, colorectal stroma) [heatmap]
  he_<ds>        H&E of the Fig. 6c section: overview (annotation outlined, one box per niche in its colour) + each box
                 zoomed (liver 1 mm, colorectal 1.5 mm) with niche and annotation outlined
  evidence_<ds>.csv  per niche: tissue fraction, sections present, annotation fraction, haematoxylin / eosin, top ions,
                 proposed_name / confirmed_name to fill in. Names enter a figure only once confirmed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

from vimet.viz.style import molecule_label
from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.config import paths
from vimet.viz.images import he_on_msi_aspect, he_rgb, stack_niches
from vimet.viz.plots import heatmap, spatial_panels
from vimet.viz.style import NICHE_PALETTE, niche_color, save_figure, use_style

use_style()
R = paths()["outputs"] / "runs"
HA = R / "half_acquisition_3d"
RUNS = {"human_livermet_desi3d": "20261114_235804_livermet_desi3d_every4",
        "human_crc_desi3d": "20261115_000338_crc_desi3d_every4"}            # the Fig. 6 stacks
ANNOT = {"human_livermet_desi3d": "Tumour", "human_crc_desi3d": "Stroma"}
PIX = pd.read_csv(R / "niches_he/20261112_141812_full/tables/pixels.csv")
ANN = pd.read_csv(R / "annotate_mz/20261111_194150_full/tables/annotations.csv")
OUT = paths()["outputs"] / "figures" / "niche_identity_3d"
OUT.mkdir(parents=True, exist_ok=True)
CROP = {"human_livermet_desi3d": 1000, "human_crc_desi3d": 1500}   # um; colorectal H&E is ~7 um/px
OTHER_SECTION = {}   # niche -> section for its box (none since the colorectal crops were dropped)
HE_CROPS = {"human_livermet_desi3d"}   # crops only where the H&E resolves cells (supplement)


def ion_label(ds, ch):
    a = ANN[(ANN.dataset == ds) & (ANN.channel == ch)]
    if len(a) and bool(a.top_plausible.iloc[0]) and isinstance(a.top.iloc[0], str):
        return f"{a.top.iloc[0].split(' [')[0]} (m/z {a.mz.iloc[0]:.2f})"
    return f"m/z {float(ch.split()[-1]):.2f}"


DSN = {"human_livermet_desi3d": "Liver metastasis", "human_crc_desi3d": "Colorectal adenocarcinoma"}
TEST, NULL = [], []
SPLIT, MEM, SIL = [], [], {}


def eta2(y, g):
    m = g >= 0
    y, g = y[m], g[m]
    mu = np.bincount(g, weights=y) / np.maximum(np.bincount(g), 1)
    return float(((mu[g] - y.mean()) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


for ds, run in RUNS.items():
    V = np.load(HA / run / "volumes" / f"{ds}_s0.npz")
    H = HeldOut3D(ds)
    masks = [H.data[i][1] for i in range(H.n)]
    SN = stack_niches(V, masks, ds)
    Lf, NN, num = SN["full"], SN["names"], SN["number"]
    _mid = len(masks) // 2; _g = -np.ones(masks[_mid].shape, int); _g[masks[_mid]] = Lf[_mid]
    _yy, _xx = np.where(masks[_mid]); SIL[ds] = _g[_yy.min():_yy.max() + 1, _xx.min():_xx.max() + 1]
    ids = sorted({int(k) for k in np.unique(np.concatenate(Lf)) if k >= 0}, key=lambda k: num[k])
    Y = np.concatenate([H.truth(i) for i in range(H.n)])                   # pixels x ions, measured
    L = np.concatenate(Lf)
    Z = (Y - Y.mean(0)) / (Y.std(0) + 1e-6)
    names = [ion_label(ds, c) for c in H.vol.sections[0].channels.name]
    prof = pd.DataFrame({k: Z[L == k].mean(0) for k in ids}, index=names).T     # niche x ion
    # membership vs 200 circular shifts of every section's niche map + same sign in both interleaved halves
    import scipy.sparse as _sp
    kid = {k: a_ for a_, k in enumerate(ids)}
    def nmeans(lab):
        ok_ = np.isin(lab, ids)
        Oh = _sp.csr_matrix((np.ones(ok_.sum()), (np.where(ok_)[0], [kid[v] for v in lab[ok_]])), shape=(len(lab), len(ids)))
        cnt = np.asarray(Oh.sum(0)).ravel()
        return (Oh.T @ Z) / np.maximum(cnt, 1)[:, None], cnt
    obs, _ = nmeans(L)
    grids = []
    for i in range(H.n):
        gi = -np.ones(masks[i].shape, int); r_ = np.argwhere(masks[i]); gi[r_[:, 0], r_[:, 1]] = Lf[i]; grids.append((gi, r_))
    rng3 = np.random.default_rng(0); exc = np.zeros_like(obs)
    for _ in range(200):
        sh = []
        for gi, r_ in grids:
            h, w = gi.shape
            dy = rng3.integers(int(0.2 * h), h - int(0.2 * h) + 1); dx = rng3.integers(int(0.2 * w), w - int(0.2 * w) + 1)
            sh.append(np.roll(gi, (dy, dx), (0, 1))[r_[:, 0], r_[:, 1]])
        nul, _ = nmeans(np.concatenate(sh))
        exc += np.abs(nul) >= np.abs(obs)
    pv = (1 + exc) / 201
    o_ = np.argsort(pv.ravel()); qv = np.empty(pv.size)
    qv[o_] = np.minimum.accumulate((pv.ravel()[o_] * pv.size / np.arange(1, pv.size + 1))[::-1])[::-1]
    qv = np.minimum(qv, 1).reshape(pv.shape)
    sec_of = np.concatenate([np.full(len(l), i) for i, l in enumerate(Lf)])
    halves = []
    for par in (0, 1):
        sel = sec_of % 2 == par
        halves.append(np.vstack([Z[sel & (L == k)].mean(0) for k in ids]))
    memb3 = (qv < 0.05) & (np.sign(halves[0]) == np.sign(obs)) & (np.sign(halves[1]) == np.sign(obs))
    from scipy.stats import spearmanr as _sr
    for a_, k in enumerate(ids):
        SPLIT.append(dict(Dataset=DSN[ds], Niche=NN[k], cluster=k, rho=float(_sr(halves[0][a_], halves[1][a_])[0]),
                          members=int(memb3[a_].sum())))
    MEM.append(pd.DataFrame([dict(Dataset=DSN[ds], dataset=ds, Niche=NN[k], cluster=k, ion=names[j], mean_z=obs[a_, j],
                                  q=qv[a_, j], member=bool(memb3[a_, j]),
                                  z_even=halves[0][a_, j], z_odd=halves[1][a_, j]) for a_, k in enumerate(ids) for j in range(len(names))]))
    print(ds, "3D members per niche", {NN[k]: int(memb3[a_].sum()) for a_, k in enumerate(ids)}, flush=True)
    top = []                                                       # columns = the Fig. 6c key ions
    for a_, k in enumerate(ids):
        cand = [(not names[j].startswith("m/z"), abs(obs[a_, j]), names[j]) for j in range(len(names)) if memb3[a_, j]]
        top += [c for _, _, c in sorted(cand, reverse=True)[:3] if c not in top]
    # annotation and stain per niche
    px = PIX[PIX.dataset == ds]
    A = []
    for i in range(H.n):
        sid = H.vol.sections[i].sample_id
        rc = np.argwhere(masks[i])
        p = px[px.section == sid]
        idx = {(r, c): j for j, (r, c) in enumerate(rc)}
        for q in p.itertuples():
            j = idx.get((q.r, q.c))
            if j is not None and Lf[i][j] >= 0:
                A.append((int(Lf[i][j]), q.annotation, q.haematoxylin, q.eosin))
    A = pd.DataFrame(A, columns=["niche", "annotation", "haematoxylin", "eosin"]).groupby("niche").mean()
    # heatmap: ions + annotation strip
    M = prof.loc[ids, top].copy()
    M.index = [NN[k] for k in ids]
    M[f"{ANNOT[ds]} (H&E annotation), fraction"] = [A.annotation.get(k, np.nan) for k in ids]
    fig, ax = plt.subplots(figsize=(1.0 + 0.42 * M.shape[1], 0.5 * len(ids) + 2.6))
    heatmap(ax, M, diverging=True, cbar_label="Mean abundance (z)", cluster_rows=True,
            row_colors={NN[k]: niche_color(k) for k in ids})
    ax.set_xticks(np.arange(M.shape[1]) + 0.5, list(M.columns), rotation=60, ha="right")   # keep "m/z" lower case
    fig.canvas.draw()
    cb = ax.collections[0].colorbar.ax
    lo = min(t.get_window_extent().transformed(fig.transFigure.inverted()).y0 for t in ax.get_xticklabels())
    b = ax.get_position(); cb.set_position([b.x0 + b.width * 0.2, lo - 0.07, b.width * 0.6, 0.025])
    save_figure(fig, f"niche_identity_3d/profile_{ds}", source_data=M.reset_index(names="Niche"))
    # g: does the niche map follow the hand-drawn annotation? eta^2 of the annotated fraction on niche (pooled over
    # sections, display niches; hidden edge niches excluded), null = 500 circular shifts of each section's niche map
    # (>= 20 % of each axis), the statistic and null of the pre-registered test (scripts/25), here on the
    # Fig. 6 niches: descriptive.
    rng = np.random.default_rng(0)
    ys, gs_ = [], []
    for i in range(H.n):
        sid_ = H.vol.sections[i].sample_id
        p_ = px[px.section == sid_]
        gi = -np.ones(masks[i].shape, int); r_ = np.argwhere(masks[i]); gi[r_[:, 0], r_[:, 1]] = Lf[i]
        ys.append((p_.r.to_numpy(), p_.c.to_numpy(), p_.annotation.to_numpy())); gs_.append(gi)
    y_all = np.concatenate([a_[2] for a_ in ys])
    obs = eta2(y_all, np.concatenate([g_[a_[0], a_[1]] for a_, g_ in zip(ys, gs_)]))
    null = []
    for _ in range(500):
        sh = []
        for a_, g_ in zip(ys, gs_):
            h, w = g_.shape
            dy = rng.integers(int(0.2 * h), h - int(0.2 * h) + 1); dx = rng.integers(int(0.2 * w), w - int(0.2 * w) + 1)
            sh.append(np.roll(g_, (dy, dx), (0, 1))[a_[0], a_[1]])
        null.append(eta2(y_all, np.concatenate(sh)))
    null = np.array(null)
    TEST.append(dict(Dataset=DSN[ds], annotation=ANNOT[ds], eta2=obs, null_median=float(np.median(null)),
                     null_95=float(np.percentile(null, 95)), p=float((1 + (null >= obs).sum()) / (1 + len(null)))))
    NULL.append(pd.DataFrame({"Dataset": DSN[ds], "eta2": null}))
    print(TEST[-1], flush=True)
    if ds not in HE_CROPS:
        pd.DataFrame([dict(niche=NN[k], cluster=k, tissue_fraction=float((L == k).mean()),
                           annotation=A.annotation.get(k, np.nan), haematoxylin=A.haematoxylin.get(k, np.nan),
                           eosin=A.eosin.get(k, np.nan)) for k in ids]).to_csv(OUT / f"evidence_{ds}.csv", index=False)
        continue

    # H&E of the Fig. 6c section (middle filled section), overview with one box per niche in its colour (the
    # annotation is shown in c and f, not here, to keep one layer), then the boxes enlarged and framed in that colour, niche edge in black (outside
    # lightened). Box = the window of side CROP[ds], fully inside tissue, not overlapping the
    # others, maximising (niche share) x (stained share); stained threshold relaxed 0.8 -> 0 until the box is >= 30 %
    # niche. A niche without such a box on this section takes it from the section named in OTHER_SECTION (shown with
    # its own small overview at the end of the row).
    from vimet.viz.style import niche_color as _nc
    fill = sorted(V["filled"].tolist())
    t0 = fill[len(fill) // 2]                                       # rule of Fig. 6c
    up = lambda a, shape: ndimage.zoom(a, (shape[0] / a.shape[0], shape[1] / a.shape[1]), order=0)  # to the H&E grid
    b = max(3, int(round(CROP[ds] / H.um)))
    cache = {}

    def sec_data(t):
        if t not in cache:
            g = -np.ones(masks[t].shape, int); r_ = np.argwhere(masks[t]); g[r_[:, 0], r_[:, 1]] = Lf[t]
            he, _ = he_on_msi_aspect(he_rgb(H.vol.sections[t].guide), g.shape)   # square pixels; stained = coloured
            st = ndimage.zoom(((he.max(-1) - he.min(-1)) > 0.08).astype(float), (g.shape[0] / he.shape[0], g.shape[1] / he.shape[1]),
                              order=1)
            p_ = px[px.section == H.vol.sections[t].sample_id]
            an = np.zeros(g.shape); an[p_.r.to_numpy(), p_.c.to_numpy()] = p_.annotation.to_numpy()
            cache[t] = dict(g=g, he=he, st=st, annl=np.where(an >= 0.5, 0, -1), s=he.shape[0] / g.shape[0],
                            taken=np.zeros(g.shape, bool))
        return cache[t]

    def box(t, k):
        d = sec_data(t); g, st, s = d["g"], d["st"], d["s"]
        nk = ndimage.uniform_filter((g == k).astype(float), b, mode="constant")
        sk = ndimage.uniform_filter(st, b, mode="constant")
        tk = ndimage.uniform_filter(masks[t].astype(float), b, mode="constant")
        for smin in (0.8, 0.7, 0.6, 0.0):
            f = nk * sk
            f[:b // 2, :] = f[-(b - b // 2):, :] = 0; f[:, :b // 2] = f[:, -(b - b // 2):] = 0
            f[d["taken"] | (tk < 0.999) | (sk < smin)] = 0
            if smin == 0.0 or nk.flat[np.argmax(f)] >= 0.3:
                break
        y, x = np.unravel_index(np.argmax(f), f.shape)
        y0, x0 = y - b // 2, x - b // 2
        d["taken"][max(0, y0 - b // 2):y0 + b + b // 2, max(0, x0 - b // 2):x0 + b + b // 2] = True
        ci = d["he"][int(y0 * s):int((y0 + b) * s), int(x0 * s):int((x0 + b) * s)]
        inn = ndimage.gaussian_filter(up((g[y0:y0 + b, x0:x0 + b] == k).astype(float), ci.shape), 0.6 * s,
                                      mode="nearest")[..., None] >= 0.6     # same smoothing as the outline
        ci = np.where(inn, ci, 0.45 * ci + 0.55)                    # outside the niche lightened
        sid_ = H.vol.sections[t].sample_id
        reg = dict(row_um=y0 * H.um, col_um=x0 * H.um, size_um=b * H.um, color=_nc(k))
        crop = dict(image=ci, kind="he", title=NN[k] + ("" if t == t0 else f" (section {int(sid_[1:])})"), name=f"crop_{num[k]}",
                    um_per_px=H.um / s, boundaries=up(np.where(g[y0:y0 + b, x0:x0 + b] == k, k, -1), ci.shape),
                    boundary_px=s, boundary_lw=1.0, boundary_color="#1f1f1f",
                    boundary_label="Niche edge (outside lightened)", frame_color=_nc(k), niche_names={k: NN[k]})
        e = dict(niche=NN[k], cluster=k, tissue_fraction=float((L == k).mean()),
                 sections=int(sum((l == k).any() for l in Lf)), annotation=A.annotation.get(k, np.nan),
                 haematoxylin=A.haematoxylin.get(k, np.nan), eosin=A.eosin.get(k, np.nan), section=sid_,
                 box_um=[round(y0 * H.um), round(x0 * H.um), round(b * H.um)],
                 box_niche_fraction=float((g[y0:y0 + b, x0:x0 + b] == k).mean()),
                 box_stained_fraction=float(st[y0:y0 + b, x0:x0 + b].mean()),
                 top_ions="; ".join((prof.loc[k] - prof.drop(index=k).mean()).sort_values(ascending=False).index[:5]),
                 low_ions="; ".join((prof.loc[k] - prof.drop(index=k).mean()).sort_values().index[:3]))
        return reg, crop, e

    sec_idx = {H.vol.sections[i].sample_id: i for i in range(H.n)}
    other = {NN[k]: k for k in ids}
    main_r, main_c, extra, ev = [], [], [], []
    def best_share(t, k):
        """Largest niche share of a window of the box size fully inside the tissue and >= 60 % stained (no boxes taken)."""
        d = sec_data(t); g = d["g"]
        nk = ndimage.uniform_filter((g == k).astype(float), b, mode="constant")
        sk = ndimage.uniform_filter(d["st"], b, mode="constant")
        tk = ndimage.uniform_filter(masks[t].astype(float), b, mode="constant")
        nk[(tk < 0.999) | (sk < 0.6)] = 0
        nk[:b // 2, :] = nk[-(b - b // 2):, :] = 0; nk[:, :b // 2] = nk[:, -(b - b // 2):] = 0
        return float(nk.max())

    for k in sorted([k for k in ids if (sec_data(t0)["g"] == k).any() or NN[k] in OTHER_SECTION.get(ds, {})],
                    key=lambda k: NN[k]):
        t = sec_idx[OTHER_SECTION[ds][NN[k]]] if NN[k] in OTHER_SECTION.get(ds, {}) else t0
        if ds in HE_CROPS and t == t0 and best_share(t0, k) < 0.5:
            # rule: a niche that fills less than half of every window here takes its box from the
            # section where its best window has the highest niche share (same window rule)
            t = max(range(H.n), key=lambda q: best_share(q, k))
            print(f"{NN[k]}: box from section {H.vol.sections[t].sample_id} (share {best_share(t, k):.2f}; "
                  f"{best_share(t0, k):.2f} on {H.vol.sections[t0].sample_id})", flush=True)
        reg, crop, e = box(t, k); ev.append(e)
        if t == t0:
            main_r.append(reg); main_c.append(crop)
        else:
            d = sec_data(t)
            extra += [dict(image=d["he"], kind="he", title=f"Section {int(str(e['section'])[1:])}", name=f"overview_{e['section']}",
                           um_per_px=H.um / d["s"], regions=[reg]), crop]
    d0 = sec_data(t0)
    over = dict(image=d0["he"], kind="he", title=f"Section {int(H.vol.sections[t0].sample_id[1:])}", name="overview",
                um_per_px=H.um / d0["s"], regions=main_r)
    row = [over] + main_c + extra
    spatial_panels(row, f"niche_identity_3d/he_{ds}", ncols=len(row), panel_size=2.4, source_data=pd.DataFrame(ev))
    print(pd.DataFrame(ev)[["niche", "box_niche_fraction", "box_stained_fraction"]].to_string(), flush=True)
    pd.DataFrame(ev).to_csv(OUT / f"evidence_{ds}.csv", index=False)

# ---- g: plot. Grey box = 500 shifted niche maps; black point = the niche map as measured; P from the shifts.
from vimet.viz.plots import box, legend_above
from vimet.viz.style import INK, NEUTRAL
T, N0 = pd.DataFrame(TEST), pd.concat(NULL)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
YL = "Variance explained by niche (η²)"
box(ax, N0.assign(Map="Shifted maps").rename(columns={"eta2": YL}), "Dataset", YL, hue="Map",
    order=list(DSN.values()))                                     # project box: median, IQR, 1.5 IQR, every shift a dot
for j, q in enumerate(T.itertuples()):                            # the niche map itself: one value per dataset
    ax.scatter([j], [q.eta2], s=70, marker="D", color=INK, zorder=5)
    ax.text(j, q.eta2 * 1.25, f"P = {q.p:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xticks(range(len(T)), [f"{d}{chr(10)}({a.lower()})" for d, a in zip(T.Dataset, T.annotation)])
ax.set_xlabel(""); ax.set_yscale("log"); ax.set_ylim(N0.eta2.min() * 0.7, 1)   # log: the null and the maps differ ~10-100x
from matplotlib.ticker import FixedLocator, FuncFormatter
ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
from matplotlib.lines import Line2D
h_, l_ = ax.get_legend_handles_labels()
if ax.get_legend():
    ax.get_legend().remove()
legend_above(ax, h_ + [Line2D([], [], ls="", marker="D", color=INK, markersize=7)], l_ + ["Niche map"])
save_figure(fig, "niche_identity_3d/annotation_test", source_data=T)
print(T.to_string())

# ---- 3D signature members and split-half agreement
pd.concat(MEM).to_csv(OUT / "signature_members_3d.csv", index=False)
SP = pd.DataFrame(SPLIT); SP.to_csv(OUT / "split_half.csv", index=False)
print(SP.to_string())


# ---- Fig. 6c keys, per 3D niche the 3 member ions with the largest |value| + annotation share
M3 = pd.concat(MEM)
for ds in RUNS:
    t3 = M3[(M3.dataset == ds)]
    ev_ = pd.read_csv(OUT / f"evidence_{ds}.csv").set_index("niche")
    krows, ksrc = [], []
    order3 = sorted(t3.Niche.unique())
    for nm_ in order3:
        t = t3[(t3.Niche == nm_) & t3.member].copy(); t["a"] = t.mean_z.abs()
        t["named"] = ~t.ion.str.startswith("m/z")                     # putatively annotated ions first (rule)
        tiles = []
        for _, q in t.sort_values(["named", "a"], ascending=False).head(3).iterrows():
            lab_ = molecule_label(q.ion).replace(" (m/z", "\n(m/z")
            tiles.append((lab_, float(q.mean_z)))
            ksrc.append(dict(niche=nm_, ion=q.ion, mean_z=q.mean_z))
        tiles += [None] * (3 - len(tiles))
        k = int(t3[t3.Niche == nm_].cluster.iloc[0])
        krows.append(dict(name=nm_, color=niche_color(k), tiles=tiles,
                          context=[(f"{ANNOT[ds]} share", f"{ev_.loc[nm_, 'annotation']:.2f}")]))
    # icons: same ions and share, icon style, silhouettes from the middle section
    from vimet.viz.plots import niche_icons
    ic = []
    for r in krows:
        k = int(t3[t3.Niche == r["name"]].cluster.iloc[0]); sh_ = ev_.loc[r["name"], "annotation"]
        ic.append(dict(number=r["name"], color=r["color"], mask=SIL[ds] == k,
                       values=[None if t_ is None else t_[1] for t_ in r["tiles"]] + [float(sh_)],
                       labels=[None if t_ is None else t_[0] for t_ in r["tiles"]] + [f"{ANNOT[ds]} {sh_:.2f}"]))
    niche_icons(ic, f"niche_identity_3d/icons_{ds}", [("ion", 3), ("he", 1)],
                source_data=pd.DataFrame(ksrc).merge(ev_[["annotation"]], left_on="niche", right_index=True))
