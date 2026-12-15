"""Fig. 2 (lead panel): multimodal signature of each 2D niche.

    python figures/niche_signature.py

Triomic series (ad1, ad2, wt1), niches of the niches_condition run, analysed niches only, names as Fig. 2a.
  signature              niche x channel, mean over brains of the niche's mean z (per brain: lipids by lipid total, all log1p,
                         z over tissue pixels); columns = per niche the top 3 lipids / 2 proteins / 1 transcript among
                         members; dot = member (q < 0.05 vs 200 circular shifts in all three brains, same sign);
  signature_repro        Spearman of the full signature (all channels) between brains, per niche [box]
  signature_members.csv  every niche x channel: mean, per-brain value and q, member flag
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vimet.viz.style import molecule_label
from vimet.data import load_sample
from vimet.eval.barcode import members, niche_scores, standardise
from vimet.utils.config import paths
from vimet.viz.images import excluded_niches, niche_names_for
from vimet.viz.plots import box, heatmap
from vimet.viz.style import INK, niche_color, save_figure, use_style

use_style()
R = paths()["outputs"] / "runs"
RUN = R / "niches_condition/20261111_194305_centred"
CELLS = R / "niche_singlecell/20261111_195255_amended/tables/niche_features.csv"
DS, BRAINS = "mouse_brain_ad_triomic", ["ad1", "ad2", "wt1"]
N_SHIFT, TOP = 200, {"lipid": 3, "protein": 2, "transcript": 1}
OUT = paths()["outputs"] / "figures" / "niche_signature"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

L = np.load(RUN / f"labels_{DS}.npz")
excl = excluded_niches(RUN, DS)
NAMES = niche_names_for(RUN, DS)
vals, qs, chans = {}, {}, None
EX_CH, EXN = "PE 42:7", []                                         # niche 3's first icon lipid, fixed in advance


def _stats():
    vals, qs, chans, EXN = {}, {}, None, []
    rng = np.random.default_rng(0)
    for sid in BRAINS:
        s = load_sample(DS, sid)
        ch = s.channels.reset_index(drop=True)
        chans = ch if chans is None else chans
        rc = L[f"rc_{sid}"]; shape = tuple(L[f"shape_{sid}"])
        lab = np.asarray(L[f"L_{sid}"]).copy(); lab[np.isin(lab, list(excl))] = -1
        X = np.asarray(s.msi, np.float32)[:, rc[:, 0], rc[:, 1]].T                     # pixels x channels
        Z = standardise(X, ch.modality)
        ks = sorted(set(lab[lab >= 0].tolist()))
        jx = list(ch.name).index(EX_CH)                                # worked example: keep this channel's null
        obs, q, tr = niche_scores(Z, lab, rc, shape, ks, N_SHIFT, rng, track=jx)
        EXN += [dict(brain=sid, cluster=k, shift=i_s, value=v) for i_s, k, v in tr]
        vals[sid] = pd.DataFrame(obs, index=ks, columns=ch.name)
        qs[sid] = pd.DataFrame(q, index=ks, columns=ch.name)
        print(sid, "done", flush=True)
    return vals, qs, chans, EXN


import vimet.eval.barcode as _bc
from vimet.utils.cache import memo, local
vals, qs, chans, EXN = memo(Path(__file__).stem + '_stats', [RUN / f'labels_{DS}.npz', BRAINS, N_SHIFT, _bc, sorted(excl)], _stats)

ks = sorted(set.intersection(*[set(v.index) for v in vals.values()]))
V = np.stack([vals[b].loc[ks].to_numpy() for b in BRAINS])               # brains x niches x channels
Q = np.stack([qs[b].loc[ks].to_numpy() for b in BRAINS])
mean = V.mean(0)
member = members(V, Q)
names = list(chans.name); mods = list(chans.modality)
rows = []
for a, k in enumerate(ks):
    for j, c in enumerate(names):
        rows.append(dict(niche=NAMES[k], cluster=k, channel=c, modality=mods[j], mean_z=mean[a, j], member=bool(member[a, j]),
                         **{f"z_{b}": V[i, a, j] for i, b in enumerate(BRAINS)}, **{f"q_{b}": Q[i, a, j] for i, b in enumerate(BRAINS)}))
T = pd.DataFrame(rows)
T.to_csv(OUT / "signature_members.csv", index=False)
pd.DataFrame(EXN).assign(channel=EX_CH).to_csv(OUT / "example_null.csv", index=False)
print(T.groupby(["niche", "modality"]).member.sum().unstack().to_string())

# columns: per niche, top members by |mean| per modality (union), grouped by modality
cols = {m: [] for m in TOP}
for k in ks:
    t = T[(T.cluster == k) & T.member]
    for m, n in TOP.items():
        for c in t[t.modality == m].reindex(t[t.modality == m].mean_z.abs().sort_values(ascending=False).index).channel[:n]:
            if c not in cols[m]:
                cols[m].append(c)
order = [c for m in TOP for c in cols[m]]
M = pd.DataFrame(mean[:, [names.index(c) for c in order]], index=[NAMES[k] for k in ks], columns=order)
memb = member[:, [names.index(c) for c in order]]

# cell context
C = pd.read_csv(CELLS); C = C[(C.dataset == DS) & C["sample"].isin(BRAINS) & C.niche.isin(ks)]
dens = []
for sid in BRAINS:
    lab = np.asarray(L[f"L_{sid}"]); s_um = load_sample(DS, sid).msi_um_per_px
    for k in ks:
        n_ = C[(C["sample"] == sid) & (C.niche == k)].n.sum()
        dens.append(dict(sample=sid, niche=k, density=n_ / ((lab == k).sum() * (s_um / 1000) ** 2)))
Dn = pd.DataFrame(dens).groupby("niche").density.mean()
cell = pd.DataFrame({"Nuclei per mm²": Dn, "Nucleus area (µm²)": C.groupby("niche").area.mean(),
                     "Large-nucleus fraction": C.groupby("niche").large_frac.mean()}).loc[ks]
cell.index = [NAMES[k] for k in ks]

import textwrap
from matplotlib.colors import to_rgb
fig = plt.figure(figsize=(0.42 * len(order) + 5.6, 0.62 * len(ks) + 4.5))   # room for rotated "Name (m/z ...)" labels
gs = fig.add_gridspec(2, 2, width_ratios=[0.35, len(order)], height_ratios=[len(ks), 0.25],
                      wspace=0.04, hspace=2.55, left=0.30, right=0.98, top=0.88, bottom=0.08)
axs_, ax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
cax = fig.add_subplot(gs[1, 1])
VMAX2 = 1.75                                                        # one colour scale for Fig. 2b and 2c
heatmap(ax, M.rename(columns=lambda c: molecule_label(c.split(" (")[0], "mouse_brain_ad_triomic") if "(lipid)" in c or "(" not in c else c), diverging=True, cbar_label="Mean in niche (SD from tissue mean)", cbar_ax=cax, vmax=VMAX2)
ax.set_yticks([]); ax.set_xticklabels(ax.get_xticklabels(), rotation=60, ha="right")
axs_.imshow(np.array([[to_rgb(niche_color(k))] for k in ks]), aspect="auto")      # niche colour strip + names
axs_.set_xticks([]); axs_.set_yticks(range(len(ks)), [textwrap.fill(NAMES[k], 30) for k in ks])
for sp in axs_.spines.values():
    sp.set_visible(False)
yy, xx = np.where(memb)
ax.scatter(xx + 0.5, yy + 0.5, s=12, color=INK, zorder=5)
from matplotlib.patches import Rectangle
from vimet.viz.style import ENTITY_COLORS
x0 = 0
for m in TOP:                                                       # modality strip above the columns
    n = len(cols[m])
    if n:
        ax.add_patch(Rectangle((x0 + 0.04, -0.62), n - 0.08, 0.36, color=ENTITY_COLORS[m], clip_on=False))
        _w = {"lipid": "Lipids", "protein": "Proteins", "transcript": "Transcripts"}[m]
        if n >= 3:                                                  # word on the strip
            ax.text(x0 + n / 2, -0.44, _w, ha="center", va="center", fontsize=10, color="white", fontweight="bold", clip_on=False)
        else:                                                       # narrow group: word above the strip, right-aligned
            ax.text(x0 + n - 0.04, -0.7, _w, ha="right", va="bottom", fontsize=10, color=ENTITY_COLORS[m], fontweight="bold", clip_on=False)
    x0 += n
_mod = [m for m in TOP for _ in cols[m]]                            # tick labels in the modality colour
for t, m in zip(ax.get_xticklabels(), _mod):
    t.set_color(ENTITY_COLORS[m])
# mark the columns shown in the Fig. 2a icons (triangle above the column)
_k = pd.read_csv(OUT / "key_2d_features.csv") if (OUT / "key_2d_features.csv").exists() else pd.DataFrame(columns=["channel"])
for xi, c in enumerate(order):
    if c in set(_k.channel):
        ax.scatter([xi + 0.5], [-0.08], marker="v", s=28, color=INK, clip_on=False, zorder=6)
save_figure(fig, "niche_signature/signature", source_data=M.reset_index(names="niche"))

# ---------------- Fig. 2: barcode per brain, same columns; rows = niche x brain ----------------
from vimet.viz.style import sample_label
jj = [names.index(c) for c in order]
rowsP, rcol, qd = [], [], []
for a, k in enumerate(ks):
    for i, b in enumerate(BRAINS):
        rowsP.append((NAMES[k], sample_label(b), V[i, a, jj])); rcol.append(niche_color(k)); qd.append(Q[i, a, jj] < 0.05)
MP = pd.DataFrame([r[2] for r in rowsP], columns=M.columns)
fig = plt.figure(figsize=(0.42 * len(order) + 4.2, 0.30 * len(rowsP) + 4.2))
gs = fig.add_gridspec(2, 2, width_ratios=[0.35, len(order)], height_ratios=[len(rowsP), 0.6],
                      wspace=0.04, hspace=1.9, left=0.20, right=0.98, top=0.90, bottom=0.06)
axs2, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]); cax2 = fig.add_subplot(gs[1, 1])
heatmap(ax2, MP.rename(columns=lambda c: molecule_label(c.split(" (")[0], "mouse_brain_ad_triomic") if "(lipid)" in c or "(" not in c else c),
        diverging=True, cbar_label="Mean in niche (SD from tissue mean)", cbar_ax=cax2)
ax2.set_yticks([]); ax2.set_xticklabels(ax2.get_xticklabels(), rotation=60, ha="right")
for t, m in zip(ax2.get_xticklabels(), _mod):
    t.set_color(ENTITY_COLORS[m])
axs2.imshow(np.array([[to_rgb(c)] for c in rcol]), aspect="auto")
axs2.set_xticks([]); axs2.set_yticks(range(len(rowsP)), [r[1] for r in rowsP], fontsize=9)
for sp in axs2.spines.values():
    sp.set_visible(False)
for a in range(1, len(ks)):                                          # white gap between niches
    ax2.axhline(3 * a, color="white", lw=3)
for a, k in enumerate(ks):                                           # niche number beside its block
    axs2.text(0, 3 * a + 1, NAMES[k].split(" ")[0], ha="center", va="center", fontsize=12, fontweight="bold",
              color="white")
yy, xx = np.where(np.array(qd))
ax2.scatter(xx + 0.5, yy + 0.5, s=8, color=INK, zorder=5)
x0 = 0
for m in TOP:
    n = len(cols[m])
    if n:
        ax2.add_patch(Rectangle((x0 + 0.04, -1.2), n - 0.08, 0.7, color=ENTITY_COLORS[m], clip_on=False))
        _w = {"lipid": "Lipids", "protein": "Proteins", "transcript": "Transcripts"}[m]
        if n >= 3:
            ax2.text(x0 + n / 2, -0.85, _w, ha="center", va="center", fontsize=10, color="white", fontweight="bold", clip_on=False)
        else:
            ax2.text(x0 + n - 0.04, -1.35, _w, ha="right", va="bottom", fontsize=10, color=ENTITY_COLORS[m], fontweight="bold", clip_on=False)
    x0 += n
save_figure(fig, "niche_signature/signature_per_brain",
            source_data=MP.assign(niche=[r[0] for r in rowsP], brain=[r[1] for r in rowsP]))

# reproducibility: Spearman of the full signature between brains, per niche
rep = []
for a, k in enumerate(ks):
    for i in range(3):
        for j in range(i + 1, 3):
            ok = ~np.isnan(V[i, a]) & ~np.isnan(V[j, a])
            rep.append(dict(Niche=NAMES[k], pair=f"{BRAINS[i]} vs {BRAINS[j]}", rho=spearmanr(V[i, a, ok], V[j, a, ok])[0]))
Rp = pd.DataFrame(rep)
fig, ax = plt.subplots(figsize=(0.9 * len(ks) + 2, 4))
Rp["Niche "] = Rp.Niche.str.split(" ").str[0]                       # number only; names in the signature panel
box(ax, Rp.rename(columns={"rho": "Agreement between brains (ρ)"}), "Niche ", "Agreement between brains (ρ)")
from matplotlib.colors import to_rgba
for pa, k in zip([p_ for p_ in ax.patches], ks):                    # niche colours, as everywhere
    pa.set_facecolor(to_rgba(niche_color(k), 0.85))
for coll, k in zip(ax.collections, ks):
    coll.set_facecolor(niche_color(k))
ax.set_xlabel("Niche")
save_figure(fig, "niche_signature/signature_repro", source_data=Rp)
print(Rp.groupby("Niche").rho.agg(["min", "median"]).round(2).to_string())


# ---------------- Fig. 3: the 2D model reproduces each niche's signature on the held-out brain ----------------
from scipy.stats import wilcoxon
from vimet.viz.plots import format_p
MAPS = {"ad1": R / "niches_predicted/20261116_140111_maps_ad_triomic_rest",
        "ad2": R / "niches_predicted/20261116_140111_maps_ad_triomic_rest",
        "wt1": R / "niches_predicted/20261116_134550_maps_ad_triomic"}
rows = []
for sid, run in MAPS.items():
    z = np.load(local(run / "preds" / f"maps__{DS}__{sid}__s0.npz"))
    lab = np.asarray(L[f"L_{sid}"]).copy(); lab[np.isin(lab, list(excl))] = -1
    assert (L[f"rc_{sid}"] == z["rc"]).all()
    nm = [(str(n), str(m)) for n, m in zip(z["names"], z["modality"])]       # some names are protein and transcript
    sig = {}
    for key in ("measured", "model", "baseline"):
        X = z[key].astype(np.float32); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        sig[key] = {k: X[lab == k].mean(0) for k in ks}
    for k in ks:
        memb_k = T[(T.cluster == k) & T.member]
        memb_k = memb_k[[c in nm for c in zip(memb_k.channel, memb_k.modality)]]
        idx = [nm.index(c) for c in zip(memb_k.channel, memb_k.modality)]
        for key, lab_ in (("model", "Virtual"), ("baseline", "Best baseline")):
            rho = spearmanr(sig[key][k], sig["measured"][k])[0]
            same = float(np.mean(np.sign(sig[key][k][idx]) == np.sign(memb_k.mean_z.to_numpy()))) if idx else np.nan
            rows.append(dict(held_out=sid, Niche=NAMES[k].split(" ")[0], cluster=k, Method=lab_, rho=rho, sign_agree=same))
G = pd.DataFrame(rows)
w = G.pivot_table(index=["held_out", "Niche"], columns="Method", values="rho")
p_ = float(wilcoxon(w["Virtual"], w["Best baseline"]).pvalue)
fig, ax = plt.subplots(figsize=(6.2, 4.4))
box(ax, G.rename(columns={"rho": "Barcode vs measured (ρ)"}), "Niche", "Barcode vs measured (ρ)", hue="Method",
    order=sorted(G.Niche.unique(), key=int))
ax.set_xlabel("Niche")
ax.text(0.02, 0.03, f"Virtual vs best baseline: {format_p(p_)} (n = {len(w)} brain × niche)", transform=ax.transAxes,
        fontsize=10, color=INK)
save_figure(fig, "niche_signature/signature_model", source_data=G)
print(G.groupby(["Niche", "Method"])[["rho", "sign_agree"]].median().round(3).to_string(), "\nP", p_)


# ---------------- Fig. 2a icons (features): per niche, 2 lipids / 1 protein / 1 transcript members with largest |value| ----
krows, ksrc = [], []
for k in ks:
    t = T[(T.cluster == k) & T.member].copy(); t["a"] = t.mean_z.abs()
    tiles = []
    for m, n in (("lipid", 2), ("protein", 1), ("transcript", 1)):
        got = t[t.modality == m].sort_values("a", ascending=False).head(n)
        for _, q in got.iterrows():
            nm_ = q.channel.split(" (")[0]
            nm_ = nm_ if len(nm_) <= 16 else nm_[:15] + "…"
            nm_ = molecule_label(nm_, "mouse_brain_ad_triomic").replace(" (m/z", "\n(m/z")
            tiles.append((nm_, float(q.mean_z)))
            ksrc.append(dict(niche=NAMES[k], channel=q.channel, modality=m, mean_z=q.mean_z))
        tiles += [None] * (n - len(got))                            # fixed columns: empty slot when no member
    krows.append(dict(name=NAMES[k], color=niche_color(k), tiles=tiles,
                      context=[("Nuclei / mm²", f"{cell.loc[NAMES[k], 'Nuclei per mm²']:,.0f}")]))
KEY2D = {r["name"]: [t_[0] for t_ in r["tiles"] if t_] for r in krows}
pd.DataFrame(ksrc).to_csv(OUT / "key_2d_features.csv", index=False)


rc_w, sh_w = L["rc_wt1"], tuple(L["shape_wt1"]); lab_w = np.asarray(L["L_wt1"])
# icons: same features, fixed slots, shared scale (whole-section extent for every niche)
from vimet.viz.plots import niche_icons
m_all = -np.ones(sh_w, int); m_all[rc_w[:, 0], rc_w[:, 1]] = lab_w
yy_, xx_ = np.where(m_all >= -0); m_all = m_all[yy_.min():yy_.max() + 1, xx_.min():xx_.max() + 1]
icons = [dict(number=NAMES[[k_ for k_ in ks if NAMES[k_] == r["name"]][0]].split(" ")[0], color=r["color"],
              mask=m_all == [k_ for k_ in ks if NAMES[k_] == r["name"]][0],
              values=[None if t_ is None else t_[1] for t_ in r["tiles"]],
              labels=[None if t_ is None else t_[0] for t_ in r["tiles"]]) for r in krows]
niche_icons(icons, "niche_signature/icons_2d", [("lipid", 2), ("protein", 1), ("transcript", 1)],
            source_data=pd.DataFrame(ksrc))
niche_icons(icons, "niche_signature/icons_2d_column", [("lipid", 2), ("protein", 1), ("transcript", 1)],
            source_data=pd.DataFrame(ksrc), vertical=True)                # Supp. Fig. S1d, one icon per row

# ---- Fig. 2b: icon grid, niches x brains; each icon = that brain's shape, tile values, full barcode strip ----
from vimet.viz.style import sample_label
ordc = [j for m in ("lipid", "protein", "transcript") for j, mm in enumerate(mods) if mm == m]   # all channels by modality
gicons, gsrc = [], []
for a, k in enumerate(ks):
    r = [r_ for r_ in krows if r_["name"] == NAMES[k]][0]
    chs = [q.channel for q in T[(T.cluster == k)].itertuples()]
    keyc = [d["channel"] for d in ksrc if d["niche"] == NAMES[k]]
    for i, b in enumerate(BRAINS):
        rc_b = L[f"rc_{b}"]; sh_b = tuple(L[f"shape_{b}"])
        lab_b = np.asarray(L[f"L_{b}"]).copy(); lab_b[np.isin(lab_b, list(excl))] = -1
        mb = -np.ones(sh_b, int); mb[rc_b[:, 0], rc_b[:, 1]] = lab_b
        yy_, xx_ = np.where(mb >= -0); mb = mb[yy_.min():yy_.max() + 1, xx_.min():xx_.max() + 1]
        vals_ = []
        for t_ in r["tiles"]:
            if t_ is None:
                vals_.append(None)
            else:
                c_ = keyc[len([v for v in vals_ if v is not None])]
                vals_.append(float(V[i, a, names.index(c_)]))
        gicons.append(dict(number=NAMES[k].split(" ")[0] if i == 0 else "", color=niche_color(k), mask=mb == k, values=vals_,
                           labels=[None if t_ is None else t_[0] for t_ in r["tiles"]] if i == len(BRAINS) - 1 else [None] * len(r["tiles"]),
                           strip=dict(values=V[i, a, ordc], modality=[mods[j] for j in ordc], member=member[a, ordc],
                                      ticks=[(names[j], mods[j]) in {(d["channel"], d["modality"]) for d in ksrc if d["niche"] == NAMES[k]} for j in ordc])))
        gsrc += [dict(niche=NAMES[k], brain=sample_label(b), channel=names[j], modality=mods[j], value=V[i, a, j],
                      member=bool(member[a, j])) for j in ordc]
nb_ = len(BRAINS)                                                    # transpose: rows = brains, columns = niches
gT = []
for i in range(nb_):
    for a in range(len(ks)):
        c_ = dict(gicons[a * nb_ + i])
        c_["number"] = NAMES[ks[a]].split(" ")[0] if i == 0 else ""
        c_["glyphs"] = i == 0                                        # modality words and glyphs on the top row only
        gT.append(c_)
niche_icons(gT, "niche_signature/icons_2d_grid", [("lipid", 2), ("protein", 1), ("transcript", 1)],
            source_data=pd.DataFrame(gsrc), grid=(nb_, len(ks)), row_labels=[sample_label(b) for b in BRAINS],
            vmax=VMAX2, colorbar=True, mod_colors=True)                  # key row

# ---- Fig. 3: barcodes of the held-out wild-type brain, measured / virtual / best baseline ----
# Niche = measured niche map; each row's values = mean of that image's standardised channels inside the niche
# (same standardisation for every row); tiles = the Fig. 2b icon features; strip = every channel in the maps,
# measured barcode members at full strength. Descriptive (no test).
HB = "wt1"
z = np.load(local(MAPS[HB] / "preds" / f"maps__{DS}__{HB}__s0.npz"))
nm = [(str(n), str(m)) for n, m in zip(z["names"], z["modality"])]
lab = np.asarray(L[f"L_{HB}"]).copy(); lab[np.isin(lab, list(excl))] = -1
rc_b = L[f"rc_{HB}"]; sh_b = tuple(L[f"shape_{HB}"])
mb = -np.ones(sh_b, int); mb[rc_b[:, 0], rc_b[:, 1]] = lab
yy_, xx_ = np.where(mb >= -0); mb = mb[yy_.min():yy_.max() + 1, xx_.min():xx_.max() + 1]
ordm = [j for m in ("lipid", "protein", "transcript") for j, (_, mm) in enumerate(nm) if mm == m]
memb_set = {(r.cluster, r.channel, r.modality) for r in T[T.member].itertuples()}
ROWS3 = [("measured", "Measured"), ("model", "Virtual"), ("baseline", "Best baseline")]
g3, s3 = [], []
for ri, (key, rl) in enumerate(ROWS3):
    Xk = z[key].astype(np.float32); Xk = (Xk - Xk.mean(0)) / (Xk.std(0) + 1e-9)
    for k in ks:
        sig_k = Xk[lab == k].mean(0)
        keyc = [(d["channel"], d["modality"]) for d in ksrc if d["niche"] == NAMES[k]]
        r = [r_ for r_ in krows if r_["name"] == NAMES[k]][0]
        vals_, it = [], iter(keyc)
        for t_ in r["tiles"]:
            if t_ is None:
                vals_.append(None)
            else:
                c_ = next(it); vals_.append(float(sig_k[nm.index(c_)]) if c_ in nm else None)
        g3.append(dict(number=NAMES[k].split(" ")[0] if ri == 0 else "", color=niche_color(k), mask=mb == k, values=vals_,
                       labels=[None if t_ is None else t_[0] for t_ in r["tiles"]] if ri == len(ROWS3) - 1 else [None] * len(r["tiles"]),
                       glyphs=ri == 0,
                       strip=dict(values=sig_k[ordm], modality=[nm[j][1] for j in ordm],
                                  member=[(k, nm[j][0], nm[j][1]) in memb_set for j in ordm])))
        s3 += [dict(niche=NAMES[k], row=rl, channel=nm[j][0], modality=nm[j][1], value=float(sig_k[j])) for j in ordm]
niche_icons(g3, "niche_signature/icons_2d_heldout", [("lipid", 2), ("protein", 1), ("transcript", 1)],
            source_data=pd.DataFrame(s3), grid=(len(ROWS3), len(ks)), row_labels=[r[1] for r in ROWS3],
            vmax=VMAX2, colorbar=False)

# ---- Fig. 3 (replaces the grid above): paired strips, measured over virtual, every held-out brain ----
from vimet.viz.plots import barcode_pairs
pc, ps = [], []
for sid in BRAINS:
    z = np.load(local(MAPS[sid] / "preds" / f"maps__{DS}__{sid}__s0.npz"))
    nm = [(str(n), str(m)) for n, m in zip(z["names"], z["modality"])]
    lab = np.asarray(L[f"L_{sid}"]).copy(); lab[np.isin(lab, list(excl))] = -1
    ordm = [j for m in ("lipid", "protein", "transcript") for j, (_, mm) in enumerate(nm) if mm == m]
    _rc = L[f"rc_{sid}"]; _mb = -np.ones(tuple(L[f"shape_{sid}"]), int); _mb[_rc[:, 0], _rc[:, 1]] = lab   # silhouettes
    Zs = {}
    for key in ("measured", "model"):
        Xk = z[key].astype(np.float32); Zs[key] = (Xk - Xk.mean(0)) / (Xk.std(0) + 1e-9)
    for k in ks:
        a_ = Zs["measured"][lab == k].mean(0); b_ = Zs["model"][lab == k].mean(0)
        full = [(c, m) for o in ("lipid", "protein", "transcript") for c, m in zip(names, mods) if m == o]  # key order
        pos = [nm.index(c) if c in nm else None for c in full]                                     # guide channels: blank
        pc.append(dict(number=NAMES[k].split(" ")[0], color=niche_color(k),
                       a=np.array([np.nan if j is None else a_[j] for j in pos]), b=np.array([np.nan if j is None else b_[j] for j in pos]),
                       modality=[m for _, m in full], member=[(k, c, m) in memb_set for c, m in full],
                       rho=spearmanr(a_, b_)[0], mask=_mb == k,
                       ticks=[(c, m) in {(d["channel"], d["modality"]) for d in ksrc if d["niche"] == NAMES[k]} for c, m in full]))
        ps += [dict(held_out=sample_label(sid), niche=NAMES[k], channel=nm[j][0], modality=nm[j][1],
                    measured=float(a_[j]), virtual=float(b_[j])) for j in ordm]
pd.DataFrame([dict(held_out=sample_label(BRAINS[i // len(ks)]), niche=c["number"], rho=c["rho"]) for i, c in enumerate(pc)]).to_csv(
    OUT / "pairs_heldout_rho.csv", index=False)                       # rho on the strips, measured vs virtual barcode
barcode_pairs(pc, "niche_signature/pairs_heldout_all", len(BRAINS), len(ks), row_labels=[sample_label(b) for b in BRAINS],
              vmax=VMAX2, source_data=pd.DataFrame(ps))                      # Supp. Fig. 9 (all held-out brains)
for ib, b_ in enumerate(BRAINS):                                         # Supp. Fig. 5c, d: one block per brain
    if b_ == "wt1":
        continue                                                           # wild type is Fig. 3g
    barcode_pairs(pc[ib * len(ks):(ib + 1) * len(ks)], f"niche_signature/pairs_heldout_{b_}", 2, 2,
                  vmax=VMAX2, source_data=pd.DataFrame(ps)[lambda d: d.held_out == sample_label(b_)], strip_w=2.2, fs=11,
                  key="below", col_labels=[sample_label(b_), ""])
iw = BRAINS.index("wt1")                                                   # Fig. 3g: wild type (as Fig. 3b, c), larger text
barcode_pairs(pc[iw * len(ks):(iw + 1) * len(ks)], "niche_signature/pairs_heldout", 2, 2, row_labels=None,
              vmax=VMAX2, source_data=pd.DataFrame(ps)[lambda d: d.held_out == sample_label("wt1")], strip_w=2.2, fs=11, key="below")

# ---- Supp.: expanded icons, averaged barcode, 4 lipid / 2 protein / 2 transcript members per niche ----
SLOTS = (("lipid", 4), ("protein", 2), ("transcript", 2))
xicons, xsrc = [], []
for a, k in enumerate(ks):
    t = T[(T.cluster == k) & T.member].copy(); t["a"] = t.mean_z.abs()
    vals_, labs_, picked = [], [], set()
    for m, n in SLOTS:
        got = t[t.modality == m].sort_values("a", ascending=False).head(n)
        for _, q in got.iterrows():
            nm_ = q.channel.split(" (")[0]; nm_ = nm_ if len(nm_) <= 16 else nm_[:15] + "…"
            labs_.append(molecule_label(nm_, "mouse_brain_ad_triomic").replace(" (m/z", "\n(m/z"))
            vals_.append(float(q.mean_z)); picked.add((q.channel, m))
            xsrc.append(dict(niche=NAMES[k], channel=q.channel, modality=m, mean_z=q.mean_z))
        vals_ += [None] * (n - len(got)); labs_ += [None] * (n - len(got))
    tk = T[T.cluster == k].set_index(["channel", "modality"]).mean_z
    xicons.append(dict(number=NAMES[k].split(" ")[0], color=niche_color(k), mask=m_all == k, values=vals_, labels=labs_,
                       strip=dict(values=V[:, a, ordc].mean(0), modality=[mods[j] for j in ordc], member=member[a, ordc],
                                  ticks=[(names[j], mods[j]) in picked for j in ordc])))
niche_icons(xicons, "niche_signature/icons_2d_expanded", list(SLOTS), source_data=pd.DataFrame(xsrc),
            grid=(1, 4), icon_w=3.3, vmax=VMAX2, colorbar=False)
