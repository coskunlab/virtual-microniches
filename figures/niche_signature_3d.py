"""3D niche barcodes from measured and virtual sections (Figs. 5 and 6). Descriptive, no test.

    python figures/niche_signature_3d.py

Stacks = the Fig. 6 one-in-four runs (seed 0); niches numbered and named as Fig. 6 (stack_niches); barcode members
= the 3D members of niche_identity_3d (circular shifts of every section + same sign in the interleaved halves).
Values: ions standardised over the measured pixels of the whole stack (as niche_identity_3d); virtual values use the
same mean and SD. Outputs (outputs/figures/niche_signature_3d/):
  pairs_filled   Fig. 5: per volume and niche of the fully measured stack, the barcode over the filled sections only,
                 measured (withheld) over virtual (model prediction); rho = Spearman between the two
  icons_<ds>     Fig. 6: icons, rows = fully measured stack / sparse virtual stack (one in four measured, rest filled by
                 the model; niches clustered on that stack and matched as Fig. 6), columns = niches
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.config import paths
from vimet.viz.images import stack_niches
from vimet.viz.plots import barcode_pairs, niche_icons
from vimet.viz.style import label, niche_color, use_style

use_style()
R = paths()["outputs"] / "runs"
HA = R / "half_acquisition_3d"
RUNS = {"human_livermet_desi3d": "20261114_235804_livermet_desi3d_every4",
        "human_crc_desi3d": "20261115_000338_crc_desi3d_every4"}
DSN = {d: label(d) for d in ("human_livermet_desi3d", "human_crc_desi3d")}   # names from vimet.viz.style
ANN = pd.read_csv(R / "annotate_mz/20261111_194150_full/tables/annotations.csv")
PIX = pd.read_csv(R / "niches_he/20261112_141812_full/tables/pixels.csv")
ANNOT = {"human_livermet_desi3d": "Tumour", "human_crc_desi3d": "Stroma"}
MEM = pd.read_csv(paths()["outputs"] / "figures/niche_identity_3d/signature_members_3d.csv")
OUT = paths()["outputs"] / "figures" / "niche_signature_3d"
OUT.mkdir(parents=True, exist_ok=True)
VMAX = 1.75


def ion_label(ds, ch):                                               # as niche_identity_3d
    a = ANN[(ANN.dataset == ds) & (ANN.channel == ch)]
    if len(a) and bool(a.top_plausible.iloc[0]) and isinstance(a.top.iloc[0], str):
        return f"{a.top.iloc[0].split(' [')[0]} (m/z {a.mz.iloc[0]:.2f})"
    return f"m/z {float(ch.split()[-1]):.2f}"


pairs, psrc, rows_rho = [], [], []
ONE, ONESRC = {}, []
for ds, run in RUNS.items():
    V = np.load(HA / run / "volumes" / f"{ds}_s0.npz")
    H = HeldOut3D(ds)
    masks = [H.data[i][1] for i in range(H.n)]
    SN = stack_niches(V, masks, ds)
    Lf, Lm, num = SN["full"], SN["model"], SN["number"]
    names = [ion_label(ds, c) for c in H.vol.sections[0].channels.name]
    Ys = [H.truth(i) for i in range(H.n)]
    Yall = np.concatenate(Ys); mu, sd = Yall.mean(0), Yall.std(0) + 1e-6
    filled = set(int(i) for i in V["filled"])
    Zm = [(y - mu) / sd for y in Ys]                                    # measured, every section
    Zv = [((V[f"pred_{i}"].astype(np.float32) - mu) / sd) if i in filled else Zm[i] for i in range(H.n)]   # sparse virtual stack
    mem = MEM[MEM.dataset == ds]
    ids = sorted({int(k) for k in mem.cluster.unique()}, key=lambda k: num[k])
    memb = {(int(r.cluster), r.ion) for r in mem[mem.member].itertuples()}

    # Fig. 5: filled sections only, inside the fully measured niches
    Lfil = np.concatenate([Lf[i] for i in sorted(filled)])
    Mfil = np.concatenate([Zm[i] for i in sorted(filled)]); Pfil = np.concatenate([Zv[i] for i in sorted(filled)])
    for k in ids:
        a_, b_ = Mfil[Lfil == k].mean(0), Pfil[Lfil == k].mean(0)
        r = spearmanr(a_, b_)[0]
        top_ = [c for c in mem[(mem.cluster == k) & mem.member].assign(a=lambda d: d.mean_z.abs())
                .sort_values("a", ascending=False).ion if not c.startswith("m/z")][:3]          # the Fig. 6d tiles
        sb_ = int(np.argmax([(l == k).sum() for l in Lf]))
        g_ = -np.ones(masks[sb_].shape, int); g_[masks[sb_]] = Lf[sb_]
        pairs.append(dict(number=num[k], color=niche_color(k), a=a_, b=b_, modality=["ion"] * len(names),
                          member=[(k, n) in memb for n in names], rho=r, mask=g_ == k, ticks=[n in top_ for n in names]))
        rows_rho.append(dict(dataset=DSN[ds], niche=num[k], rho=r))
        psrc += [dict(dataset=DSN[ds], niche=num[k], ion=n, measured=float(a_[j]), virtual=float(b_[j])) for j, n in enumerate(names)]

    # Fig. 6: icons, fully measured vs sparse virtual stack
    mid = len(masks) // 2
    Lmc = np.concatenate(Lm)
    shown = [k for k in ids if (Lmc == k).any()]                       # niches found in both stacks
    print(ds, "not in sparse stack:", [num[k] for k in ids if k not in shown])
    icons, src = [], []
    px = PIX[PIX.dataset == ds]; SH0 = {}

    def share(lab_, k):                                                # mean annotated fraction of the niche's pixels (as niche_identity_3d)
        v = []
        for i in range(H.n):
            p = px[px.section == H.vol.sections[i].sample_id]
            g = -np.ones(masks[i].shape, int); g[masks[i]] = lab_[i]
            r_, c_ = p.r.to_numpy(), p.c.to_numpy(); ok = (r_ < g.shape[0]) & (c_ < g.shape[1])
            v.append(p.annotation.to_numpy()[ok][g[r_[ok], c_[ok]] == k])
        v = np.concatenate(v); return float(v.mean()) if len(v) else np.nan
    for ri, (lab_, Zs, rl) in enumerate(((Lf, Zm, "Fully measured"), (Lm, Zv, "One in four measured"))):
        L_ = np.concatenate(lab_); Z_ = np.concatenate(Zs)
        for k in shown:
            vk = Z_[L_ == k].mean(0) if (L_ == k).any() else np.full(len(names), np.nan)
            top = mem[(mem.cluster == k) & mem.member].assign(a=lambda d: d.mean_z.abs()).sort_values("a", ascending=False).ion
            top = [c for c in top if not c.startswith("m/z")][:3]                 # named ions only on tiles
            top += [None] * (3 - len(top))
            sh_k = share(lab_, k)
            if ri == 0:
                SH0[k] = sh_k
            sb = int(np.argmax([(l == k).sum() for l in Lf]))                  # section where the niche is largest (measured stack)
            g = -np.ones(masks[sb].shape, int); g[masks[sb]] = lab_[sb]
            yy, xx = np.where(masks[sb]); g = g[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
            icons.append(dict(number=SN["names"][k] if ri == 0 else "", color=niche_color(k), mask=g == k,
                              values=[None if (c is None or np.isnan(vk[names.index(c)])) else float(vk[names.index(c)]) for c in top] + [sh_k],
                              labels=([None if c is None else c.replace(" (m/z", "\n(m/z") for c in top] if ri == 1 else [None] * 3) + ([None] if ri == 0 else [f"{ANNOT[ds]} {SH0[k]:.2f} / {sh_k:.2f}"]),
                              glyphs=ri == 0,
                              strip=dict(values=vk, modality=["ion"] * len(names), member=[(k, n) in memb for n in names],
                                         ticks=[n in top for n in names], absent_text="Not found in this stack")))
            src += [dict(stack=rl, niche=num[k], ion=n, value=float(vk[j])) for j, n in enumerate(names)]
    niche_icons(icons, f"niche_signature_3d/icons_rows_{ds}", [("ion", 3), ("he", 1)], source_data=pd.DataFrame(src),
                grid=(2, len(shown)), row_labels=["Fully measured", "One in four"], vmax=VMAX, colorbar=True,
                mod_colors=False)                                          # Supp. Fig. 23h, i
    one = []                                                           # Fig. 6d: one-in-four row only, full labels, names on top
    for a_, c in enumerate(icons[len(shown):]):
        c = dict(c, number=icons[a_]["number"], glyphs=True)
        c["labels"] = list(c["labels"][:3]) + [c["labels"][3].split(" / ")[0].rsplit(" ", 1)[0] + f" {c['values'][3]:.2f}"]
        one.append(c)
    ONE[ds] = one                                                      # Fig. 6d: both datasets in one file, below
    ONESRC.append(pd.DataFrame(src)[lambda d: d["stack"] == "One in four measured"].assign(dataset=DSN[ds]))
    print(ds, "niches", [num[k] for k in ids], "filled", len(filled))

nk = max(sum(1 for p in pairs[:i + 1]) for i in range(len(pairs)))
n1 = sum(1 for r in rows_rho if r["dataset"] == DSN["human_livermet_desi3d"])
n2 = len(pairs) - n1
ncol = max(n1, n2)
nc6 = max(len(v) for v in ONE.values())
cells6 = [c for v in ONE.values() for c in v + [dict(number="", color="white", mask=np.zeros((2, 2), bool), values=[None] * 4,
                                                      labels=[None] * 4, glyphs=False)] * (nc6 - len(v))]
niche_icons(cells6, "niche_signature_3d/icons_one_in_four", [("ion", 3), ("he", 1)], source_data=pd.concat(ONESRC),
            grid=(len(ONE), nc6), row_labels=list(DSN[d] for d in ONE), vmax=VMAX, colorbar="right",
            mod_colors=False, shape_h=1.7)                             # one row per dataset, large shapes
L1, L2 = pairs[:n1], pairs[n1:]                                   # two columns (liver, colorectal), niches down
blank = dict(number="", color="white", a=np.full(1, np.nan), b=np.full(1, np.nan), modality=["ion"], member=[False])
cells = [x for i in range(ncol) for x in ((L1[i] if i < n1 else blank), (L2[i] if i < n2 else blank))]
barcode_pairs(cells, "niche_signature_3d/pairs_filled", ncol, 2, col_labels=[DSN["human_livermet_desi3d"], DSN["human_crc_desi3d"]], vmax=VMAX,
              strip_w=2.2, fs=11, source_data=pd.DataFrame(psrc), mod_colors=False)
print(pd.DataFrame(rows_rho).round(3).to_string())
pd.DataFrame(rows_rho).to_csv(OUT / "pairs_filled_rho.csv", index=False)   # rho on the strips
