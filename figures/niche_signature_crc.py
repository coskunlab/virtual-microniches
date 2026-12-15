"""Colorectal cancer MALDI + IMC: lipid niche barcodes with their cell types (Supplementary Fig. 8).

    python figures/niche_signature_crc.py

Niches = the lipid niches of the niche_celltypes run (K = 8, six tissues, three patients). Barcode (vimet.eval.barcode,
same test as the mouse series) per tissue; a lipid is a barcode member of a niche when q < 0.05 with the same sign in
every tissue where the niche has at least 20 pixels, and the niche is present in at least two patients.
Cell types: mean log2 enrichment of each IMC cell-type group in the niche (niche_celltypes run, reported flag as
there). Outputs (outputs/figures/niche_signature_crc/): signature_members.csv, icons (one per niche: shape in the
tissue where the niche is largest, lipid strip, two leading lipids, two most enriched cell types).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from vimet.data import load_sample
from vimet.eval.barcode import niche_scores, standardise
from vimet.utils.config import load_yaml, paths
from vimet.viz.plots import niche_icons
from vimet.viz.style import molecule_label, niche_color, use_style

use_style()
RUN = paths()["outputs"] / "runs/niche_celltypes/20261111_195953_full"
DS, N_SHIFT, VMAX = "human_crc_imc", 200, 1.75
OUT = paths()["outputs"] / "figures" / "niche_signature_crc"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
cfg = load_yaml(ROOT / f"config/datasets/{DS}.yaml")
TISSUES = list(cfg["samples"]); PAT = {t: cfg["samples"][t]["patient"] for t in TISSUES}
L = np.load(RUN / "labels.npz"); K = int(L["K"])

vals, qs, npx, chans = {}, {}, {}, None
for t in TISSUES:
    s = load_sample(DS, t)
    ch = s.channels.reset_index(drop=True)
    keep = np.where(ch.modality == "lipid")[0]                       # lipid niches: barcode over the lipids
    ch = ch.iloc[keep].reset_index(drop=True); chans = ch if chans is None else chans
    rc = L[f"rc_{t}"]; shape = tuple(L[f"shape_{t}"]); lab = np.asarray(L[f"L_{t}"])
    X = np.asarray(s.msi, np.float32)[keep][:, rc[:, 0], rc[:, 1]].T
    Z = standardise(X, ch.modality)
    obs, q = niche_scores(Z, lab, rc, shape, list(range(K)), N_SHIFT, rng)
    vals[t], qs[t] = obs, q
    npx[t] = np.bincount(lab[lab >= 0], minlength=K)
    print(t, "done", flush=True)

V = np.stack([vals[t] for t in TISSUES]); Q = np.stack([qs[t] for t in TISSUES])
present = np.stack([npx[t] >= 20 for t in TISSUES])                  # tissues x niches
names = list(chans.name)
rows, member = [], np.zeros((K, len(names)), bool)
for k in range(K):
    ti = np.where(present[:, k])[0]
    if len({PAT[TISSUES[i]] for i in ti}) < 2:
        continue
    v, qq = V[ti, k], Q[ti, k]
    member[k] = (qq < 0.05).all(0) & (np.sign(v) == np.sign(v[0])).all(0)
    for j, c in enumerate(names):
        rows.append(dict(niche=k + 1, cluster=k, channel=c, modality="lipid", mean_z=float(np.nanmean(v[:, j])),
                         member=bool(member[k, j]), n_tissues=len(ti)))
T = pd.DataFrame(rows)
T.to_csv(OUT / "signature_members.csv", index=False)
print(T.groupby("niche").agg(members=("member", "sum"), tissues=("n_tissues", "first")).to_string())

# cell types: mean log2 enrichment per group (niche_celltypes reported table)
RP = pd.read_csv(RUN / "tables/reported.csv"); RP = RP[RP.level == "group"]
ks = sorted(T.cluster.unique())
icons, src = [], []
for k in ks:
    t = T[(T.cluster == k) & T.member].copy(); t["a"] = t.mean_z.abs()
    lip = list(t.sort_values("a", ascending=False).channel[:2]); lip += [None] * (2 - len(lip))
    ct = RP[(RP.niche == k) & RP.reported]                           # reported cell types only (enriched or depleted)
    ct = ct.reindex(ct.mean_log2.abs().sort_values(ascending=False).index).head(2)
    big = TISSUES[int(np.argmax([npx[x][k] for x in TISSUES]))]
    rc = L[f"rc_{big}"]; sh = tuple(L[f"shape_{big}"]); lab = np.asarray(L[f"L_{big}"])
    m = -np.ones(sh, int); m[rc[:, 0], rc[:, 1]] = lab
    vk = T[T.cluster == k].set_index("channel").mean_z
    icons.append(dict(number=str(k + 1), color=niche_color(k), mask=m == k,
                      values=[None if c is None else float(vk[c]) for c in lip] + [float(x) for x in ct.mean_log2] + [None] * (2 - len(ct)),
                      labels=[None if c is None else molecule_label(c.split(" [")[0], DS).replace(" (m/z", "\n(m/z") for c in lip]
                      + list(ct.type) + [None] * (2 - len(ct)),
                      strip=dict(values=vk.loc[names].to_numpy(), modality=["lipid"] * len(names),
                                 member=T[T.cluster == k].set_index("channel").member.loc[names].to_numpy(),
                                 ticks=[c in lip for c in names])))
    src += [dict(niche=k + 1, kind="lipid", name=c, value=float(vk[c])) for c in lip if c] + \
           [dict(niche=k + 1, kind="cell type", name=r.type, value=float(r.mean_log2), reported=bool(r.reported)) for r in ct.itertuples()]
niche_icons(icons, "niche_signature_crc/icons", [("lipid", 2), ("cells", 2)], source_data=pd.DataFrame(src),
            grid=(1, len(icons)), vmax=VMAX, colorbar=False,
            mod_colors=False)                                            # niche 2 is orange
