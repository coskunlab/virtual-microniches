"""Clozapine series niche barcodes, same definition as Fig. 2 (vimet.eval.barcode).

    python figures/niche_signature_clozapine.py

Niches = the clozapine niches of the niches_condition run used for Fig. 2 (analysed niches only, names as
Supplementary Fig. 18). Barcode members: q < 0.05 in all three brains (Vehicle, Low dose, High dose), same sign.
Outputs (outputs/figures/niche_signature_clozapine/):
  signature_members.csv   every niche x channel: mean, per-brain value and q, member flag
  icons_grid              barcode icons, rows = brains, columns = niches (Fig. 4 / supplement)
  pairs_heldout           paired strips, measured over virtual, every held-out brain (Fig. 3, with the triomic rows)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vimet.data import load_sample
from vimet.eval.barcode import members, niche_scores, standardise
from vimet.utils.config import paths
from vimet.viz.images import excluded_niches, niche_names_for
from vimet.viz.plots import barcode_pairs, niche_icons
from vimet.viz.style import molecule_label, niche_color, sample_label, use_style

use_style()
R = paths()["outputs"] / "runs"
RUN = R / "niches_condition/20261111_194305_centred"
MAPS = R / "niches_predicted/20261116_141656_maps_clozapine"
DS, BRAINS = "mouse_brain_clozapine", ["dose0", "dose_low", "dose_high"]
N_SHIFT, VMAX = 200, 1.75
OUT = paths()["outputs"] / "figures" / "niche_signature_clozapine"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

L = np.load(RUN / f"labels_{DS}.npz")
excl = excluded_niches(RUN, DS)
NAMES = niche_names_for(RUN, DS)
vals, qs, chans = {}, {}, None
def _stats():
    vals, qs, chans = {}, {}, None
    rng = np.random.default_rng(0)
    for sid in BRAINS:
        s = load_sample(DS, sid)
        ch = s.channels.reset_index(drop=True)
        chans = ch if chans is None else chans
        rc = L[f"rc_{sid}"]; shape = tuple(L[f"shape_{sid}"])
        lab = np.asarray(L[f"L_{sid}"]).copy(); lab[np.isin(lab, list(excl))] = -1
        X = np.asarray(s.msi, np.float32)[:, rc[:, 0], rc[:, 1]].T
        Z = standardise(X, ch.modality)
        ks = sorted(set(lab[lab >= 0].tolist()))
        obs, q = niche_scores(Z, lab, rc, shape, ks, N_SHIFT, rng)
        vals[sid] = pd.DataFrame(obs, index=ks, columns=ch.name)
        qs[sid] = pd.DataFrame(q, index=ks, columns=ch.name)
        print(sid, "done", flush=True)
    return vals, qs, chans


import vimet.eval.barcode as _bc
from vimet.utils.cache import memo, local
vals, qs, chans = memo(Path(__file__).stem + '_stats', [RUN / f'labels_{DS}.npz', BRAINS, N_SHIFT, _bc, sorted(excl)], _stats)

ks = sorted(set.intersection(*[set(v.index) for v in vals.values()]))
V = np.stack([vals[b].loc[ks].to_numpy() for b in BRAINS])
Q = np.stack([qs[b].loc[ks].to_numpy() for b in BRAINS])
member = members(V, Q)
names, mods = list(chans.name), list(chans.modality)
T = pd.DataFrame([dict(niche=NAMES[k], cluster=k, channel=c, modality=mods[j], mean_z=V[:, a, j].mean(), member=bool(member[a, j]),
                       **{f"z_{b}": V[i, a, j] for i, b in enumerate(BRAINS)}, **{f"q_{b}": Q[i, a, j] for i, b in enumerate(BRAINS)})
                  for a, k in enumerate(ks) for j, c in enumerate(names)])
T.to_csv(OUT / "signature_members.csv", index=False)
# reproducibility of the full profile between brains (as Fig. 2d), descriptive; benchmark for the virtual barcodes
rep = [dict(niche=NAMES[k], pair=f"{sample_label(BRAINS[i])} vs {sample_label(BRAINS[j])}",
            rho=spearmanr(V[i, a], V[j, a], nan_policy="omit")[0])
       for a, k in enumerate(ks) for i in range(len(BRAINS)) for j in range(i + 1, len(BRAINS))]
pd.DataFrame(rep).to_csv(OUT / "signature_repro.csv", index=False)
print("between brains:", pd.DataFrame(rep).rho.describe().round(3).to_dict())
print(T.groupby(["niche", "modality"]).member.sum().unstack().to_string())

# icon features: 2 lipids + 1 protein members with the largest |mean| (no transcripts in this series)
SLOTS = [("lipid", 2), ("protein", 1)]
key = {}
for k in ks:
    t = T[(T.cluster == k) & T.member].copy(); t["a"] = t.mean_z.abs()
    key[k] = [(m, c) for m, n in SLOTS for c in list(t[t.modality == m].sort_values("a", ascending=False).channel[:n])
              + [None] * (n - len(t[t.modality == m].head(n)))]


def short(c):
    if c is None:
        return None
    n = c.split(" [")[0].split(" (")[0]
    return molecule_label(n, DS).replace(" (m/z", "\n(m/z")


ordc = [j for m in ("lipid", "protein") for j, mm in enumerate(mods) if mm == m]
# reported dose changes (Fig. 4; niche_specific run on the same niche maps):
# niche-specific changes, marked on the dose row where |change vs vehicle| >= 0.3 SD
NS = pd.read_csv(R / "niche_specific/20261208_225240_one_rule_centred/tables/niche_specific.csv")
NS = NS[(NS.dataset == DS) & NS.niche_specific]
NS["channel"] = NS.readout.str.replace(r" \((protein|lipid|transcript)\)$", "", regex=True)
CHG = {(int(r.niche), r.channel, b) for r in NS.itertuples() for b, col in (("dose_low", "diff_dose_low"), ("dose_high", "diff_dose_high"))
       if abs(getattr(r, col)) >= 0.3}
print("marked changes:", sorted(CHG))
icons, src = [], []
for i, b in enumerate(BRAINS):
    rc_b = L[f"rc_{b}"]; sh_b = tuple(L[f"shape_{b}"])
    lab_b = np.asarray(L[f"L_{b}"]).copy(); lab_b[np.isin(lab_b, list(excl))] = -1
    mb = -np.ones(sh_b, int); mb[rc_b[:, 0], rc_b[:, 1]] = lab_b
    yy, xx = np.where(mb >= -0); mb = mb[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    for a, k in enumerate(ks):
        icons.append(dict(number=NAMES[k].split(" ")[0] if i == 0 else "", color=niche_color(k), mask=mb == k,
                          values=[None if c is None else float(V[i, a, names.index(c)]) for _, c in key[k]],
                          labels=[short(c) for _, c in key[k]] if i == len(BRAINS) - 1 else [None] * len(key[k]),
                          glyphs=i == 0, strip=dict(values=V[i, a, ordc], modality=[mods[j] for j in ordc], member=member[a, ordc],
                                                      marks=[(k, names[j], b) in CHG for j in ordc],
                                                      ticks=[names[j] in {c for _, c in key[k]} for j in ordc])))
        src += [dict(niche=NAMES[k], brain=sample_label(b), channel=names[j], modality=mods[j], value=V[i, a, j],
                     member=bool(member[a, j])) for j in ordc]
niche_icons(icons, "niche_signature_clozapine/icons_grid", SLOTS, source_data=pd.DataFrame(src),
            grid=(len(BRAINS), len(ks)), row_labels=[sample_label(b) for b in BRAINS], vmax=VMAX, colorbar=False,
            mod_colors=False)                                            # niche colours here include orange / purple
# Fig. 4h: compact and wide, only niches with a marked dose change, one row: niche x dose; protein tile =
# the niche-specific protein with the largest change; full grid above -> Supp. Fig. 18e
kc = [a_ for a_, k in enumerate(ks) if any(c[0] == k for c in CHG) and k not in excl]
kc = [max(kc, key=lambda a_: sum(c[0] == ks[a_] for c in CHG))]   # square slot: niche with most changes
DOSES = [0, len(BRAINS) - 1]                                       # vehicle and high dose; all doses in Supp. Fig. 18e
sub, ssrc = [], []
for a_ in kc:
    k = ks[a_]
    ns_k = NS[NS.niche == k].assign(m=lambda d: d[["diff_dose_low", "diff_dose_high"]].abs().max(1)).sort_values("m", ascending=False)
    prot = ns_k.channel.iloc[0]
    lips = [c for m, c in key[k] if m == "lipid"]
    chs = lips + [prot]
    for i, b in [(i_, BRAINS[i_]) for i_ in DOSES]:
        c = dict(icons[i * len(ks) + a_])
        c["values"] = [None if x is None else float(V[i, a_, names.index(x)]) for x in chs]
        c["labels"] = [None if x is None else (short(x) if "m/z" in short(x) else short(x).split("/")[0]) for x in chs]                      # names under every icon: side by side
        c["number"] = NAMES[k].split(" ")[0] if i == 0 else ""
        c["glyphs"] = True                                                   # same height in one row
        c["strip"] = dict(c["strip"]); c["strip"]["ticks"] = [names[j_] in set(chs) for j_ in ordc]
        sub.append(c)
        ssrc += [dict(niche=NAMES[k], brain=sample_label(b), channel=x, value=float(V[i, a_, names.index(x)])) for x in chs if x]
niche_icons(sub, "niche_signature_clozapine/icons_changed", SLOTS, source_data=pd.DataFrame(ssrc),
            grid=(1, len(sub)), col_labels=[sample_label(BRAINS[i_]) for _ in kc for i_ in DOSES], vmax=VMAX, colorbar=False,
            mod_colors=False)

# paired strips, measured over virtual, every held-out brain (Fig. 3)
memb_set = {(r.cluster, r.channel, r.modality) for r in T[T.member].itertuples()}
pc, ps = [], []
for sid in BRAINS:
    z = np.load(local(MAPS / "preds" / f"maps__{DS}__{sid}__s0.npz"))
    nm = [(str(n), str(m)) for n, m in zip(z["names"], z["modality"])]
    lab = np.asarray(L[f"L_{sid}"]).copy(); lab[np.isin(lab, list(excl))] = -1
    assert (L[f"rc_{sid}"] == z["rc"]).all()
    _rc = L[f"rc_{sid}"]; _mb = -np.ones(tuple(L[f"shape_{sid}"]), int); _mb[_rc[:, 0], _rc[:, 1]] = lab   # silhouettes
    ordm = [j for m in ("lipid", "protein", "transcript") for j, (_, mm) in enumerate(nm) if mm == m]
    Zs = {key_: (lambda X: (X - X.mean(0)) / (X.std(0) + 1e-9))(z[key_].astype(np.float32)) for key_ in ("measured", "model")}
    for k in ks:
        a_ = Zs["measured"][lab == k].mean(0); b_ = Zs["model"][lab == k].mean(0)
        full = [(c, m) for o in ("lipid", "protein", "transcript") for c, m in zip(names, mods) if m == o]  # key order
        pos = [nm.index(c) if c in nm else None for c in full]                                     # guide channels: blank
        pc.append(dict(number=NAMES[k].split(" ")[0], color=niche_color(k),
                       a=np.array([np.nan if j is None else a_[j] for j in pos]), b=np.array([np.nan if j is None else b_[j] for j in pos]),
                       modality=[m for _, m in full], member=[(k, c, m) in memb_set for c, m in full],
                       rho=spearmanr(a_, b_)[0], mask=_mb == k, ticks=[c in {x for _, x in key[k]} for c, m in full]))
        ps += [dict(held_out=sample_label(sid), niche=NAMES[k], channel=nm[j][0], modality=nm[j][1],
                    measured=float(a_[j]), virtual=float(b_[j])) for j in ordm]
pd.DataFrame([dict(held_out=sample_label(BRAINS[i // len(ks)]), niche=c["number"], rho=c["rho"]) for i, c in enumerate(pc)]).to_csv(
    OUT / "pairs_heldout_rho.csv", index=False)                       # rho on the strips, measured vs virtual barcode
barcode_pairs(pc, "niche_signature_clozapine/pairs_heldout", len(BRAINS), len(ks),
              row_labels=[sample_label(b) for b in BRAINS], vmax=VMAX, source_data=pd.DataFrame(ps), mod_colors=True)
for ib, b_ in enumerate(BRAINS):                                         # Supp. Fig. 20c-e: one block per dose
    barcode_pairs(pc[ib * len(ks):(ib + 1) * len(ks)], f"niche_signature_clozapine/pairs_heldout_{b_}", 3, 2, vmax=VMAX,
                  source_data=pd.DataFrame(ps)[lambda d: d.iloc[:, 0] == sample_label(b_)], mod_colors=True, strip_w=2.2,
                  fs=11, key=True, col_labels=[sample_label(b_), ""])
iv = BRAINS.index("dose0")                                                  # Fig. 3g, second row: vehicle, larger text
barcode_pairs(pc[iv * len(ks):(iv + 1) * len(ks)], "niche_signature_clozapine/pairs_heldout_vehicle", 3, 2,
              row_labels=None, vmax=VMAX, source_data=pd.DataFrame(ps)[lambda d: d.iloc[:, 0] == sample_label("dose0")],
              mod_colors=True, strip_w=2.2, fs=11, key=True)                   # modality colours as the triomic row
print(pd.DataFrame([dict(brain=r // len(ks), niche=c["number"], rho=round(c["rho"], 3)) for r, c in enumerate(pc)]).to_string())

# ---- Supp.: expanded icons, mean over the three brains, 4 lipid / 2 protein members; triangles = any dose ----
XSLOTS = [("lipid", 4), ("protein", 2)]
mall = -np.ones(tuple(L[f"shape_{BRAINS[0]}"]), int); _rc = L[f"rc_{BRAINS[0]}"]
_lb = np.asarray(L[f"L_{BRAINS[0]}"]).copy(); _lb[np.isin(_lb, list(excl))] = -1; mall[_rc[:, 0], _rc[:, 1]] = _lb
yy, xx = np.where(mall >= 0); mall = mall[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
xicons, xsrc = [], []
for a, k in enumerate(ks):
    t = T[(T.cluster == k) & T.member].copy(); t["a"] = t.mean_z.abs()
    kk = [c for m, n in XSLOTS for c in list(t[t.modality == m].sort_values("a", ascending=False).channel[:n])
          + [None] * (n - min(n, int((t.modality == m).sum())))]
    xicons.append(dict(number=NAMES[k].split(" ")[0], color=niche_color(k), mask=mall == k,
                       values=[None if c is None else float(V[:, a, names.index(c)].mean()) for c in kk],
                       labels=[short(c) for c in kk],
                       strip=dict(values=V[:, a, ordc].mean(0), modality=[mods[j] for j in ordc], member=member[a, ordc],
                                  marks=[any((k, names[j], b) in CHG for b in BRAINS) for j in ordc],
                                  ticks=[names[j] in set(kk) for j in ordc])))
    xsrc += [dict(niche=NAMES[k], channel=c, value=float(V[:, a, names.index(c)].mean())) for c in kk if c]
niche_icons(xicons, "niche_signature_clozapine/icons_expanded", XSLOTS, source_data=pd.DataFrame(xsrc),
            grid=(1, len(xicons)), icon_w=2.6, vmax=VMAX, colorbar=False, mod_colors=False)
