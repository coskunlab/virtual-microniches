"""Mass spectrometry images behind the 2D niche results: marker lipids per niche and the reported proteins.

    python figures/niches_msi_maps.py [--run outputs/runs/niches_condition/<run>]   (default: latest *_centred)

Panels (outputs/figures/niches_msi_maps/):
  lipids_<dataset>_<sample>   one marker lipid per niche, one brain (main figure: the reference brain)
  lipids_<dataset>            the same markers in every brain (rows = niches, columns = brains; supplement)
  proteins_<dataset>_top      three reported protein changes, every brain (main figure): one per group (tissue-wide,
                              each niche) with a change >= 0.3 SD, the most spatially coherent of that group's changes
                              >= 0.3 SD (neighbour correlation, mean over brains), filled up by strength. Protein
                              images are shown smoothed (Gaussian, sigma 1 lipid pixel, inside the tissue only)
  proteins_<dataset>          every reported protein change, every brain (supplement)
Cache: data/processed/<dataset>/msi_maps_cache.npz holds the standardised values, pixel positions and niche labels;
it is reused while it was made from the same niches_condition run (delete it to force a reload of the raw data).
Values are those the analysis used: lipids lipid-TIC + log1p, proteins / transcripts log1p only, z-scored per
channel over all brains of the series, so one colour scale per row is comparable across brains.
Selection rules (fixed, display only; nothing here is a new test):
  marker lipid of niche k = highest (mean z in k - mean z outside k), pooled over brains, each lipid used once;
  proteins = all tissue-wide and niche-specific changes passing the reporting rule (18_niche_specific), ranked by
  mean |change| over the disease brains (AD) or |change| at high dose (clozapine). The relevant niche is outlined.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import textwrap

import numpy as np
import pandas as pd

from vimet.viz.style import molecule_label
from vimet.viz.style import SAMPLE_LABELS
from vimet.data import load_sample
from vimet.eval.baselines import normalize
from vimet.eval.data import msi_matrix
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.images import niche_anatomy, niche_numbers
from vimet.viz.style import use_style

ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((paths()["outputs"] / "runs" / "niches_condition").glob("*_centred"))[-1]
srun = sorted((paths()["outputs"] / "runs" / "niche_specific").glob("*_centred"))[-1]
cfg = load_yaml(run / "config.yaml")
prof = pd.read_csv(run / "tables/niche_profile.csv")
spec = pd.read_csv(srun / "tables/niche_specific.csv")
_shown = [n in niche_numbers(run, d) for d, n in zip(spec.dataset, spec.niche)]            # niches hidden on figures are analysed, not drawn
print("reported changes in niches not drawn:", spec[spec.niche_specific & ~np.array(_shown)][["dataset", "niche", "readout"]].to_dict("records"))
spec = spec[_shown]
wide = pd.read_csv(srun / "tables/tissue_wide.csv")
use_style()
N_TOP = 3
MIN_GROUP_SD = 0.3
CB = "Intensity (SD)"
LO, HI = 10, 99.5                  # colour range: percentiles over all brains of the series (low dropout pixels clip)
SAMPLE = SAMPLE_LABELS
from vimet.viz.style import PROTEIN_LABELS as PROTEIN


def img(vals, rc, shape):
    a = np.full(shape, np.nan)
    a[rc[:, 0], rc[:, 1]] = vals
    return a


SMOOTH_PX = 1.0                    # protein display: Gaussian sigma in lipid pixels (20 um), tissue-normalised


def smooth(a):
    """Gaussian smoothing inside the tissue only (normalised convolution: no bleed from background)."""
    from scipy.ndimage import gaussian_filter
    m = np.isfinite(a)
    num = gaussian_filter(np.where(m, a, 0.0), SMOOTH_PX)
    den = gaussian_filter(m.astype(float), SMOOTH_PX)
    return np.where(m, num / np.maximum(den, 1e-6), np.nan)


def coherence(a):
    """Spatial coherence of an image: correlation between each pixel and the mean of its 4 neighbours (raw values)."""
    nb = np.nanmean(np.stack([np.roll(a, 1, 0), np.roll(a, -1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)]), 0)
    m = np.isfinite(a) & np.isfinite(nb)
    return float(np.corrcoef(a[m], nb[m])[0, 1])


for ds, dc in cfg["datasets"].items():
    L = np.load(run / f"labels_{ds}.npz")
    sids = dc["samples"]
    ref = dc["reference"]
    order = [s for s in sids if dc["group"][s] == ref] + [s for s in sids if dc["group"][s] != ref]
    cache = paths()["data_processed"] / ds / "msi_maps_cache.npz"   # derived values, not raw data
    S = {}
    if cache.exists() and str(np.load(cache, allow_pickle=True)["run"]) == run.name:
        C = np.load(cache, allow_pickle=True)
        for sid in sids:
            S[sid] = {k: C[f"{sid}__{k}"] for k in ("lip", "pro", "rc", "shape", "L")}
            S[sid]["shape"] = tuple(S[sid]["shape"])
            S[sid]["um"] = float(C[f"{sid}__um"])
            S[sid]["lip_names"], S[sid]["pro_names"] = list(C["lip_names"]), list(C["pro_names"])
        print(ds, "values from cache", cache)
    else:
        for sid in sids:
            s = load_sample(ds, sid)
            M = msi_matrix(s)
            assert len(M.rc) == len(L[f"rc_{sid}"]) and (M.rc == L[f"rc_{sid}"]).all(), "pixel order differs from run"
            ch = M.channels
            il = ch.index[ch.modality == cfg["input_modality"]].to_numpy()
            io = ch.index[(ch.modality != cfg["input_modality"]) & ~ch.name.isin(cfg["exclude_targets"])].to_numpy()
            xi, xo, _ = normalize(M.X[:, il], M.X[:, io])
            if cfg.get("readout_scaling") == "none":                # one rule
                xo = np.log1p(M.X[:, io])
            S[sid] = dict(lip=xi, pro=xo, rc=M.rc, shape=M.shape, L=L[f"L_{sid}"], um=s.cfg["msi"]["um_per_px"],
                          lip_names=ch.name.iloc[il].tolist(),
                          pro_names=[f"{n} ({m})" for n, m in zip(ch.name.iloc[io], ch.modality.iloc[io])])
        for key in ("lip", "pro"):                                    # z per channel over all brains of the series
            allx = np.concatenate([S[s][key] for s in sids])
            mu, sd = allx.mean(0), allx.std(0) + 1e-9
            for s in sids:
                S[s][key] = ((S[s][key] - mu) / sd).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, run=run.name, lip_names=np.array(S[sids[0]]["lip_names"], object),
                            pro_names=np.array(S[sids[0]]["pro_names"], object),
                            **{f"{sid}__{k}": np.asarray(S[sid][k]) for sid in sids
                               for k in ("lip", "pro", "rc", "shape", "L", "um")})
        print(ds, "values cached to", cache)
    lip_names, pro_names = S[sids[0]]["lip_names"], S[sids[0]]["pro_names"]
    bad = set(prof[(prof.dataset == ds) & (prof.no_readout | ~prof.comparable)].niche)
    Lall = np.concatenate([S[s]["L"] for s in sids])
    Zl = np.concatenate([S[s]["lip"] for s in sids])

    NN = niche_numbers(run, ds)                                     # display numbers
    AN = {k: v[0].lower() + v[1:] for k, v in niche_anatomy(ds).items()}
    # ---- marker lipids: one per shown niche, each lipid used once ----
    niches = [k for k in sorted(np.unique(Lall)) if k not in bad and k in NN]
    enr = np.array([Zl[Lall == k].mean(0) - Zl[Lall != k].mean(0) for k in niches])
    used, markers = set(), []
    for i in np.argsort(-enr.max(1)):                                 # strongest niche picks first
        j = next(j for j in np.argsort(-enr[i]) if j not in used)
        used.add(j)
        markers.append((niches[i], j, float(enr[i, j])))
    markers.sort()
    src = pd.DataFrame([dict(niche=k, lipid=lip_names[j], enrichment_sd=e) for k, j, e in markers])

    def lipid_panel(sid, k, j, title):
        v = S[sid]["lip"][:, j]
        pool = np.concatenate([S[s]["lip"][:, j] for s in sids])
        return dict(image=img(v, S[sid]["rc"], S[sid]["shape"]), kind="msi", um_per_px=S[sid]["um"], title=title,
                    vmin=float(np.percentile(pool, LO)), vmax=float(np.percentile(pool, HI)), cbar_label=CB,
                    name=f"{sid}_niche{k}_{lip_names[j]}")

    one = [lipid_panel(ref_sid, k, j, f"Niche {NN[k]}: {molecule_label(lip_names[j], ds)}") for ref_sid in order[:1] for k, j, _ in markers]
    for p in one:
        p["cbar"] = True
    plots.spatial_panels(one, f"niches_msi_maps/lipids_{ds}_{order[0]}", ncols=min(len(one), 4), panel_size=3.2,
                         source_data=src)
    grid = [lipid_panel(sid, k, j, f"Niche {NN[k]}: {molecule_label(lip_names[j], ds)}, {SAMPLE.get(sid, sid)}") for k, j, _ in markers for sid in order]
    plots.spatial_panels(grid, f"niches_msi_maps/lipids_{ds}", ncols=len(order), panel_size=3.2, source_data=src)

    # ---- reported proteins ----
    others = [s for s in order if s != order[0]]
    sp = spec[(spec.dataset == ds) & spec.niche_specific].copy()
    sp["score"] = (sp[[f"resid_{x}" for x in others]].abs().mean(axis=1) if ds.endswith("ad_triomic")
                   else sp[f"resid_{others[-1]}"].abs())
    sp["kind"] = "niche-specific"
    wd = wide[(wide.dataset == ds) & wide.tissue_wide].copy()
    wd["score"] = (wd[[f"wide_{x}" for x in others]].abs().mean(axis=1) if ds.endswith("ad_triomic")
                   else wd[f"wide_{others[-1]}"].abs())
    wd["kind"], wd["niche"] = "tissue-wide", -1
    rep = pd.concat([sp[["niche", "readout", "score", "kind"]], wd[["niche", "readout", "score", "kind"]]])
    rep = rep[rep.readout.str.endswith("(protein)")].sort_values("score", ascending=False).reset_index(drop=True)
    # main panel: the strongest change of each group (tissue-wide, each niche), then the next strongest overall
    # within each group, among changes >= 0.3 SD, the one with the most spatially coherent images (mean over brains)
    rep["coherence"] = [np.mean([coherence(img(S[s]["pro"][:, pro_names.index(r)], S[s]["rc"], S[s]["shape"]))
                                 for s in sids]) for r in rep.readout]
    strong = rep[rep.score >= MIN_GROUP_SD]
    lead = strong.sort_values(["score"], ascending=False).drop_duplicates("niche")      # group order: strongest first
    pick = strong.sort_values("coherence", ascending=False).drop_duplicates("niche").set_index("niche")
    top = pick.loc[lead.niche].reset_index().head(N_TOP)
    top.index = [rep.index[(rep.niche == n) & (rep.readout == r)][0] for n, r in zip(top.niche, top.readout)]
    top = pd.concat([top, rep.drop(top.index).drop_duplicates("readout")]).drop_duplicates("readout").head(N_TOP)

    def protein_rows(r):
        out = []
        for _, x in r.iterrows():
            j = pro_names.index(x.readout)
            sm = {s: smooth(img(S[s]["pro"][:, j], S[s]["rc"], S[s]["shape"])) for s in sids}
            pool = np.concatenate([v[np.isfinite(v)] for v in sm.values()])
            nm = x.readout.replace(" (protein)", "")
            nm = PROTEIN.get(nm, nm)
            where = f"niche {NN[int(x.niche)]}" if x.niche >= 0 else "tissue-wide"
            shown = AN.get(int(x.niche), where) if x.niche >= 0 else where       # niche name in titles
            for sid in order:
                p = dict(image=sm[sid], kind="msi",
                         um_per_px=S[sid]["um"], title=None,
                         vmin=float(np.percentile(pool, LO)), vmax=float(np.percentile(pool, HI)), cbar_label=CB,
                         name=f"{sid}_{nm}_{where}")
                if x.niche >= 0:                                      # outline the niche the change refers to
                    lab = img(np.where(S[sid]["L"] == x.niche, x.niche, -1), S[sid]["rc"], S[sid]["shape"])
                    p["boundaries"] = np.nan_to_num(lab, nan=-1).astype(int)
                    p["boundary_px"] = 1.0
                    p["legend_inside"] = True
                    p["niche_names"] = {int(x.niche): f"Niche {NN[int(x.niche)]}"}
                out.append(p)
        return out

    rs = rep.reset_index(drop=True)
    top = top.reset_index(drop=True)
    def row_names(r):                                                  # protein, then where (wrapped)
        out = []
        for _, x in r.iterrows():
            nm = x.readout.replace(" (protein)", ""); nm = PROTEIN.get(nm, nm)
            w = AN.get(int(x.niche), f"niche {NN.get(int(x.niche), '')}") if x.niche >= 0 else "tissue-wide"
            out.append(nm + "\n" + textwrap.fill(w, 16))
        return out
    cols = [SAMPLE.get(s, s) for s in order]
    # main figure: the tissue-wide row and the row of the niche with the most niche-specific changes (Fig. 4c)
    if ds == "mouse_brain_ad_triomic":                     # Fig. 4b only; clozapine (Supp. Fig. 15c) keeps all rows
        nmain = rep[rep.niche >= 0].niche.value_counts().idxmax()
        top = pd.concat([top[top.niche < 0].head(1), top[top.niche == nmain].head(1)]).reset_index(drop=True)
    plots.spatial_panels(protein_rows(top), f"niches_msi_maps/proteins_{ds}_top", ncols=len(order),
                         panel_size=3.2, source_data=top, row_labels=row_names(top), col_labels=cols)
    plots.spatial_panels(protein_rows(rs), f"niches_msi_maps/proteins_{ds}", ncols=len(order), panel_size=3.2,
                         source_data=rs, row_labels=row_names(rs), col_labels=cols)
    print(ds, "markers:", src.to_dict("records"))
    print(ds, "main proteins:", top[["niche", "readout", "score"]].to_dict("records"))
