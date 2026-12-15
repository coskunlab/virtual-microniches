"""Supplementary Figs. 1 (mouse series) and 2 (tumour volumes): the measured data used to develop and test the two models (no model output).

    python figures/datasets.py [--only <panel> ...]

Panels (outputs/figures/datasets/):
  triomic, clozapine, protein, development   mouse series (2D model): columns = brains / sections, rows = IF and one
                                             measured channel per modality
  liver, colorectal                          tumour volumes (3D model): five evenly spaced sections, H&E and one ion
Channel rule (measured images only): per series and modality, the named channel with the strongest spatial structure
(correlation of each interior pixel with the mean of its four neighbours, mean over the brains or the sections shown).
Proteins also imaged by IF in that series are left out, so a protein row never repeats an IF channel. The protein and
development series share one panel of proteins and one choice.
Values: normalised to the total signal of the acquisition (lipids; all ions in 3D), log1p; proteins and transcripts log1p only.
One colour scale per row (10th to 99.5th percentile over its tissue pixels, as niches_msi_maps.py).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from vimet.data import load_sample
from vimet.eval.data import msi_matrix
from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.config import paths
from vimet.viz.images import he_on_msi_aspect, he_rgb
from vimet.viz.plots import spatial_panels
from vimet.viz.style import molecule_label, sample_label, use_style

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
args = ap.parse_args()
use_style()
CB = "Intensity (log)"
MOUSE = {"triomic": ("mouse_brain_ad_triomic", ["ad1", "ad2", "wt1"]),
         "clozapine": ("mouse_brain_clozapine", ["dose0", "dose_low", "dose_high"]),
         "protein": ("mouse_brain_ad_he", ["ad", "wt"]),
         "development": ("mouse_brain_ad_reps", ["rep1", "rep2", "rep3"])}
NAMES = {"ad": "AD", "wt": "Wild type", "rep1": "Replicate 1", "rep2": "Replicate 2", "rep3": "Replicate 3"}
MOL = {"SNCA (a-Synuclein)": "α-Synuclein", "NCAM1 (CD56)": "NCAM1", "NeuN/RBFOX3": "NeuN", "GLUT1 (SLC2A1)": "GLUT1", "GLUT1/SLC2A1": "GLUT1",
       "SYN-I": "Synapsin I", "SYN1": "Synapsin I", "B3-Tubulin": "βIII-tubulin", "TUBB3": "βIII-tubulin",
       "a/b-Synuclein": "α/β-synuclein", "a/B-Synuclein": "α/β-synuclein", "SNCA_B": "α/β-synuclein"}
VOLUMES = {"liver": "human_livermet_desi3d", "colorectal": "human_crc_desi3d"}
N_SECTIONS = 5


def raster(v, rc, shape):
    img = np.full(shape, np.nan, np.float32)
    img[rc[:, 0], rc[:, 1]] = v
    return img


def structure(img, band=3):
    """Correlation of each interior tissue pixel (> band px from the border) with the mean of its 4 neighbours."""
    a = np.pad(img, 1, constant_values=np.nan)
    nb = np.stack([a[:-2, 1:-1], a[2:, 1:-1], a[1:-1, :-2], a[1:-1, 2:]]).mean(0)      # NaN if any neighbour is outside
    ok = np.isfinite(nb) & (distance_transform_edt(np.isfinite(img)) > band)
    return float(np.corrcoef(img[ok], nb[ok])[0, 1]) if img[ok].std() > 0 else -1.0


def lognorm(X):
    tic = X.sum(1)
    med = np.median(tic[tic > 0])
    return np.log1p(X * (med / np.maximum(tic, 0.1 * med))[:, None])


def row_range(imgs):
    return tuple(np.percentile(np.concatenate([i[np.isfinite(i)] for i in imgs]), [10, 99.5]))


def load_mouse(ds, sids):
    out = []
    for sid in sids:
        s = load_sample(ds, sid)
        M = msi_matrix(s)
        ch, X = M.channels.reset_index(drop=True), M.X.astype(np.float32)
        V = np.empty_like(X)
        lip = (ch.modality == "lipid").to_numpy()
        V[:, lip] = lognorm(X[:, lip])                                   # one rule
        V[:, ~lip] = np.log1p(X[:, ~lip])                                # proteins and transcripts: log1p only
        g = np.asarray(s.guide, np.float32)[:, ::4, ::4]
        out.append(dict(sid=sid, V=V, rc=M.rc, shape=M.shape, ch=ch, guide=g, gm=s.tissue_mask(g.shape[1:], scale=0.25),
                        um=float(s.cfg["msi"]["um_per_px"]), gum=4 * float(s.cfg["guide"]["um_per_px"]),
                        channels=s.cfg["guide"]["channels"], dual=set(s.cfg["guide"]["dual_label"].values())))
        print("loaded", ds, sid, flush=True)
    return out


def pick(brains, modality):
    ch = brains[0]["ch"]
    idx = [j for j in np.where(ch.modality == modality)[0]
           if ch.name[j] not in brains[0]["dual"] and not str(ch.name[j]).startswith("m/z")]
    sc = pd.Series({j: np.mean([structure(raster(b["V"][:, j], b["rc"], b["shape"])) for b in brains]) for j in idx})
    top = sc.sort_values(ascending=False)
    print(modality, [(ch.name[j], round(v, 3)) for j, v in top.head(5).items()], flush=True)
    return int(top.index[0])


def mouse_panel(key, brains, picks):
    ds = MOUSE[key][0]
    panels = [dict(image=b["guide"], kind="if", mask=b["gm"], um_per_px=b["gum"], channels=b["channels"],
                   name=f"{b['sid']}_IF") for b in brains]
    rows, src = ["IF"], []
    for mod, j in picks.items():
        imgs = [raster(b["V"][:, j], b["rc"], b["shape"]) for b in brains]
        lo, hi = row_range(imgs)
        raw = brains[0]["ch"].name[j]
        nm = molecule_label(MOL.get(raw, raw), ds if mod == "lipid" else None)
        for k, (b, im) in enumerate(zip(brains, imgs)):
            panels.append(dict(image=np.nan_to_num(im, nan=lo), kind="msi", mask=np.isfinite(im), um_per_px=b["um"],
                               vmin=lo, vmax=hi, cbar_label=CB, title=nm, name=f"{b['sid']}_{mod}"))
            src.append(dict(series=key, sample=NAMES.get(b["sid"], sample_label(b["sid"])), modality=mod, channel=nm,
                            vmin=lo, vmax=hi))
        rows.append(mod.capitalize())
    spatial_panels(panels, f"datasets/{key}", ncols=len(brains), panel_size=2.6, row_labels=rows,
                   col_labels=[NAMES.get(b["sid"], sample_label(b["sid"])) for b in brains],
                   source_data=pd.DataFrame(src))


def volume_panel(key):
    ds = VOLUMES[key]
    H = HeldOut3D(ds)
    ts = np.round(np.linspace(0, H.n - 1, N_SECTIONS + 2)[1:-1]).astype(int)      # evenly spaced, stack ends left out
    ann = pd.read_csv(paths()["outputs"] / "runs/annotate_mz/20261111_194150_full/tables/annotations.csv")
    ann = ann[(ann.dataset == ds) & ann.top_plausible.astype(bool) & ann.top.notna()]
    mzs = {round(float(m), 3): t.split(" [")[0] for m, t in zip(ann.mz, ann.top)}
    ch = H.vol.sections[0].channels.reset_index(drop=True)
    named = {j: mzs[round(float(m), 3)] for j, m in enumerate(ch.mz.astype(float)) if round(float(m), 3) in mzs}
    im = lambda t, j: np.where(H.data[t][1], H.data[t][0][j], np.nan)
    sc = pd.Series({j: np.mean([structure(im(t, j)) for t in ts]) for j in named}).sort_values(ascending=False)
    print(key, len(named), [(named[j], ch.mz[j], round(v, 3)) for j, v in sc.head(5).items()], flush=True)
    j = int(sc.index[0])
    nm = f"{named[j]} (m/z {float(ch.mz[j]):.2f})"
    imgs = [im(t, j) for t in ts]
    lo, hi = row_range(imgs)
    panels = []
    for t in ts:
        he, k = he_on_msi_aspect(he_rgb(H.vol.sections[t].guide), H.data[t][1].shape)
        panels.append(dict(image=he, kind="he", um_per_px=H.um / k, name=f"section{t + 1}_HE"))
    panels += [dict(image=np.nan_to_num(a, nan=lo), kind="msi", mask=np.isfinite(a), um_per_px=H.um, vmin=lo, vmax=hi,
                    cbar_label=CB, title=nm, name=f"section{t + 1}_ion") for t, a in zip(ts, imgs)]
    depth = [(H.z[t] - H.z[0]) / 1000 for t in ts]
    spatial_panels(panels, f"datasets/{key}", ncols=len(ts), panel_size=2.6, row_labels=["H&E", "Ion"],
                   col_labels=[f"Depth {d:.1f} mm" for d in depth],
                   source_data=pd.DataFrame(dict(dataset=ds, section=ts + 1, sections_total=H.n, depth_mm=depth,
                                                 channel=nm, vmin=lo, vmax=hi)))


want = lambda k: not args.only or k in args.only
for key in ("triomic", "clozapine"):
    if want(key):
        B = load_mouse(*MOUSE[key])
        mods = [m for m in ("lipid", "protein", "transcript") if (B[0]["ch"].modality == m).any()]
        mouse_panel(key, B, {m: pick(B, m) for m in mods})
if want("protein") or want("development"):
    P, D = load_mouse(*MOUSE["protein"]), load_mouse(*MOUSE["development"])
    assert list(P[0]["ch"].name) == list(D[0]["ch"].name)
    j = pick(P + D, "protein")
    mouse_panel("protein", P, {"protein": j})
    mouse_panel("development", D, {"protein": j})
for key in VOLUMES:
    if want(key):
        volume_panel(key)
