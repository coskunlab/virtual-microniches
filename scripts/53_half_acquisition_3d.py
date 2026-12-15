"""ViMET in 3D: sparse acquisition.

Sparse-acquisition volume (--every m: one section in m measured; m = 2 half): every other section's MSI kept, the sections in between filled from their own H&E by the
frozen 3D model (descriptive, no pass rule).

    python scripts/53_half_acquisition_3d.py --dataset human_livermet_desi3d [--seeds 0 1 2] [--tag ...]

Measured set J = even section indices (MSI used); filled set = odd indices (MSI withheld, H&E used).
Frozen model (config/experiments/he_fine_3d.yaml `model`): late fusion, an H&E-only U-Net trained on J minus
n_val validation sections, per-ion blend weight with gauss3d fitted on those, 3-network ensemble. Training uses J only
and is the same for every filled section, so each network is trained once per seed and applied to every filled section
(identical to scripts/50 called per section). gauss3d setting per filled section chosen by inner held-out sections
of J (H.select, k = 2), as in the test.
Volumes compared (values in the held-out-section space of vimet.eval.heldout3d: TIC, log1p):
  full        all sections measured (reference)
  half_model  J measured + filled sections from the model
  half_gauss  J measured + filled sections from gauss3d (comparator)
Niches: each volume's pixels z-scored per section and channel, pooled PCA (20) + k-means (K_niches), seed 0.
Scores: ARI to the full-volume niches per section (filled sections are the ones that differ); median r per filled
section (as the test). Arrays: volumes/<ds>_s<seed>.npz (filled predictions, labels per volume).
Tables: sections.csv, summary.csv.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.color import rgb2gray, rgb2hed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from vimet.crossmodal import fit, predict_image
from vimet.eval import pixel_holdout
from vimet.eval.heldout3d import HeldOut3D, med_r
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/he_fine_3d.yaml")
ap.add_argument("--dataset", required=True)
ap.add_argument("--every", type=int, default=2, help="measure one section in `every` (2 = half)")
ap.add_argument("--seeds", type=int, nargs="*", default=[0])
ap.add_argument("--tag", default="")
ap.add_argument("--smoke", action="store_true", help="code check only: 30 steps, 1 network")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
mp = cfg["model"]
if args.smoke:
    cfg["he_net"] = dict(cfg["he_net"], steps=30, val_every=10)
    mp = dict(mp, ensemble=1)
    args.tag = "smoke"
assert mp.get("fusion") == "late"
run = start_run("half_acquisition_3d", config=dict(cfg, cli=vars(args)), tag=args.tag or f'{args.dataset.replace("human_", "")}_every{args.every}')
(run.root / "volumes").mkdir(exist_ok=True)
DEV, K = "cuda", cfg["K_niches"]
H = HeldOut3D(args.dataset, cfg["tic_floor"], cfg["min_weight"], cfg["gauss3d"], cfg["max_inner"])
J = [j for j in range(H.n) if j % args.every == 0]
FILL = [t for t in range(H.n) if t % args.every]
print(f"{args.dataset}: {H.n} sections, {len(J)} measured, {len(FILL)} filled", flush=True)
_he = {}


def he_sub(i, R):
    """As scripts/50: (4 R^2, h, w) space-to-depth H&E on the section's MSI raster."""
    if (i, R) not in _he:
        m = H.data[i][1]
        h, w = m.shape
        rgb = np.moveaxis(np.asarray(H.vol.sections[i].guide), 0, -1)
        rgb = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else max(float(rgb.max()), 1.0))
        maps = np.stack(list(np.moveaxis(rgb2hed(rgb), -1, 0)) + [rgb2gray(rgb)]).astype(np.float32)
        tis = cv2.resize(m.astype(np.float32), maps.shape[:0:-1], interpolation=cv2.INTER_NEAREST) > 0
        maps = (maps - maps[:, tis].mean(1)[:, None, None]) / (maps[:, tis].std(1)[:, None, None] + 1e-6)
        hi = np.stack([cv2.resize(c, (w * R, h * R), interpolation=cv2.INTER_AREA) for c in maps])
        _he[i, R] = F.pixel_unshuffle(torch.as_tensor(hi)[None], R)[0].numpy() * m[None]
    return _he[i, R]


def zsec(j):
    Yj = H.truth(j)
    return (Yj - Yj.mean(0)) / (Yj.std(0) + 1e-6)


def tens(j, pix=None):
    m = H.data[j][1]
    rc = np.argwhere(m)
    X = np.concatenate([he_sub(j, mp["R"]), m[None].astype(np.float32)])
    Yimg = np.zeros((H.C,) + m.shape, np.float32)
    if j in J:                                                        # MSI of filled sections is never read
        Yimg[:, rc[:, 0], rc[:, 1]] = zsec(j).T
    msk = np.zeros(m.shape, bool)
    sel = np.ones(len(rc), bool) if pix is None else pix
    msk[rc[sel, 0], rc[sel, 1]] = True
    return tuple(torch.as_tensor(a, device=DEV) for a in (X, Yimg, msk))


def rescale(P, G):
    return (P - P.mean(0)) / (P.std(0) + 1e-6) * G.std(0) + G.mean(0)


def late_fusion_all(seed):
    """scripts/50 late_fusion with the training set J, applied to every filled section."""
    nv = mp.get("n_val", 3)
    val = [J[q] for q in np.unique(np.linspace(1, len(J) - 2, nv).astype(int))]
    trn = [j for j in J if j not in val]
    hold = {j: pixel_holdout(np.argwhere(H.data[j][1]), **cfg["val_holdout"]) for j in trn}
    net = fit([tens(j, ~hold[j]) for j in trn], [tens(j, hold[j]) for j in trn], 4 * mp["R"] ** 2 + 1, H.C,
              **dict(cfg["he_net"], seed=seed))

    def p_he(j):
        P, _ = predict_image(net, tens(j)[0])
        return P[:, H.data[j][1]].T.cpu().numpy()

    num, den = np.zeros(H.C), np.zeros(H.C)
    for j in val:
        G = H.gauss(j, [i for i in J if i != j], ST[j])[0]
        D = rescale(p_he(j), G) - G
        E = H.truth(j) - G
        num += (D * E).sum(0)
        den += (D * D).sum(0)
    w = np.clip(num / np.maximum(den, 1e-9), 0, 1)
    out = {t: GA[t] + w * (rescale(p_he(t), GA[t]) - GA[t]) for t in FILL}
    del net
    torch.cuda.empty_cache()
    return out, float(np.median(w))


def niches(vals):
    Z = [(v - v.mean(0)) / (v.std(0) + 1e-6) for v in vals]
    P = np.concatenate(Z)
    fit_ = P[np.random.default_rng(0).choice(len(P), min(60000, len(P)), replace=False)]
    emb = PCA(20, random_state=0).fit(fit_)
    cent = KMeans(K, n_init=4, random_state=0).fit(emb.transform(fit_)).cluster_centers_
    L = np.concatenate([((emb.transform(P[i:i + 20000])[:, None] - cent[None]) ** 2).sum(-1).argmin(1)
                        for i in range(0, len(P), 20000)])
    return np.split(L, np.cumsum([len(v) for v in vals])[:-1])


t0 = time.time()
ST = {j: H.select(j, [i for i in J if i != j], args.every) for j in J}       # for the blend-weight validation sections
ST.update({t: H.select(t, J, args.every) for t in FILL})
GA = {t: H.gauss(t, J, ST[t])[0] for t in FILL}
truth = [H.truth(i) for i in range(H.n)]
L_full = niches(truth)
rows = []
for t in FILL:
    rows.append(dict(dataset=args.dataset, every=args.every, section=H.vol.sections[t].sample_id, z_um=H.z[t], seed=0,
                     method="gauss3d", r=med_r(GA[t], truth[t])))
L_gauss = niches([GA[i] if i in GA else truth[i] for i in range(H.n)])
for seed in args.seeds:
    ens = mp.get("ensemble", 1)
    outs = [late_fusion_all(seed * 100 + e if ens > 1 else seed) for e in range(ens)]
    pred = {t: np.mean([o[0][t] for o in outs], 0) for t in FILL}
    L_model = niches([pred[i] if i in pred else truth[i] for i in range(H.n)])
    for t in FILL:
        rows.append(dict(dataset=args.dataset, every=args.every, section=H.vol.sections[t].sample_id, z_um=H.z[t], seed=seed,
                         method="he_fine", r=med_r(pred[t], truth[t]), he_weight=np.mean([o[1] for o in outs])))
    for i in range(H.n):
        for name, L in [("half_model", L_model), ("half_gauss", L_gauss)]:
            rows.append(dict(dataset=args.dataset, every=args.every, section=H.vol.sections[i].sample_id, z_um=H.z[i], seed=seed,
                             method=name, filled=i in FILL, ari_to_full=adjusted_rand_score(L_full[i], L[i])))
    np.savez_compressed(run.root / "volumes" / f"{args.dataset}_s{seed}.npz",
                        **{f"pred_{t}": pred[t].astype(np.float16) for t in FILL},
                        **{f"gauss_{t}": GA[t].astype(np.float16) for t in FILL},
                        **{f"L_full_{i}": L_full[i] for i in range(H.n)}, **{f"L_model_{i}": L_model[i] for i in range(H.n)},
                        **{f"L_gauss_{i}": L_gauss[i] for i in range(H.n)}, filled=np.array(FILL), measured=np.array(J))
    df = pd.DataFrame(rows)
    run.save_csv(df, "sections")
    a = df[(df.seed == seed) & df.filled.fillna(False).astype(bool)]
    print(f"seed {seed} ({time.time() - t0:.0f}s): filled-section ARI to full niches model "
          f"{a[a.method == 'half_model'].ari_to_full.median():.3f} vs gauss {a[a.method == 'half_gauss'].ari_to_full.median():.3f}; "
          f"r model {df[(df.seed == seed) & (df.method == 'he_fine')].r.median():.3f} vs gauss "
          f"{df[df.method == 'gauss3d'].r.median():.3f}", flush=True)
df = pd.DataFrame(rows)
summ = df.groupby(["dataset", "seed", "method", "filled"], dropna=False)[["r", "ari_to_full"]].median().reset_index()
run.save_csv(summ, "summary")
print(summ.round(3).to_string())
