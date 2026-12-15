"""Register 3D serial sections directly on the MSI (rigid: rotation + translation, native grid).

    python scripts/10_register_3d_msi.py --dataset human_livermet_desi3d [--tag ...]

Why: human_livermet_desi3d's MSI and H&E crops were cut independently (separate tissue-bbox
thresholds, preview-JPG H&E), so guide-based transforms carry ~1-3 MSI px of MSI-to-MSI error.
Per section: log total-ion image, tissue mask (Otsu + largest component). Consecutive sections (z order)
are aligned by ECC (MOTION_EUCLIDEAN) on 4x-upsampled, z-scored log-TIC images, initialised from the mask
centroid offset and a coarse rotation search; pairwise transforms are composed to the middle section.
Output: data/processed/<dataset>/registration_msi/transforms.json (MSI px -> reference MSI px).
Registration uses the even channels only; odd channels are held out for scoring.
Table (run): pairs.csv - per consecutive pair, guide-based vs MSI-based: tissue-mask overlap (Dice),
log-TIC r (fitted signal) and median r over held-out odd channels after mapping, so the new registration is judged against the old one on the same metric.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_otsu

from vimet.data.volume import load_volume, section_key
from vimet.utils.config import paths
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--up", type=int, default=4)
args = ap.parse_args()
run = start_run("register_3d_msi", config=vars(args), tag=args.tag or args.dataset)

vol = load_volume(args.dataset, source="guide")
imgs, masks, held = [], [], []
for s in vol.sections:
    t = np.log1p(s.msi[0::2].astype(np.float64).sum(0))             # even channels only: odd ones score it
    held.append(np.log1p(s.msi[1::2].astype(np.float32)))
    m = t > threshold_otsu(t[t > 0])
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, np.ones((2, 2))))
    lab, n = ndimage.label(m)
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1) if n else m
    z = np.zeros_like(t)
    z[m] = (t[m] - t[m].mean()) / t[m].std()
    imgs.append(z.astype(np.float32))
    masks.append(m)
print(f"{len(imgs)} sections; shapes {sorted({im.shape for im in imgs})[:3]} ...", flush=True)


def rigid(theta, tx, ty, c):
    """Rotation by theta about point c (x, y), then translation."""
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return np.hstack([R, (np.asarray(c) - R @ c + [tx, ty])[:, None]])


def register(mov, fix, mm, mf):
    """2x3 rigid affine mapping mov pixel (x, y) -> fix pixel (x, y)."""
    U = args.up
    H, W = max(mov.shape[0], fix.shape[0]) + 20, max(mov.shape[1], fix.shape[1]) + 20
    pad = lambda a: np.pad(a, ((0, H - a.shape[0]), (0, W - a.shape[1])))
    big = lambda a: cv2.resize(cv2.GaussianBlur(pad(a), (0, 0), 0.7), (W * U, H * U), interpolation=cv2.INTER_CUBIC)
    M, F = big(mov), big(fix)
    cm = np.array(ndimage.center_of_mass(mm))[::-1]
    cf = np.array(ndimage.center_of_mass(mf))[::-1]
    best = (-np.inf, None)
    for deg in range(-30, 31, 10):
        A0 = rigid(np.deg2rad(deg), *(cf - cm), cm)                     # native px
        A0u = _to_up(A0, U)
        try:
            cc, Wm = cv2.findTransformECC(F, M, np.linalg.inv(np.vstack([A0u, [0, 0, 1]]))[:2].astype(np.float32),
                                          cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
        except cv2.error:
            continue
        if cc > best[0]:
            best = (cc, Wm)
    cc, Wm = best
    if Wm is None:                                                      # ECC diverged at every start: centroid shift
        return rigid(0.0, *(cf - cm), cm), float("nan")
    Au = np.linalg.inv(np.vstack([Wm, [0, 0, 1]]))[:2]                 # ECC warp maps fix -> mov; invert
    return _from_up(Au, U), cc


def _to_up(A, U):
    """Native-px affine -> upsampled-px affine (pixel-centre convention x_u = U x + (U - 1) / 2)."""
    S = np.array([[U, 0, (U - 1) / 2], [0, U, (U - 1) / 2], [0, 0, 1]])
    return (S @ np.vstack([A, [0, 0, 1]]) @ np.linalg.inv(S))[:2]


def _from_up(Au, U):
    S = np.array([[U, 0, (U - 1) / 2], [0, U, (U - 1) / 2], [0, 0, 1]])
    return (np.linalg.inv(S) @ np.vstack([Au, [0, 0, 1]]) @ S)[:2]


n = len(imgs)
ref = n // 2
pair, ccs = {}, {}
for i in range(n - 1):
    pair[i], ccs[i] = register(imgs[i], imgs[i + 1], masks[i], masks[i + 1])          # i -> i+1
    print(f"  {vol.sections[i].sample_id} -> {vol.sections[i + 1].sample_id}: ECC {ccs[i]:.3f}", flush=True)
H = lambda A: np.vstack([A, [0, 0, 1]])
to_ref = {ref: np.eye(3)}
for i in range(ref - 1, -1, -1):
    to_ref[i] = to_ref[i + 1] @ H(pair[i])
for i in range(ref + 1, n):
    to_ref[i] = to_ref[i - 1] @ np.linalg.inv(H(pair[i - 1]))
out = paths()["data_processed"] / args.dataset / "registration_msi"
out.mkdir(parents=True, exist_ok=True)
(out / "transforms.json").write_text(json.dumps(dict(
    reference_section=section_key(vol.meta[ref]), method="ECC MOTION_EUCLIDEAN on log-TIC, MSI grid",
    units="MSI px (x, y) -> reference MSI px (x, y)", run=str(run.root),
    transforms_to_reference={section_key(m): to_ref[i][:2].tolist() for i, m in enumerate(vol.meta)},
    pairwise_ecc={f"{vol.sections[i].sample_id}->{vol.sections[i + 1].sample_id}": float(ccs[i]) for i in ccs}), indent=1))

# ---- judge old (guide-based) vs new (MSI-based) on the same metrics ----
vol_msi = load_volume(args.dataset, source="msi")
rows = []
for name, v in [("guide", vol), ("msi", vol_msi)]:
    for i in range(n - 1):
        rc = np.argwhere(masks[i] | True)
        pj = v.to_pixel(i + 1, v.coords_um(i, rc.astype(float)))
        mj = ndimage.map_coordinates(masks[i + 1].astype(float), pj.T, order=1, cval=0)
        tj = ndimage.map_coordinates(imgs[i + 1], pj.T, order=1, cval=0)
        mi = masks[i][rc[:, 0], rc[:, 1]]
        inter = (mi * mj).sum()
        dice = 2 * inter / (mi.sum() + masks[i + 1].sum())
        both = mi & (mj > 0.5)
        r = np.corrcoef(imgs[i][rc[both, 0], rc[both, 1]], tj[both])[0, 1]
        hj = [ndimage.map_coordinates(c, pj[both].T, order=1) for c in held[i + 1]]
        hi = held[i][:, rc[both, 0], rc[both, 1]]
        rh = np.nanmedian([np.corrcoef(x, y)[0, 1] for x, y in zip(hi, hj) if x.std() > 0 and y.std() > 0])
        rows.append(dict(registration=name, a=vol.sections[i].sample_id, b=vol.sections[i + 1].sample_id,
                         dz_um=vol.z_um[i + 1] - vol.z_um[i], dice=dice, log_tic_r=r, heldout_channel_median_r=rh))
df = pd.DataFrame(rows)
run.save_csv(df, "pairs")
print(df.groupby("registration")[["dice", "log_tic_r", "heldout_channel_median_r"]].describe().round(3).T.to_string())
print(f"saved {out / 'transforms.json'}")
