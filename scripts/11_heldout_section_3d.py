"""Pre-registered 3D held-out-section test.

    python scripts/11_heldout_section_3d.py [--config config/experiments/heldout_section_3d.yaml] [--tag ...]

Each interior section t is held out and its measured MSI pixels are predicted, at their own positions, from
the other sections only. Gap factor k: only sections j with (j - t) divisible by k may be used, so the nearest
usable neighbours sit k sections away (human_crc_desi3d: 10 / 20 / 50 / 100 um). Sources are sampled at the
target's pixel centres through the per-section registration (`vimet.data.volume`; bilinear, normalised by
tissue support); no section is resampled onto a common grid.
Scored pixels (identical for every method): tissue pixels of t with >= min_weight support in both the nearest
usable section below and above.

Tables:
  selection.csv  gauss3d settings: inner held-out score per dataset / k / t / setting
  sections.csv   per dataset / k / held-out section / method: median r over channels, detail r (vs linear_z)
  summary.csv    median over held-out sections per dataset / k / method
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from sklearn.decomposition import PCA

from vimet.data.volume import load_volume, section_tissue_mask
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/heldout_section_3d.yaml")
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "baselines")


def prep(s):
    """Per-section TIC normalisation (floored, as in 2D) + log1p; zero outside the hand-traced tissue border."""
    X = s.msi.astype(np.float32)
    m = section_tissue_mask(s)
    tic = X.sum(0)
    med = np.median(tic[m])
    N = np.log1p(X * (med / np.maximum(tic, cfg["tic_floor"] * med)))
    return N * m, m


def med_r(P, Y):
    r = [np.corrcoef(P[:, j], Y[:, j])[0, 1] for j in range(Y.shape[1]) if P[:, j].std() > 0 and Y[:, j].std() > 0]
    return float(np.nanmedian(r)) if r else np.nan


sel_rows, sec_rows = [], []
for ds, dcfg in cfg["datasets"].items():
    vol = load_volume(ds)
    data = [prep(s) for s in vol.sections]
    n, C = len(data), data[0][0].shape[0]
    print(f"{ds}: {n} sections, {C} channels, registration={vol.source}", flush=True)
    _sm = {}

    def smoothed(j, sxy):
        if (j, sxy) not in _sm:
            N, m = data[j]
            if sxy > 0:
                num = np.stack([ndimage.gaussian_filter(c, sxy) for c in N])
                den = ndimage.gaussian_filter(m.astype(np.float32), sxy)
            else:
                num, den = N, m.astype(np.float32)
            _sm[j, sxy] = (num, den)
        return _sm[j, sxy]

    _samp = {}

    def sample(j, t, sxy=0):
        """Section j's values (n_t, C) and tissue support (n_t,) at section t's tissue-pixel centres."""
        key = (j, t, sxy)
        if key not in _samp:
            rc = np.argwhere(data[t][1]).astype(float)
            p = vol.to_pixel(j, vol.coords_um(t, rc)).T
            num, den = smoothed(j, sxy)
            w = ndimage.map_coordinates(den, p, order=1, cval=0)
            v = np.stack([ndimage.map_coordinates(c, p, order=1, cval=0) for c in num], 1) / np.maximum(w, 1e-6)[:, None]
            _samp[key] = (v.astype(np.float32), w)
        return _samp[key]

    def truth(t):
        N, m = data[t]
        return N[:, m].T

    def predict(method, t, J, setting=None):
        """J: usable source indices (sorted). Returns (n_t, C) prediction."""
        z = vol.z_um
        below, above = [j for j in J if j < t], [j for j in J if j > t]
        b, a = below[-1], above[0]
        if method == "nearest":
            j = min(J, key=lambda j: (abs(z[j] - z[t]), j))
            return sample(j, t)[0]
        if method == "neighbour_average":
            return 0.5 * (sample(b, t)[0] + sample(a, t)[0])
        if method in ("linear_z", "pca_linear_z"):
            wa = (z[t] - z[b]) / (z[a] - z[b])
            vb, va = sample(b, t)[0], sample(a, t)[0]
            if method == "linear_z":
                return (1 - wa) * vb + wa * va
            F = np.concatenate([truth(j) for j in J])
            F = F[np.random.default_rng(0).choice(len(F), min(20000, len(F)), replace=False)]
            p = PCA(cfg["pca_dims"], random_state=0).fit(F)
            return p.inverse_transform((1 - wa) * p.transform(vb) + wa * p.transform(va))
        if method == "pchip_z":
            src = below[-2:] + above[:2]
            if len(src) < 3:
                return predict("linear_z", t, J)
            V = np.stack([sample(j, t)[0] for j in src])
            return PchipInterpolator(z[src], V, axis=0)(z[t]).astype(np.float32)
        if method == "gauss3d":
            sxy, sz = setting
            num = 0.0
            den = 0.0
            for j in J:
                v, w = sample(j, t, sxy)
                g = np.exp(-0.5 * ((z[j] - z[t]) / sz) ** 2) * w
                num = num + g[:, None] * v
                den = den + g
            return num / np.maximum(den, 1e-9)[:, None]
        raise ValueError(method)

    def score_mask(t, J):
        below, above = [j for j in J if j < t], [j for j in J if j > t]
        return (sample(below[-1], t)[1] >= cfg["min_weight"]) & (sample(above[0], t)[1] >= cfg["min_weight"])

    dz = np.median(np.diff(vol.z_um))
    for k in dcfg["gap_factors"]:
        outer = [t for t in range(n) if t - k >= 0 and t + k < n]
        for t in outer:
            J = [j for j in range(n) if j != t and (j - t) % k == 0]
            # inner selection for gauss3d: other interior sections of J, predicted from J minus themselves
            inner = [u for u in J if u - k >= 0 and u + k < n and any(j < u for j in J if j != u)
                     and any(j > u for j in J if j != u)]
            inner = [inner[i] for i in np.unique(np.linspace(0, len(inner) - 1, min(cfg["max_inner"], len(inner))).astype(int))] if inner else []
            grid = [(sxy, rel * k * dz) for sxy in cfg["gauss3d"]["sigma_xy_px"] for rel in cfg["gauss3d"]["sigma_z_rel"]]
            best, best_s = None, -np.inf
            for st in grid:
                v = []
                for u in inner:
                    Ju = [j for j in J if j != u]
                    msk = score_mask(u, Ju)
                    v.append(med_r(predict("gauss3d", u, Ju, st)[msk], truth(u)[msk]))
                sc = float(np.nanmean(v)) if v else np.nan
                sel_rows.append(dict(dataset=ds, k=k, held_out=vol.sections[t].sample_id, sigma_xy_px=st[0],
                                     sigma_z_um=st[1], inner_r=sc))
                if sc > best_s or best is None:
                    best, best_s = st, sc
            msk = score_mask(t, J)
            Y = truth(t)[msk]
            lin = predict("linear_z", t, J)[msk]
            for method in cfg["methods"]:
                P = predict(method, t, J, best if method == "gauss3d" else None)[msk]
                dr = np.nan if method == "linear_z" else med_r(P - lin, Y - lin)
                sec_rows.append(dict(dataset=ds, k=k, spacing_um=k * dz, held_out=vol.sections[t].sample_id,
                                     z_um=vol.z_um[t], n_px=int(msk.sum()), method=method, r=med_r(P, Y), detail_r=dr,
                                     setting=str(best) if method == "gauss3d" else ""))
            print(f"{ds} k={k} {vol.sections[t].sample_id}: " +
                  " ".join(f"{r['method']}={r['r']:.3f}" for r in sec_rows[-len(cfg['methods']):]), flush=True)
        run.save_csv(pd.DataFrame(sel_rows), "selection")
        run.save_csv(pd.DataFrame(sec_rows), "sections")

secs = pd.DataFrame(sec_rows)
summ = secs.groupby(["dataset", "k", "spacing_um", "method"])[["r", "detail_r"]].median().reset_index()
run.save_csv(summ, "summary")
print(summ.pivot_table(index=["dataset", "spacing_um"], columns="method", values="r").round(3).to_string())
print(summ.pivot_table(index=["dataset", "spacing_um"], columns="method", values="detail_r").round(3).to_string())
