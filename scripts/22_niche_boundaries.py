"""Nuclear density and NF-L intensity vs signed distance to lipid-niche boundaries (cellular resolution).

    python scripts/22_niche_boundaries.py [--config config/experiments/niche_boundaries.yaml] [--tag ...]

Niche labels are drawn on the guide grid by nearest lookup (labels
only). Writes tables/profiles.csv (per tissue, pair, bin), widths.csv (10-90 % transition width per pair, pooled
and per tissue) and pairs.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import curve_fit
from skimage.measure import regionprops_table

from vimet.data import load_sample
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niche_boundaries.yaml")
ap.add_argument("--tag")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
src = ROOT / cfg["condition_run"]
ccfg = load_yaml(src / "config.yaml")
prof = pd.read_csv(src / "tables/niche_profile.csv")
edges = np.arange(-cfg["max_dist_um"], cfg["max_dist_um"] + cfg["bin_um"], cfg["bin_um"])
mids = (edges[:-1] + edges[1:]) / 2


def logistic(x, lo, hi, x0, s):
    return lo + (hi - lo) / (1 + np.exp(-(x - x0) / s))


def width(x, y):
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, np.nan
    try:
        p, _ = curve_fit(logistic, x[ok], y[ok], p0=[y[ok][:5].mean(), y[ok][-5:].mean(), 0, 10], maxfev=20000)
    except RuntimeError:
        return np.nan, np.nan
    return float(2 * np.log(9) * abs(p[3])), float(p[2])         # 10-90 % width, centre


rows, pair_rows = [], []
for ds, dc in ccfg["datasets"].items():
    L = np.load(src / f"labels_{ds}.npz")
    ok = sorted(prof[(prof.dataset == ds) & prof.comparable].niche)
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        nuc = np.asarray(s.nuclei)
        H, W = nuc.shape
        gu = s.cfg["guide"]["um_per_px"]
        h, w = L[f"shape_{sid}"]
        grid = -np.ones((h, w), np.int16)
        rc = L[f"rc_{sid}"]
        grid[rc[:, 0], rc[:, 1]] = L[f"L_{sid}"]
        G = grid[(np.arange(H) * h // H)[:, None], (np.arange(W) * w // W)[None, :]]   # labels, nearest
        nf = np.asarray(s.guide[0], np.float32)
        tm = G >= 0
        lo_, hi_ = np.percentile(nf[tm], [1, 99])
        nf = np.clip((nf - lo_) / (hi_ - lo_), 0, 1)
        cen = pd.DataFrame(regionprops_table(nuc, properties=("centroid",)))
        cr = np.clip(cen["centroid-0"].astype(int), 0, H - 1)
        cc = np.clip(cen["centroid-1"].astype(int), 0, W - 1)
        dist_to = {k: ndimage.distance_transform_edt(G != k).astype(np.float32) * gu for k in ok}
        for i, a in enumerate(ok):
            not_a = ndimage.distance_transform_edt(G == a).astype(np.float32) * gu   # inside a: distance to not-a
            for b in ok[i + 1:]:
                bd = (G == a) & ndimage.binary_dilation(G == b)
                if bd.sum() * gu < cfg["min_boundary_um"]:
                    continue
                not_b = ndimage.distance_transform_edt(G == b).astype(np.float32) * gu
                in_a = (G == a) & (dist_to[b] <= not_a + gu)              # nearest other niche is b
                in_b = (G == b) & (dist_to[a] <= not_b + gu)
                d = np.full(G.shape, np.nan, np.float32)
                d[in_a] = -dist_to[b][in_a]
                d[in_b] = dist_to[a][in_b]
                sel = np.isfinite(d) & (np.abs(d) < cfg["max_dist_um"])
                bi = np.digitize(d[sel], edges) - 1
                area = np.bincount(bi, minlength=len(mids))[:len(mids)] * (gu / 1000) ** 2
                nfs = np.bincount(bi, weights=nf[sel], minlength=len(mids))[:len(mids)]
                dc_ = d[cr, cc]
                okc = np.isfinite(dc_) & (np.abs(dc_) < cfg["max_dist_um"])
                ncount = np.bincount(np.digitize(dc_[okc], edges) - 1, minlength=len(mids))[:len(mids)]
                pair_rows.append(dict(dataset=ds, sample=sid, a=a, b=b, boundary_um=float(bd.sum() * gu)))
                for j, m in enumerate(mids):
                    rows.append(dict(dataset=ds, sample=sid, pair=f"{a}|{b}", a=a, b=b, dist_um=m, area_mm2=area[j],
                                     n_nuclei=int(ncount[j]), nfl_sum=float(nfs[j]),
                                     n_px=int(area[j] / (gu / 1000) ** 2)))
                print(f"{ds}/{sid} niches {a}|{b}: boundary {bd.sum() * gu / 1000:.1f} mm", flush=True)

P = pd.DataFrame(rows)
P["density_per_mm2"] = P.n_nuclei / P.area_mm2.replace(0, np.nan)
P["nfl_mean"] = P.nfl_sum / P.n_px.replace(0, np.nan)
run.save_csv(P, "profiles")
run.save_csv(pd.DataFrame(pair_rows), "pairs")
wrows = []
for (ds, pair), g in P.groupby(["dataset", "pair"]):
    pooled = g.groupby("dist_um").sum(numeric_only=True)
    for scope, gg in [("pooled", pooled)] + [(sid, x.set_index("dist_um")) for sid, x in g.groupby("sample")]:
        dens = (gg.n_nuclei / gg.area_mm2.replace(0, np.nan)).reindex(mids).to_numpy()
        nfl = (gg.nfl_sum / gg.n_px.replace(0, np.nan)).reindex(mids).to_numpy()
        for name, y in [("nuclear_density", dens), ("nfl", nfl)]:
            wd, x0 = width(mids, y)
            step = np.nanmean(y[mids > 25]) - np.nanmean(y[mids < -25])
            wrows.append(dict(dataset=ds, pair=pair, scope=scope, readout=name, width_10_90_um=wd, centre_um=x0,
                              step=float(step), rel_step=float(step / np.nanmean(y))))
Wd = pd.DataFrame(wrows)
run.save_csv(Wd, "widths")
pd.set_option("display.width", 220)
print(Wd[Wd.scope == "pooled"].round(2).to_string())
print("run:", run.root)
