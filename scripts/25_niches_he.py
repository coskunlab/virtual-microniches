"""3D niches vs hand-drawn H&E annotations and H&E stain features.

    python scripts/25_niches_he.py [--config config/experiments/niches_he.yaml] [--tag ...] [--raw_masks]

Masks (stroma / tumour, hand-drawn on the H&E) and haematoxylin / eosin (colour deconvolution) are aggregated from
the H&E grid down to each section's MSI pixels (per-axis scale; MSI never upsampled). Test: eta^2 of each readout
on 3D niche (edge niches excluded), null = circular shifts of each section's niche map. Secondary: eta^2 for niches
fitted on single sections vs 3D niches (interior pixels), and haematoxylin profiles across 3D niche boundaries.
Tables: pixels.csv, cleaning.csv, test.csv, per_niche.csv, per_section.csv, boundaries.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage.color import rgb2hed
from skimage.morphology import remove_small_holes, remove_small_objects
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vimet.data.volume import load_volume, merge_close_channels, prep_section
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niches_he.yaml")
ap.add_argument("--tag")
ap.add_argument("--raw_masks", action="store_true", help="sensitivity: masks without cleaning")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or ("raw" if args.raw_masks else "full"))
nrun = ROOT / cfg["niches_run"] if cfg.get("niches_run") else sorted((ROOT / "outputs/runs/niches_3d").glob("*_corrected"))[-1]
ncfg = load_yaml(nrun / "config.yaml")
print("niches run:", nrun.name, flush=True)
rng = np.random.default_rng(cfg["seed"])


def eta2(y, g):
    m = g >= 0
    y, g = y[m], g[m]
    mu = np.bincount(g, weights=y) / np.maximum(np.bincount(g), 1)
    return float(((mu[g] - y.mean()) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def fit_assign(F, fitm, K, seed):
    X = F[fitm]
    if len(X) > ncfg["fit_max_pixels"]:
        X = X[np.random.default_rng(seed).choice(len(X), ncfg["fit_max_pixels"], replace=False)]
    emb = make_pipeline(StandardScaler(), PCA(min(ncfg["pca_dims"], F.shape[1]), random_state=seed)).fit(X)
    cent = KMeans(K, n_init=4, random_state=seed).fit(emb.transform(X)).cluster_centers_
    Z = emb.transform(F)
    return ((Z[:, None] - cent[None]) ** 2).sum(-1).argmin(1)


pix_rows, clean_rows, test_rows, niche_rows, sec_rows, bnd_rows = [], [], [], [], [], []
for ds in cfg["datasets"]:
    L = np.load(nrun / f"labels_{ds}.npz")
    K = int(L["K"])
    vol = load_volume(ds)
    ch = vol.sections[0].channels
    groups = merge_close_channels(ch.name.str.replace("m/z ", "").astype(float).to_numpy(), ncfg["merge_tol_da"])
    mname = list(vol.sections[0].cfg["masks"])[0]
    secs = []
    edge_n, tot_n = np.zeros(K), np.zeros(K)
    for t, s in enumerate(vol.sections):
        h, w = s.msi.shape[1:]
        rc = L[f"rc_{t}"]
        lab3 = -np.ones((h, w), int)
        lab3[rc[:, 0], rc[:, 1]] = L[f"3d_{t}"]
        tis = lab3 >= 0
        near = ndimage.distance_transform_edt(tis) <= cfg["edge_px"]
        np.add.at(edge_n, lab3[near & tis], 1)
        np.add.at(tot_n, lab3[tis], 1)
        he = np.moveaxis(np.asarray(s.guide), 0, -1)
        H, W = he.shape[:2]
        mask = tifffile.imread(s.dir / s.cfg["masks"][mname]) > 0
        assert mask.shape == (H, W), (mask.shape, H, W)
        htis = s.tissue_mask((H, W))
        area = (H / h) * (W / w)                                  # H&E px per MSI px
        if not args.raw_masks:
            cm = remove_small_holes(remove_small_objects(mask, int(area)), int(area))
            clean_rows.append(dict(dataset=ds, section=s.sample_id, frac_before=mask[htis].mean(),
                                   frac_after=cm[htis].mean(), changed_frac=(cm != mask)[htis].mean()))
            mask = cm
        hed = rgb2hed(he)
        r = (np.arange(H) * h // H)[:, None].repeat(W, 1)[htis]
        c = (np.arange(W) * w // W)[None, :].repeat(H, 0)[htis]
        idx = r * w + c
        cnt = np.bincount(idx, minlength=h * w).reshape(h, w)

        def agg(v):
            return np.bincount(idx, weights=v[htis], minlength=h * w).reshape(h, w) / np.maximum(cnt, 1)

        ok = tis & (cnt >= 0.5 * area)                            # MSI tissue pixels mostly covered by H&E tissue
        secs.append(dict(s=s, lab3=lab3, ok=ok, near=near, f=agg(mask.astype(float)), hem=agg(hed[..., 0]),
                         eos=agg(hed[..., 1])))
    edge = set(np.where(edge_n >= cfg["edge_frac"] * np.maximum(tot_n, 1))[0].tolist())
    for d in secs:
        d["g"] = np.where(d["ok"] & ~np.isin(d["lab3"], list(edge)), d["lab3"], -1)
    print(f"{ds}: K={K}, edge niches {sorted(edge)}", flush=True)

    for feat, key in {"annotation": "f", "haematoxylin": "hem", "eosin": "eos"}.items():
        y = np.concatenate([d[key][d["ok"]] for d in secs])
        g = np.concatenate([d["g"][d["ok"]] for d in secs])
        obs = eta2(y, g)
        null = []
        for _ in range(cfg["n_shifts"]):
            gs = []
            for d in secs:
                h, w = d["g"].shape
                dy = rng.integers(int(cfg["min_shift_frac"] * h), h - int(cfg["min_shift_frac"] * h) + 1)
                dx = rng.integers(int(cfg["min_shift_frac"] * w), w - int(cfg["min_shift_frac"] * w) + 1)
                gs.append(np.roll(d["g"], (dy, dx), (0, 1))[d["ok"]])
            null.append(eta2(y, np.concatenate(gs)))
        null = np.array(null)
        p = (1 + (null >= obs).sum()) / (1 + len(null))
        test_rows.append(dict(dataset=ds, readout=feat, mask=mname, eta2=obs, null_median=np.median(null),
                              null_95=np.percentile(null, 95), p=p, passes=p < 0.05))
        print(test_rows[-1], flush=True)
        for k in sorted(set(g[g >= 0].tolist())):
            niche_rows.append(dict(dataset=ds, readout=feat, niche=int(k), n_px=int((g == k).sum()),
                                   mean=float(y[g == k].mean())))

    # secondary: single-section niches (in-plane smoothing only, same K) vs 3D niches, interior pixels
    maps = {}                                                         # both label maps per section, for display
    for d in secs:
        N, m, fit = prep_section(d["s"], groups, ncfg["tic_floor"], center=True, band_px=ncfg["border_band_px"])
        sxy = ncfg["sigma_xy_px"]
        num = np.stack([ndimage.gaussian_filter(c, sxy) for c in N])
        den = ndimage.gaussian_filter(m.astype(np.float32), sxy)
        F = (num[:, m] / np.maximum(den[m], 1e-6)).T.astype(np.float32)
        l2 = -np.ones(m.shape, int)
        l2[m] = fit_assign(F, fit[m], K, 0)
        inner = d["ok"] & ~d["near"] & (l2 >= 0) & (d["lab3"] >= 0)
        maps[f"single_{d['s'].sample_id}"], maps[f"3d_{d['s'].sample_id}"] = l2, d["lab3"]
        sec_rows.append(dict(dataset=ds, section=d["s"].sample_id, n_px=int(inner.sum()),
                             eta2_3d=eta2(d["f"][inner], d["lab3"][inner]),
                             eta2_single=eta2(d["f"][inner], l2[inner])))
    np.savez_compressed(run.root / f"single_vs_3d_{ds}.npz", **maps)
    ps = pd.DataFrame([r for r in sec_rows if r["dataset"] == ds])
    print(ds, "median eta2 annotation: 3D", round(ps.eta2_3d.median(), 3), "single", round(ps.eta2_single.median(), 3),
          flush=True)

    # secondary: haematoxylin across 3D niche boundaries (signed distance in MSI px), pooled over sections
    acc = {}
    for d in secs:
        g = d["g"]
        for a in range(K):
            A = g == a
            if not A.any():
                continue
            dA = ndimage.distance_transform_edt(~A)
            for b in range(a + 1, K):
                B = g == b
                if not B.any():
                    continue
                dB = ndimage.distance_transform_edt(~B)
                shared = int((A & (dB <= 1)).sum())
                if shared == 0:
                    continue
                sd = np.where(A, -dB, np.where(B, dA, np.nan))   # negative inside a, positive inside b
                sel = np.isfinite(sd) & (np.abs(sd) <= cfg["boundary_px"])
                e = acc.setdefault((a, b), dict(shared=0, d=[], v=[]))
                e["shared"] += shared
                e["d"].append(np.round(sd[sel]).astype(int))
                e["v"].append(d["hem"][sel])
    for (a, b), e in acc.items():
        if e["shared"] < cfg["min_boundary_px"]:
            continue
        dd, vv = np.concatenate(e["d"]), np.concatenate(e["v"])
        for k in range(-cfg["boundary_px"], cfg["boundary_px"] + 1):
            if (dd == k).any():
                bnd_rows.append(dict(dataset=ds, niche_a=a, niche_b=b, shared_px=e["shared"], distance_px=k,
                                     distance_um=100 * k, haematoxylin=float(np.median(vv[dd == k])),
                                     n=int((dd == k).sum())))
    for d in secs:
        rr, cc = np.where(d["ok"])
        pix_rows.append(pd.DataFrame(dict(dataset=ds, section=d["s"].sample_id, r=rr, c=cc, niche=d["lab3"][rr, cc],
                                          compared=d["g"][rr, cc] >= 0, annotation=d["f"][rr, cc],
                                          haematoxylin=d["hem"][rr, cc], eosin=d["eos"][rr, cc])))

run.save_csv(pd.concat(pix_rows), "pixels")
if clean_rows:
    run.save_csv(pd.DataFrame(clean_rows), "cleaning")
run.save_csv(pd.DataFrame(test_rows), "test")
run.save_csv(pd.DataFrame(niche_rows), "per_niche")
run.save_csv(pd.DataFrame(sec_rows), "per_section")
run.save_csv(pd.DataFrame(bnd_rows), "boundaries")
pd.set_option("display.width", 200)
print(pd.DataFrame(test_rows).round(4).to_string())
if clean_rows:
    print(pd.DataFrame(clean_rows).groupby("dataset")[["frac_before", "frac_after", "changed_frac"]].median().round(4))
print("run:", run.root)
