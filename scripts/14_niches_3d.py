"""Showcases 1-2: 3D niches of serial-section MSI and how well 2D sections
sample them.

    python scripts/14_niches_3d.py [--config config/experiments/niches_3d.yaml] [--tag ...] [--quick]

Features per section pixel (no common-grid resampling):
  3d      gauss3d: each section's TIC + log1p MSI, smoothed in xy (sigma_xy, normalised by tissue support) and
          averaged over sections with Gaussian weights in z (sigma_z), sampled at this pixel through the affines.
  2d      same xy smoothing, this section only.
Niches: PCA + k-means on pooled pixels. K chosen by stability (mean ARI over seeds) on the 3D fit; the same K
is used for the pooled 2D fit and the per-section 2D fits.

Tables:
  k_selection.csv   K -> stability (3D fit)
  composition.csv   per fit (3d / 2d_pooled) / niche / section: pixel fraction
  niches.csv        per fit / niche: volume (mm^3), z-extent (um), sections present, z-continuity
  markers.csv       per 3D niche: top channels by one-vs-rest AUC
  per_section.csv   per section / seed: ARI(2D per-section fit, 3D), niches missed by the section
  recovery.csv      niches fit on n evenly spaced sections -> ARI to the all-section fit (all sections)
  slides.csv        niches fit within one slide -> ARI to the all-section fit on that slide (livermet)
Preprocessing: merged close m/z, TIC + log1p, per-section per-channel median centring;
fits exclude a border band (all tissue pixels are assigned).
Arrays: labels_<ds>.npz (per section: 3d, 2d_pooled, 2d_section labels on the tissue pixels + rc)
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vimet.data.volume import load_volume, merge_close_channels, prep_section
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niches_3d.yaml")
ap.add_argument("--tag", default="")
ap.add_argument("--quick", action="store_true", help="smoke: livermet only, small K grid, 1 seed")
args = ap.parse_args()
cfg = load_yaml(args.config)
if args.quick:
    cfg.update(datasets=["human_livermet_desi3d"], K=[8, 12], seeds=[0], stability_seeds=2, fit_max_pixels=10000)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or ("quick" if args.quick else "full"))


class Niches:
    def __init__(self, K, seed):
        self.K, self.seed = K, seed

    def fit(self, F):
        if len(F) > cfg["fit_max_pixels"]:
            F = F[np.random.default_rng(self.seed).choice(len(F), cfg["fit_max_pixels"], replace=False)]
        self.emb = make_pipeline(StandardScaler(), PCA(min(cfg["pca_dims"], F.shape[1]), random_state=self.seed)).fit(F)
        self.cent = KMeans(self.K, n_init=4, random_state=self.seed).fit(self.emb.transform(F)).cluster_centers_
        self.F = F
        return self

    def assign(self, F):
        Z = self.emb.transform(F)
        return ((Z[:, None] - self.cent[None]) ** 2).sum(-1).argmin(1)


sel_rows, comp_rows, niche_rows, mark_rows, sec_rows, rec_rows, slide_rows = [], [], [], [], [], [], []
for ds in cfg["datasets"]:
    vol = load_volume(ds)
    ch = vol.sections[0].channels
    groups = merge_close_channels(ch.name.str.replace("m/z ", "").astype(float).to_numpy(), cfg["merge_tol_da"])
    names = ["/".join(ch.name.iloc[g]) for g in groups]
    pp = [prep_section(s, groups, cfg["tic_floor"], center=True, band_px=cfg["border_band_px"]) for s in vol.sections]
    data = [(N, m) for N, m, _ in pp]
    n = len(data)
    z = vol.z_um
    dz = float(np.median(np.diff(z)))
    sz, sxy = cfg["sigma_z_rel"] * dz, cfg["sigma_xy_px"]
    sm = []
    for N, m in data:
        num = np.stack([ndimage.gaussian_filter(c, sxy) for c in N])
        sm.append((num, ndimage.gaussian_filter(m.astype(np.float32), sxy)))
    rc = [np.argwhere(m) for _, m in data]
    print(f"{ds}: {n} sections, {sum(map(len, rc))} px, registration={vol.source}", flush=True)

    def at(j, t):
        p = vol.to_pixel(j, vol.coords_um(t, rc[t].astype(float))).T
        num, den = sm[j]
        w = ndimage.map_coordinates(den, p, order=1, cval=0)
        v = np.stack([ndimage.map_coordinates(c, p, order=1, cval=0) for c in num], 1)
        return v, w

    F2, F3 = [], []
    for t in range(n):
        num, den = sm[t]
        F2.append((num[:, data[t][1]] / np.maximum(den[data[t][1]], 1e-6)).T.astype(np.float32))
        acc, wsum = 0.0, 0.0
        for j in range(n):
            if abs(z[j] - z[t]) > cfg["z_cutoff_sigma"] * sz:
                continue
            v, w = at(j, t)
            g = np.exp(-0.5 * ((z[j] - z[t]) / sz) ** 2)
            acc, wsum = acc + g * v, wsum + g * w
        F3.append((acc / np.maximum(wsum, 1e-6)[:, None]).astype(np.float32))
    P3, P2 = np.concatenate(F3), np.concatenate(F2)
    sec_of = np.concatenate([np.full(len(r), t) for t, r in enumerate(rc)])
    fitpx = np.concatenate([f[r[:, 0], r[:, 1]] for (_, _, f), r in zip(pp, rc)])

    # K by stability on the 3D fit
    stab = {}
    for K in cfg["K"]:
        ms = [Niches(K, s).fit(P3[fitpx]) for s in range(cfg["stability_seeds"])]
        lab = [m.assign(ms[0].F) for m in ms]
        stab[K] = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(lab, 2)]))
        sel_rows.append(dict(dataset=ds, K=K, stability=stab[K]))
        print(f"{ds} K={K} stability={stab[K]:.3f}", flush=True)
    K = max(stab, key=stab.get)
    run.save_csv(pd.DataFrame(sel_rows), "k_selection")

    seed0 = cfg["seeds"][0]
    fits = {"3d": Niches(K, seed0).fit(P3[fitpx]), "2d_pooled": Niches(K, seed0).fit(P2[fitpx])}
    labels = {"3d": fits["3d"].assign(P3), "2d_pooled": fits["2d_pooled"].assign(P2)}

    # composition, z-extent, continuity (fraction of pixels whose niche matches the nearest pixel at t +- 1)
    for fit, L in labels.items():
        per = [L[sec_of == t] for t in range(n)]
        cont = np.zeros(K)
        cnt = np.zeros(K)
        for t in range(n - 1):
            p = np.rint(vol.to_pixel(t + 1, vol.coords_um(t, rc[t].astype(float)))).astype(int)
            grid = -np.ones(data[t + 1][1].shape, int)
            grid[rc[t + 1][:, 0], rc[t + 1][:, 1]] = per[t + 1]
            ok = (p[:, 0] >= 0) & (p[:, 0] < grid.shape[0]) & (p[:, 1] >= 0) & (p[:, 1] < grid.shape[1])
            nb = np.full(len(p), -1)
            nb[ok] = grid[p[ok, 0], p[ok, 1]]
            has = nb >= 0
            np.add.at(cont, per[t][has], (nb[has] == per[t][has]))
            np.add.at(cnt, per[t][has], 1)
        px_um2 = float(np.abs(np.linalg.det(vol.affines[0][:, :2])))
        for k in range(K):
            frac = np.array([np.mean(p == k) for p in per])
            present = np.where(frac >= cfg["missed_frac"])[0]
            for t in range(n):
                comp_rows.append(dict(dataset=ds, fit=fit, niche=k, section=vol.sections[t].sample_id, z_um=z[t],
                                      frac=frac[t]))
            niche_rows.append(dict(dataset=ds, fit=fit, niche=k, K=K, n_px=int((L == k).sum()),
                                   volume_mm3=(L == k).sum() * px_um2 * dz / 1e9, n_sections=len(present),
                                   z_extent_um=float(z[present].max() - z[present].min()) if len(present) else 0.0,
                                   continuity=cont[k] / max(cnt[k], 1)))
    run.save_csv(pd.DataFrame(comp_rows), "composition")
    run.save_csv(pd.DataFrame(niche_rows), "niches")

    # markers: one-vs-rest AUC on the unsmoothed per-pixel MSI (subsample)
    Xraw = np.concatenate([data[t][0][:, data[t][1]].T for t in range(n)])
    sub = np.random.default_rng(0).choice(len(Xraw), min(30000, len(Xraw)), replace=False)
    for k in range(K):
        y = labels["3d"][sub] == k
        if y.all() or not y.any():
            continue
        auc = np.array([roc_auc_score(y, Xraw[sub, c]) for c in range(Xraw.shape[1])])
        for rank, c in enumerate(np.argsort(-auc)[:cfg["n_markers"]]):
            mark_rows.append(dict(dataset=ds, niche=k, rank=rank + 1, channel=names[c], auc=auc[c]))
    run.save_csv(pd.DataFrame(mark_rows), "markers")

    # showcase 2: per-section 2D fits vs 3D; niches missed by a single section
    vol_frac = np.bincount(labels["3d"], minlength=K) / len(labels["3d"])
    for seed in cfg["seeds"]:
        f3 = fits["3d"] if seed == seed0 else Niches(K, seed).fit(P3[fitpx])
        L3 = f3.assign(P3)
        for t in range(n):
            l3 = L3[sec_of == t]
            l2 = Niches(K, seed).fit(F2[t][fitpx[sec_of == t]]).assign(F2[t])
            fr = np.bincount(l3, minlength=K) / len(l3)
            missed = [k for k in range(K) if vol_frac[k] >= cfg["missed_frac"] and fr[k] < cfg["missed_frac"]]
            sec_rows.append(dict(dataset=ds, section=vol.sections[t].sample_id, z_um=z[t], seed=seed, K=K,
                                 ari_2d_vs_3d=adjusted_rand_score(l3, l2), n_missed=len(missed),
                                 missed=" ".join(map(str, missed))))
        print(f"{ds} seed {seed}: median ARI 2D-section vs 3D "
              f"{np.median([r['ari_2d_vs_3d'] for r in sec_rows if r['dataset'] == ds and r['seed'] == seed]):.3f}",
              flush=True)
    run.save_csv(pd.DataFrame(sec_rows), "per_section")

    # niche recovery vs number of sections used to fit
    for seed in cfg["seeds"]:
        ref = (fits["3d"] if seed == seed0 else Niches(K, seed).fit(P3[fitpx])).assign(P3)
        for m_ in cfg["n_sections_recovery"] + [n]:
            use = [n // 2] if m_ == 1 else np.unique(np.linspace(0, n - 1, m_).astype(int)).tolist()
            f = Niches(K, seed).fit(np.concatenate([F3[t][fitpx[sec_of == t]] for t in use]))
            rec_rows.append(dict(dataset=ds, seed=seed, n_sections=len(use), ari_to_all=adjusted_rand_score(ref, f.assign(P3))))
    run.save_csv(pd.DataFrame(rec_rows), "recovery")

    # robustness: niches fit within one slide only vs the all-section fit (datasets with slide metadata)
    slides = [m_.get("group_name") for m_ in vol.meta]
    if all(slides):
        for sl in dict.fromkeys(slides):
            ts = [t for t in range(n) if slides[t] == sl]
            sel = np.isin(sec_of, ts)
            for seed in cfg["seeds"]:
                f = Niches(K, seed).fit(P3[sel & fitpx])
                slide_rows.append(dict(dataset=ds, slide=sl, sections=" ".join(vol.sections[t].sample_id for t in ts),
                                       seed=seed, ari_to_all=adjusted_rand_score(labels["3d"][sel], f.assign(P3[sel]))))
        run.save_csv(pd.DataFrame(slide_rows), "slides")
        print(pd.DataFrame(slide_rows).query("dataset == @ds").groupby("slide", sort=False).ari_to_all.mean().round(3).to_string())

    np.savez_compressed(run.root / f"labels_{ds}.npz", K=K, **{f"rc_{t}": rc[t] for t in range(n)},
                        **{f"{fit}_{t}": labels[fit][sec_of == t] for fit in labels for t in range(n)})
    nd = pd.DataFrame(niche_rows)
    print(nd[nd.dataset == ds].groupby("fit")[["n_sections", "z_extent_um", "continuity"]].median().round(3).to_string())
    print(pd.DataFrame(rec_rows).query("dataset == @ds").groupby("n_sections").ari_to_all.mean().round(3).to_string(),
          flush=True)
