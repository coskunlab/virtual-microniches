"""Continuous 3D reconstruction of serial-section MSI and tracking of selected m/z along z.

    python scripts/15_reconstruct_3d.py [--config config/experiments/reconstruct_3d.yaml] [--tag ...]

Field: gauss3d (setting validated by the held-out-section test). Each section's TIC + log1p MSI is smoothed in
xy (normalised by tissue support); the value at reference point (y, x, z) is the Gaussian-in-z weighted mean
of all sections sampled at (y, x) through their affines. Evaluated on an output grid (xy = MSI pixel size,
z = grid_z_um) for display and tracking only; nothing is fitted to this grid. Between-section values are
interpolation: trust is bounded by the held-out-section r at the dataset's spacing.

Preprocessing: merged close m/z, TIC + log1p, per-section per-channel median centring,
so values are relative to each section's median: spatial redistribution along z, not absolute level.
m/z picked from the data: top-1 marker per 3D niche (niches_run) + the n_z_varying channels whose spatial
pattern is most consistent between registered adjacent sections (mean Pearson r, z-smoothness).

Tables: channels.csv (picked m/z + why), z_profiles.csv (per m/z / z: mean over supported tissue, q25, q75)
Volumes: volumes/<ds>_<mz>.tif (Z, Y, X float32, NaN outside support; ImageJ calibration in um);
         volumes/sections_<ds>.npz: each measured section alone on the same xy grid (xy smoothing only), z_um
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from vimet.data.volume import load_volume, merge_close_channels, prep_section
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/reconstruct_3d.yaml")
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
markers = pd.read_csv(Path(cfg["niches_run"]) / "tables" / "markers.csv")
(run.root / "volumes").mkdir(exist_ok=True)
ann = pd.read_csv(Path(cfg["annotate_run"]) / "tables" / "annotations.csv")
ann["isotope"] = ann.isotope_of.fillna("").ne("") & ann.label.str.contains("13C")


def is_isotope(ds, merged):                                       # merged name "m/z a/m/z b": all parts isotopes
    parts = ["m/z " + x for x in merged.replace("m/z ", "").split("/")]
    a = ann[(ann.dataset == ds) & ann.channel.isin(parts)]
    return len(a) > 0 and bool(a.isotope.all())


def label_of(ds, merged):
    first = "m/z " + merged.replace("m/z ", "").split("/")[0]
    a = ann[(ann.dataset == ds) & (ann.channel == first)]
    return a.label.iloc[0].replace(first, merged) if len(a) else merged


ch_rows, prof_rows = [], []
for ds in cfg["datasets"]:
    vol = load_volume(ds)
    ch = vol.sections[0].channels
    groups = merge_close_channels(ch.name.str.replace("m/z ", "").astype(float).to_numpy(), cfg["merge_tol_da"])
    names = ["/".join(ch.name.iloc[g]) for g in groups]
    pp = [prep_section(s, groups, cfg["tic_floor"], center=True, band_px=cfg["border_band_px"]) for s in vol.sections]
    sm = [(N, m) for N, m, _ in pp]
    smooth_r = []                                                  # z-smoothness of each channel's spatial pattern
    for t in range(len(sm) - 1):
        rc = np.argwhere(pp[t][2])                                 # interior only: edge ions are not z-structure
        p = np.rint(vol.to_pixel(t + 1, vol.coords_um(t, rc.astype(float)))).astype(int)
        h, w = sm[t + 1][1].shape
        ok = (p[:, 0] >= 0) & (p[:, 0] < h) & (p[:, 1] >= 0) & (p[:, 1] < w)
        ok[ok] = pp[t + 1][2][p[ok, 0], p[ok, 1]]
        A, B = sm[t][0][:, rc[ok, 0], rc[ok, 1]], sm[t + 1][0][:, p[ok, 0], p[ok, 1]]
        smooth_r.append([np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan for x, y in zip(A, B)])
    ratio = np.nanmean(np.array(smooth_r), 0)
    picks = {}
    for mz in markers[(markers.dataset == ds) & (markers["rank"] == 1)].channel.unique():
        if not is_isotope(ds, mz):
            picks.setdefault(names.index(mz), "niche marker")
    for c in np.argsort(-ratio):
        if len([k for k, v in picks.items() if v == "z-smooth"]) >= cfg["n_z_varying"]:
            break
        if not is_isotope(ds, names[int(c)]):
            picks.setdefault(int(c), "z-smooth")
    for c, why in picks.items():
        ch_rows.append(dict(dataset=ds, channel=names[c], label=label_of(ds, names[c]), why=why,
                            z_smoothness_r=float(ratio[c])))
    idx = sorted(picks)
    print(f"{ds}: {[names[c] for c in idx]}", flush=True)

    sxy = cfg["sigma_xy_px"]
    smooth = []
    for N, m in sm:
        smooth.append((np.stack([ndimage.gaussian_filter(N[c], sxy) for c in idx]),
                       ndimage.gaussian_filter(m.astype(np.float32), sxy)))
    # output grid: bounding box of all sections' tissue in reference um
    pts = np.concatenate([vol.coords_um(i, np.argwhere(m).astype(float)) for i, (_, m) in enumerate(sm)])
    g = cfg["grid_xy_um"]
    ys = np.arange(pts[:, 0].min(), pts[:, 0].max() + g, g)
    xs = np.arange(pts[:, 1].min(), pts[:, 1].max() + g, g)
    YX = np.stack(np.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
    z = vol.z_um
    sz = cfg["sigma_z_rel"] * float(np.median(np.diff(z)))
    zs = np.arange(z.min(), z.max() + 1e-6, cfg["grid_z_um"])
    at = []
    for j, (num, den) in enumerate(smooth):
        p = vol.to_pixel(j, YX).T
        at.append((np.stack([ndimage.map_coordinates(c, p, order=1, cval=0) for c in num], 1),
                   ndimage.map_coordinates(den, p, order=1, cval=0)))
    meas = np.full((len(z), len(idx), len(ys), len(xs)), np.nan, np.float32)   # each section alone, same grid
    for j, (num_j, den_j) in enumerate(at):
        okj = den_j >= cfg["min_support"]
        vj = num_j / np.maximum(den_j, 1e-6)[:, None]
        vj[~okj] = np.nan
        meas[j] = vj.T.reshape(len(idx), len(ys), len(xs))
    np.savez_compressed(run.root / "volumes" / f"sections_{ds}.npz", measured=meas, z_um=np.asarray(z),
                        grid_z_um=zs, channels=np.array([names[c] for c in idx], object))
    V = np.full((len(idx), len(zs), len(ys), len(xs)), np.nan, np.float32)
    for k, zz in enumerate(zs):
        acc, ws, gs = 0.0, 0.0, 0.0
        for j in range(len(z)):
            if abs(z[j] - zz) > cfg["z_cutoff_sigma"] * sz:
                continue
            w = np.exp(-0.5 * ((z[j] - zz) / sz) ** 2)
            acc, ws, gs = acc + w * at[j][0], ws + w * at[j][1], gs + w
        sup = ws / max(gs, 1e-9)
        val = acc / np.maximum(ws, 1e-6)[:, None]
        ok = sup >= cfg["min_support"]
        val[~ok] = np.nan
        V[:, k] = val.T.reshape(len(idx), len(ys), len(xs))
        for i, c in enumerate(idx):
            v = val[ok, i]
            if len(v):
                prof_rows.append(dict(dataset=ds, channel=names[c], z_um=zz, mean=float(v.mean()),
                                      q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)), n_px=int(ok.sum())))
    for i, c in enumerate(idx):
        tifffile.imwrite(run.root / "volumes" / f"{ds}_{names[c].replace('m/z ', 'mz').replace('/', '+')}.tif", V[i], imagej=True,
                         resolution=(1 / g, 1 / g), metadata={"axes": "ZYX", "unit": "um", "spacing": cfg["grid_z_um"]})
    run.save_csv(pd.DataFrame(ch_rows), "channels")
    run.save_csv(pd.DataFrame(prof_rows), "z_profiles")
    print(f"{ds}: volume {V.shape[1:]} (z, y, x) written", flush=True)
