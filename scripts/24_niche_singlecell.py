"""Single-cell (nucleus-level) features within lipid niches.

    python scripts/24_niche_singlecell.py [--config config/experiments/niche_singlecell.yaml] [--tag ...]

Per nucleus: area, eccentricity, nuclear IF intensity, NF-L-rich surround (ring outside nucleus), nuclear class
(2-component GMM per tissue on log area + nuclear intensity), niche and pixel context (MSI pixel of centroid).
Validation: Spearman(fraction large-class nuclei per pixel, MALDI-IHC NeuN) over pixels with >= 2 nuclei.
Condition comparison per niche: median area, median surround, large-class fraction; tissue-wide / niche-specific.
Writes tables/nuclei.csv, validation.csv, niche_features.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.measure import regionprops_table
from skimage.segmentation import expand_labels
from sklearn.mixture import GaussianMixture

from vimet.data import load_sample
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niche_singlecell.yaml")
ap.add_argument("--tag")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
src = ROOT / cfg["condition_run"]
ccfg = load_yaml(src / "config.yaml")
prof = pd.read_csv(src / "tables/niche_profile.csv")


def scale(x, ref):
    lo, hi = np.percentile(ref, [1, 99])
    return (x - lo) / (hi - lo)


allnuc, val = [], []
if cfg.get("reuse_nuclei"):                         # recompute comparisons only, from a previous run's tables
    val = pd.read_csv(ROOT / cfg["reuse_nuclei"] / "tables/validation.csv").drop(columns="passes").to_dict("records")
for ds, dc in ({} if cfg.get("reuse_nuclei") else ccfg["datasets"]).items():
    L = np.load(src / f"labels_{ds}.npz")
    ok = set(prof[(prof.dataset == ds) & prof.comparable].niche)
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        nuc = np.asarray(s.nuclei).astype(np.int64)
        H, W = nuc.shape
        g = np.asarray(s.guide, np.float32)
        tm = s.tissue_mask((H, W))
        um = s.cfg["guide"]["um_per_px"]
        p = pd.DataFrame(regionprops_table(nuc, intensity_image=g[1], properties=(
            "label", "centroid", "area", "eccentricity", "intensity_mean")))
        p["area_um2"] = p.area * um ** 2
        r0, r1 = cfg["ring_px"]
        e1, e3 = expand_labels(nuc, r0), expand_labels(nuc, r1)
        ring = np.where(e1 == 0, e3, 0)
        cnt = np.bincount(ring.ravel(), minlength=nuc.max() + 1)
        sm = np.bincount(ring.ravel(), weights=g[0].ravel(), minlength=nuc.max() + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p["surround"] = scale((sm / cnt)[p.label], g[0][tm])
        p["nuc_int"] = scale(p.intensity_mean, g[1][tm])
        a0, a1 = cfg["area_um2"]
        p = p[(p.area_um2 >= a0) & (p.area_um2 <= a1) & p.surround.notna()].copy()
        h, w = L[f"shape_{sid}"]
        rc, lab = L[f"rc_{sid}"], L[f"L_{sid}"]
        grid = -np.ones((h, w), int)
        grid[rc[:, 0], rc[:, 1]] = lab
        p["r"] = np.clip((p["centroid-0"] * h / H).astype(int), 0, h - 1)
        p["c"] = np.clip((p["centroid-1"] * w / W).astype(int), 0, w - 1)
        p["niche"] = grid[p.r, p.c]
        p = p[p.niche >= 0]
        X = np.c_[np.log(p.area_um2), p.nuc_int]
        X = (X - X.mean(0)) / X.std(0)
        gm = GaussianMixture(2, random_state=0, n_init=3).fit(X)
        big = int(np.argmax(gm.means_[:, 0]))
        p["large"] = gm.predict(X) == big
        # pixel context: validation marker (raw MSI, Spearman is rank-based)
        mk = cfg["validation_marker"][ds]
        ci = [i for i, c in enumerate(s.channels.name) if c == mk][0]
        msi = np.asarray(s.msi[ci], np.float32)
        assert msi.shape == (h, w), (msi.shape, h, w)
        p["pixel_NeuN"] = msi[p.r, p.c]
        px = p.groupby(["r", "c"]).agg(n=("large", "size"), frac=("large", "mean"), neun=("pixel_NeuN", "first"))
        px = px[px.n >= 2]
        rho, pv = spearmanr(px.frac, px.neun)
        val.append(dict(dataset=ds, sample=sid, n_pixels=len(px), spearman=rho, p=pv, n_nuclei=len(p),
                        large_frac=p.large.mean(),
                        large_area=p[p.large].area_um2.median(), small_area=p[~p.large].area_um2.median()))
        print(val[-1], flush=True)
        p = p.assign(dataset=ds, sample=sid, condition=dc["group"][sid], comparable=p.niche.isin(ok))
        allnuc.append(p[["dataset", "sample", "condition", "label", "centroid-0", "centroid-1", "r", "c", "niche",
                         "comparable", "area_um2", "eccentricity", "nuc_int", "surround", "large", "pixel_NeuN"]])

nucs = pd.concat(allnuc) if allnuc else pd.read_csv(ROOT / cfg["reuse_nuclei"] / "tables/nuclei.csv")
run.save_csv(nucs, "nuclei")
v = pd.DataFrame(val)
v["passes"] = v.spearman > 0
run.save_csv(v, "validation")

f = (nucs[nucs.comparable].groupby(["dataset", "sample", "condition", "niche"])
     .agg(n=("area_um2", "size"), area=("area_um2", "median"), surround=("surround", "median"),
          large_frac=("large", "mean")).reset_index())
thr = cfg["headline_rel"]
out = []
for ds, dc in ccfg["datasets"].items():
    t = f[f.dataset == ds]
    keep = t.groupby("niche").n.min()
    keep = set(keep[keep >= cfg["min_nuclei"]].index)
    t = t[t.niche.isin(keep)]
    ref = t[t.condition == dc["reference"]].set_index("niche")
    for x in [x for x in dc["samples"] if dc["group"][x] != dc["reference"]]:
        q = t[t["sample"] == x].set_index("niche")
        for feat in ("area", "surround", "large_frac"):
            if feat == "surround":                     # scaled intensity: difference
                lr = q[feat] - ref[feat]
            elif feat == "large_frac" and not v.set_index("dataset").passes.loc[[ds]].all():
                continue                                # class not validated in every tissue of this dataset
            else:
                lr = np.log(q[feat] / ref[feat])
            out.append(pd.DataFrame(dict(dataset=ds, sample=x, feature=feat, niche=lr.index, log_ratio=lr.to_numpy())))
rel = pd.concat(out)
rel["wide"] = rel.groupby(["dataset", "sample", "feature"]).log_ratio.transform("median")
rel["specific"] = rel.log_ratio - rel.wide
lin = rel.feature != "surround"                     # log-ratio features -> percent; surround stays a difference
for c in ("wide", "specific"):
    rel.loc[lin, c] = np.expm1(rel.loc[lin, c])


def passes(vv, ds):
    if ccfg["datasets"][ds]["reference"] == "WT":
        a = np.array(list(vv.values()))
        return bool(np.all(a >= thr) or np.all(a <= -thr))
    lo, hi = vv["dose_low"], vv["dose_high"]
    return bool(np.sign(lo) == np.sign(hi - lo) and abs(hi) >= thr)


hd = [dict(dataset=ds, feature=ft, niche=k, headline=passes(dict(zip(g["sample"], g.specific)), ds))
      for (ds, ft, k), g in rel.groupby(["dataset", "feature", "niche"])]
rel = rel.merge(pd.DataFrame(hd), on=["dataset", "feature", "niche"])
run.save_csv(f, "niche_features")
run.save_csv(rel, "changes")
pd.set_option("display.width", 220)
print(v.round(3).to_string())
print(rel.round(3).to_string())
print("run:", run.root)
