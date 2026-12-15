"""Sub-pixel niche borders against bicubic (pre-registered).

    python scripts/52_subpixel_borders.py [--test_run outputs/runs/subpixel_2d/<run>] [--tag ...]

Uses the frozen test crops of scripts/50 (IF of the scored protein, bicubic, sub-pixel). Each image is smoothed
(Gaussian, sigma 2 IF px), split by its own Otsu threshold into high / low, and its border compared with the IF border:
symmetric mean nearest-border distance (um, primary) and Dice of the high region (secondary).
Test: one-sided Wilcoxon over crops that sub-pixel distance < bicubic distance.
Tables: borders.csv, tests.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from scipy.stats import wilcoxon
from skimage.filters import threshold_otsu

from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--test_run", default="outputs/runs/subpixel_2d/20261130_201447_test")
ap.add_argument("--tag", default="")
args = ap.parse_args()
CFG = dict(test_run=args.test_run, sigma_px=2, um_per_px=2.6, alpha=0.05)
run = start_run("subpixel_borders", CFG, args.tag)


def region(a):
    s = gaussian_filter(a.astype(np.float64), CFG["sigma_px"])
    return s > threshold_otsu(s)


def border(m):
    return m & ~binary_erosion(m, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]), border_value=1)


def sym_dist(b, ref):
    if not b.any() or not ref.any():
        return np.nan
    d_ref, d_b = distance_transform_edt(~ref), distance_transform_edt(~b)
    return 0.5 * (d_ref[b].mean() + d_b[ref].mean()) * CFG["um_per_px"]


rows = []
for f in sorted((ROOT / args.test_run / "crops").glob("*.npz")):
    sample, rest = f.stem.split("_", 1)
    target, crop = rest.rsplit("_", 1)
    z = np.load(f)
    truth = region(z["IF"]); tb = border(truth)
    for method in ["subpixel", "bicubic"]:
        m = region(z[method])
        rows.append(dict(sample=sample, target=target, crop=int(crop), method=method,
                         border_distance_um=sym_dist(border(m), tb),
                         dice=2 * (m & truth).sum() / (m.sum() + truth.sum())))
df = pd.DataFrame(rows)
w = df.pivot_table(index=["sample", "target", "crop"], columns="method", values=["border_distance_um", "dice"])
tests = []
for metric, alt in [("border_distance_um", "less"), ("dice", "greater")]:
    a, b = w[(metric, "subpixel")], w[(metric, "bicubic")]
    p = wilcoxon(a, b, alternative=alt).pvalue
    tests.append(dict(metric=metric, n=len(a), subpixel_median=a.median(), bicubic_median=b.median(),
                      better_in=int(((a < b) if alt == "less" else (a > b)).sum()), p_one_sided=p,
                      primary=metric == "border_distance_um",
                      result=("PASS" if p < CFG["alpha"] else "FAIL") if metric == "border_distance_um" else ""))
    for t in ["MBP", "Histone_H2A.X"]:
        k = w.index.get_level_values("target") == t
        tests.append(dict(metric=f"{metric} [{t}]", n=int(k.sum()), subpixel_median=a[k].median(), bicubic_median=b[k].median(),
                          better_in=int(((a[k] < b[k]) if alt == "less" else (a[k] > b[k])).sum())))
tests = pd.DataFrame(tests)
(run.root / "tables").mkdir(exist_ok=True)
tests.to_csv(run.root / "tables" / "tests.csv", index=False)
df.to_csv(run.root / "tables" / "borders.csv", index=False)
print(tests.round(4).to_string())
