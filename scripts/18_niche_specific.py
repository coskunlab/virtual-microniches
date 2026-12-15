"""Split within-niche readout shifts into tissue-wide (median over niches) and niche-specific (residual).

    python scripts/18_niche_specific.py [--config config/experiments/niche_specific.yaml] [--tag ...]

Rule: residual = diff - median_niches(diff) per sample x readout; headline rule
as in showcases 3-4 (AD: both replicates same sign, |x| >= thr; clozapine: monotonic, |high| >= thr).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niche_specific.yaml")
ap.add_argument("--tag")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
src = ROOT / cfg["condition_run"]
ccfg = load_yaml(src / "config.yaml")
thr = cfg["headline_composition_sd"]

c = pd.read_csv(src / "tables/composition.csv")
c = c[~c.no_readout & c.comparable & c["diff"].notna()].copy()
c["wide"] = c.groupby(["dataset", "sample", "readout"])["diff"].transform("median")
c["resid"] = c["diff"] - c["wide"]


def passes(vals, ds):
    """vals: dict sample -> value (non-reference samples)."""
    dc = ccfg["datasets"][ds]
    if dc["reference"] == "WT":
        v = np.array([vals.get(s, np.nan) for s in dc["samples"] if dc["group"][s] != "WT"])
        return bool(np.all(np.isfinite(v)) and (np.all(v >= thr) or np.all(v <= -thr)))
    lo, hi = vals.get("dose_low", np.nan), vals.get("dose_high", np.nan)
    return bool(np.isfinite(lo) and np.isfinite(hi) and np.sign(lo) == np.sign(hi - lo) and abs(hi) >= thr)


rows = []
for (ds, k, r), g in c.groupby(["dataset", "niche", "readout"]):
    d = dict(zip(g["sample"], g["resid"]))
    rows.append(dict(dataset=ds, niche=k, readout=r, **{f"resid_{s}": v for s, v in d.items()},
                     **{f"diff_{s}": v for s, v in zip(g["sample"], g["diff"])}, niche_specific=passes(d, ds)))
spec = pd.DataFrame(rows)
wide = []
for (ds, r), g in c.drop_duplicates(["dataset", "sample", "readout"]).groupby(["dataset", "readout"]):
    d = dict(zip(g["sample"], g["wide"]))
    wide.append(dict(dataset=ds, readout=r, **{f"wide_{s}": v for s, v in d.items()}, tissue_wide=passes(d, ds)))
wide = pd.DataFrame(wide)
run.save_csv(spec, "niche_specific")
run.save_csv(wide, "tissue_wide")
pd.set_option("display.width", 250)
print(wide[wide.tissue_wide].round(2).to_string())
print(spec[spec.niche_specific].round(2).to_string())
print("run:", run.root)
