"""Load every sample of every dataset through vimet.data and report shapes / consistency.

    python scripts/01_check_data.py [--only <dataset> ...]

Writes outputs/qc/data_check.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from vimet.data import load_sample, sample_ids
from vimet.utils.config import list_datasets, paths

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
args = ap.parse_args()

rows = []
for ds in args.only or list_datasets():
    for sid in sample_ids(ds):
        s = load_sample(ds, sid)
        msi, guide = s.msi, s.guide
        ratio = (guide.shape[1] / msi.shape[1], guide.shape[2] / msi.shape[2])
        r = dict(dataset=ds, sample=sid, msi_shape=msi.shape, guide_shape=guide.shape,
                 grid_ratio=f"{ratio[0]:.2f}x{ratio[1]:.2f}",
                 n_channels=len(s.channels), modalities=dict(s.channels["modality"].value_counts()),
                 n_nuclei=int(s.nuclei.max()) if s.nuclei is not None else None,
                 n_border_polys=len(s.border_polygons))
        if s.border_polygons:
            import numpy as np
            v = np.concatenate(s.border_polygons)
            tol = 0.03 * np.array(guide.shape[1:])  # hand-drawn borders overshoot image edges slightly
            r["border_in_guide"] = bool((v.min(0) >= -tol).all() and (v.max(0) <= guide.shape[1:] + tol).all())
            r["tissue_frac"] = round(float(s.tissue_mask().mean()), 3)
        rows.append(r)
        print({k: r[k] for k in ("dataset", "sample", "msi_shape", "guide_shape", "grid_ratio", "n_nuclei")}, flush=True)
        del s

out = paths()["outputs"] / "qc"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "data_check.csv", index=False)
print("wrote", out / "data_check.csv")
