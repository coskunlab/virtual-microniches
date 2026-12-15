"""Select the ions of a three-dimensional DESI dataset from its centroided spectra.

    python scripts/prep_3d/select_ions_3d.py crc --src <Colorectal_Adenocarcinoma.h5>
    python scripts/prep_3d/select_ions_3d.py livermet --src <dir with *-centroid.imzML> --top 75

Bins (0.01 Da; the colorectal file is already binned) are ranked by total intensity over all sections and
cut at the knee of the ranking. --top keeps the N most intense bins instead (they lie above the knee).
Writes ions_ranked.csv (all bins), ions_selected.csv (in m/z order, the order of the section images) and
ions_summary.json to data/processed/<dataset>/prep_3d/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vimet.data.ions import BIN_WIDTH_DA, bin_key, knee_from_scores  # noqa: E402

DATASETS = {"crc": "human_crc_desi3d", "livermet": "human_livermet_desi3d"}


def totals_crc(h5_path):
    import h5py
    with h5py.File(h5_path, "r") as f:
        mz = f["mz"][()].ravel()
        total = np.zeros(len(mz))
        for name in sorted(f["data"], key=lambda s: int(s[1:])):
            total += f[f"data/{name}/x"][()].sum(axis=(1, 2))
    return pd.DataFrame({"channel_idx": np.arange(len(mz)), "mz": mz, "total_intensity": total})


def totals_livermet(raw_dir):
    from pyimzml.ImzMLParser import ImzMLParser
    acc = {}
    files = sorted(Path(raw_dir).glob("*-centroid.imzML"))
    for i, path in enumerate(files, 1):
        p = ImzMLParser(str(path))
        for idx in range(len(p.coordinates)):
            mz, inten = p.getspectrum(idx)
            keys, sums = np.unique(bin_key(mz), return_inverse=True)
            s = np.bincount(sums, weights=inten)
            for k, v in zip(keys, s):
                acc[k] = acc.get(k, 0.0) + float(v)
        print(f"[{i}/{len(files)}] {path.stem}: {len(acc)} bins so far")
    keys = np.array(sorted(acc))
    return pd.DataFrame({"bin_key": keys, "mz": keys * BIN_WIDTH_DA,
                         "total_intensity": [acc[k] for k in keys]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--top", type=int, default=None)
    a = ap.parse_args()

    df = totals_crc(a.src) if a.dataset == "crc" else totals_livermet(a.src)
    ranked = df.sort_values("total_intensity", ascending=False, kind="stable").reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    k_knee = knee_from_scores(ranked["total_intensity"].to_numpy())
    k = a.top if a.top else k_knee
    if k > k_knee:
        print(f"note: --top {k} goes beyond the knee ({k_knee})")
    selected = ranked.head(k).sort_values("mz").reset_index(drop=True)

    out = ROOT / "data" / "processed" / DATASETS[a.dataset] / "prep_3d"
    out.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out / "ions_ranked.csv", index=False)
    selected.to_csv(out / "ions_selected.csv", index=False)
    summary = {"n_bins": int(len(ranked)), "n_knee": int(k_knee), "n_selected": int(k),
               "bin_width_da": BIN_WIDTH_DA,
               "mz_range_selected": [float(selected.mz.min()), float(selected.mz.max())],
               "mz_range_all": [float(df.mz.min()), float(df.mz.max())]}
    (out / "ions_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
