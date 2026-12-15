"""Re-segment nuclei with Mesmer (tuned to split merges at 2.6 um/px), then drop elongated
vessel-like objects. Writes data/processed/<dataset>/<sample>/nuclei_mesmer.tif (+ stats).
Original masks in data/raw are left untouched. Skips samples that are already done.

    python scripts/02_segment_nuclei.py [--only <dataset> ...]

Settings were chosen on 3 crops of mouse_brain_ad_triomic/ad1 (outputs/qc/nuclei_seg_test/):
vs the old masks, merged objects 20-29% -> 4-7%, missed nuclear peaks 3-5% -> 2-3%.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential

from vimet.data import load_sample, sample_ids
from vimet.utils.config import ROOT, paths

MESMER_PY = os.environ.get("MESMER_PYTHON", "python")   # Python of the environment with Mesmer (DeepCell)
WORKER = ROOT / "src" / "vimet" / "data" / "mesmer_worker.py"
MOUSE = ["mouse_brain_ad_triomic", "mouse_brain_clozapine", "mouse_brain_ad_reps",
         "mouse_brain_ad_he", "mouse_brain_respair"]
NUCLEAR_GUIDE_CHANNEL = 1  # Histone H2A.X


MIN_AREA_PX = 5  # ~34 um^2 at 2.6 um/px; smaller objects are noise or split fragments


def filter_objects(lab):
    """Remove tiny fragments and elongated / branched objects (vessel walls are bright in H2A.X)."""
    small, vessel = [], []
    for p in regionprops(lab):
        if p.area < MIN_AREA_PX:
            small.append(p.label)
        elif p.area >= 15 and (p.solidity < 0.7 or p.major_axis_length > 3.5 * max(p.minor_axis_length, 1)):
            vessel.append(p.label)
    lab[np.isin(lab, small + vessel)] = 0
    return relabel_sequential(lab)[0], len(small), len(vessel)


def clip_to_tissue(lab, tissue):
    """Drop nuclei whose centroid lies outside the tissue border."""
    ids = np.arange(1, lab.max() + 1)
    cen = np.round(ndi.center_of_mass(np.ones_like(lab), lab, ids)).astype(int)
    outside = ids[~tissue[cen[:, 0], cen[:, 1]]]
    lab[np.isin(lab, outside)] = 0
    return relabel_sequential(lab)[0], len(outside)


ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
ap.add_argument("--reclip", action="store_true", help="only re-apply tissue clipping to existing masks")
args = ap.parse_args()

for ds in args.only or MOUSE:
    for sid in sample_ids(ds):
        out_dir = paths()["data_processed"] / ds / sid
        out_tif = out_dir / "nuclei_mesmer.tif"
        if args.reclip:
            s = load_sample(ds, sid)
            stats = json.loads((out_dir / "nuclei_mesmer_stats.json").read_text())
            if "n_removed_outside_tissue" not in stats:
                lab, n_out = clip_to_tissue(tifffile.imread(out_tif), s.tissue_mask())
                tifffile.imwrite(out_tif, lab.astype(np.uint32), compression="zlib")
                stats.update(n_nuclei=int(lab.max()), n_removed_outside_tissue=n_out)
                (out_dir / "nuclei_mesmer_stats.json").write_text(json.dumps(stats, indent=2))
            print("reclipped", ds, sid, stats, flush=True)
            continue
        if out_tif.exists():
            print("skip", ds, sid, flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        s = load_sample(ds, sid)
        npz, npy = out_dir / "_nuclear_in.npz", out_dir / "_labels_raw.npy"
        np.savez(npz, nuclear=s.guide[NUCLEAR_GUIDE_CHANNEL].astype(np.float32), mpp=s.guide_um_per_px)
        print("segmenting", ds, sid, s.guide.shape, flush=True)
        with open(out_dir / "mesmer_stderr.log", "w") as log:  # TF is very noisy on stderr
            subprocess.run([MESMER_PY, str(WORKER), str(npz), str(npy)], check=True, stderr=log)
        lab, n_small, n_vessel = filter_objects(np.load(npy))
        lab, n_out = clip_to_tissue(lab, s.tissue_mask())
        tifffile.imwrite(out_tif, lab.astype(np.uint32), compression="zlib")
        areas = np.bincount(lab.ravel())[1:]
        stats = dict(n_nuclei=int(lab.max()), n_removed_small=n_small, n_removed_vessel_like=n_vessel,
                     n_removed_outside_tissue=n_out,
                     median_area_px=float(np.median(areas)), um_per_px=s.guide_um_per_px)
        (out_dir / "nuclei_mesmer_stats.json").write_text(json.dumps(stats, indent=2))
        npz.unlink(); npy.unlink()
        print("done", ds, sid, stats, flush=True)
