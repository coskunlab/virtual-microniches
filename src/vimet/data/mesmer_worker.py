"""Tiled Mesmer nuclear segmentation. Runs in the separate `mesmer` conda env (deepcell/TF), so it
imports nothing from vimet. Called by scripts/02_segment_nuclei.py:

    <mesmer-python> mesmer_worker.py in.npz out.npy

in.npz: `nuclear` (H, W) float32, `mpp` (um/px). Tiles of TILE px with MARGIN px context; a nucleus is
kept from the tile whose core contains its centroid, so tile seams do not split or duplicate nuclei.
"""
import sys
import time

import numpy as np
from deepcell.applications import Mesmer
from scipy import ndimage as ndi

TILE, MARGIN = 1024, 64
POSTPROCESS = dict(maxima_threshold=0.02, maxima_smooth=0, interior_threshold=0.1, small_objects_threshold=3)


def main(in_path, out_path):
    d = np.load(in_path)
    nuc, mpp = d["nuclear"].astype(np.float32), float(d["mpp"])
    H, W = nuc.shape
    out = np.zeros((H, W), np.int32)
    app = Mesmer()
    next_id, t0 = 1, time.time()
    tiles = [(r, c) for r in range(0, H, TILE) for c in range(0, W, TILE)]
    for k, (r, c) in enumerate(tiles):
        r0, c0 = max(r - MARGIN, 0), max(c - MARGIN, 0)
        r1, c1 = min(r + TILE + MARGIN, H), min(c + TILE + MARGIN, W)
        crop = nuc[r0:r1, c0:c1]
        if crop.max() <= 0:
            continue
        img = np.stack([crop, crop], -1)[None]
        lab = app.predict(img, image_mpp=mpp, compartment="nuclear", postprocess_kwargs_nuclear=POSTPROCESS)[0, ..., 0]
        ids = np.arange(1, lab.max() + 1)
        if len(ids) == 0:
            continue
        cents = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids))
        cr, cc = cents[:, 0] + r0, cents[:, 1] + c0
        keep = ids[(cr >= r) & (cr < r + TILE) & (cc >= c) & (cc < c + TILE)]
        remap = np.zeros(lab.max() + 1, np.int32)
        remap[keep] = np.arange(next_id, next_id + len(keep))
        next_id += len(keep)
        new = remap[lab]
        view = out[r0:r1, c0:c1]
        view[(new > 0) & (view == 0)] = new[(new > 0) & (view == 0)]
        print(f"tile {k + 1}/{len(tiles)} nuclei={next_id - 1} {time.time() - t0:.0f}s", flush=True)
    np.save(out_path, out)
    print("MESMER_DONE", out_path, next_id - 1, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
