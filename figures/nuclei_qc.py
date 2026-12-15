"""Supp. Fig. S3c: nuclear segmentation quality, wild-type triomic brain (descriptive, no test).

    python figures/nuclei_qc.py

  windows   four 156 µm windows from sparse to densest nuclear coverage (10th, 50th, 90th, 99.5th percentile of the
            local nuclear area fraction), immunofluorescence, NF-L red / histone H3 green (top) and with segmented nuclei outlined (bottom)
  Also prints: share of nuclei with two intensity peaks (3000 random nuclei) and share of bright stain peaks
  outside every nucleus.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import find_boundaries

from vimet.data import load_sample
from vimet.viz.plots import spatial_panels
from vimet.viz.style import use_style

use_style()
DS, SID, HALF, Q = "mouse_brain_ad_triomic", "wt1", 30, (10, 50, 90, 99.5)
s = load_sample(DS, SID)
G, N = np.asarray(s.guide[:2], float), np.asarray(s.nuclei); g = G[1]      # g = nuclear channel (segmented)
um = s.guide_um_per_px if hasattr(s, "guide_um_per_px") else 2.6

# summary numbers
gs = ndi.gaussian_filter(g, 0.7)
objs = ndi.find_objects(N)
ids = np.random.default_rng(0).choice(np.nonzero([o is not None for o in objs])[0] + 1, 3000, replace=False)
multi = np.mean([len(peak_local_max(np.where(N[objs[i - 1]] == i, gs[objs[i - 1]], 0), min_distance=2,
                                    threshold_rel=0.6, labels=(N[objs[i - 1]] == i).astype(int))) >= 2 for i in ids])
pk = peak_local_max(gs, min_distance=2, threshold_abs=np.percentile(gs[N > 0], 25))
missed = 1 - (N[pk[:, 0], pk[:, 1]] > 0).mean()

D = ndi.uniform_filter((N > 0).astype(float), 2 * HALF)
lo, hi = np.percentile(g, [1, 99.5])
panels, rows = [], []
cen = [np.unravel_index(np.argmin(np.abs(D - np.percentile(D[D > 0.02], q))), D.shape) for q in Q]
for show_outline in (False, True):
    for q, (r, c) in zip(Q, cen):
        sl = (slice(r - HALF, r + HALF), slice(c - HALF, c + HALF))
        p = dict(image=G[(slice(None),) + sl], kind="if", channels=["NF-L", "Histone H3"], um_per_px=um,
                 name=f"q{q}_{'outlined' if show_outline else 'stain'}")
        if show_outline:                                           # same convention as Fig. 2d-e
            p.update(outline=find_boundaries(N[sl], mode="inner"), outline_color="white")
        panels.append(p)
        if not show_outline:
            rows.append(dict(percentile=q, row=r, col=c, area_fraction=float(D[r, c]),
                             nuclei=int(len(np.unique(N[sl])) - 1)))
spatial_panels(panels, "nuclei_qc/windows", ncols=4, panel_size=2.6,
               col_labels=["Sparse", "Typical", "Dense", "Densest"],
               row_labels=["Immuno-" + chr(10) + "fluorescence", "Segmented" + chr(10) + "nuclei"],   # two lines: fit the row height
               source_data=pd.DataFrame(rows).assign(multi_peak_share=multi, unlabelled_peak_share=missed))
print(pd.DataFrame(rows).to_string(), f"\nmulti-peak {multi:.3f}  unlabelled bright peaks {missed:.3f}")
