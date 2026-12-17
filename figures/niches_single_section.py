"""Single-section niches next to the 3D niches on the same sections (Fig. 6 spatial panels).

    python figures/niches_single_section.py

Reads the label maps saved by scripts/25_niches_he.py (single_vs_3d_<dataset>.npz: per section the niches clustered
from that section alone, in-plane smoothing only, same K, and the 3D niches on the same MSI grid).
Panels (outputs/figures/niches_single_section/):
  maps_<dataset>   top: single-section niches, labels matched to the 3D labels of that section by maximum overlap
                   (Hungarian); bottom: the same map where it disagrees with the 3D niches (agreeing pixels light grey).
                   Sections are ones shown in Fig. 5b,c (3D maps not repeated here). Edge niches (>= 50 % of pixels
                   within 3 px of the tissue edge) are grey in the top row, blank in the bottom row; the rule is
                   applied to each fit separately. Titles: adjusted Rand index and % of non-edge pixels that differ.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from vimet.utils.config import paths
from vimet.viz import plots
from vimet.viz.style import use_style

R = paths()["outputs"] / "runs"
run = sorted((R / "niches_he").glob("*_full"))[-1]
use_style()
DS = {"human_livermet_desi3d": "Liver metastasis", "human_crc_desi3d": "Colorectal adenocarcinoma"}
EDGE_PX, EDGE_FRAC, N_SEC = 3, 0.5, 3
NAMES = {k: f"Niche {k + 1}" for k in range(50)}              # numbered from 1 on figures


def edge_niches(maps):
    near, tot = {}, {}
    for g in maps:
        tis = g >= 0
        e = (ndimage.distance_transform_edt(tis) <= EDGE_PX) & tis
        for k in np.unique(g[tis]):
            near[k] = near.get(k, 0) + int((g[e] == k).sum())
            tot[k] = tot.get(k, 0) + int((g[tis] == k).sum())
    return {k for k in tot if near[k] >= EDGE_FRAC * tot[k]}


for ds, name in DS.items():
    Z = np.load(run / f"single_vs_3d_{ds}.npz")
    sids = sorted((k[len("single_"):] for k in Z.files if k.startswith("single_")), key=lambda s: int(s.lstrip("s")))
    m3 = [Z[f"3d_{s}"] for s in sids]
    edge3 = edge_niches(m3)                                        # 3D edge niches over the whole stack
    shown = np.linspace(0, len(sids) - 1, 6).astype(int)            # the six sections of Fig. 5b,c (niches_3d.py)
    pick = shown[[1, 3, 4]]
    top, bottom, rows = [], [], []
    for i in pick:
        s = sids[i]
        g3, g2 = Z[f"3d_{s}"].copy(), Z[f"single_{s}"].copy()
        tis = (g3 >= 0) & (g2 >= 0)
        K = int(max(g3.max(), g2.max())) + 1
        ov = np.zeros((K, K))
        np.add.at(ov, (g2[tis], g3[tis]), 1)
        a, b = linear_sum_assignment(-ov)
        lut = np.arange(K)
        lut[a] = b
        g2 = np.where(g2 >= 0, lut[np.maximum(g2, 0)], g2)
        ari = adjusted_rand_score(g3[tis], g2[tis])
        rows.append(dict(dataset=ds, section=s, ari=ari))
        e2 = edge_niches([g2])                                     # edge rule on the single-section fit itself
        edge_px = np.isin(g2, list(e2)) | np.isin(g3, list(edge3))
        diff = np.where(g2 == g3, -3, g2)                          # disagreeing pixels keep their single-section niche
        diff[edge_px | (g2 < 0)] = -1
        inner = tis & ~edge_px
        pct = 100 * float((g2[inner] != g3[inner]).mean())
        rows[-1]["pct_differ"] = pct
        g2[np.isin(g2, list(e2))] = -2
        top.append(dict(image=g2, kind="niche", um_per_px=100.0, niche_names=NAMES, excluded_label="Edge niche",
                        title=f"Section {int(s[1:])} alone, ARI {ari:.2f}", name=f"single_{s}"))
        bottom.append(dict(image=diff, kind="niche", um_per_px=100.0, niche_names=NAMES, light_label="Same niche as 3D",
                           title=f"Section {int(s[1:])}, differs from 3D: {pct:.0f}%", name=f"differs_{s}"))
    plots.spatial_panels(top + bottom, f"niches_single_section/maps_{ds}", ncols=N_SEC, panel_size=4.2,
                         suptitle=name, source_data=pd.DataFrame(rows))
    print(pd.DataFrame(rows).round(3).to_string())
