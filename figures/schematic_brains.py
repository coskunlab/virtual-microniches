"""Cache IF thumbnails of the three Alzheimer's triomic brains for the test-design schematic (Fig. 3a).

    python figures/schematic_brains.py

Same IF display as Fig. 1d (vimet.viz.images.if_rgb, tissue mask, 1/8 guide resolution), cropped to the tissue.
Writes outputs/figures/_cache/schematic_brains.npz (keys ad1, ad2, wt1).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from vimet.data import load_sample
from vimet.utils.config import paths
from vimet.viz import schematic as S
from vimet.viz.images import if_rgb

out = {}
for sid in ("ad1", "ad2", "wt1"):
    s = load_sample("mouse_brain_ad_triomic", sid)
    g = np.asarray(s.guide, np.float32)[:, ::8, ::8]
    m = s.tissue_mask(g.shape[1:], scale=1 / 8)
    rgb = if_rgb(g, m)
    rgb[~m] = 1.0
    out[sid] = S.crop(rgb)
    print(sid, out[sid].shape, flush=True)
cache = paths()["outputs"] / "figures" / "_cache"
cache.mkdir(parents=True, exist_ok=True)
np.savez_compressed(cache / "schematic_brains.npz", **out)
