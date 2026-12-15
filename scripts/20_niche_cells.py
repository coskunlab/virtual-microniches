"""Nuclear density (nuclei per mm^2) per lipid niche and tissue; change vs reference (showcases 3-4).

    python scripts/20_niche_cells.py [--config config/experiments/niche_cells.yaml] [--tag ...]

Nuclei (guide grid) are counted by centroid in MSI pixels. Comparable niches only; headline rule as logged in
Density change split into tissue-wide (median log ratio over niches) and niche-specific parts; headline on the
niche-specific part. Zoom windows avoid saturated IF artefacts. Writes tables/density.csv,
density_tissue_wide.csv and zoom_windows.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

from vimet.data import load_sample
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niche_cells.yaml")
ap.add_argument("--tag")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
src = ROOT / cfg["condition_run"]
ccfg = load_yaml(src / "config.yaml")
prof = pd.read_csv(src / "tables/niche_profile.csv")

rows, wins = [], []
for ds, dc in ccfg["datasets"].items():
    L = np.load(src / f"labels_{ds}.npz")
    ok = set(prof[(prof.dataset == ds) & prof.comparable].niche)
    for sid in dc["samples"]:
        s = load_sample(ds, sid)
        nuc = np.asarray(s.nuclei)
        H, W = nuc.shape
        h, w = L[f"shape_{sid}"]
        rc, lab = L[f"rc_{sid}"], L[f"L_{sid}"]
        grid = -np.ones((h, w), int)
        grid[rc[:, 0], rc[:, 1]] = lab
        cen = pd.DataFrame(regionprops_table(nuc, properties=("centroid",)))
        r = np.clip((cen["centroid-0"] * h / H).astype(int), 0, h - 1)
        c = np.clip((cen["centroid-1"] * w / W).astype(int), 0, w - 1)
        count = np.zeros((h, w))
        np.add.at(count, (r, c), 1)
        px_mm2 = (s.cfg["msi"]["um_per_px"] / 1000) ** 2
        for k in sorted(ok):
            m = grid == k
            rows.append(dict(dataset=ds, sample=sid, condition=dc["group"][sid], niche=k, n_px=int(m.sum()),
                             n_nuclei=int(count[m].sum()), density_per_mm2=float(count[m].sum() / (m.sum() * px_mm2))))
        # zoom window: the window (zoom_um side) containing the most comparable niches with >= 20 % each
        u = s.cfg["msi"]["um_per_px"]
        side = int(round(cfg["zoom_um"] / u))
        g = np.asarray(s.guide, np.float32)
        tm = s.tissue_mask((H, W))
        hi = [np.percentile(g[ch][tm], 99.5) for ch in (0, 1)]
        sat = np.maximum(g[0] > hi[0], g[1] > hi[1])                 # either channel saturated: artefact
        gs = int(round(side * H / h))
        best = None
        for i in range(0, h - side, max(1, side // 4)):
            for j in range(0, w - side, max(1, side // 4)):
                win = grid[i:i + side, j:j + side]
                if (win < 0).mean() > 0.05:
                    continue
                gi, gj = int(i * H / h), int(j * W / w)
                if sat[gi:gi + gs, gj:gj + gs].mean() > 0.003:
                    continue
                fr = [(win == k).mean() for k in ok]
                score = (sum(f >= 0.2 for f in fr), -abs(np.sort(fr)[-1] - np.sort(fr)[-2]))
                if best is None or score > best[0]:
                    best = (score, i, j)
        wins.append(dict(dataset=ds, sample=sid, row_um=best[1] * u, col_um=best[2] * u, size_um=side * u))
        print(f"{ds}/{sid}: {len(cen)} nuclei", flush=True)

d = pd.DataFrame(rows)
thr = cfg["headline_rel"]
out = []
for ds, dc in ccfg["datasets"].items():
    t = d[d.dataset == ds]
    ref = t[t.condition == dc["reference"]].set_index("niche").density_per_mm2
    for x in [x for x in dc["samples"] if dc["group"][x] != dc["reference"]]:
        v = t[t["sample"] == x].set_index("niche").density_per_mm2
        out.append(pd.DataFrame(dict(dataset=ds, sample=x, niche=v.index, rel_diff=(v / ref - 1).to_numpy())))
rel = pd.concat(out)
rel["log_ratio"] = np.log1p(rel.rel_diff)
rel["wide"] = rel.groupby(["dataset", "sample"]).log_ratio.transform("median")
rel["specific_pct"] = np.expm1(rel.log_ratio - rel.wide)
rel["wide_pct"] = np.expm1(rel.wide)


def passes(vv, ds):
    if ccfg["datasets"][ds]["reference"] == "WT":
        a = np.array(list(vv.values()))
        return bool(np.all(a >= thr) or np.all(a <= -thr))
    lo, hi = vv["dose_low"], vv["dose_high"]
    return bool(np.sign(lo) == np.sign(hi - lo) and abs(hi) >= thr)


wide_rows = []
for ds, g in rel.drop_duplicates(["dataset", "sample"]).groupby("dataset"):
    wide_rows.append(dict(dataset=ds, **{f"wide_{x}": v for x, v in zip(g["sample"], g.wide_pct)},
                          tissue_wide=passes(dict(zip(g["sample"], g.wide_pct)), ds)))
head = []
for (ds, k), g in rel.groupby(["dataset", "niche"]):
    head.append(dict(dataset=ds, niche=k, headline=passes(dict(zip(g["sample"], g.specific_pct)), ds)))
rel = rel.merge(pd.DataFrame(head), on=["dataset", "niche"])
d = d.merge(rel, on=["dataset", "sample", "niche"], how="left")
run.save_csv(d, "density")
run.save_csv(pd.DataFrame(wins), "zoom_windows")
run.save_csv(pd.DataFrame(wide_rows), "density_tissue_wide")
print(pd.DataFrame(wide_rows).round(3).to_string())
pd.set_option("display.width", 200)
print(d.round(3).to_string())
print("run:", run.root)
