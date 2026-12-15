"""3D niches vs manual H&E annotations.

    python figures/niches_he.py [--run outputs/runs/niches_he/<run>]   (default: latest *_full)

Panels (outputs/figures/niches_he/):
  maps            middle section of each dataset (rows): H&E, manual annotation (dark), 3D niches
  annotation      annotated fraction (stroma / tumour) per 3D niche, one point per section
  single_vs_3d    eta² of the annotation on niche, per section: 3D vs single-section niches
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from vimet.data.volume import load_volume
from vimet.utils.config import load_yaml, paths
from vimet.viz import plots
from vimet.viz.style import save_figure, use_style

R = paths()["outputs"] / "runs"
ap = argparse.ArgumentParser()
ap.add_argument("--run")
args = ap.parse_args()
run = Path(args.run) if args.run else sorted((R / "niches_he").glob("*_full"))[-1]
nrun = sorted((R / "niches_3d").glob("*_corrected"))[-1]
print("runs:", run.name, nrun.name)
use_style()
DS = {"human_crc_desi3d": ("Colorectal adenocarcinoma", "Stroma"), "human_livermet_desi3d": ("Liver metastasis", "Tumour")}

px = pd.read_csv(run / "tables/pixels.csv")
px = px[px.compared]
per = px.groupby(["dataset", "section", "niche"]).annotation.mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1, 2]))
for ax, (ds, (name, what)) in zip(axes, DS.items()):
    t = per[per.dataset == ds].copy()
    order = t.groupby("niche").annotation.mean().sort_values(ascending=False).index
    t["Niche"] = [f"Niche {k}" for k in t.niche]
    plots.bar(ax, t, "Niche", "annotation", order=[f"Niche {k}" for k in order], title=name)
    ax.set_xlabel("")
    ax.set_ylabel(f"{what} fraction (manual H&E annotation)")
save_figure(fig, "niches_he/annotation", source_data=per)

sec = pd.read_csv(run / "tables/per_section.csv")
long = sec.melt(id_vars=["dataset", "section"], value_vars=["eta2_3d", "eta2_single"], var_name="fit", value_name="eta2")
long["Niches"] = long.fit.map({"eta2_3d": "3D", "eta2_single": "Single section"})
long["Dataset"] = long.dataset.map({k: v[0] for k, v in DS.items()})
fig, ax = plt.subplots(figsize=(6.5, 4.2))
plots.box(ax, long, "Dataset", "eta2", hue="Niches", order=[v[0] for v in DS.values()],
          title="Agreement with the H&E annotation per section")
ax.set_xlabel("")
ax.set_ylabel("Variance explained by niche (η²)")
save_figure(fig, "niches_he/single_vs_3d", source_data=long)
for ds, (name, _) in DS.items():                                    # one file per dataset (Supplementary Fig. 9a, b)
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    plots.box(ax, long[long.dataset == ds], "Niches", "eta2", order=["3D", "Single section"], title=name)
    ax.set_xlabel("")
    ax.set_ylabel("Variance explained by niche (η²)")
    save_figure(fig, f"niches_he/single_vs_3d_{ds}", source_data=long[long.dataset == ds])

from matplotlib.colors import to_rgb  # noqa: E402
ANN = to_rgb("#4a5560")                                           # annotated region (dark slate; not a niche colour)
combined, srcs = [], []
for ds, (name, what) in sorted(DS.items(), key=lambda kv: kv[0] != "human_livermet_desi3d"):
    L = np.load(nrun / f"labels_{ds}.npz")
    vol = load_volume(ds)
    t = len(vol.sections) // 2
    s = vol.sections[t]
    h, w = s.msi.shape[1:]
    he = np.moveaxis(np.asarray(s.guide), 0, -1)
    H, W = he.shape[:2]
    mask = tifffile.imread(s.dir / s.cfg["masks"][list(s.cfg["masks"])[0]]) > 0
    uy, ux = 100.0 * h / H, 100.0 * w / W
    if abs(ux / uy - 1) > 0.02:                                   # square H&E pixels for display
        he = ndimage.zoom(he, (1, ux / uy, 1), order=1)
        mask = ndimage.zoom(mask.astype(np.uint8), (1, ux / uy), order=0) > 0
    rc = L[f"rc_{t}"]
    g = -np.ones((h, w), int)
    g[rc[:, 0], rc[:, 1]] = L[f"3d_{t}"]
    edge = set(pd.read_csv(paths()["outputs"] / "figures/niches_3d/border_niches.csv").query(
        "dataset == @ds and border").niche)
    g[np.isin(g, list(edge))] = -2
    ann = np.ones(mask.shape + (3,))
    tissue = ndimage.binary_opening(np.asarray(he, float).sum(-1) < 2.6 * (255 if he.max() > 1.5 else 1), iterations=2)
    ann[tissue] = to_rgb("#e6e4de")                                # rest of the tissue, pale
    ann[mask] = ANN                                               # drawn as its own RGB image (kind "he")
    short = "Liver metastasis" if "livermet" in ds else "Colorectal adenocarcinoma"
    combined += [
        dict(image=he, kind="he", um_per_px=uy, title=f"{short} ({s.sample_id}), H&E", name=f"he_{ds}_{s.sample_id}"),
        dict(image=ann, kind="he", um_per_px=uy, title=f"{what} (manual annotation)",
             name=f"annotation_{ds}_{s.sample_id}"),
        dict(image=g, kind="niche", um_per_px=100.0, excluded_label="Edge niche", title="3D niches",
             name=f"niches_{ds}_{s.sample_id}")]
    srcs.append(dict(dataset=ds, section=s.sample_id, annotated=what, annotated_frac=float(mask.mean())))
plots.spatial_panels(combined, "niches_he/maps", ncols=3, panel_size=3.6, source_data=pd.DataFrame(srcs))
