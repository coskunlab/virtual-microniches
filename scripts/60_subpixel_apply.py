"""Sub-pixel output as a standalone tool (module `vimet.subpixel`; method of Supplementary Figs. 12, 13).

Train and save the frozen network (settings of config/experiments/subpixel_2d.yaml, trained on the replicate series):
    python scripts/60_subpixel_apply.py train [--targets MBP "Histone H2A.X"]   (protein or MSI channel names)
        -> outputs/models/subpixel_2d/<target>.pt

Apply a saved network to any sample with a guide:
    python scripts/60_subpixel_apply.py apply --dataset mouse_brain_ad_he --sample ad --channels MBP
        [--model outputs/models/subpixel_2d/MBP.pt] [--guide <guide channel>] [--out <dir>]
        -> <out>/<sample>_<channel>.npz (subpixel, bicubic, tissue, guide_um, native_um) + .tif preview

Validated scope: MBP and H2A.X with the swap guide. Other channels or datasets run, but are not validated; use for
display only.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import tifffile

from vimet.data import load_sample
from vimet.subpixel import apply, fit, load_model, prepare_target, save_model, train_pair
from vimet.utils.config import dataset_config, load_yaml, paths

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
t = sub.add_parser("train")
t.add_argument("--config", default="config/experiments/subpixel_2d.yaml")
t.add_argument("--targets", nargs="*", help="MSI channel names (default: the dual-labelled proteins)")
a = sub.add_parser("apply")
a.add_argument("--dataset", required=True)
a.add_argument("--sample", required=True)
a.add_argument("--channels", nargs="+", required=True)
a.add_argument("--model", help="saved network (default: outputs/models/subpixel_2d/<channel>.pt)")
a.add_argument("--guide", help="guide channel (default: swap guide for dual-labelled proteins)")
a.add_argument("--out")
a.add_argument("--device", default="cuda")
args = ap.parse_args()
MODELS = paths()["outputs"] / "models" / "subpixel_2d"


def fname(s):
    return s.replace(" ", "_").replace("/", "-")


if args.cmd == "train":
    cfg = load_yaml(args.config)
    ds = cfg["dev"]["dataset"]
    samples = [load_sample(ds, s) for s in cfg["dev"]["samples"]]
    targets = args.targets or list(dataset_config(ds)["guide"]["dual_label"])   # protein names
    for ch in targets:
        pairs = [train_pair(prepare_target(s, ch, nuclear_sigma_px=cfg["nuclear_prior_sigma_px"]), cfg["model"]["factor"])
                 for s in samples]
        net = fit(pairs, cfg["model"], cfg["seed"])
        save_model(net, MODELS / f"{fname(ch)}.pt", cfg["model"], channel=ch, dataset=ds,
                   samples=cfg["dev"]["samples"], nuclear_prior_sigma_px=cfg["nuclear_prior_sigma_px"])
        print("saved", MODELS / f"{fname(ch)}.pt", flush=True)
else:
    s = load_sample(args.dataset, args.sample)
    out = Path(args.out) if args.out else paths()["outputs"] / "subpixel" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    for ch in args.channels:
        net, meta = load_model(args.model or MODELS / f"{fname(ch)}.pt", args.device)
        d = prepare_target(s, ch, guide=args.guide, nuclear_sigma_px=meta["nuclear_prior_sigma_px"])
        img, bic = apply(net, d)
        f = out / f"{args.sample}_{fname(ch)}"
        np.savez_compressed(f.with_suffix(".npz"), subpixel=img.astype(np.float32), bicubic=bic.astype(np.float32),
                            tissue=d["tis"], guide=d["guide"], guide_um=2.6,
                            native_um=2.6 * d["tis"].shape[0] / d["native"].shape[0])
        tifffile.imwrite(f.with_suffix(".tif"), np.where(d["tis"], img, np.nan).astype(np.float32))
        print("wrote", f.with_suffix(".npz"), f"(guide: {d['guide']}; model trained on {meta['channel']})", flush=True)
