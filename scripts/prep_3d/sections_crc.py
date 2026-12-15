"""Per-section images of the colorectal adenocarcinoma volume (GigaDB 100131).

    python scripts/prep_3d/sections_crc.py --src <Colorectal_Adenocarcinoma.h5>

Reads the ions chosen by select_ions_3d.py and writes, for each of the 26 sections,
data/processed/human_crc_desi3d/prep_3d/sections/sNN/ with lowres_stack.tif (ions x h x w, float32,
order of ions_selected.csv), guide.tif (H&E, 3 x H x W, uint8) and meta.json (depth and pixel sizes).
The H&E in the file is already aligned with the MSI.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "human_crc_desi3d" / "prep_3d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    a = ap.parse_args()
    import h5py

    ions = pd.read_csv(OUT / "ions_selected.csv")
    idx = ions["channel_idx"].to_numpy()
    with h5py.File(a.src, "r") as f:
        px = {"x": float(f.attrs["pixelSizeX"]), "y": float(f.attrs["pixelSizeY"])}
        pz = float(f.attrs["pixelSizeZ"])
        names = sorted(f["data"], key=lambda s: int(s[1:]))
        for name in names:
            g = f[f"data/{name}"]
            msi = g["x"][()][idx].astype(np.float32)
            he = np.nan_to_num(g["op"][()], nan=1.0)          # outside the scan = white background
            he = np.clip(255 * he, 0, 255).astype(np.uint8)
            z = float(np.asarray(g["zPosition"][()]).ravel()[0])
            d = OUT / "sections" / f"s{int(name[1:]):02d}"
            d.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(d / "lowres_stack.tif", msi)
            tifffile.imwrite(d / "guide.tif", he)
            meta = {"section": int(name[1:]), "z_position_um": z, "pixel_size_lowres_um": px,
                    "pixel_size_z_um": pz, "lowres_shape": list(msi.shape), "guide_shape": list(he.shape),
                    "n_ions": int(len(idx)), "mz": ions["mz"].tolist()}
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            print(f"{d.name}: MSI {msi.shape}, H&E {he.shape}, z = {z} um")


if __name__ == "__main__":
    main()
