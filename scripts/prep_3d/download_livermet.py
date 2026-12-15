"""Download the liver metastasis 3D DESI data (MetaboLights MTBLS282): centroided imzML/ibd of the
13 slides (51 sections), the H&E previews of each slide and the study metadata.

    python scripts/prep_3d/download_livermet.py --out <dir>
Writes <dir>/raw, <dir>/previews and <dir>/metadata. Existing files are skipped.
"""
import argparse
from pathlib import Path

import requests

BASE = "https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS282"
# slide names as in the repository: sections on each slide and their position (spaces as published)
SLIDES = [
    "7TopRight, 17BottomRight, 27BottomLeft, 37TopLeft",
    "47TopRight, 57BottomRight, 67BottomLeft, 77TopLeft",
    "87TopRight, 97BottomRight, 107BottomLeft, 117TopLeft",
    "127TopRight, 137BottomRight, 147BottomLeft, 157TopLeft",
    "167TopRight, 177 BottomRight, 187BottomLeft, 197TopLeft",
    "207TopRight, 217 BottomRight, 227BottomLeft, 237TopLeft",
    "246TopRight, 256 BottomRight, 266BottomLeft, 276TopLeft",
    "287TopRight, 297 BottomRight, 307BottomLeft, 317TopLeft",
    "327TopRight, 337 BottomRight, 347BottomLeft, 357TopLeft",
    "367TopRight, 377 BottomRight, 387BottomLeft, 397TopLeft",
    "407TopRight, 417 BottomRight, 427BottomLeft, 437TopLeft",
    "447TopRight, 457BottomRight, 467BottomLeft, 477TopLeft",
    "487TopRight, 497 BottomRight, 507BottomLeft",
]
METADATA = ["i_Investigation.txt", "s_MTBLS282.txt",
            "a_MTBLS282_ml-icl-liver3d_metabolite_profiling_mass_spectrometry.txt"]


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    q = requests.utils.quote
    for s in SLIDES:
        for suffix in ("-centroid.imzML", "-centroid.ibd"):
            fetch(f"{BASE}/FILES/{q(s + suffix)}", a.out / "raw" / (s + suffix))
        fetch(f"{BASE}/{q(s + '.jpg')}", a.out / "previews" / (s + ".jpg"))
    for m in METADATA:
        fetch(f"{BASE}/{m}", a.out / "metadata" / m)


if __name__ == "__main__":
    main()
