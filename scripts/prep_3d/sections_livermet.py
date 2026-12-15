"""Per-section images of the liver metastasis volume (MetaboLights MTBLS282).

    python scripts/prep_3d/sections_livermet.py --src <dir from download_livermet.py>

Each of the 13 slides carries three or four sections, named in the file name by section number and
position on the slide (e.g. "7TopRight"). For every slide the selected ions are summed into 0.01 Da bins
on the MSI raster, each section is found as the largest tissue piece in its quadrant (Otsu threshold on the
total ion count; on the H&E preview, on its darkness), and both are cropped to it. Following the study
protocol, the H&E previews are rotated 90 degrees clockwise to match the MSI. One preview was scanned at a
higher resolution than the others and is scaled to the median slide size. Section depth = section number x
10 um (every tenth 10 um section was imaged).

Writes data/processed/human_livermet_desi3d/prep_3d/sections/sNN/ (lowres_stack.tif, guide.tif, meta.json),
numbered in slide order, and sections_manifest.csv.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vimet.data.ions import bin_key  # noqa: E402

OUT = ROOT / "data" / "processed" / "human_livermet_desi3d" / "prep_3d"
MSI_UM = 100.0
MIN_PIECE_MSI = 300      # MSI pixels; sections are about 3,000 pixels, smaller pieces are debris
MIN_PIECE_HE = 5000      # preview pixels
PAD_MSI = 2              # pixels around each MSI crop
PAD_HE = 0.02            # fraction of the box around each H&E crop


def slide_sections(slide):
    """'487TopRight, 497 BottomRight, 507BottomLeft' -> [(487, 'TopRight'), ...]."""
    out = []
    for part in (p.strip() for p in slide.split(",")):
        m = re.match(r"(\d+)\s*(TopRight|TopLeft|BottomRight|BottomLeft)", part)
        if not m:
            raise ValueError(f"cannot read section {part!r} of slide {slide!r}")
        out.append((int(m.group(1)), m.group(2)))
    return out


def quadrant(cx, cy, w, h):
    return ("Top" if cy < h / 2 else "Bottom") + ("Right" if cx > w / 2 else "Left")


def pieces(mask, min_size):
    lab, n = ndi.label(mask)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) >= min_size:
            out.append({"size": len(ys), "cx": xs.mean(), "cy": ys.mean(),
                        "bbox": (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))})
    return out


def largest_per_quadrant(found, w, h):
    by_q = {}
    for b in found:
        q = quadrant(b["cx"], b["cy"], w, h)
        if q not in by_q or b["size"] > by_q[q]["size"]:
            by_q[q] = b
    return by_q


def split_touching(mask, by_q, required, w, h):
    """Two touching sections can form one piece, leaving a quadrant empty. If so, and the largest piece is
    at least 1.5 times the mean of the others, split it in two by k-means on its pixel coordinates."""
    missing = [q for q in required if q not in by_q]
    if not missing or len(by_q) < 2:
        return by_q
    sizes = {q: b["size"] for q, b in by_q.items()}
    big = max(sizes, key=sizes.get)
    if sizes[big] < 1.5 * np.mean([s for q, s in sizes.items() if q != big]):
        return by_q
    x0, x1, y0, y1 = by_q[big]["bbox"]
    ys, xs = np.where(mask[y0:y1 + 1, x0:x1 + 1])
    if len(ys) < 100:
        return by_q
    lab = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.c_[xs, ys].astype(float)).labels_
    halves = {}
    for k in (0, 1):
        sx, sy = xs[lab == k] + x0, ys[lab == k] + y0
        halves[quadrant(sx.mean(), sy.mean(), w, h)] = {
            "size": int(len(sx)), "cx": sx.mean(), "cy": sy.mean(),
            "bbox": (int(sx.min()), int(sx.max()), int(sy.min()), int(sy.max()))}
    if big in halves and any(m in halves for m in missing):
        return {**by_q, **halves}
    return by_q


def ion_stack(imzml, keys):
    from pyimzml.ImzMLParser import ImzMLParser
    p = ImzMLParser(str(imzml))
    w = int(p.imzmldict["max count of pixels x"])
    h = int(p.imzmldict["max count of pixels y"])
    to_ch = {int(k): i for i, k in enumerate(keys)}
    stack = np.zeros((len(keys), h, w), np.float32)
    tic = np.zeros((h, w), np.float32)
    for idx, (x, y, *_) in enumerate(p.coordinates):
        mz, inten = p.getspectrum(idx)
        tic[y - 1, x - 1] = inten.sum()
        for k, v in zip(bin_key(mz), inten):
            ch = to_ch.get(int(k))
            if ch is not None:
                stack[ch, y - 1, x - 1] += v
    return stack, tic


def preview_scales(slides, preview_dir):
    """Scale factor per slide preview: previews larger than 1.5 times the median area are scaled down to it."""
    areas = {}
    for s in slides:
        with Image.open(preview_dir / f"{s}.jpg") as im:
            areas[s] = im.size[0] * im.size[1]
    med = float(np.median(list(areas.values())))
    return {s: (float(np.sqrt(med / a)) if a > 1.5 * med else 1.0) for s, a in areas.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    a = ap.parse_args()

    ions = pd.read_csv(OUT / "ions_selected.csv")
    keys = ions["bin_key"].to_numpy()
    files = sorted((a.src / "raw").glob("*-centroid.imzML"))
    slides = [f.name.replace("-centroid.imzML", "") for f in files]
    scales = preview_scales(slides, a.src / "previews")

    n, rows = 0, []
    for imzml, slide in zip(files, slides):
        spec = slide_sections(slide)
        required = [q for _, q in spec]
        stack, tic = ion_stack(imzml, keys)
        h, w = tic.shape
        lt = np.log1p(tic)
        mask = ndi.binary_opening(lt > threshold_otsu(lt[lt > 0]), structure=np.ones((2, 2)))
        msi_q = split_touching(mask, largest_per_quadrant(pieces(mask, MIN_PIECE_MSI), w, h), required, w, h)

        he = Image.open(a.src / "previews" / f"{slide}.jpg").convert("RGB").rotate(-90, expand=True)
        if scales[slide] != 1.0:
            he = he.resize((round(he.width * scales[slide]), round(he.height * scales[slide])), Image.LANCZOS)
        he_arr = np.array(he)
        hg, wg = he_arr.shape[:2]
        dark = 255 - np.asarray(he.convert("L"), dtype=np.float32)
        gmask = ndi.binary_closing(ndi.binary_opening(dark > threshold_otsu(dark[dark > 5]), np.ones((5, 5))),
                                   np.ones((15, 15)))
        he_q = split_touching(gmask, largest_per_quadrant(pieces(gmask, MIN_PIECE_HE), wg, hg), required, wg, hg)

        for number, q in spec:
            if q not in msi_q or q not in he_q:
                print(f"section {number} ({q}) not found on slide {slide!r}; skipped")
                continue
            x0, x1, y0, y1 = msi_q[q]["bbox"]
            x0, y0, x1, y1 = max(0, x0 - PAD_MSI), max(0, y0 - PAD_MSI), min(w - 1, x1 + PAD_MSI), min(h - 1, y1 + PAD_MSI)
            msi = stack[:, y0:y1 + 1, x0:x1 + 1]
            gx0, gx1, gy0, gy1 = he_q[q]["bbox"]
            px, py = int((gx1 - gx0) * PAD_HE), int((gy1 - gy0) * PAD_HE)
            gx0, gy0, gx1, gy1 = max(0, gx0 - px), max(0, gy0 - py), min(wg - 1, gx1 + px), min(hg - 1, gy1 + py)
            guide = np.transpose(he_arr[gy0:gy1 + 1, gx0:gx1 + 1], (2, 0, 1))

            n += 1
            d = OUT / "sections" / f"s{n:02d}"
            d.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(d / "lowres_stack.tif", msi)
            tifffile.imwrite(d / "guide.tif", guide)
            meta = {"section_number": number, "z_position_um": number * 10.0, "position_on_slide": q,
                    "slide": slide, "pixel_size_lowres_um": MSI_UM, "lowres_shape": list(msi.shape),
                    "guide_shape": list(guide.shape), "n_ions": int(len(keys)), "mz": ions["mz"].tolist(),
                    "msi_box": [x0, x1, y0, y1], "he_box": [gx0, gx1, gy0, gy1]}
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            rows.append({"section": d.name, "section_number": number, "z_position_um": number * 10.0,
                         "slide": slide, "position_on_slide": q})
            print(f"{d.name}: section {number} ({q}), MSI {msi.shape}, H&E {guide.shape}")

    pd.DataFrame(rows).sort_values("z_position_um").to_csv(OUT / "sections_manifest.csv", index=False)
    print(f"{n} of 51 sections written")


if __name__ == "__main__":
    main()
