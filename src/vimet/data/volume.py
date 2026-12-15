"""3D datasets: serial sections as `Sample`s plus the geometry linking them (no resampling).

Each section keeps its MSI on its own native grid. Each section has one 2x3 affine mapping its MSI pixel
centres (x = col, y = row; OpenCV convention [x', y'] = A [x, y, 1]) to physical reference-frame um.
Two sources, chosen by the dataset YAML:
- `registration_msi` (data/processed, preferred): sections registered directly on the MSI
  (scripts/10_register_3d_msi.py); transforms are in MSI pixels of the reference grid.
- `registration` (data/raw): transforms between guide (H&E) images; MSI pixel -> guide pixel
  assumes the section's H&E spans the same field as its MSI raster (scale per axis).
z comes from each section's meta.json (`z_position_um`), times the dataset YAML's optional `z_scale` (default 1;
human_crc_desi3d: 10, its meta records the 10 um cutting step but every tenth section was imaged).
"""
import json
from dataclasses import dataclass

import numpy as np

from vimet.data.sample import Sample, load_sample, sample_ids
from vimet.utils.config import dataset_config, paths


def _meta(s: Sample) -> dict:
    return json.loads((s.dir / s.cfg["section_meta"]).read_text())


def section_key(m: dict) -> str:
    return str(m.get("global_section_index", m.get("section")))


def _guide_per_msi(m: dict) -> np.ndarray:
    """Guide pixels per MSI pixel along (y, x)."""
    return np.array(m["guide_shape"][1:], float) / np.array(m["lowres_shape"][1:], float)


def _h(A):
    return np.vstack([np.asarray(A, float), [0, 0, 1]])


@dataclass
class Volume:
    dataset: str
    sections: list            # Sample, sorted by z
    z_um: np.ndarray
    meta: list
    affines: list             # per section (2, 3): MSI pixel (x, y) -> reference um (x, y)
    source: str               # which registration was used

    def coords_um(self, i: int, rc: np.ndarray) -> np.ndarray:
        """(n, 2) MSI (row, col) of section i -> (n, 2) reference-frame (y, x) in um."""
        A = self.affines[i]
        return (rc[:, ::-1] @ A[:, :2].T + A[:, 2])[:, ::-1]

    def to_pixel(self, i: int, yx_um: np.ndarray) -> np.ndarray:
        """Inverse of coords_um: reference (y, x) um -> fractional MSI (row, col) of section i."""
        Ai = np.linalg.inv(_h(self.affines[i]))[:2]
        return (yx_um[:, ::-1] @ Ai[:, :2].T + Ai[:, 2])[:, ::-1]


def load_volume(dataset: str, source: str = "auto") -> Volume:
    """source: 'auto' (MSI registration if present, else guide), 'msi' or 'guide'."""
    cfg = dataset_config(dataset)
    assert cfg.get("dims") == 3, f"{dataset} is not a 3D dataset"
    secs = [load_sample(dataset, s) for s in sample_ids(dataset)]
    metas = [_meta(s) for s in secs]
    order = np.argsort([m["z_position_um"] for m in metas], kind="stable")
    secs, metas = [secs[i] for i in order], [metas[i] for i in order]
    um = float(cfg["msi"]["um_per_px"])
    f_msi = paths()["data_processed"] / dataset / cfg["registration_msi"] if cfg.get("registration_msi") else None
    if source == "msi" or (source == "auto" and f_msi is not None and f_msi.exists()):
        T = json.loads(f_msi.read_text())["transforms_to_reference"]
        aff = [um * np.asarray(T[section_key(m)], float) for m in metas]
        src = "msi"
    else:
        reg = json.loads((paths()["data_raw"] / dataset / cfg["registration"]).read_text())
        T = {str(k): v for k, v in reg["transforms_to_reference"].items()}
        ref = next(m for m in metas if section_key(m) == str(reg["reference_section"]))
        um_g = um / _guide_per_msi(ref)[::-1]                          # reference guide um/px (x, y)
        aff = []
        for m in metas:
            s = _guide_per_msi(m)[::-1]                                # (x, y)
            G = np.array([[s[0], 0, 0.5 * s[0] - 0.5], [0, s[1], 0.5 * s[1] - 0.5]])   # MSI px -> guide px
            A = _h(T[section_key(m)]) @ _h(G)
            aff.append((np.diag(um_g) @ A[:2]))
        src = "guide"
    z = float(cfg.get("z_scale", 1.0)) * np.array([m["z_position_um"] for m in metas], float)
    return Volume(dataset, secs, z, metas, aff, src)


def section_spacing_um(dataset: str) -> float:
    """Median distance between imaged sections (um), meta z times `z_scale`, without loading any image."""
    cfg = dataset_config(dataset)
    z = sorted(_meta(load_sample(dataset, s))["z_position_um"] for s in sample_ids(dataset))
    return float(cfg.get("z_scale", 1.0)) * float(np.median(np.diff(z)))


def msi_tissue_mask(stack: np.ndarray) -> np.ndarray:
    """Tissue on the MSI grid: Otsu on log total ion count, opened, holes filled, largest component."""
    from scipy import ndimage
    from skimage.filters import threshold_otsu
    t = np.log1p(stack.astype(np.float64).sum(0))
    m = t > threshold_otsu(t[t > 0])
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, np.ones((2, 2))))
    lab, n = ndimage.label(m)
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1) if n else m


def section_tissue_mask(s: Sample, min_signal_frac: float = 0.1) -> np.ndarray:
    """Tissue on a section's MSI grid: hand-traced border (guide coords, scaled per axis to the MSI raster,
    whose H&E spans the same field), minus near-empty pixels (total < min_signal_frac x median), as 2D."""
    from skimage.draw import polygon
    h, w = s.msi.shape[1:]
    H, W = s.guide.shape[1:]
    m = np.zeros((h, w), bool)
    for p in s.border_polygons:
        rr, cc = polygon((p[:, 0] + 0.5) * h / H - 0.5, (p[:, 1] + 0.5) * w / W - 0.5, (h, w))
        m[rr, cc] = True
    tot = s.msi.astype(np.float64).sum(0)
    return m & (tot > min_signal_frac * np.median(tot[m]))


def merge_close_channels(mz: np.ndarray, tol_da: float = 0.025) -> list:
    """Groups of channel indices whose m/z lie within tol_da of their neighbour (sorted by m/z)."""
    o = np.argsort(mz)
    groups = [[int(o[0])]]
    for a, b in zip(o[:-1], o[1:]):
        if mz[b] - mz[a] <= tol_da:
            groups[-1].append(int(b))
        else:
            groups.append([int(b)])
    return groups


def prep_section(s: Sample, groups: list, tic_floor: float = 0.1, center: bool = True, band_px: int = 0):
    """Merged channels -> TIC normalisation (floored) -> log1p -> per-channel median centring over tissue.
    Returns (N (C', h, w), zero outside tissue; tissue mask; fit mask = tissue minus a band_px border band)."""
    from scipy import ndimage
    X = s.msi.astype(np.float32)
    X = np.stack([X[g].sum(0) for g in groups])
    m = section_tissue_mask(s)
    tic = X.sum(0)
    med = np.median(tic[m])
    N = np.log1p(X * (med / np.maximum(tic, tic_floor * med)))
    if center:
        N = N - np.median(N[:, m], 1)[:, None, None]
    fit = m & ndimage.binary_erosion(m, iterations=band_px) if band_px else m
    return (N * m).astype(np.float32), m, fit
