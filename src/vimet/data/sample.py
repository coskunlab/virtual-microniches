"""Generic, config-driven sample loader.

Every dataset is described by config/datasets/<name>.yaml; `load_sample` turns one sample of it into
a `Sample` with the same fields regardless of dataset. Arrays are loaded lazily (on first access)
because guide-resolution stacks are large.
"""
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from vimet.utils.config import ROOT, dataset_config, paths

_CACHE = Path.home() / ".cache" / "vimet_images"     # local disk; raw images live on the network drive
_CACHE_MAX_GB = 20                                 # oldest-used files are removed beyond this (C: is nearly full)


def read_tif(path) -> np.ndarray:
    """tifffile.imread with a local-disk cache: the first read stores an uncompressed .npy copy under
    ~/.cache/vimet_images keyed by path, size and modification time, later reads load it (seconds instead of
    minutes over the network), capped at _CACHE_MAX_GB. A changed source file gets a new key, so stale copies are never used. The cache is
    a copy of read-only data; deleting the folder is always safe."""
    import hashlib
    path = Path(path)
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
    f = _CACHE / f"{path.stem}_{key}.npy"
    if f.exists():
        try:
            f.touch()                                   # mark as recently used
            return np.load(f)
        except (OSError, ValueError):
            f.unlink(missing_ok=True)
    a = tifffile.imread(path)
    try:
        import shutil
        _CACHE.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(_CACHE).free - a.nbytes < 15e9:      # always leave >= 15 GB free on the disk
            return a
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, a)
        tmp.replace(f)
        files = sorted(_CACHE.glob("*.npy"), key=lambda x: x.stat().st_mtime)
        total = sum(x.stat().st_size for x in files)
        while total > _CACHE_MAX_GB * 1e9 and len(files) > 1:
            total -= files[0].stat().st_size
            files.pop(0).unlink(missing_ok=True)
    except OSError:
        pass                                            # no space / no permission: just return the array
    return a


def load_channels(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / rel_path, sep="\t", dtype={"mz": str}, keep_default_na=False)


def sample_ids(name: str) -> list:
    cfg = dataset_config(name)
    s = cfg["samples"]
    if isinstance(s, dict) and "glob" in s:
        return sorted(p.name for p in (paths()["data_raw"] / name).glob(s["glob"]) if p.is_dir())
    return list(s)


@dataclass
class Sample:
    dataset: str
    sample_id: str
    dir: Path
    cfg: dict
    meta: dict = field(default_factory=dict)

    def _file(self, rel):
        return self.dir / rel if rel else None

    # --- tables -------------------------------------------------------------------------------
    @cached_property
    def channels(self) -> pd.DataFrame:
        return load_channels(self.cfg["channels"])

    @cached_property
    def guide_channels(self) -> list:
        g = self.cfg["guide"]
        if "channels_file" in g:
            return list(load_channels(g["channels_file"])["name"])
        return list(g.get("channels", []))

    # --- images -------------------------------------------------------------------------------
    @cached_property
    def msi(self) -> np.ndarray:
        """(C, h, w) registered MSI stack on its native pixel grid."""
        a = read_tif(self._file(self.cfg["msi"]["file"]))
        assert a.shape[0] == len(self.channels), (
            f"{self.dataset}/{self.sample_id}: MSI has {a.shape[0]} channels, table has {len(self.channels)}")
        return a

    @cached_property
    def guide(self) -> np.ndarray:
        """(G, H, W) high-res guide (channel-first; RGB guides are transposed)."""
        a = read_tif(self._file(self.cfg["guide"]["file"]))
        if a.ndim == 2:
            a = a[None]
        elif a.shape[-1] in (3, 4) and a.shape[0] not in (3, 4):
            a = np.moveaxis(a, -1, 0)
        return a

    @cached_property
    def nuclei(self):
        """Nucleus/cell label image on the guide grid: a mask shipped with the data (`nuclei.mask`,
        in data/raw) or one we built (`nuclei.processed`, in data/processed). None if not available."""
        n = self.cfg.get("nuclei") or {}
        if n.get("processed"):
            f = paths()["data_processed"] / self.dataset / self.sample_id / n["processed"]
        else:
            f = self._file(n.get("mask"))
        return read_tif(f) if f and f.exists() else None

    @cached_property
    def phenotypes(self):
        """pd.Series cell id (1-based, as in `nuclei`) -> phenotype label, or None. File pattern from
        `phenotypes:` in the dataset YAML, formatted with the sample's metadata."""
        rel = self.cfg.get("phenotypes")
        if not rel:
            return None
        f = paths()["data_raw"] / self.dataset / rel.format(**self.meta)
        lab = pd.read_csv(f, header=None)[0]
        return pd.Series(lab.to_numpy(), index=np.arange(1, len(lab) + 1), name="phenotype")

    def mask(self, key: str) -> np.ndarray:
        return read_tif(self._file(self.cfg["masks"][key]))

    # --- tissue border ------------------------------------------------------------------------
    @cached_property
    def border_polygons(self) -> list:
        """List of (N, 2) arrays of (row, col) vertices in guide pixel coordinates, or []."""
        rel = self.cfg.get("tissue_border")
        if not rel:
            return []
        df = pd.read_csv(self._file(rel))
        axes = sorted(c for c in df.columns if c.startswith("axis-"))[-2:]  # 3D files carry a leading z axis
        return [g.sort_values("vertex-index")[axes].to_numpy() for _, g in df.groupby("index")]

    def tissue_mask(self, shape=None, scale: float = 1.0) -> np.ndarray:
        """Boolean tissue mask from the border polygons, rasterized on `shape` with vertex
        coordinates multiplied by `scale` (e.g. guide->MSI). All-True if no border is defined."""
        from skimage.draw import polygon
        shape = shape or self.guide.shape[-2:]
        if not self.border_polygons:
            return np.ones(shape, bool)
        m = np.zeros(shape, bool)
        for p in self.border_polygons:
            rr, cc = polygon(p[:, 0] * scale, p[:, 1] * scale, shape)
            m[rr, cc] = True
        return m

    # --- geometry -----------------------------------------------------------------------------
    @property
    def msi_um_per_px(self) -> float:
        return self.meta.get("msi_um_per_px", self.cfg["msi"]["um_per_px"])

    @property
    def guide_um_per_px(self):
        return self.cfg["guide"].get("um_per_px")


def load_sample(dataset: str, sample_id: str) -> Sample:
    cfg = dataset_config(dataset)
    d = paths()["data_raw"] / dataset / sample_id
    if not d.is_dir():
        raise FileNotFoundError(d)
    meta = cfg["samples"].get(sample_id, {}) if "glob" not in cfg["samples"] else {}
    return Sample(dataset, sample_id, d, cfg, dict(meta or {}))
