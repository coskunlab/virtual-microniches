"""MSI data as an evaluation-ready matrix: tissue pixels x channels on the native MSI grid."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vimet.data import Sample


@dataclass
class MSIMatrix:
    X: np.ndarray            # (n_pixels, n_channels) float32, raw intensities of tissue pixels
    rc: np.ndarray           # (n_pixels, 2) row/col on the MSI grid
    shape: tuple             # MSI grid (h, w)
    channels: pd.DataFrame   # channel table (index, name, modality, mz)
    sample: str

    def image(self, values: np.ndarray, fill=np.nan) -> np.ndarray:
        """Put per-pixel values (n_pixels,) back on the MSI grid."""
        img = np.full(self.shape, fill, dtype=float)
        img[self.rc[:, 0], self.rc[:, 1]] = values
        return img


def tissue_mask_msi(s: Sample) -> np.ndarray:
    """Tissue mask on the MSI grid (border polygons are in guide coordinates)."""
    h = s.msi.shape[1]
    return s.tissue_mask((h, s.msi.shape[2]), scale=h / s.guide.shape[1])


MIN_SIGNAL_FRAC = 0.1


def msi_matrix(s: Sample, min_signal_frac: float = MIN_SIGNAL_FRAC) -> MSIMatrix:
    """Pixels inside the tissue border whose total signal exceeds `min_signal_frac` x the median total.
    Hand-drawn borders overshoot the measured tissue; those near-empty pixels (~4% in clozapine) make all
    channels look correlated (they are low everywhere at once) and must not enter evaluation or training."""
    msi = s.msi.astype(np.float32)
    tissue = tissue_mask_msi(s)
    tot = msi.sum(0)
    m = tissue & (tot > min_signal_frac * np.median(tot[tissue]))
    rc = np.argwhere(m)
    return MSIMatrix(msi[:, m].T.copy(), rc, msi.shape[1:], s.channels.reset_index(drop=True),
                     f"{s.dataset}/{s.sample_id}")
