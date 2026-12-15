"""Held-out-section protocol for 3D MSI (as scripts/11_heldout_section_3d.py), shared by the 3D scripts.

Preprocessing (per-section TIC normalisation, floored, log1p, zero outside the hand-traced border), sampling of a
source section at any reference-frame position through the registration (bilinear, normalised by tissue support;
no common grid), gauss3d, linear_z, the scored-pixel rule and the gauss3d setting selection by inner held-out
sections (training sections only).
"""
import numpy as np
from scipy import ndimage

from vimet.data.volume import load_volume, section_tissue_mask


def med_r(P, Y):
    r = [np.corrcoef(P[:, j], Y[:, j])[0, 1] for j in range(Y.shape[1]) if P[:, j].std() > 0 and Y[:, j].std() > 0]
    return float(np.nanmedian(r)) if r else np.nan


class HeldOut3D:
    def __init__(self, dataset, tic_floor=0.1, min_weight=0.5, gauss_grid=None, max_inner=8):
        self.vol = load_volume(dataset)
        self.tic_floor, self.min_weight, self.max_inner = tic_floor, min_weight, max_inner
        self.gauss_settings = gauss_grid or {"sigma_xy_px": [0, 0.5, 1], "sigma_z_rel": [0.5, 1, 2]}
        self.data = [self._prep(s) for s in self.vol.sections]
        self.n, self.C = len(self.data), self.data[0][0].shape[0]
        self.z = self.vol.z_um
        self.dz = float(np.median(np.diff(self.z)))
        self.rcs = [np.argwhere(m).astype(float) for _, m in self.data]
        self.um = float(np.sqrt(abs(np.linalg.det(self.vol.affines[0][:, :2]))))   # µm per MSI pixel
        self._sm, self._samp = {}, {}

    def _prep(self, s):
        X = s.msi.astype(np.float32)
        m = section_tissue_mask(s)
        tic = X.sum(0)
        med = np.median(tic[m])
        N = np.log1p(X * (med / np.maximum(tic, self.tic_floor * med)))
        return N * m, m

    def smoothed(self, j, sxy):
        if (j, sxy) not in self._sm:
            N, m = self.data[j]
            if sxy > 0:
                self._sm[j, sxy] = (np.stack([ndimage.gaussian_filter(c, sxy) for c in N]),
                                    ndimage.gaussian_filter(m.astype(np.float32), sxy))
            else:
                self._sm[j, sxy] = (N, m.astype(np.float32))
        return self._sm[j, sxy]

    def yx_um(self, i):
        """Reference-frame (y, x) µm of section i's tissue-pixel centres."""
        return self.vol.coords_um(i, self.rcs[i])

    def sample_at(self, j, yx_um, sxy=0):
        """Section j's values (n, C) and tissue support (n,) at reference positions yx_um (n, 2)."""
        p = self.vol.to_pixel(j, yx_um).T
        num, den = self.smoothed(j, sxy)
        w = ndimage.map_coordinates(den, p, order=1, cval=0)
        v = np.stack([ndimage.map_coordinates(c, p, order=1, cval=0) for c in num], 1) / np.maximum(w, 1e-6)[:, None]
        return v.astype(np.float32), w.astype(np.float32)

    def sample(self, j, i, sxy=0):
        """Section j at section i's tissue-pixel centres (cached)."""
        key = (j, i, sxy)
        if key not in self._samp:
            self._samp[key] = self.sample_at(j, self.yx_um(i), sxy)
        return self._samp[key]

    def sample_grid(self, j, i, sxy=0):
        """Section j on section i's full MSI raster: values (C, h, w) and tissue support (h, w) (cached)."""
        key = ("grid", j, i, sxy)
        if key not in self._samp:
            h, w = self.data[i][1].shape
            rc = np.argwhere(np.ones((h, w), bool)).astype(float)
            v, sup = self.sample_at(j, self.vol.coords_um(i, rc), sxy)
            self._samp[key] = (v.T.reshape(-1, h, w), sup.reshape(h, w))
        return self._samp[key]

    def gauss_grid(self, i, S, st, cutoff=None):
        """gauss3d on section i's full raster (C, h, w) and support (h, w)."""
        sxy, sz = st
        if cutoff is not None:
            S = [j for j in S if abs(self.z[j] - self.z[i]) <= cutoff * sz]
        num, den, gs = 0.0, 0.0, 0.0
        for j in S:
            v, w = self.sample_grid(j, i, sxy)
            g = np.exp(-0.5 * ((self.z[j] - self.z[i]) / sz) ** 2)
            num, den, gs = num + (g * w)[None] * v, den + g * w, gs + g
        return (num / np.maximum(den, 1e-9)[None]).astype(np.float32), den / max(gs, 1e-12)

    def truth(self, i):
        N, m = self.data[i]
        return N[:, m].T

    def gauss(self, i, S, st, cutoff=None):
        """gauss3d at section i's tissue pixels from sources S, and the weighted tissue support (0-1)."""
        sxy, sz = st
        if cutoff is not None:
            S = [j for j in S if abs(self.z[j] - self.z[i]) <= cutoff * sz]
        num, den, gs = 0.0, 0.0, 0.0
        for j in S:
            v, w = self.sample(j, i, sxy)
            g = np.exp(-0.5 * ((self.z[j] - self.z[i]) / sz) ** 2)
            num, den, gs = num + (g * w)[:, None] * v, den + g * w, gs + g
        return num / np.maximum(den, 1e-9)[:, None], den / max(gs, 1e-12)

    def neighbours(self, i, S):
        return [j for j in S if j < i][-1], [j for j in S if j > i][0]

    def linear(self, i, S):
        b, a = self.neighbours(i, S)
        wa = (self.z[i] - self.z[b]) / (self.z[a] - self.z[b])
        return (1 - wa) * self.sample(b, i)[0] + wa * self.sample(a, i)[0]

    def score_mask(self, i, S):
        b, a = self.neighbours(i, S)
        return (self.sample(b, i)[1] >= self.min_weight) & (self.sample(a, i)[1] >= self.min_weight)

    def select(self, t, J, k):
        """gauss3d setting by inner held-out sections (training sections only)."""
        n = self.n
        inner = [u for u in J if u - k >= 0 and u + k < n and any(j < u for j in J if j != u)
                 and any(j > u for j in J if j != u)]
        if inner:
            idx = np.unique(np.linspace(0, len(inner) - 1, min(self.max_inner, len(inner))).astype(int))
            inner = [inner[i] for i in idx]
        grid = [(sxy, rel * k * self.dz) for sxy in self.gauss_settings["sigma_xy_px"] for rel in self.gauss_settings["sigma_z_rel"]]
        best, best_s = None, -np.inf
        for st in grid:
            v = []
            for u in inner:
                Ju = [j for j in J if j != u]
                msk = self.score_mask(u, Ju)
                v.append(med_r(self.gauss(u, Ju, st)[0][msk], self.truth(u)[msk]))
            sc = float(np.nanmean(v)) if v else np.nan
            if best is None or sc > best_s:
                best, best_s = st, sc
        return best
