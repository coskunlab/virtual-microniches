"""Synthetic tissue for the concept schematic (Fig. 1a): one ground-truth niche field drives every drawn
element (IF / H&E texture, MSI channels, clustered niches, signature icons), so the drawing follows the pipeline.

All coordinates are unit slide coordinates (u to the right, v up), as in `schematic.vsection`.
"""
import numpy as np
from matplotlib.path import Path as MPath
from scipy import ndimage
from scipy.cluster.vq import kmeans2

K = 4                                    # niches: 0 fibre band, 1 cell-rich layer, 2 lower left, 3 lower right
BAND, CELL_LAYER, HE_ZONE = 0, 1, 2      # IF fibres follow BAND, nuclei denser in CELL_LAYER, H&E dense zone = HE_ZONE
MODS = ["lipid"] * 4 + ["protein"] * 2 + ["transcript"] * 2
NAMES = ["Lipid 1", "Lipid 2", "Lipid 3", "Lipid 4", "Protein 1", "Protein 2", "Transcript 1", "Transcript 2"]
# niche x channel profile (SD units); every niche differs in every modality
PROFILE = np.array([
    [1.4, -1.2, 0.2, 0.9, -0.3, 1.1, -0.9, 0.2],
    [-0.9, 1.1, 0.8, -0.4, 1.2, -0.6, 0.9, -0.3],
    [0.2, 0.3, -1.3, -0.8, -0.7, 0.4, 0.1, 1.2],
    [-0.6, -0.3, 0.5, 0.6, 0.2, -0.9, -0.4, -1.0]])
R = 200                                  # fine grid of the ground truth


def tissue_uv():
    from vimet.viz.schematic import _tissue_uv
    return _tissue_uv()


def arc(u, shift=0.0):
    """Centre line of the fibre band (also used to draw the IF fibres)."""
    return 0.40 + 0.16 * np.sin(np.pi * (u - 0.1) / 0.8) + 0.05 * shift


def truth(shift=0.0):
    """Designed ground truth (schematic, Z24): four connected regions with smooth borders on an R x R grid (row = v,
    col = u), -1 outside the tissue. 0 = curved fibre band; 1 = cell-rich layer above it; 2 / 3 = two regions below,
    split by a gently curved line. shift drifts the layout between neighbouring 3D sections."""
    vv, uu = np.mgrid[0:R, 0:R] / (R - 1)
    a = arc(uu, shift)
    split = 0.46 + 0.06 * np.sin(vv * 5 + 1) + 0.08 * shift
    lab = np.where(vv > a, CELL_LAYER, np.where(uu < split, 2, 3))
    lab = np.where(np.abs(vv - a) < 0.085, BAND, lab)
    inside = MPath(tissue_uv()).contains_points(np.c_[uu.ravel(), vv.ravel()]).reshape(R, R)
    return np.where(inside, lab, -1)


def label_at(lab, u, v):
    return lab[int(np.clip(v, 0, 1) * (R - 1)), int(np.clip(u, 0, 1) * (R - 1))]


def channels(lab, seed=0, noise=0.12):
    """Fine channel images: niche profile, smoothed at niche borders, plus smooth noise. (C, R, R)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in range(PROFILE.shape[1]):
        img = np.where(lab >= 0, PROFILE[np.clip(lab, 0, None), c], 0.0)
        img = ndimage.gaussian_filter(img, 3) + noise * ndimage.gaussian_filter(rng.normal(size=lab.shape), 4) * 4
        out.append(img)
    return np.array(out)


def pixels(lab, imgs, g, gv):
    """Average fine images into g x gv drawn MSI pixels (pixel integration). Returns values (gv, g, C) and tissue
    fraction (gv, g); row 0 = bottom (v = 0)."""
    iy = (np.arange(R) * gv // R); ix = (np.arange(R) * g // R)
    tis = (lab >= 0).astype(float)
    frac = np.zeros((gv, g)); val = np.zeros((gv, g, imgs.shape[0]))
    for i in range(gv):
        for j in range(g):
            m = (iy[:, None] == i) & (ix[None, :] == j)
            frac[i, j] = tis[m].mean()
            w = tis[m].sum()
            val[i, j] = (imgs[:, m] * tis[m]).sum(1) / w if w else np.nan
    return val, frac


class World:
    """One synthetic tissue (2D: one section; 3D: n sections drifting with depth) on a given drawn pixel grid."""

    def __init__(self, g, gv, n_sections=1, drift=0.0, seed=0, noise=0.12):
        self.g, self.gv = g, gv
        self.labs = [truth(drift * k) for k in range(n_sections)]
        self.imgs = [channels(l, seed + k, noise) for k, l in enumerate(self.labs)]
        P = [pixels(l, im, g, gv) for l, im in zip(self.labs, self.imgs)]
        self.val = np.array([p[0] for p in P]); self.frac = np.array([p[1] for p in P])
        self.ok = self.frac >= 0.5                                          # pixels counted as tissue
        X = self.val[self.ok]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        _, cl = kmeans2(Z, _init(self, Z), minit="matrix", seed=seed)
        # name each cluster after the ground-truth niche it overlaps most (one to one by construction of init)
        self.cells = -np.ones(self.ok.shape, int); self.cells[self.ok] = cl
        self.cells = np.array([tidy(c) for c in self.cells])               # display: one connected region per niche
        self.z = np.full(self.val.shape, np.nan); self.z[self.ok] = Z
        he = np.array([[[self._share(s, i, j, HE_ZONE) for j in range(g)] for i in range(gv)] for s in range(n_sections)])
        self.he = he

    def _share(self, s, i, j, k):
        lab = self.labs[s]; iy = (np.arange(R) * self.gv // R); ix = (np.arange(R) * self.g // R)
        m = (iy[:, None] == i) & (ix[None, :] == j) & (lab >= 0)
        return (lab[m] == k).mean() if m.any() else 0.0

    def channel01(self, s, c):
        """Channel c of section s scaled to 0-1 over the tissue pixels of the whole world (NaN outside)."""
        v = np.where(self.ok[s], self.val[s, :, :, c], np.nan)
        lo, hi = np.nanpercentile(self.val[..., c][self.ok], [2, 98])
        return np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)

    def signature(self, k, slots=(("lipid", 2), ("protein", 1), ("transcript", 1))):
        """Mean z per channel in niche k; tiles = largest |z| per modality, in slot order. Returns [(name, z, kind)]."""
        m = self.cells == k
        mz = np.nanmean(self.z[m], 0)
        out = []
        for mod, n in slots:
            idx = [c for c in np.argsort(-np.abs(mz)) if MODS[c] == mod][:n]
            out += [(NAMES[c], float(mz[c]), mod) for c in idx]
        return out

    def he_share(self, k):
        m = self.cells == k
        return float(self.he[m].mean()) if m.any() else 0.0


def _init(w, Z):
    """k-means start: the mean z of the pixels whose majority ground-truth niche is k (fixes cluster k = niche k, so
    colours match the ground truth; the assignment itself is plain k-means)."""
    maj = np.zeros(w.ok.shape, int)
    for s, lab in enumerate(w.labs):
        for i in range(w.gv):
            for j in range(w.g):
                sh = [w._share(s, i, j, k) for k in range(K)]
                maj[s, i, j] = int(np.argmax(sh))
    m = maj[w.ok]
    return np.array([Z[m == k].mean(0) for k in range(K)])


def smooth_cells(cells, tissue_lab, sigma=0.6):
    """Niche map for display, as in the real figures: the clustered MSI pixels upsampled to the fine grid and lightly
    smoothed (sigma in MSI pixels), inside the tissue. Returns fine labels (row = v), -1 outside."""
    gv, g = cells.shape
    iy = np.arange(R) * gv // R; ix = np.arange(R) * g // R
    up = cells[iy[:, None], ix[None, :]]
    sp = sigma * R / g
    score = np.stack([ndimage.gaussian_filter((up == k).astype(float), sp) for k in range(K)])
    lab = np.argmax(score, 0)
    return np.where((tissue_lab >= 0) & (score.max(0) > 0), lab, -1)


def tidy(cells):
    """Schematic display (Z24): each niche kept as its largest connected piece; other pieces take the most common
    neighbouring niche. Repeated until stable."""
    from collections import Counter
    c = cells.copy()
    for _ in range(10):
        changed = False
        for k in range(K):
            lab, n = ndimage.label(c == k)
            if n <= 1:
                continue
            sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            keep = 1 + int(np.argmax(sizes))
            for piece in range(1, n + 1):
                if piece == keep:
                    continue
                m = lab == piece
                ring = ndimage.binary_dilation(m) & ~m & (c >= 0) & (c != k)
                if ring.any():
                    c[m] = Counter(c[ring].tolist()).most_common(1)[0][0]; changed = True
        if not changed:
            break
    return c
