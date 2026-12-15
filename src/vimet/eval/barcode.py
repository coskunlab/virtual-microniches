"""Niche barcodes (Methods, "Niche barcodes"; one definition for every figure).

For one section: the mean of every standardised channel inside each niche, against the same means inside circularly
shifted copies of the niche map (shifts of at least 20 % of each axis keep niche shape and spatial autocorrelation).
P = (1 + shifts at least as extreme) / (1 + n_shift), Benjamini-Hochberg over niches x channels within the section.
Across sections (brains, or the two halves of a stack), a channel is a barcode member of a niche when q < alpha in
every section with the same sign.
"""
import numpy as np

from vimet.eval.baselines import normalize


def standardise(X, modality):
    """pixels x channels -> z per channel. Lipids: normalised to the lipid TIC then log1p (via `normalize`); other
    modalities log1p only (one rule)."""
    modality = np.asarray(modality)
    Z = np.zeros_like(X, dtype=np.float32)
    for mod in dict.fromkeys(modality.tolist()):
        j = np.where(modality == mod)[0]
        v = normalize(X[:, j])[0] if mod == "lipid" else np.log1p(X[:, j])
        Z[:, j] = (v - v.mean(0)) / (v.std(0) + 1e-9)
    return Z


def bh(p):
    p = np.asarray(p, float); n = p.size; o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def niche_scores(Z, lab, rc, shape, ks, n_shift, rng, min_px=20, track=None):
    """Z (n_px, C) standardised values of the tissue pixels at rows/cols `rc` of a grid `shape`; lab (n_px,) niche
    labels (-1 = not analysed); ks niches to score. Returns obs (len(ks), C) means, q (len(ks), C), and, if `track`
    is a channel index, the list of (shift, niche, value) for that channel (shift -1 = observed)."""
    def means(lb):
        out = np.full((len(ks), Z.shape[1]), np.nan)
        for a, k in enumerate(ks):
            m = lb == k
            if m.sum() >= min_px:
                out[a] = Z[m].mean(0)
        return out
    obs = means(lab)
    g = -np.ones(shape, int); g[rc[:, 0], rc[:, 1]] = lab
    exceed = np.zeros_like(obs)
    tr = [] if track is None else [(-1, k, obs[a, track]) for a, k in enumerate(ks)]
    for i_s in range(n_shift):
        dy = rng.integers(int(0.2 * shape[0]), shape[0] - int(0.2 * shape[0]) + 1)
        dx = rng.integers(int(0.2 * shape[1]), shape[1] - int(0.2 * shape[1]) + 1)
        nul = means(np.roll(g, (dy, dx), (0, 1))[rc[:, 0], rc[:, 1]])
        exceed += np.abs(np.nan_to_num(nul)) >= np.abs(obs)
        if track is not None:
            tr += [(i_s, k, nul[a, track]) for a, k in enumerate(ks)]
    p = (1 + exceed) / (1 + n_shift)
    q = bh(p.ravel()).reshape(p.shape)
    return (obs, q, tr) if track is not None else (obs, q)


def members(V, Q, alpha=0.05):
    """V, Q (sections, niches, channels) -> member (niches, channels): q < alpha in every section, same sign."""
    return (Q < alpha).all(0) & (np.sign(V) == np.sign(V[0])).all(0)
