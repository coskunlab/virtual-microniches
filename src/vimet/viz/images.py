"""Fixed display conventions for spatial images. Every spatial panel is converted to RGB here, so the
same kind of image always looks the same:

    kind="msi"  MSI channel / model prediction -> viridis, robust 1-99 percentile range (or given vmin/vmax)
    kind="he"   H&E -> shown in its own RGB
    kind="if"   mouse-brain dual IF -> red = guide ch0 (MBP; NF-L in triomic and clozapine), green = guide ch1 (nuclear:
                Histone H2A.X; Histone H3 in triomic), black outside
                tissue; per-channel 1-99.5 pct stretch in tissue + gamma so both channels have the same
                tissue-median brightness (0.25).
    kind="gray" a single guide channel (e.g. one IMC marker) -> gray
    kind="niche" integer niche labels (-1 = outside tissue -> white; -2 = border niche -> neutral gray)
                -> vimet.viz.style.NICHE_PALETTE in fixed order
"""
import numpy as np
from matplotlib import colormaps

MSI_CMAP = "viridis"
IF_TARGET_MEDIAN = 0.25


def msi_range(image, mask=None, percentile=(1, 99)):
    v = np.asarray(image, float)
    v = v[mask] if mask is not None else v[np.isfinite(v)]
    return tuple(np.percentile(v, percentile)) if v.size else (0.0, 1.0)


def msi_rgb(image, vmin, vmax, mask=None):
    x = np.clip((np.asarray(image, float) - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    rgb = colormaps[MSI_CMAP](x)[..., :3]
    if mask is not None:
        rgb[~mask] = 0
    return rgb.astype(np.float32)


def he_rgb(image):
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    a = a[..., :3].astype(np.float32)
    return a / 255.0 if a.max() > 1.5 else a


def he_on_msi_aspect(he, msi_shape):
    """H&E resized so its pixels are square in the frame of the MSI grid (same physical extent; the colorectal H&E
    has different row / column scales to its MSI). Returns (image, H&E pixels per MSI pixel)."""
    import cv2
    s = max(he.shape[0] / msi_shape[0], he.shape[1] / msi_shape[1])
    h, w = int(round(msi_shape[0] * s)), int(round(msi_shape[1] * s))
    if (h, w) == he.shape[:2]:
        return he, s
    return np.clip(cv2.resize(np.ascontiguousarray(he, np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1), s


def if_rgb(guide, tissue=None):
    """guide: (2, H, W); ch0 -> red, ch1 (nuclear) -> green."""
    g = np.asarray(guide, float)
    t = np.ones(g.shape[1:], bool) if tissue is None else tissue
    comp = []
    for ch in (0, 1):
        v = g[ch]
        lo, hi = np.percentile(v[t], [1, 99.5])
        v = np.clip((v - lo) / (hi - lo + 1e-8), 0, 1)
        med = float(np.clip(np.median(v[t]), 0.02, 0.9))
        comp.append(np.where(t, v ** (np.log(IF_TARGET_MEDIAN) / np.log(med)), 0))
    return np.stack([comp[0], comp[1], np.zeros_like(comp[0])], -1).astype(np.float32)


def gray_rgb(image, mask=None, percentile=(1, 99.5)):
    lo, hi = msi_range(image, mask, percentile)
    x = np.clip((np.asarray(image, float) - lo) / max(hi - lo, 1e-12), 0, 1)
    if mask is not None:
        x = np.where(mask, x, 0)
    return np.repeat(x[..., None], 3, -1).astype(np.float32)


def to_rgb(kind, image, mask=None, vmin=None, vmax=None):
    """Returns (rgb float32 HxWx3, (vmin, vmax) or None)."""
    if kind == "msi":
        if vmin is None or vmax is None:
            lo, hi = msi_range(image, mask)
            vmin, vmax = (lo if vmin is None else vmin), (hi if vmax is None else vmax)
        return msi_rgb(image, vmin, vmax, mask), (vmin, vmax)
    if kind == "diff":                        # signed difference (residual): diverging map centred on 0
        from vimet.viz.style import DIV_CMAP
        v = float(vmax if vmax is not None else np.nanpercentile(np.abs(image[mask] if mask is not None else image), 99))
        x = np.clip((np.nan_to_num(image) + v) / (2 * v), 0, 1)
        rgb = DIV_CMAP(x)[..., :3]
        if mask is not None:
            rgb[~mask] = 1.0
        return rgb.astype(np.float32), (-v, v)
    if kind == "he":
        return he_rgb(image), None
    if kind == "if":
        return if_rgb(image, mask), None
    if kind == "gray":
        return gray_rgb(image, mask), None
    if kind == "niche":
        return niche_rgb(image), None
    raise ValueError(f"unknown image kind {kind!r} (msi, he, if, gray)")


def niche_rgb(labels):
    from matplotlib.colors import to_rgb
    from vimet.viz.style import NEUTRAL, NEUTRAL_LIGHT, NICHE_PALETTE, niche_color
    lab = np.asarray(labels)
    rgb = np.ones(lab.shape + (3,), np.float32)
    rgb[lab == -2] = to_rgb(NEUTRAL)
    rgb[lab == -3] = to_rgb(NEUTRAL_LIGHT)                   # -3: a second, lighter background class (e.g. "same as")
    for k in np.unique(lab[lab >= 0]):
        rgb[lab == k] = to_rgb(niche_color(int(k)))
    return rgb


def excluded_niches(run_dir, dataset):
    """Niches not analysed (edge artefacts / below 1 % of a section / no readout), from the niches_condition run's
    niche_profile.csv: drawn as blank background and left out of legends."""
    import pandas as pd
    from pathlib import Path
    p = pd.read_csv(Path(run_dir) / "tables" / "niche_profile.csv")
    extra = set(_niche_display().get("exclude", {}).get(dataset, []))
    return set(p[(p.dataset == dataset) & (p.no_readout | ~p.comparable)].niche.astype(int)) | extra


def _niche_display():
    import yaml
    from pathlib import Path
    f = Path(__file__).resolve().parents[3] / "config" / "niche_display.yaml"
    return yaml.safe_load(open(f, encoding="utf-8")) if f.exists() else {}


def niche_anatomy(dataset):
    """{cluster id: anatomical name} (config/niche_display.yaml)."""
    return {int(k): v for k, v in (_niche_display().get("names", {}).get(dataset) or {}).items()}


def excluded_niches_3d(labels, masks, border_px=3, edge_frac=0.5, min_frac=0.01):
    """3D display rule: a niche of a stack is hidden when at least half of its pixels lie
    within border_px of the tissue edge, or it covers under 1 % of the whole stack. labels[i] = niche per tissue pixel
    of section i (np.argwhere(masks[i]) order). Display only; every result keeps all niches."""
    from scipy import ndimage
    L = np.concatenate(labels)
    E = np.concatenate([(ndimage.distance_transform_edt(m) <= border_px)[m] for m in masks])
    return {int(k) for k in np.unique(L) if k >= 0 and (E[L == k].mean() >= edge_frac or (L == k).mean() < min_frac)}


def niche_names_3d(dataset):
    """{cluster id: name} of the 3D stack niches (config/niche_display.yaml names_3d)."""
    return {int(k): v for k, v in (_niche_display().get("names_3d", {}).get(dataset) or {}).items()}


def stack_niches(V, masks, dataset=None):
    """Display labels of a sparse-acquisition volume: the model- and Gaussian-filled stacks are
    relabelled to the fully measured stack by maximum pooled overlap (Hungarian), edge niches are hidden per stack
    (excluded_niches_3d), and niches are numbered 1..n by the fully measured stack (cluster order), then any niche
    shown only in a filled stack. Returns dict(full, model, gauss: lists of label arrays, hidden, number {id: n},
    names {id: "Niche n"}). Display only."""
    from scipy.optimize import linear_sum_assignment
    n = len(masks)
    Lf = [V[f"L_full_{i}"] for i in range(n)]
    K = int(max(l.max() for l in Lf)) + 1

    def match(Ls):
        C = np.zeros((K, K))
        for a, b in zip(Ls, Lf):
            np.add.at(C, (a, b), 1)
        ri, ci = linear_sum_assignment(-C)
        lut = np.arange(K); lut[ri] = ci
        return [lut[a] for a in Ls]
    out = dict(full=Lf, model=match([V[f"L_model_{i}"] for i in range(n)]),
               gauss=match([V[f"L_gauss_{i}"] for i in range(n)]))
    hid = {k: excluded_niches_3d(v, masks) for k, v in out.items()}
    for k in out:
        out[k] = [drop_excluded(l, hid[k]) for l in out[k]]
    shown = {k: sorted(set(np.unique(np.concatenate(v)).tolist()) - {-1}) for k, v in out.items()}
    order = shown["full"] + sorted(set(shown["model"] + shown["gauss"]) - set(shown["full"]))
    num = {int(k): i + 1 for i, k in enumerate(order)}
    nm = niche_names_3d(dataset) if dataset else {}
    names = {k: nm.get(k, f"Niche {v}") for k, v in num.items()}
    # a niche shown only in a filled stack: when >= 50 % of its pixels lie in one named niche of the fully measured
    # stack (raw labels), it is a finer split of that niche: shade of its colour, "<name> 2" (parent becomes "<name> 1")
    from vimet.viz.style import register_subniche
    raw = np.concatenate(Lf)
    for q in [k for k in order if k not in shown["full"]]:
        tally = {}
        for st in ("model", "gauss"):
            L = np.concatenate(out[st]); v, c = np.unique(raw[L == q], return_counts=True)
            for a_, c_ in zip(v, c):
                tally[int(a_)] = tally.get(int(a_), 0) + int(c_)
        if not tally:
            continue
        par, cnt = max(tally.items(), key=lambda x: x[1])
        if par in nm and par in shown["full"] and cnt >= 0.5 * sum(tally.values()):
            new = register_subniche(par, 1, 2)
            for st in ("model", "gauss"):
                out[st] = [np.where(l == q, new, l) for l in out[st]]
            num[new] = num.pop(q); names.pop(q, None)
            names[new] = f"{nm[par]} 2"                     # numbered like other niches of one kind
            names[par] = f"{nm[par]} 1"
    cols = {int(k): v for k, v in (_niche_display().get("colors_3d", {}).get(dataset) or {}).items()} if dataset else {}
    if cols:                                      # own colours per dataset: display ids 500 + cluster
        from vimet.viz.style import EXTRA_NICHE_COLORS
        for k, c in cols.items():
            EXTRA_NICHE_COLORS[500 + k] = c
        rid = lambda k: 500 + k if k in cols else k
        for st in ("full", "model", "gauss"):
            out[st] = [np.where(np.isin(l, list(cols)), l + 500, l) for l in out[st]]
        num = {rid(k): v for k, v in num.items()}; names = {rid(k): v for k, v in names.items()}
        hid = {st: {rid(k) for k in v} for st, v in hid.items()}
    out.update(hidden=hid, number=num, names=names)
    return out


def drop_excluded(labels, excluded):
    """Copy of a niche label array with excluded niches set to -1 (background)."""
    out = np.array(labels, copy=True)
    out[np.isin(out, list(excluded))] = -1
    return out


def niche_numbers(run_dir, dataset):
    """Display numbers of the analysed 2D niches: consecutive from 1 in cluster-id order, edge niches skipped
. Colours stay tied to the cluster id; only the printed number changes."""
    import pandas as pd
    from pathlib import Path
    p = pd.read_csv(Path(run_dir) / "tables" / "niche_profile.csv")
    ids = sorted(set(p[p.dataset == dataset].niche.astype(int)) - excluded_niches(run_dir, dataset))
    return {k: i + 1 for i, k in enumerate(ids)}


def niche_names_for(run_dir, dataset):
    """{cluster id: 'Niche n'} for legends (spatial_panels niche_names)."""
    an = niche_anatomy(dataset)
    return {k: f"{n} {an[k]}" if k in an else f"Niche {n}" for k, n in niche_numbers(run_dir, dataset).items()}
