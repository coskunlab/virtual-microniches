"""Schematic (workflow) panels drawn from real image thumbnails, boxes and arrows, in the project style.

All drawing is in data coordinates of one axis made by `canvas(w, h)` (units are arbitrary, aspect equal).
Thumbnails are RGB arrays from `vimet.viz.images` (msi_rgb / niche_rgb / if_rgb / he_rgb), so colours follow the
same conventions as the data panels. Save with `vimet.viz.style.save_figure` like any other panel.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from vimet.viz.style import INK, INK_SECONDARY, MUTED, NEUTRAL


_ELEMS = []          # elements of the current schematic, exported one per file by save() (manual editing)
_REC = [True]


def _record(kind, payload):
    if _REC[0]:
        _ELEMS.append((kind, payload))


def save(fig, rel_stem, **kw):
    """save_figure + every element of the schematic saved alone in outputs/figures/<rel_stem>_panels/:
    images (tissue drawings, data thumbnails, slides) as PNG at full resolution, icons (U-Net, bell, niche icon,
    blend circle) as SVG + PNG. The combined panel stays the reference; these are for manual layout edits."""
    from vimet.utils.config import paths
    from vimet.viz.style import save_figure
    kw.setdefault("crop_to_content", True)                # no empty canvas around the drawing
    out = paths()["outputs"] / "figures" / f"{rel_stem}_panels"
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.png")) + list(out.glob("*.svg")):
        old.unlink()
    _REC[0] = False
    try:
        for i, (kind, payload) in enumerate(_ELEMS):
            stem = out / f"{i + 1:02d}_{kind}"
            if isinstance(payload, np.ndarray):
                plt.imsave(f"{stem}.png", np.clip(payload, 0, 1))
            else:
                fn, args, kwargs, (w, h) = payload
                m = 0.15 * max(w, h)                                # margin: arcs / outlines reach past (w, h)
                f2, a2 = plt.subplots(figsize=(w + 2 * m, h + 2 * m))
                a2.set_xlim(-m, w + m); a2.set_ylim(-m, h + m); a2.set_aspect("equal"); a2.set_axis_off()
                f2.subplots_adjust(0, 0, 1, 1)
                if fn is vsection:
                    fn(a2, args[0], 0.05, 0.05, *args[1:], **kwargs)
                else:
                    fn(a2, 0, 0, *args, **kwargs)
                for ext in ("svg", "png"):
                    f2.savefig(f"{stem}.{ext}", dpi=300, transparent=True)
                plt.close(f2)
    finally:
        _REC[0] = True
    _ELEMS.clear()
    return save_figure(fig, rel_stem, **kw)


def canvas(w, h, scale=0.9):
    _ELEMS.clear()
    fig, ax = plt.subplots(figsize=(w * scale, h * scale))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def crop(rgb, pad=2):
    """Crop an RGB thumbnail to its non-background content (white or black background)."""
    a = np.asarray(rgb)
    fg = (np.abs(a - 1).sum(-1) > 0.03) & (a.sum(-1) > 0.03)
    if not fg.any():
        return a
    r, c = np.where(fg)
    return a[max(r.min() - pad, 0):r.max() + pad + 1, max(c.min() - pad, 0):c.max() + pad + 1]


def thumb(ax, rgb, x, y, w, frame=True, dashed=False, label=None, label_pos="below", fontsize=11):
    """Image with its lower-left corner at (x, y) and width w (height from the image aspect). Returns (w, h)."""
    a = np.asarray(rgb)
    _record("image", a)
    h = w * a.shape[0] / a.shape[1]
    ax.imshow(a, extent=(x, x + w, y, y + h), interpolation="nearest", zorder=2)
    if frame:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=1.0, ec=INK, ls=(0, (3, 2)) if dashed else "-",
                               zorder=3))
    if label:
        ty, va = (y - 0.12, "top") if label_pos == "below" else (y + h + 0.12, "bottom")
        ax.text(x + w / 2, ty, label, ha="center", va=va, fontsize=fontsize, color=INK, zorder=4)
    return w, h


def stack(ax, imgs, x, y, w, dx=0.18, dy=0.18, label=None, highlight=None, fontsize=11):
    """Serial sections drawn back to front with an offset; `highlight` = index (or set of indices) drawn with a
    dashed frame."""
    hl = set(highlight) if isinstance(highlight, (list, tuple, set)) else {highlight}
    hs = []
    for i, im in reversed(list(enumerate(imgs))):
        _, h = thumb(ax, im, x + i * dx, y + i * dy, w, dashed=(i in hl))
        hs.append(h)
    if label:
        ax.text(x + w / 2 + (len(imgs) - 1) * dx / 2, y - 0.12, label, ha="center", va="top", fontsize=fontsize)
    return w + (len(imgs) - 1) * dx, max(hs) + (len(imgs) - 1) * dy


def step(ax, x, y, w, h, text, fill="#f3f2ee", fontsize=11):
    """Rounded box with centred text (one processing step)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=INK_SECONDARY,
                                lw=1.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=INK, zorder=3,
            linespacing=1.2)


def arrow(ax, p0, p1, dashed=False, color=INK, text=None, text_offset=(0, 0.12), fontsize=10, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=1.3, color=color,
                                 ls=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}", zorder=4))
    if text:
        mx, my = (p0[0] + p1[0]) / 2 + text_offset[0], (p0[1] + p1[1]) / 2 + text_offset[1]
        ax.text(mx, my, text, ha="center", va="bottom", fontsize=fontsize, color=INK_SECONDARY, zorder=5)


def note(ax, x, y, text, fontsize=10, color=INK_SECONDARY, ha="left", va="center", style="normal"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, color=color, style=style, zorder=5)


def bars(ax, x, y, values, width=0.32, gap=0.12, scale=1.0, colors=None, baseline=None, label=None):
    """Small bar chart drawn on the canvas (toy illustration); optional dashed baseline at value `baseline`."""
    for i, v in enumerate(values):
        c = (colors or [NEUTRAL] * len(values))[i]
        bx = x + i * (width + gap)
        ax.add_patch(Rectangle((bx, y), width, v * scale, fc=c, ec=INK, lw=0.6, zorder=3))
    xe = x + len(values) * (width + gap) - gap
    ax.plot([x - 0.08, xe + 0.08], [y, y], color=INK, lw=1.0, zorder=3)
    if baseline is not None:
        ax.plot([x - 0.08, xe + 0.08], [y + baseline * scale] * 2, color=MUTED, lw=1.3, ls=(0, (4, 3)), zorder=4)
    if label:
        ax.text((x + xe) / 2, y - 0.12, label, ha="center", va="top", fontsize=10)
    return xe


# ---------------------------------------------------------------- polished elements
from matplotlib.transforms import Affine2D
from vimet.viz.style import PALETTE

ACCENT = PALETTE[0]          # the learned models
ACCENT_LIGHT = "#e8f1fc"
CARD = "#f7f6f2"


def tight_canvas(w, h, scale=0.9):
    """canvas() with no margins: the figure is exactly the drawing (save crops to it)."""
    fig, ax = canvas(w, h, scale)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def card(ax, x, y, w, h, title=None, color=INK, fill=None, fontsize=12.5, title_h=0.42):
    """One stage of a workflow, in the style of the lab's papers: no box, a bold upper-case heading centred above
    the stage (coloured only for the learned models). Kept the old name so every schematic switches at once."""
    if title:
        ax.text(x + w / 2, y + h - title_h / 2, title.upper(), ha="center", va="center", color=color if color in
                (ACCENT, PALETTE[7]) else INK, fontsize=fontsize, fontweight="bold", zorder=7)


def glass_slide(ax, x, y, w, h, skew=0.6, zorder=1):
    """Microscope slide in perspective (pale glass with a frosted label end), lower-left corner (x, y)."""
    from matplotlib.patches import Polygon
    sx = skew * h
    ax.add_patch(Polygon([[x, y], [x + w, y], [x + w + sx, y + h], [x + sx, y + h]], closed=True,
                         fc="#dfe9ef", ec="#9fb3bf", lw=0.9, zorder=zorder))
    lw_ = 0.18 * w
    ax.add_patch(Polygon([[x, y], [x + lw_, y], [x + lw_ + sx, y + h], [x + sx, y + h]], closed=True,
                         fc="#c3d0d8", ec="none", zorder=zorder + 0.01))
    ax.add_patch(Polygon([[x, y - 0.06], [x + w, y - 0.06], [x + w, y], [x, y]], closed=True, fc="#b7c6cf", ec="none",
                         zorder=zorder - 0.01))


def slab(ax, rgb, x, y, w, skew=0.45, squash=0.55, edge=INK, lw=0.8, dashed=False, alpha=1.0, zorder=2,
         grid=None, grid_color="white", h=None):
    """Image drawn as a tilted section (parallelogram), lower-left corner at (x, y), width w, height h (default from
    the image aspect x squash); the image is stretched to fill and clipped to the outline. grid = cells across,
    drawn as a pixel lattice. Returns (top-right x, top y)."""
    from matplotlib.patches import Polygon
    a = np.asarray(rgb)
    _record("section", a)
    h = h if h is not None else w * a.shape[0] / a.shape[1] * squash
    sx = skew * h
    tr = Affine2D().scale(w / a.shape[1], h / a.shape[0]).skew(np.arctan(sx / h), 0).translate(x, y) + ax.transData
    im = ax.imshow(a[::-1], origin="lower", extent=(0, a.shape[1], 0, a.shape[0]), interpolation="antialiased",
                   zorder=zorder, alpha=alpha)
    im.set_transform(tr)
    corners = np.array([[x, y], [x + w, y], [x + w + sx, y + h], [x + sx, y + h]])
    clip = Polygon(corners, closed=True, transform=ax.transData, fc="none", ec="none")
    ax.add_patch(clip)
    im.set_clip_path(clip)
    ax.add_patch(Polygon(corners, closed=True, fc="none", ec=edge, lw=lw, ls=(0, (3, 2)) if dashed else "-",
                         zorder=zorder + 0.1))
    if grid:
        rows = max(1, int(round(grid * h / w)))
        for k in range(1, grid):
            f = k / grid
            ax.plot([x + f * w, x + f * w + sx], [y, y + h], color=grid_color, lw=0.6, alpha=0.85, zorder=zorder + 0.05)
        for k in range(1, rows):
            f = k / rows
            ax.plot([x + f * sx, x + w + f * sx], [y + f * h, y + f * h], color=grid_color, lw=0.6, alpha=0.85,
                    zorder=zorder + 0.05)
    return x + w + sx, y + h


def unet(ax, x, y, w, h, color=ACCENT, label="U-Net", fontsize=11):
    """U-Net glyph: encoder bars shrinking, decoder bars growing, skip connections as thin arcs."""
    _record("unet", (unet, (w, h,), dict(color=color, label=label, fontsize=fontsize), (w, h)))
    hs = [1.0, 0.72, 0.48, 0.32, 0.48, 0.72, 1.0]
    n = len(hs)
    bw = w / (n * 1.6)
    xs = [x + i * (w - bw) / (n - 1) for i in range(n)]
    for i, (xi, f) in enumerate(zip(xs, hs)):
        bh = h * f
        ax.add_patch(FancyBboxPatch((xi, y + (h - bh) / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=color, ec="none", alpha=0.35 + 0.65 * (1 - f) if i != n // 2 else 1.0, zorder=3))
    for i in range(n // 2):
        j = n - 1 - i
        ax.add_patch(FancyArrowPatch((xs[i] + bw / 2, y + (h + h * hs[i]) / 2 + 0.03),
                                     (xs[j] + bw / 2, y + (h + h * hs[j]) / 2 + 0.03),
                                     connectionstyle=f"arc3,rad={-0.25 - 0.1 * i}", arrowstyle="-", lw=0.9,
                                     color=color, alpha=0.7, zorder=2.5))
    if label:
        ax.text(x + w / 2, y - 0.12, label, ha="center", va="top", fontsize=fontsize, color=INK, fontweight="bold")


def conv_stack(ax, x, y, w, h, n=8, color=ACCENT, label="CNN", fontsize=11):
    """Plain convolutional network glyph: n equal bars (no down-sampling, no skip connections), unlike `unet`."""
    _record("conv_stack", (conv_stack, (w, h,), dict(n=n, color=color, label=label, fontsize=fontsize), (w, h)))
    bw = w / (n * 1.6)
    for i in range(n):
        xi = x + i * (w - bw) / (n - 1)
        ax.add_patch(FancyBboxPatch((xi, y + h * 0.1), bw, h * 0.8, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=color, ec="none", alpha=0.45 + 0.55 * i / (n - 1), zorder=3))
    if label:
        ax.text(x + w / 2, y - 0.12, label, ha="center", va="top", fontsize=fontsize, color=INK, fontweight="bold")


def bell(ax, x, y, w, h, color=INK_SECONDARY, label=None, fontsize=11):
    """Gaussian bell glyph."""
    _record("bell", (bell, (w, h,), dict(color=color, label=label, fontsize=fontsize), (w, h)))
    t = np.linspace(-3, 3, 80)
    ax.fill_between(x + (t + 3) / 6 * w, y, y + h * np.exp(-t ** 2 / 2), color=color, alpha=0.25, lw=0, zorder=3)
    ax.plot(x + (t + 3) / 6 * w, y + h * np.exp(-t ** 2 / 2), color=color, lw=1.6, zorder=3.1)
    ax.plot([x, x + w], [y, y], color=color, lw=1.0, zorder=3.1)
    if label:
        ax.text(x + w / 2, y - 0.12, label, ha="center", va="top", fontsize=fontsize, color=INK, fontweight="bold")


def pill(ax, x, y, text, color=ACCENT, fontsize=10, text_color="white", ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fontsize, color=text_color, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=color, ec="none"))


def flow(ax, p0, p1, color=INK, lw=2.2, rad=0.0, dashed=False, head=16):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                 ls=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, capstyle="round", zorder=4))


def circle_op(ax, x, y, r, symbol="+", color=ACCENT):
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=2.0, zorder=5))
    ax.text(x, y, symbol, ha="center", va="center", fontsize=16 * r / 0.25, color=color, fontweight="bold", zorder=6)


def lattice(ax, rgb, x, y, w, cells, color="white", lw=0.6, frame=INK):
    """Flat image with a pixel lattice (cells across) drawn on top: shows a coarse grid over fine data."""
    a = np.asarray(rgb)
    _record("lattice", a)
    h = w * a.shape[0] / a.shape[1]
    ax.imshow(a, extent=(x, x + w, y, y + h), interpolation="nearest", zorder=2)
    for k in range(1, cells):
        ax.plot([x + k * w / cells] * 2, [y, y + h], color=color, lw=lw, zorder=2.5)
    rows = max(1, int(round(cells * h / w)))
    for k in range(1, rows):
        ax.plot([x, x + w], [y + k * h / rows] * 2, color=color, lw=lw, zorder=2.5)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=frame, lw=1.2, zorder=3))
    return w, h


def niche_icon(ax, x, y, w, h, n=4, seed=3, labels=True, fontsize=11):
    """Drawn (not data) illustration of niches: a smooth tissue outline divided into n balanced smooth regions in the
    niche colours (warped Voronoi around fixed centres), outlined in dark ink and numbered. Deterministic (seed)."""
    _record("niche_icon", (niche_icon, (w, h,), dict(n=n, seed=seed, labels=labels, fontsize=fontsize), (w, h)))
    from scipy import ndimage
    from vimet.viz.style import NICHE_PALETTE
    from matplotlib.colors import to_rgb
    Rx, Ry = 300, int(300 * h / w)
    yy, xx = np.mgrid[0:Ry, 0:Rx].astype(float)
    xx, yy = xx / (Rx - 1) * w, yy / (Ry - 1) * h                    # axis units, so circles stay round
    cx, cy = w / 2, h / 2
    th = np.arctan2(yy - cy, xx - cx)
    rad = 0.38 * min(w, h) * (1 + 0.07 * np.sin(3 * th + 0.6) + 0.05 * np.cos(5 * th + 2.0))
    tissue = np.hypot((xx - cx) / 1.12, yy - cy) < rad
    rng = np.random.default_rng(seed)
    warp = ndimage.gaussian_filter(rng.normal(size=(2, Ry, Rx)), (0, 25, 25))
    warp *= 0.35 * min(w, h) / np.abs(warp).max()
    ang = np.linspace(0.35, 0.35 + 2 * np.pi, n, endpoint=False)
    cen = [(cx + 0.24 * w * np.cos(a), cy + 0.24 * h * np.sin(a)) for a in ang]
    d = np.stack([np.hypot(xx + warp[0] - px, yy + warp[1] - py) for px, py in cen])
    lab = np.argmin(d, 0)
    rgb = np.ones((Ry, Rx, 3))
    for k in range(n):
        rgb[(lab == k) & tissue] = to_rgb(NICHE_PALETTE[k % len(NICHE_PALETTE)])
    ax.imshow(rgb, extent=(x, x + w, y, y + h), origin="lower", interpolation="bilinear", zorder=3)
    lab_t = np.where(tissue, lab, -1)
    gx, gy = np.linspace(x, x + w, Rx), np.linspace(y, y + h, Ry)
    for k in range(n):
        ax.contour(gx, gy, (lab_t == k).astype(float), levels=[0.5], colors=INK, linewidths=0.9, zorder=4)
        if labels:
            m = lab_t == k
            py, px = ndimage.center_of_mass(m)
            ax.text(x + w * px / (Rx - 1), y + h * py / (Ry - 1), str(k + 1), ha="center", va="center",
                    fontsize=fontsize, fontweight="bold", color="white", zorder=5)
    ax.contour(gx, gy, tissue.astype(float), levels=[0.5], colors=INK, linewidths=1.6, zorder=4.5)


def drawn_tissue(kind, H=540, W=960, seed=7, blocks=None):
    """Drawn (not data) RGB texture of a tissue section for concept panels: kind 'if' (red / green speckle with
    nuclei-like dots), 'he' (pink / purple), 'msi' (smooth viridis field, optionally in coarse blocks). White outside
    a smooth tissue outline shared by all kinds (same seed). Deterministic."""
    from scipy import ndimage
    from matplotlib import colormaps
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W] / np.array([H - 1, W - 1])[:, None, None]
    th = np.arctan2(yy - 0.5, (xx - 0.5) * W / H)
    rad = 0.41 * (1 + 0.08 * np.sin(3 * th + 0.6) + 0.05 * np.cos(5 * th + 2.0))
    tissue = np.hypot((xx - 0.5) * W / H / 1.45, yy - 0.5) < rad
    smooth = lambda s: ndimage.gaussian_filter(rng.normal(size=(H, W)), s)
    big = smooth(66); big = (big - big.min()) / (np.ptp(big) + 1e-9)
    if kind == "if":
        red = 0.25 + 0.55 * big + 0.15 * smooth(3.5) / 0.04
        green = 0.12 + 0.18 * (1 - big)
        dots = ndimage.binary_dilation(rng.random((H, W)) > 0.998, iterations=4)
        green = np.where(dots, 0.95, green)
        rgb = np.stack([np.clip(red, 0, 1) * 0.9, np.clip(green, 0, 1), 0.08 * np.ones((H, W))], -1)
        bg = 1.0
    elif kind == "he":                    # pink stroma with fibre streaks, crisp purple nuclei, denser in one part
        fib = ndimage.gaussian_filter(rng.normal(size=(H, W)), (1.2, 9))           # streaks along x
        stroma = np.clip(0.5 + 2.5 * fib + 0.25 * (big - 0.5), 0, 1)
        pink_l, pink_d = np.array([0.97, 0.80, 0.88]), np.array([0.90, 0.55, 0.72])
        rgb = pink_l * (1 - stroma[..., None]) + pink_d * stroma[..., None]
        dens = 0.0006 + 0.0022 * big                                               # nuclei denser where big is high
        seeds = rng.random((H, W)) < dens
        nuc = ndimage.binary_dilation(seeds, iterations=5)
        rgb[nuc] = np.array([0.36, 0.20, 0.50])
        bg = 1.0
    else:
        f = big
        if blocks:
            b = H // blocks
            f = ndimage.zoom(f[::b, ::b], b, order=0)[:H, :W]
            f = np.pad(f, ((0, H - f.shape[0]), (0, W - f.shape[1])), mode="edge")
        f = (f - f[tissue].min()) / (np.ptp(f[tissue]) + 1e-9)
        rgb = colormaps["viridis"](0.02 + 0.96 * f)[..., :3]
        bg = 1.0
    rgb = np.where(tissue[..., None], rgb, bg)
    return rgb.astype(np.float32)


def drawn_niches(H=360, W=640, n=4, seed=7, shift=0.0):
    """Drawn (not data) niche map texture for concept panels: the drawn_tissue outline (same seed) divided into n
    smooth regions in the niche colours; white outside. shift moves the region centres (neighbouring 3D sections)."""
    from scipy import ndimage
    from matplotlib.colors import to_rgb
    from vimet.viz.style import NICHE_PALETTE
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W] / np.array([H - 1, W - 1])[:, None, None]
    th = np.arctan2(yy - 0.5, (xx - 0.5) * W / H)
    rad = 0.41 * (1 + 0.08 * np.sin(3 * th + 0.6) + 0.05 * np.cos(5 * th + 2.0))
    tissue = np.hypot((xx - 0.5) * W / H / 1.45, yy - 0.5) < rad
    warp = ndimage.gaussian_filter(rng.normal(size=(2, H, W)), (0, 30, 30))
    warp *= 0.12 / np.abs(warp).max()
    ang = np.linspace(0.35 + shift, 0.35 + shift + 2 * np.pi, n, endpoint=False)
    d = np.stack([np.hypot(xx + warp[0] - (0.5 + 0.28 * np.cos(a)), (yy + warp[1] - (0.5 + 0.28 * np.sin(a))) * H / W * 1.6)
                  for a in ang])
    lab = np.argmin(d, 0)
    rgb = np.ones((H, W, 3))
    for k in range(n):
        rgb[(lab == k) & tissue] = to_rgb(NICHE_PALETTE[k % len(NICHE_PALETTE)])
    return rgb.astype(np.float32)


# ---------------------------------------------------------------- flat vector icons (BioRender-like, all shapes)
def _tissue_uv(n=240, wobble=(0.08, 0.05), aspect=1.7):
    """Smooth tissue outline in unit (u, v) coordinates of a slide."""
    t = np.linspace(0, 2 * np.pi, n)
    r = 0.36 * (1 + wobble[0] * np.sin(3 * t + 0.6) + wobble[1] * np.cos(5 * t + 2.0))
    return np.c_[0.5 + r * np.cos(t) * aspect / 1.7 * 1.05, 0.5 + r * np.sin(t) * 1.15]


GRID_DENSITY = {"if": 16.0, "msi2d": 9.0, "msi3d": 8.0}   # cells per unit slide width; same everywhere (consistency)


def vsection(ax, kind, x, y, w, h, skew=0.6, dashed=False, grid=None, seed=7, shift=0.0, zorder=2, lw=0.9,
             edge=INK, shadow=True, values=None, cells=None, lab=None, arc=None):
    """A tissue section drawn entirely as vector shapes on a tilted slide (lower-left (x, y), width w, height h,
    horizontal skew = skew * h at the top). kind: 'he' (pink tissue, purple nuclei, fibre curves), 'if' (dark
    tissue, green nuclei, red fibres), 'msi' (flat viridis squares, grid cells across = grid), 'niches' (flat niche
    regions; shift moves region centres between neighbouring sections). Deterministic (seed).
    Synthetic world (Z24, `vimet.viz.synthetic`): values = (gv, g) MSI pixel values 0-1 (NaN = no tissue) for 'msi';
    cells = (gv, g) niche labels (-1 = none) for 'niches', drawn on the MSI pixels; lab = fine ground-truth labels and
    arc = fibre centre-line function for 'if' / 'he' (dense zone and fibres follow the niches)."""
    _record(f"section_{kind}", (vsection, (kind, w, h),
                                 dict(skew=skew, dashed=dashed, grid=grid, seed=seed, shift=shift, lw=lw, edge=edge,
                                      shadow=shadow, values=values, cells=cells, lab=lab, arc=arc), (w + skew * h + 0.1, h + 0.1)))
    from matplotlib.patches import Polygon, PathPatch
    from matplotlib.path import Path as MPath
    from matplotlib import colormaps
    from matplotlib.colors import to_rgb
    from vimet.viz.style import NICHE_PALETTE
    rng = np.random.default_rng(seed)
    if grid in GRID_DENSITY:                                   # named density -> cells across this slide
        grid = max(2, int(round(GRID_DENSITY[grid] * w)))
    T = lambda uv: np.c_[x + uv[:, 0] * w + uv[:, 1] * skew * h, y + uv[:, 1] * h]
    slide = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    if shadow:
        ax.add_patch(Polygon(T(slide) + [0.05, -0.05], closed=True, fc="#000000", alpha=0.07, ec="none",
                             zorder=zorder - 0.02))
    ax.add_patch(Polygon(T(slide), closed=True, fc="white", ec=edge, lw=lw, ls=(0, (3, 2)) if dashed else "-",
                         zorder=zorder))
    tis_uv = _tissue_uv()
    tis = Polygon(T(tis_uv), closed=True, zorder=zorder + 0.01)
    fills = {"he": ("#f7d3e2", "#d48aad"), "if": ("#1e1c22", "#4a4750"), "msi": ("#ffffff", INK),
             "niches": ("#ffffff", INK)}
    fc, ec = fills[kind]
    tis.set_facecolor(fc); tis.set_edgecolor("none")
    ax.add_patch(tis)
    clip = Polygon(T(tis_uv), closed=True, transform=ax.transData)

    def blob(cu, cv, r, color, z, alpha=1.0, ang=0.0, ecc=1.0):
        a = np.linspace(0, 2 * np.pi, 18)
        ex, ey = r * np.cos(a), r * ecc * np.sin(a)                 # ellipse, rotated by ang
        px, py = ex * np.cos(ang) - ey * np.sin(ang), ex * np.sin(ang) + ey * np.cos(ang)
        p = Polygon(T(np.c_[cu + px / w, cv + py / h * 0.75]), closed=True, fc=color,
                    ec="none", alpha=alpha, zorder=z)
        p.set_clip_path(clip); ax.add_patch(p)

    def inside(u, v):
        return MPath(tis_uv).contains_point((u, v))

    def curve(color, lwc, z, alpha):
        u0, v0 = rng.uniform(0.2, 0.8), rng.uniform(0.25, 0.75)
        s = np.linspace(-0.25, 0.25, 40)
        ang = rng.uniform(-0.4, 0.4)
        uv = np.c_[u0 + s * np.cos(ang), v0 + s * np.sin(ang) + 0.04 * np.sin(s * 14 + rng.uniform(0, 6))]
        ln, = ax.plot(*T(uv).T, color=color, lw=lwc, alpha=alpha, solid_capstyle="round", zorder=z)
        ln.set_clip_path(clip)

    if kind in ("he", "if"):
        # two tissue zones split by a wavy line (dense: tumour in H&E, cell-rich layer in IF); same per seed
        ph = rng.uniform(0, 6)
        if lab is not None:                                     # synthetic world: the zone is one niche
            from skimage import measure
            from vimet.viz import synthetic as SY
            zk = SY.HE_ZONE if kind == "he" else SY.CELL_LAYER
            dense = lambda u, v: SY.label_at(lab, u, v) == zk
            for c_ in measure.find_contours(np.pad((lab == zk).astype(float), 1), 0.5):
                zp = Polygon(T((c_[:, ::-1] - 1) / (SY.R - 1)), closed=True, fc="#eeb3cd" if kind == "he" else "#2a2730",
                             ec="none", zorder=zorder + 0.015)
                zp.set_clip_path(clip); ax.add_patch(zp)
        else:
            split = lambda v: 0.47 + 0.08 * np.sin(v * 7 + ph)
            dense = lambda u, v: u < split(v)
            vv = np.linspace(0, 1, 60)
            zone = np.r_[np.c_[np.zeros(60), vv], np.c_[split(vv[::-1]), vv[::-1]]]
            zp = Polygon(T(zone), closed=True, fc="#eeb3cd" if kind == "he" else "#2a2730", ec="none",
                         zorder=zorder + 0.015)
            zp.set_clip_path(clip); ax.add_patch(zp)
        if kind == "he":
            for _ in range(5):                                  # lumens (vessels) in the paler zone
                while True:
                    u, v = rng.uniform(0.55, 0.88), rng.uniform(0.2, 0.8)
                    if inside(u, v) and not dense(u, v):
                        break
                blob(u, v, rng.uniform(0.03, 0.05), "white", zorder + 0.025, ang=rng.uniform(0, 3), ecc=0.6)
        fcol = "#e9a2c3" if kind == "he" else "#e34948"

        def fibre(uv, lw_, al_):
            ln, = ax.plot(*T(uv).T, color=fcol, lw=lw_, alpha=al_, solid_capstyle="round", zorder=zorder + 0.02)
            ln.set_clip_path(clip)

        def wander(n, amp):                                     # smooth random wobble along a fibre
            k_ = np.linspace(0, 1, n)
            return sum(rng.normal(0, amp / (q + 1)) * np.sin((q + 1) * np.pi * k_ + rng.uniform(0, 6)) for q in range(3))

        if kind == "if":
            # one tract: fibres follow a shared arc, crowded in the middle and fanned at the ends
            t_ = np.linspace(0, 1, 80)
            cu = 0.18 + 0.66 * t_
            cv = arc(cu) if arc is not None else 0.42 + 0.22 * np.sin(np.pi * t_ + ph * 0.1) - 0.1
            for _ in range(9):
                off = rng.normal(0, 0.03)
                fan = off * (1 + 2.5 * (2 * t_ - 1) ** 2)       # spread grows towards both ends
                a0, a1 = sorted(rng.uniform(0, 1, 2))
                m = (t_ >= a0 * 0.3) & (t_ <= 0.7 + a1 * 0.3)
                fibre(np.c_[cu, cv + fan + wander(80, 0.012)][m], rng.uniform(0.5, 1.1), rng.uniform(0.55, 0.95))
        # scattered short wavy fibres at random angles (grey-matter axons / H&E stromal fibres)
        for _ in range(16 if kind == "if" else 7):
            while True:
                u0, v0 = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
                if inside(u0, v0):
                    break
            ang, L = rng.uniform(0, np.pi), rng.uniform(0.06, 0.18)
            sl = np.linspace(-L / 2, L / 2, 30)
            wob = wander(30, 0.02)
            uv = np.c_[u0 + sl * np.cos(ang) - wob * np.sin(ang), v0 + sl * np.sin(ang) * 1.6 + wob * np.cos(ang)]
            fibre(uv, rng.uniform(0.4, 0.8), rng.uniform(0.35, 0.65))
            if kind == "if" and rng.random() < 0.25:            # occasional branch
                b0 = uv[len(uv) // 2]
                ba = ang + rng.choice([-0.7, 0.7])
                sb = np.linspace(0, L * 0.4, 12)
                fibre(np.c_[b0[0] + sb * np.cos(ba), b0[1] + sb * np.sin(ba) * 1.6], 0.4, 0.45)
        n_nuc = int((210 if kind == "he" else 200) * w * h / (2.3 * 1.0))  # nuclei: many, varied, denser in one zone
        cols = ["#5b2f86", "#6a3d8f", "#7d55a3"] if kind == "he" else ["#46d17a", "#5fe08f", "#35b866"]
        k = 0
        while k < n_nuc:
            u, v = rng.uniform(0.08, 0.92), rng.uniform(0.08, 0.92)
            if not inside(u, v) or (not dense(u, v) and rng.random() > 0.35):
                continue
            blob(u, v, rng.uniform(0.009, 0.016), cols[rng.integers(3)], zorder + 0.03,
                 alpha=rng.uniform(0.8, 1.0), ang=rng.uniform(0, 3.14), ecc=rng.uniform(0.6, 0.95))
            k += 1
    if kind == "if" and grid:                                  # fine IF pixel lattice
        gv = max(2, int(round(grid * h / w * 1.6)))
        for j in range(1, grid):
            ln, = ax.plot(*T(np.array([[j / grid, 0], [j / grid, 1]])).T, color="white", lw=0.25, alpha=0.35,
                          zorder=zorder + 0.04)
            ln.set_clip_path(clip)
        for i in range(1, gv):
            ln, = ax.plot(*T(np.array([[0, i / gv], [1, i / gv]])).T, color="white", lw=0.25, alpha=0.35,
                          zorder=zorder + 0.04)
            ln.set_clip_path(clip)
    if kind == "msi":
        g = grid or 10
        gv = max(2, int(round(g * h / w * 1.6)))
        from scipy import ndimage
        if values is not None:                                  # synthetic world: the drawn pixels are the data
            field = np.asarray(values, float); g, gv = field.shape[1], field.shape[0]
        else:
            field = ndimage.gaussian_filter(rng.normal(size=(gv, g)), 1.6)
            field = (field - field.min()) / (np.ptp(field) + 1e-9)
        cm = colormaps["viridis"]
        for i in range(gv):
            for j in range(g):
                if not np.isfinite(field[i, j]):
                    continue
                sq = np.array([[j, i], [j + 1, i], [j + 1, i + 1], [j, i + 1]], float) / [g, gv]
                p = Polygon(T(sq), closed=True, fc=cm(0.05 + 0.9 * field[i, j]), ec="white", lw=0.35,
                            zorder=zorder + 0.02)
                p.set_clip_path(clip); ax.add_patch(p)
    elif kind == "niches" and cells is not None and np.asarray(cells).shape[0] < 60:   # synthetic: niches on MSI pixels
        cells = np.asarray(cells); gv_, g_ = cells.shape
        for i in range(gv_):
            for j in range(g_):
                if cells[i, j] < 0:
                    continue
                sq = np.array([[j, i], [j + 1, i], [j + 1, i + 1], [j, i + 1]], float) / [g_, gv_]
                p = Polygon(T(sq), closed=True, fc=to_rgb(NICHE_PALETTE[cells[i, j]]), ec="white", lw=0.35,
                            zorder=zorder + 0.02)
                p.set_clip_path(clip); ax.add_patch(p)
    elif kind == "niches" and cells is not None:              # synthetic world: smoothed niche map (fine labels)
        from skimage import measure
        cells = np.asarray(cells); Rf = cells.shape[0]
        for k in np.unique(cells[cells >= 0]):
            for c in measure.find_contours(np.pad((cells == k).astype(float), 1), 0.5):
                uv = (c[:, ::-1] - 1) / (Rf - 1)
                p = Polygon(T(uv), closed=True, fc=to_rgb(NICHE_PALETTE[k]), ec="white", lw=0.8, zorder=zorder + 0.02)
                p.set_clip_path(clip); ax.add_patch(p)
    elif kind == "niches":
        from skimage import measure
        R = 160
        vv, uu = np.mgrid[0:R, 0:R] / (R - 1)
        base = np.random.default_rng(seed).uniform(0, 2 * np.pi)          # layout per map (seed); 3D drift via shift
        ang = np.linspace(base + shift, base + shift + 2 * np.pi, 4, endpoint=False)
        jit = np.random.default_rng(seed + 1).normal(0, 0.05, (4, 2)) + shift * 0.25
        d = np.stack([np.hypot(uu - (0.5 + 0.22 * np.cos(a) + jit[k, 0]),
                               (vv - (0.5 + 0.22 * np.sin(a) + jit[k, 1])) * 0.8) for k, a in enumerate(ang)])
        lab = np.argmin(d, 0)
        for k in range(4):
            m = np.pad((lab == k).astype(float), 1)
            for c in measure.find_contours(m, 0.5):
                uv = (c[:, ::-1] - 1) / (R - 1)
                p = Polygon(T(uv), closed=True, fc=to_rgb(NICHE_PALETTE[k]), ec="white", lw=0.8, zorder=zorder + 0.02)
                p.set_clip_path(clip); ax.add_patch(p)
    out = Polygon(T(tis_uv), closed=True, fill=False, ec=ec if kind in ("he", "if") else "#3a3936", lw=0.9,
                  zorder=zorder + 0.05)
    ax.add_patch(out)
    return T(slide)


def ridge_icon(ax, x, y, w, h, seed=3):
    """Linear readout glyph: scattered points with a fitted line (lower-left (x, y), size w x h)."""
    _record("ridge", (ridge_icon, (w, h), dict(seed=seed), (w, h)))
    rg = np.random.default_rng(seed)
    xs = rg.uniform(0, 1, 9); ys = 0.15 + 0.7 * xs + rg.normal(0, 0.08, 9)
    ax.scatter(x + w * xs, y + h * ys, s=12, color=INK_SECONDARY, zorder=3)
    ax.plot([x, x + w], [y + h * 0.15, y + h * 0.85], color=INK, lw=1.6, zorder=3.1)


def mlp_icon(ax, x, y, w, h):
    """Small neural-network glyph: 3-4-1 nodes with all connections."""
    _record("mlp", (mlp_icon, (w, h), {}, (w, h)))
    from vimet.viz.style import NEUTRAL
    L = [np.linspace(y + 0.11 * h, y + 0.89 * h, 3), np.linspace(y, y + h, 4), [y + 0.5 * h]]
    for a in range(2):
        for y1 in L[a]:
            for y2 in L[a + 1]:
                ax.plot([x + a * w / 2, x + (a + 1) * w / 2], [y1, y2], color=INK_SECONDARY, lw=0.5, zorder=3)
    for a, ys in enumerate(L):
        ax.scatter([x + a * w / 2] * len(ys), ys, s=26, color=NEUTRAL, edgecolors=INK, linewidths=0.6, zorder=4)


def boxplot_icon(ax, x, y, w, h, colors=None):
    """Two box-plot glyphs side by side (model higher than baseline)."""
    _record("boxplot", (boxplot_icon, (w, h), dict(colors=colors), (w, h)))
    from vimet.viz.style import NEUTRAL
    colors = colors or [ACCENT, NEUTRAL]
    bw = w * 0.38
    for k, (c, med) in enumerate(zip(colors, [0.62, 0.45])):
        xk = x + k * (w - bw)
        ax.add_patch(Rectangle((xk, y + h * (med - 0.2)), bw, h * 0.4, fc=c, ec=INK, lw=0.8, zorder=3))
        ax.plot([xk, xk + bw], [y + h * med] * 2, color=INK, lw=1.4, zorder=3.1)
        ax.plot([xk + bw / 2] * 2, [y + h * (med - 0.42), y + h * (med - 0.2)], color=INK, lw=1, zorder=3)
        ax.plot([xk + bw / 2] * 2, [y + h * (med + 0.2), y + h * (med + 0.42)], color=INK, lw=1, zorder=3)



def scatter_icon(ax, x, y, w, h, xlabel=None, ylabel=None, color=None, fontsize=10):
    """Model-vs-comparator scatter glyph: one dot per item, identity line, most dots above it (drawn, not data)."""
    _record("scatter", (scatter_icon, (w, h), dict(xlabel=xlabel, ylabel=ylabel, color=color, fontsize=fontsize), (w, h)))
    color = color or ACCENT
    ax.plot([x, x, x + w], [y + h, y, y], color=INK, lw=0.9, zorder=3)
    ax.plot([x, x + w], [y, y + h], color="#9a9890", lw=1.0, ls=(0, (3, 2)), zorder=3)
    pts = [(0.18, 0.30), (0.30, 0.42), (0.40, 0.47), (0.50, 0.64), (0.58, 0.55), (0.66, 0.80), (0.76, 0.84), (0.84, 0.95),
           (0.46, 0.40)]
    ax.scatter([x + w * a for a, _ in pts], [y + h * b for _, b in pts], s=34, color=color, ec="white", lw=0.6, zorder=4)
    if xlabel:
        ax.text(x + w / 2, y - 0.1, xlabel, ha="center", va="top", fontsize=fontsize, color=INK)
    if ylabel:
        ax.text(x - 0.1, y + h / 2, ylabel, ha="right", va="center", rotation=90, fontsize=fontsize, color=INK)
