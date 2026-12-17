"""The only plotting functions figure scripts should use, so a given chart type looks identical
across all experiments. All take a tidy DataFrame and column names (code names); labels are
converted with `label()`. Call `use_style()` once before plotting.

    box(ax, df, x="guide_variant", y="pearson_r", hue=None)
    bar(ax, df, x=..., y=...)              # mean ± 95% CI over rows
    scatter(ax, df, x=..., y=..., hue=...)
    line(ax, df, x=..., y=..., hue=...)
    heatmap(ax, matrix_df, diverging=False, cluster_rows=False, row_colors=None)   # optional dendrogram + identity bar
    brackets on box / bar: brackets=[(level_a, level_b, p), ...] -> bracket with the exact P value
    spatial(ax, image, kind="msi"|"he"|"if"|"gray", ...)   # one spatial panel, fixed conventions
    spatial_panels(panels, "fig/panel")   # multi-panel + each panel saved bare (no title/padding)
    spatial_zoom(panels, regions, "fig/panel")   # overview + zoomed regions per image (convention)

Extend this module (do not style plots inside figure scripts) when a new chart type is needed.
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from vimet.utils.config import paths
from vimet.viz.images import MSI_CMAP, to_rgb
from vimet.viz.style import DIV_CMAP, ENTITY_COLORS, INK, SEQ_CMAP, label, palette_for, save_figure

BOX_WIDTH = 0.6
POINT_SIZE = 4


def _finish(ax, x, y, hue=None, title=None, legend_title=None):
    if x:
        ax.set_xlabel(label(x))
    if y:
        ax.set_ylabel(label(y))
    if title:
        ax.set_title(title)
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()
    if hue is not None:  # rebuilt from handles: one row above the plot area (never covers data)
        handles, names = ax.get_legend_handles_labels()
        seen = {}
        for h, n in zip(handles, names):
            seen.setdefault(n, h)
        legend_above(ax, list(seen.values()), [label(n) for n in seen], title=title)


def legend_above(ax, handles=None, labels=None, title=None, max_cols=4):
    """Project legend convention for charts: entries in a row (wrapping after max_cols) centred above the axes,
    no legend title, no frame; an axes title is lifted above the legend."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    if not handles:
        return None
    ncol = min(len(handles), max_cols)
    nrow = int(np.ceil(len(handles) / ncol))
    leg = ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=ncol, frameon=False,
                    borderaxespad=0, handlelength=1.2, columnspacing=1.2, handletextpad=0.5)
    t = title if title is not None else ax.get_title()
    if t:
        ax.set_title(t, pad=8 + 22 * nrow)
    return leg


def _relabel_ticks(ax, axis="x", wrap=True):
    """Readable tick labels via label(). Categorical x labels are wrapped onto several lines so that
    neighbouring labels never overlap (width = space per tick at the current font size)."""
    ticks = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    setter = ax.set_xticklabels if axis == "x" else ax.set_yticklabels
    names = [label(t.get_text()) for t in ticks]
    if axis == "x" and wrap and names:
        import textwrap
        fs = mpl.rcParams["xtick.labelsize"]
        fs = fs if isinstance(fs, (int, float)) else mpl.rcParams["font.size"]
        width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72 / len(names)
        n_chars = max(6, int(0.9 * width_pt / (0.55 * fs)))
        names = [textwrap.fill(n, n_chars, break_long_words=False) for n in names]
    setter(names)


def _colors(df, x, hue):
    key = hue or x
    order = list(dict.fromkeys(df[key]))
    return key, order, palette_for(order)


def format_p(p):
    """Exact P for figures (Nature style): P = 0.032, P = 4.1 x 10^-5 (two significant digits)."""
    if p >= 0.001:
        return "P = 1" if p >= 0.995 else f"P = {p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"P = {m} × 10$^{{{int(e)}}}$"


def brackets(ax, order, pairs, ymax=None, hue_offsets=None):
    """Comparison brackets with exact P above the data. order: category levels on x (positions 0..n-1);
    pairs: [(a, b, p)], a / b = x levels or (x level, hue level) when hue_offsets {hue level: dx} is given."""
    lo, hi = ax.get_ylim()
    top = hi if ymax is None else ymax
    step = 0.08 * (hi - lo)

    def pos(v):
        if isinstance(v, tuple):
            return order.index(v[0]) + (hue_offsets or {}).get(v[1], 0.0)
        return order.index(v)
    for k, (a, b, p) in enumerate(sorted(pairs, key=lambda t: abs(pos(t[1]) - pos(t[0])))):
        x1, x2 = sorted([pos(a), pos(b)])
        y = top + step * (0.4 + k)
        ax.plot([x1, x1, x2, x2], [y - 0.25 * step, y, y, y - 0.25 * step], color=INK, lw=1.0, clip_on=False)
        ax.text((x1 + x2) / 2, y + 0.05 * step, format_p(p), ha="center", va="bottom", fontsize="small", color=INK)
    ax.set_ylim(lo, top + step * (0.9 + len(pairs)))


def _hue_offsets(ax_levels, hue_levels, width=BOX_WIDTH):
    n = len(hue_levels)
    return {h: (i - (n - 1) / 2) * width / n for i, h in enumerate(hue_levels)}


def box(ax, df, x, y, hue=None, order=None, points=True, title=None, rotate=0, brackets=None):
    """Box (median, IQR, 1.5 IQR whiskers, no fliers) + every observation as a jittered dot."""
    key, levels, pal = _colors(df, x, hue)
    order = order or list(dict.fromkeys(df[x]))
    sns.boxplot(data=df, x=x, y=y, hue=key, order=order, palette=pal, width=BOX_WIDTH,
                showfliers=False, linewidth=1.2, linecolor=INK, legend=hue is not None,
                boxprops=dict(alpha=0.85), ax=ax)
    if points:
        sns.stripplot(data=df, x=x, y=y, hue=key, order=order, palette=pal, dodge=hue is not None,
                      size=POINT_SIZE, edgecolor=INK, linewidth=0.5, jitter=0.15, legend=False, ax=ax)
    _relabel_ticks(ax, wrap=not rotate)
    if rotate:
        ax.tick_params(axis="x", labelrotation=rotate)
    _finish(ax, x, y, hue, title)
    if brackets:
        _draw_brackets(ax, df, x, y, hue, order, brackets)


def _draw_brackets(ax, df, x, y, hue, order, pairs):
    hl = list(dict.fromkeys(df[hue])) if hue else None
    globals()["brackets"](ax, order, pairs, ymax=float(df[y].max()), hue_offsets=_hue_offsets(order, hl) if hue else None)


def bar(ax, df, x, y, hue=None, order=None, title=None, rotate=0, brackets=None):
    """Mean with 95% bootstrap CI; individual observations overlaid."""
    key, levels, pal = _colors(df, x, hue)
    order = order or list(dict.fromkeys(df[x]))
    sns.barplot(data=df, x=x, y=y, hue=key, order=order, palette=pal, errorbar=("ci", 95),
                capsize=0.15, err_kws=dict(color=INK, linewidth=1.2), width=BOX_WIDTH,
                legend=hue is not None, ax=ax)
    sns.stripplot(data=df, x=x, y=y, hue=key, order=order, palette=pal, dodge=hue is not None,
                  size=POINT_SIZE, edgecolor=INK, linewidth=0.5, jitter=0.15, legend=False, ax=ax)
    _relabel_ticks(ax, wrap=not rotate)
    if rotate:
        ax.tick_params(axis="x", labelrotation=rotate)
    _finish(ax, x, y, hue, title)
    if brackets:
        _draw_brackets(ax, df, x, y, hue, order, brackets)


def scatter(ax, df, x, y, hue=None, identity_line=False, title=None):
    pal = palette_for(list(dict.fromkeys(df[hue]))) if hue else None
    sns.scatterplot(data=df, x=x, y=y, hue=hue, palette=pal, s=40, edgecolor="white", linewidth=0.5,
                    legend=hue is not None, ax=ax)
    if identity_line:
        lo = np.nanmin([df[x].min(), df[y].min()]); hi = np.nanmax([df[x].max(), df[y].max()])
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1.2, color="#898781", zorder=0)
    _finish(ax, x, y, hue, title)


def dots(ax, df, x, y, hue=None, order=None, title=None, zero_line=True):
    """Dot plot: categories on the y axis (`y`), values on x, one dot per hue level (no bars, no jitter)."""
    pal = palette_for(list(dict.fromkeys(df[hue]))) if hue else None
    if zero_line:
        ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    sns.stripplot(data=df, x=x, y=y, hue=hue, order=order, palette=pal, jitter=False, size=POINT_SIZE * 2,
                  linewidth=0.6, edgecolor="white", orient="h", ax=ax)
    ax.grid(axis="y", color="0.92", lw=0.8, zorder=0)
    _finish(ax, x, None, hue, title)
    ax.set_ylabel("")                     # categories are passed as display names (label() would capitalise β -> Β)


def line(ax, df, x, y, hue=None, title=None):
    pal = palette_for(list(dict.fromkeys(df[hue]))) if hue else None
    sns.lineplot(data=df, x=x, y=y, hue=hue, palette=pal, errorbar=("ci", 95), marker="o",
                 markersize=7, linewidth=2, legend=hue is not None, ax=ax)
    _finish(ax, x, y, hue, title)


def heatmap(ax, mat, diverging=False, center=None, annot=False, fmt=".2f", cbar_label=None, title=None,
            cluster_rows=False, row_colors=None, cbar_ax=None, vmax=None):
    """`mat`: DataFrame (index -> rows, columns -> columns); labels converted with label().
    cluster_rows: rows reordered by average-linkage clustering (correlation), dendrogram drawn left.
    row_colors: {row index: colour} identity bar (e.g. niche colours) between dendrogram and heatmap."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    div = make_axes_locatable(ax) if (cluster_rows or row_colors is not None) else None
    Z = None
    if cluster_rows and len(mat) > 2:
        from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
        Z = linkage(mat.fillna(0).to_numpy(), "average", metric="correlation")
        mat = mat.iloc[leaves_list(Z)]
    if row_colors is not None:                                   # appended first: sits next to the heatmap
        from matplotlib.colors import to_rgb as _rgb
        cax = div.append_axes("left", size="3%", pad=0.02)
        cax.imshow(np.array([[_rgb(row_colors[i])] for i in mat.index]), aspect="auto")
        cax.set_axis_off()
    if Z is not None:
        dax = div.append_axes("left", size="12%", pad=0.02)
        dendrogram(Z, orientation="left", ax=dax, no_labels=True, color_threshold=0,
                   above_threshold_color=INK, link_color_func=lambda _: INK)
        dax.invert_yaxis()
        dax.set_axis_off()
    m = mat.rename(index=label, columns=label)
    kw = dict(cmap=DIV_CMAP, center=0 if center is None else center) if diverging else dict(cmap=SEQ_CMAP)
    if vmax is not None:                                         # fixed symmetric scale (shared with icons)
        kw.update(vmin=-vmax, vmax=vmax)
    if cbar_ax is not None:                                      # caller places the colour bar (aligned layouts)
        sns.heatmap(m, annot=annot, fmt=fmt, linewidths=0.5, linecolor="white", square=False, cbar_ax=cbar_ax,
                    cbar_kws=dict(label=cbar_label or "", orientation="horizontal"), ax=ax, **kw)
    else:
      sns.heatmap(m, annot=annot, fmt=fmt, linewidths=0.5, linecolor="white", square=False,
                cbar_kws=dict(label=cbar_label or "", orientation="horizontal", pad=0.08, shrink=0.8, aspect=30)
                if div else dict(label=cbar_label or "", pad=0.05), ax=ax, **kw)   # row names right: bar below
    ax.set_xlabel(""); ax.set_ylabel("")
    if div:                                                      # dendrogram / identity bar left: row names right
        ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelrotation=0)
    if title:
        ax.set_title(title)


def spatial(ax, image, kind="msi", mask=None, title=None, um_per_px=None, vmin=None, vmax=None,
            cbar=False, cbar_label=None, bar_um=None, outline=None, outline_color="white"):
    """One spatial panel with the project's fixed convention for `kind` (see vimet.viz.images):
    msi = viridis, he = native RGB, if = red guide ch0 / green nuclear ch1 (legend from channels), gray = single guide channel.
    Returns the displayed RGB array (used by `spatial_panels` to save the bare image)."""
    rgb, rng = to_rgb(kind, image, mask, vmin, vmax)
    if outline is not None:  # boolean (H, W): e.g. nucleus boundaries, drawn white (or outline_color)
        from matplotlib.colors import to_rgb as _c2rgb
        rgb = rgb.copy(); rgb[np.asarray(outline, bool)] = _c2rgb(outline_color)
    h, w = rgb.shape[:2]
    f = int(np.ceil(800 / max(h, w))) if max(h, w) < 400 else 1   # small images: repeat whole pixels so SVG /
    big = np.repeat(np.repeat(rgb, f, 0), f, 1) if f > 1 else rgb   # PowerPoint viewers cannot smooth them
    ax.imshow(big, interpolation="nearest", extent=(-0.5, w - 0.5, h - 0.5, -0.5))
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    if um_per_px:
        _scale_bar(ax, rgb.shape, um_per_px, bar_um, color=INK if kind in ("he", "niche", "diff") else "white")
    if cbar and rng is not None:
        from vimet.viz.style import DIV_CMAP as _DIV
        sm = ScalarMappable(Normalize(*rng), cmap=_DIV if kind == "diff" else MSI_CMAP)
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.06)   # hugs the displayed image
        cb = ax.figure.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        if cbar_label:
            cb.set_label(cbar_label)
        ax._vmn_cbar_ax = cb.ax                                   # row legends are placed right after it
    return rgb


def _save_bare(stem, rgb):
    """One image alone: PNG (1 data pixel = 1 PNG pixel) and SVG (same pixels embedded, no title / axes / padding)."""
    plt.imsave(f"{stem}.png", rgb)
    h, w = rgb.shape[:2]
    f = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    a = f.add_axes([0, 0, 1, 1])
    a.imshow(rgb, interpolation="nearest")
    a.set_axis_off()
    f.savefig(f"{stem}.svg", dpi=100, pad_inches=0)
    plt.close(f)


def spatial_panels(panels, rel_stem, ncols=None, panel_size=4.0, suptitle=None, source_data=None,
                   _overlay_regions=None, row_labels=None, col_labels=None, legend_rows=None, wspace=0.12, pack=False, equal_row_width=False, legend_by_row=False):
    """Multi-panel spatial figure + every panel saved alone as a bare image.

    panels: list of dicts with keys image, kind, um_per_px (required: scale bar on every panel), and
            optional name, title, mask, vmin, vmax, cbar (default True for MSI panels), cbar_label
            (default "Intensity"); kind "if" also needs channels = [red name, green name]; kind "niche"
            takes optional niche_names {id: name} and excluded_label (for -2, default "Excluded").
            Colour legends are drawn automatically (convention): one below the grid listing the IF channels and
            niches present; legend_by_row="below" puts each row's legend right under that row instead. Orthogonal views: cut_rows / cut_cols
            (pixel positions of other views' cuts, drawn dashed) and axis_arrows = (horizontal name,
            vertical name), e.g. ("x", "z (depth)"), drawn at the top-left corner. outline: boolean (outline_color, default white)
            (H, W) drawn white (e.g. nucleus boundaries); boundaries: label image (H, W) whose region
            borders are drawn as smooth outlines in each niche's colour (boundary_px = size of one label pixel in image pixels, e.g. MSI/guide scale). Panels sharing an MSI scale should pass the same vmin / vmax; MSI
            panels of one row with identical vmin / vmax get one shared colour bar at the row's end.
    Image grids (convention, as in the lab's papers): row_labels (one per row, e.g. dataset / tissue) are drawn
    large and rotated left of the first column; col_labels (one per column, e.g. modality) as headers above the
    first row. With headers, per-panel titles are only for what differs between panels (or omitted).
    Writes outputs/figures/<rel_stem>.png/.svg (+ source data) and
           outputs/figures/<rel_stem>_panels/<NN>_<name>.png: image pixels only (1 data pixel = 1 PNG
           pixel), no title, axes, padding, colorbar or scale bar.
    """
    no_ch = [p.get("title") or i for i, p in enumerate(panels) if p["kind"] == "if" and len(p.get("channels") or []) < 2]
    if no_ch:  # convention: two-colour IF always carries a channel legend
        raise ValueError(f"channels=[red, green] required for IF panels (missing: {no_ch})")
    missing = [p.get("title") or i for i, p in enumerate(panels) if not p.get("um_per_px")]
    if missing:  # convention: every spatial panel carries a scale bar
        raise ValueError(f"um_per_px required for every spatial panel (missing: {missing})")
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))

    def aspect(p):
        a = np.asarray(p["image"])
        h, w = a.shape[-2:] if p["kind"] in ("msi", "diff", "gray", "if", "niche") else a.shape[:2]
        return w / h

    # MSI panels in one row with an identical (vmin, vmax) share a single colour bar at the row's end
    show_cbar = [p.get("cbar", p["kind"] in ("msi", "diff")) for p in panels]
    for r in range(nrows):
        row = [i for i in range(r * ncols, min((r + 1) * ncols, n)) if show_cbar[i]]
        rngs = {(panels[i].get("vmin"), panels[i].get("vmax")) for i in row}
        if len(row) > 1 and len(rngs) == 1 and None not in next(iter(rngs)):
            for i in row[:-1]:
                show_cbar[i] = False
    cb_cols = {i % ncols for i in range(n) if show_cbar[i]}
    title_lines = max([str(p.get("title") or "").count(chr(10)) + 1 for p in panels] + [1])
    CB_FRAC = 0.05                                                 # colour bar (4 %) + pad, attached to the image
    ratios = [max(aspect(panels[c]), 0.5) / (1 - CB_FRAC if c in cb_cols else 1)
              for c in range(min(ncols, n))]                       # image width kept; colour bar added on top
    has_legend = any(p["kind"] in ("if", "niche") and not p.get("legend_inside") for p in panels)
    if equal_row_width:   # each row keeps its own panel widths; row heights scaled so every row spans the same width
        rrat = []
        for r in range(nrows):
            idx = list(range(r * ncols, min((r + 1) * ncols, n)))
            rrat.append([max(aspect(panels[i]), 0.3) / (1 - CB_FRAC if show_cbar[i] else 1) for i in idx]
                        + [1e-3] * (ncols - len(idx)))
        span = max(sum(rr) for rr in rrat)
        heights = [span / sum(rr) for rr in rrat]                  # relative row heights at equal total width
        fig = plt.figure(figsize=(panel_size * span + 0.3 * ncols + 0.9 * bool(cb_cols), panel_size * sum(heights)))
        outer = fig.add_gridspec(nrows, 1, height_ratios=heights, hspace=0.12 + 0.13 * title_lines + (0.22 if legend_by_row == "below" else 0))
        axes = np.empty((nrows, ncols), dtype=object)
        for r in range(nrows):
            inner = outer[r].subgridspec(1, ncols, width_ratios=rrat[r], wspace=wspace)
            for c in range(ncols):
                axes[r, c] = fig.add_subplot(inner[c])
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * sum(ratios) + 0.3 * ncols + 0.9 * bool(cb_cols)
, panel_size * nrows),
                                 squeeze=False, gridspec_kw=dict(width_ratios=ratios, wspace=wspace,
                                                                 hspace=0.12 + 0.13 * title_lines + (0.22 if legend_by_row == "below" else 0)))
    bare = paths()["outputs"] / "figures" / f"{rel_stem}_panels"
    bare.mkdir(parents=True, exist_ok=True)
    for old in list(bare.glob("*.png")) + list(bare.glob("*.svg")):  # a re-render replaces the panel set
        old.unlink()
    for i, (ax, p) in enumerate(zip(axes.ravel(), panels)):
        if p.get("blank"):                    # intentionally empty slot (e.g. no signature member): nothing drawn
            ax.set_axis_off()
            continue
        rgb = spatial(ax, p["image"], kind=p["kind"], mask=p.get("mask"), title=p.get("title"),
                      um_per_px=p.get("um_per_px"), vmin=p.get("vmin"), vmax=p.get("vmax"),
                      cbar=show_cbar[i], cbar_label=p.get("cbar_label", "Intensity"), outline=p.get("outline"),
                      outline_color=p.get("outline_color", "white"))
        if p.get("title_color"):                                    # e.g. modality colour
            ax.title.set_color(p["title_color"]); ax.title.set_fontweight("bold")
        _ortho_marks(ax, rgb.shape, p)
        if p.get("box") is not None:      # zoom location: (row, col, size) in this panel's pixels, white square
            from matplotlib.patches import Rectangle as _R
            br, bc, bs = p["box"]
            ax.add_patch(_R((bc - 0.5, br - 0.5), bs, bs, fill=False, ec="black", lw=4.0, zorder=6))
            ax.add_patch(_R((bc - 0.5, br - 0.5), bs, bs, fill=False, ec="#ffe100", lw=2.4, zorder=6.1))
        if p.get("boundaries") is not None:  # label image on this panel's grid: smooth niche outlines
            p["_outlined"] = _niche_outlines(ax, np.asarray(p["boundaries"]), p.get("boundary_px", 4.0),
                                             p.get("boundary_color"), lw=p.get("boundary_lw", 1.8))
        if p.get("regions"):                  # boxes on this panel: {row_um, col_um, size_um, color}
            from matplotlib.patches import Rectangle as _Rr
            u_ = p["um_per_px"]
            for reg in p["regions"]:
                for lw_, ec_ in ((4.0, INK), (2.4, reg.get("color", "white"))):
                    ax.add_patch(_Rr((reg["col_um"] / u_, reg["row_um"] / u_), reg["size_um"] / u_, reg["size_um"] / u_,
                                     fill=False, lw=lw_, ec=ec_, zorder=6))
        if p.get("frame_color"):              # coloured frame linking a zoomed panel to its box on an overview
            from matplotlib.patches import Rectangle as _Rf
            for lw_, ec_ in ((5.0, INK), (3.2, p["frame_color"])):
                ax.add_patch(_Rf((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=lw_, ec=ec_, zorder=7,
                                 clip_on=False))
        if p.get("boundaries2") is not None:  # a second outline set in one colour (e.g. a hand-drawn annotation)
            _niche_outlines(ax, np.asarray(p["boundaries2"]), p.get("boundary2_px", p.get("boundary_px", 4.0)),
                            p.get("boundary2_color", "white"), lw=p.get("boundary_lw", 1.8))
        name = re.sub(r"[^A-Za-z0-9.+-]+", "_", p.get("name") or p.get("title") or f"panel{i}").strip("_")
        _save_bare(bare / f"{i + 1:02d}_{name}", np.clip(rgb, 0, 1))
    if _overlay_regions:  # region boxes on the first (overview) panel of every row
        from matplotlib.patches import Rectangle
        regions, nc = _overlay_regions
        for i in range(0, n, nc):
            u = panels[i]["um_per_px"]
            for j, reg in enumerate(regions):
                if reg.get("color"):              # box in the niche's colour (dark edge keeps it visible), no number
                    axes.ravel()[i].add_patch(Rectangle((reg["col_um"] / u, reg["row_um"] / u), reg["size_um"] / u,
                                                        reg["size_um"] / u, fill=False, lw=4.0, ec=INK, zorder=6))
                axes.ravel()[i].add_patch(Rectangle((reg["col_um"] / u, reg["row_um"] / u), reg["size_um"] / u,
                                                    reg["size_um"] / u, fill=False, lw=2.4 if reg.get("color") else 1.8,
                                                    ec=reg.get("color", "white"), zorder=6.1))
                if not reg.get("color"):
                    axes.ravel()[i].text(reg["col_um"] / u, reg["row_um"] / u, f" {j + 1}", color="white",
                                         va="bottom", ha="left")
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    if col_labels:
        for c, t in enumerate(col_labels):
            has_title = any(p.get("title") for p in panels[:ncols])   # room only for first-row titles
            axes[0, c].annotate(t, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 8 + 14 * title_lines * has_title),
                                textcoords="offset points", ha="center", va="bottom", fontweight="bold",
                                fontsize="large")
    if row_labels:
        for r, t in enumerate(row_labels):
            axes[r, 0].annotate(t, xy=(0, 0.5), xycoords="axes fraction", xytext=(-10, 0), textcoords="offset points",
                                ha="right", va="center", rotation=90, fontweight="bold", fontsize="x-large")
    if suptitle:
        fig.suptitle(suptitle)
    if pack:                                            # images pushed towards each other (no centred gaps)
        for a_i, a_ in enumerate(axes.ravel()[:n]):
            c_ = a_i % ncols
            a_.set_anchor("E" if c_ == 0 else ("W" if c_ == ncols - 1 else "C"))
    fig.tight_layout()
    fig.canvas.draw()                                   # legends placed again after layout: clear of colour bars
    # one legend for the whole grid, below it, in columns (no side strip)
    allh, seen_l = [], set()
    for r in range(nrows):
        idx = list(range(r * ncols, min((r + 1) * ncols, n)))
        if legend_rows is None or r in legend_rows:            # legend_rows: rows whose entries are listed
            for h in _row_legend(axes.ravel()[idx[-1]], [panels[i] for i in idx]) or []:
                if h.get_label() not in seen_l:
                    seen_l.add(h.get_label()); allh.append(h)
    if legend_by_row == "below":       # one legend per row, centred right under that row (between rows)
        rr = fig.canvas.get_renderer()
        for r in range(nrows):
            idx = list(range(r * ncols, min((r + 1) * ncols, n)))
            if legend_rows is None or r in legend_rows:
                hs = _row_legend(axes.ravel()[idx[-1]], [panels[i] for i in idx]) or []
                if hs:
                    y0 = min(axes.ravel()[i].get_tightbbox(rr).transformed(fig.transFigure.inverted()).y0 for i in idx)
                    longest = max(len(h.get_label()) for h in hs)
                    ncol = max(1, min(len(hs), int(fig.get_figwidth() / (0.105 * longest + 0.7))))
                    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, y0 - 0.005), ncol=ncol,
                               frameon=False, handlelength=1.2, columnspacing=1.5, borderaxespad=0)
        allh = []
    elif legend_by_row == "right":       # one legend per row, in its own column right of that row
        fig.canvas.draw()
        rr = fig.canvas.get_renderer()
        x0 = max(a_.get_tightbbox(rr).transformed(fig.transFigure.inverted()).x1 for a_ in axes.ravel()[:n]) + 0.01
        for r in range(nrows):
            idx = list(range(r * ncols, min((r + 1) * ncols, n)))
            if legend_rows is None or r in legend_rows:
                hs = _row_legend(axes.ravel()[idx[-1]], [panels[i] for i in idx]) or []
                if hs:
                    bb = axes.ravel()[idx[0]].get_position()
                    fig.legend(handles=hs, loc="center left", bbox_to_anchor=(x0, (bb.y0 + bb.y1) / 2), ncol=1,
                               frameon=False, handlelength=1.2, borderaxespad=0)
        allh = []
    elif legend_by_row and row_labels:   # one titled legend per row, side by side below the grid
        groups = []
        for r in range(nrows):
            idx = list(range(r * ncols, min((r + 1) * ncols, n)))
            if legend_rows is None or r in legend_rows:
                hs = _row_legend(axes.ravel()[idx[-1]], [panels[i] for i in idx]) or []
                if hs:
                    groups.append((row_labels[r], hs))
        rr = fig.canvas.get_renderer()
        y0 = min(a_.get_tightbbox(rr).transformed(fig.transFigure.inverted()).y0 for a_ in axes.ravel()[:n])
        need = [max(len(h.get_label()) for h in hs) for _, hs in groups]      # width share by longest label x cols
        cols = [2 if L > 14 else 3 for L in need]
        share = np.array([c * (L + 4) for c, L in zip(cols, need)], float); share /= share.sum()
        x_ = 0.02
        for g, (title, hs) in enumerate(groups):           # each legend placed right after the previous one
            leg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x_, y0 - 0.01), ncol=min(cols[g], len(hs)),
                             frameon=False, handlelength=1.2, columnspacing=1.2, borderaxespad=0, title=title,
                             alignment="left")
            fig.canvas.draw()
            x_ = leg.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.04
            leg.get_title().set_fontweight("bold")
        allh = []
    if allh:
        rr = fig.canvas.get_renderer()
        y0 = min(a_.get_tightbbox(rr).transformed(fig.transFigure.inverted()).y0 for a_ in axes.ravel()[:n])
        longest = max(len(h.get_label()) for h in allh)
        ncol = max(1, min(len(allh), int(fig.get_figwidth() / (0.105 * longest + 0.7))))   # as many as fit the width
        fig.legend(handles=allh, loc="upper center", bbox_to_anchor=(0.5, y0 - 0.01), ncol=ncol, frameon=False,
                   handlelength=1.2, columnspacing=1.5, borderaxespad=0)
    return save_figure(fig, rel_stem, source_data=source_data)


def _ortho_marks(ax, shape, p):
    """Cut lines (where the other orthogonal views slice this one) and axis-direction arrows."""
    col = INK if p["kind"] in ("he", "niche") else "white"
    h, w = shape[:2]
    for r in p.get("cut_rows") or []:
        ax.axhline(r, color=col, lw=1.0, ls=(0, (4, 3)), alpha=0.9)
    for c in p.get("cut_cols") or []:
        ax.axvline(c, color=col, lw=1.0, ls=(0, (4, 3)), alpha=0.9)
    if p.get("axis_arrows"):
        hx, vy = p["axis_arrows"]
        o, L = (0.04, 0.96), 0.16
        kw = dict(xycoords="axes fraction", textcoords="axes fraction", color=col,
                  arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
        ax.annotate("", xy=(o[0] + L, o[1]), xytext=o, **kw)
        ax.annotate("", xy=(o[0], o[1] - L * w / max(h, 1) if h > w else o[1] - L), xytext=o, **kw)
        ax.text(o[0] + L + 0.01, o[1], hx, transform=ax.transAxes, color=col, va="center", ha="left", fontsize=9)
        ax.text(o[0] + 0.015, o[1] - L - 0.02, vy, transform=ax.transAxes, color=col, va="top", ha="left",
                fontsize=9)


def _niche_outlines(ax, lab, coarse_px, color=None, lw=1.8):
    """Smooth outline of each niche in its own colour. lab: niche labels on the image grid (-1 = none); coarse_px:
    size of one label pixel (MSI pixel) in image pixels. Each niche's indicator is Gaussian-smoothed (sigma 0.6
    label pixel) and contoured slightly inside its edge (level 0.6), so a border between two niches shows both
    colours side by side; islands smaller than about two label pixels are not drawn."""
    from matplotlib import patheffects as pe
    from scipy.ndimage import gaussian_filter
    from skimage.measure import find_contours
    from vimet.viz.style import NICHE_PALETTE, niche_color
    min_area = 2.0 * coarse_px ** 2
    drawn = set()
    for k in np.unique(lab[lab >= 0]).astype(int):
        m = gaussian_filter((lab == k).astype(float), sigma=0.6 * coarse_px, mode="nearest")
        for c in find_contours(m, 0.6):
            y, x = c[:, 0], c[:, 1]
            closed = np.allclose(c[0], c[-1])
            if closed and 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) < min_area:
                continue                                          # small island
            if not closed and np.hypot(np.diff(x), np.diff(y)).sum() < 2 * coarse_px:
                continue                                          # open line crossing a crop edge: judged by length
            drawn.add(int(k))
            ax.plot(x, y, color=color or niche_color(k), lw=lw, solid_capstyle="round",
                    path_effects=[pe.Stroke(linewidth=lw + (1.2 if lw >= 1.5 else 0.5), foreground="black"), pe.Normal()], zorder=5)
    return drawn


def _row_legend(ax, row, beside_cbar=False):
    """Legend handles for the IF channels and niche colours shown in one row of panels."""
    from matplotlib.colors import to_rgb as _rgb
    from matplotlib.patches import Patch
    from vimet.viz.style import NEUTRAL, NICHE_PALETTE, niche_color
    handles, seen, _bh = [], set(), {}
    for p in row:
        if p["kind"] == "if":
            for nm, col in zip(p["channels"][:2], [(1, 0, 0), (0, 1, 0)]):
                if nm and ("if", nm) not in seen:                 # None: channel not shown
                    seen.add(("if", nm)); handles.append(Patch(facecolor=col, edgecolor=INK, lw=0.5, label=nm))
    if any(p.get("boundaries") is not None for p in row):
        from matplotlib.lines import Line2D
        bids = set()
        if any(p.get("boundary_color") for p in row):
            import matplotlib.patheffects as _pe
            handles.append(Line2D([], [], color=next(p["boundary_color"] for p in row if p.get("boundary_color")),
                                  lw=2.5, label=next(p.get("boundary_label", "Niche boundary") for p in row if p.get("boundary_color")),       # dark edge: a white line stays visible
                                  path_effects=[_pe.Stroke(linewidth=4.0, foreground=INK), _pe.Normal()]))
        for p in row:
            if p.get("boundaries") is not None and not p.get("boundary_color"):
                bids |= p.get("_outlined", set())          # only niches with an outline actually drawn
        bnames = {}
        for p in row:
            if p["kind"] != "niche":
                bnames.update(p.get("niche_names") or {})
        for k in sorted(bids):
            handles.append(Line2D([], [], color=_rgb(niche_color(k)), lw=2.5,
                                  label=bnames.get(k, f"Niche {k}") + " outline"))
            _bh[k] = handles[-1]
    if any(p.get("boundaries2") is not None for p in row):
        import matplotlib.patheffects as _pe2
        from matplotlib.lines import Line2D as _L2
        q = next(p for p in row if p.get("boundaries2") is not None)
        handles.append(_L2([], [], color=q.get("boundary2_color", "white"), lw=2.5, label=q.get("boundary2_label", "Annotation"),
                           path_effects=[_pe2.Stroke(linewidth=4.0, foreground=INK), _pe2.Normal()]))
    if any(p.get("outline") is not None for p in row):
        oc = next(p.get("outline_color", "white") for p in row if p.get("outline") is not None)
        handles.append(Patch(facecolor="none", edgecolor="0.3" if oc == "white" else oc, lw=1 if oc == "white" else 2,
                             label="Nucleus outline"))
    ids, excl, names, light = set(), None, {}, None
    for p in row:
        if p["kind"] == "niche":
            a = np.asarray(p["image"])
            ids |= set(np.unique(a[a >= 0]).astype(int).tolist())
            if (a == -2).any():
                excl = p.get("excluded_label", "Excluded")
            if (a == -3).any():
                light = p.get("light_label", "Other")
            names.update(p.get("niche_names") or {})
    import re as _re
    def _num(k):                                  # legend order = displayed number when names carry one
        m_ = _re.match(r"\D*(\d+)", names.get(k, ""))
        return (int(m_.group(1)) if m_ else 10 ** 6 + k, k)
    for k_, h_ in list(_bh.items()):              # a niche filled in this row needs no separate outline entry
        if k_ in ids and h_ in handles:
            handles.remove(h_)
    if any(p.get("legend_niches") is False for p in row):    # a separate niche key replaces the colour entries
        ids = set()
    for k in sorted(ids, key=_num):
        handles.append(Patch(facecolor=_rgb(niche_color(k)), edgecolor=INK, lw=0.5,
                             label=names.get(k, f"Niche {k}")))
    if excl:
        handles.append(Patch(facecolor=_rgb(NEUTRAL), edgecolor=INK, lw=0.5, label=excl))
    if light:
        from vimet.viz.style import NEUTRAL_LIGHT
        handles.append(Patch(facecolor=_rgb(NEUTRAL_LIGHT), edgecolor=INK, lw=0.5, label=light))
    if handles and any(p.get("legend_inside") for p in row):    # small framed legend inside the row's last image
        ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.85, facecolor="white",
                  edgecolor="none", handlelength=1.0, borderpad=0.3, fontsize="small")
        return
    return handles


def _scale_bar(ax, shape, um_per_px, bar_um=None, color="white"):
    h, w = shape[:2]
    if bar_um is None:  # a round length spanning ~15-25% of the width
        target = 0.2 * w * um_per_px
        bar_um = min([10, 20, 50, 100, 200, 250, 500, 1000, 2000, 5000], key=lambda v: abs(v - target))
    L = bar_um / um_per_px
    x1, y = w * 0.95, h * 0.94
    from matplotlib import patheffects as pe
    hc = "black" if color == "white" else "white"
    ax.plot([x1 - L, x1], [y, y], color=color, lw=3, solid_capstyle="butt", zorder=7,
            path_effects=[pe.Stroke(linewidth=5, foreground=hc), pe.Normal()])
    txt = f"{bar_um / 1000:g} mm" if bar_um >= 1000 else f"{bar_um:g} µm"
    # label: a soft box instead of a text halo (path effects turn SVG text into non-editable outlines)
    ax.text(x1, y - h * 0.025, txt, color=color, ha="right", va="bottom", zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc=hc, ec="none", alpha=0.45))


def spatial_zoom(panels, regions, rel_stem, panel_size=3.2, suptitle=None, source_data=None):
    """Overview + zoomed regions, one row per image (the project convention for whole-section maps).

    panels:  as in `spatial_panels` (image, kind, um_per_px required, ...). Each becomes a row:
             overview with the region boxes outlined and numbered, then one zoomed panel per region.
    regions: list of dicts {row_um, col_um, size_um[, name]}: top-left corner and side length in µm from
             the image origin, so one region definition works on the MSI and on the guide grid.
             Define regions once per sample in config/datasets/<name>.yaml (`regions:`), not per figure.
    Zoomed panels keep the row's intensity range (same vmin / vmax as the overview). Regions are
    "Region 1..n" unless named. Besides the bare panels, each overview is also saved bare WITH its
    numbered region boxes (`<NN>_<name>_overview_regions.png`).
    """
    from vimet.viz.images import msi_range
    flat = []
    for p in panels:
        img = np.asarray(p["image"])
        vmin, vmax = p.get("vmin"), p.get("vmax")
        if p["kind"] == "msi" and (vmin is None or vmax is None):
            lo, hi = msi_range(img, p.get("mask"))
            vmin, vmax = (lo if vmin is None else vmin), (hi if vmax is None else vmax)
        base = p.get("name") or p.get("title")
        flat.append(dict(p, vmin=vmin, vmax=vmax, name=f"{base}_overview"))
        for j, reg in enumerate(regions):
            reg.setdefault("name", f"Region {j + 1}")
            u = p["um_per_px"]
            r0, c0, n = int(reg["row_um"] / u), int(reg["col_um"] / u), max(int(reg["size_um"] / u), 2)
            crop = img[:, r0:r0 + n, c0:c0 + n] if p["kind"] == "if" else img[r0:r0 + n, c0:c0 + n]
            mask = p.get("mask")
            flat.append(dict(p, image=crop, mask=None if mask is None else mask[r0:r0 + n, c0:c0 + n],
                             vmin=vmin, vmax=vmax, title=reg["name"],
                             name=f"{base}_{reg['name']}"))
    out = spatial_panels(flat, rel_stem, ncols=1 + len(regions), panel_size=panel_size, suptitle=suptitle,
                         source_data=source_data, _overlay_regions=(regions, 1 + len(regions)))
    from matplotlib.patches import Rectangle
    bare = paths()["outputs"] / "figures" / f"{rel_stem}_panels"
    for i in range(0, len(flat), 1 + len(regions)):  # bare overview with numbered boxes, pixel-exact size
        p = flat[i]
        rgb, _ = to_rgb(p["kind"], p["image"], p.get("mask"), p.get("vmin"), p.get("vmax"))
        h, w = rgb.shape[:2]
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(rgb, interpolation="nearest"); ax.set_axis_off()
        u, lw = p["um_per_px"], max(1.5, w / 400)
        for j, reg in enumerate(regions):
            x, y, s = reg["col_um"] / u, reg["row_um"] / u, reg["size_um"] / u
            ax.add_patch(Rectangle((x, y), s, s, fill=False, lw=lw, ec="white"))
            ax.text(x, y, f" {j + 1}", color="white", va="bottom", ha="left", fontsize=max(8, w / 120))
        name = re.sub(r"[^A-Za-z0-9.+-]+", "_", p["name"]).strip("_")
        fig.savefig(bare / f"{i + 1:02d}_{name}_regions.png", dpi=100, bbox_inches=None, pad_inches=0)
        plt.close(fig)
    return out


def niche_surfaces(ax, labels, niches, spacing, names=None, title=None, smooth=1.0, alpha=0.55, z_exaggeration=1.0):
    """3D surface rendering of selected niches in a label volume (Z, Y, X) on a 3D axis
    (fig.add_subplot(projection="3d")). spacing = (dz, dy, dx) in µm; colours follow NICHE_PALETTE so they match
    the niche maps. Surfaces from marching cubes on the lightly smoothed niche indicator. z_exaggeration stretches
    only the drawn box (axis ticks stay in true µm); say so in the title."""
    from matplotlib.colors import to_rgb as _rgb
    from matplotlib.patches import Patch
    from scipy import ndimage
    from skimage.measure import marching_cubes
    from vimet.viz.style import NICHE_PALETTE, niche_color
    lab = np.pad(np.asarray(labels), 1, constant_values=-1)
    handles = []
    for k in niches:
        m = ndimage.gaussian_filter((lab == k).astype(np.float32), smooth)
        if m.max() < 0.5:
            continue
        v, f, _, _ = marching_cubes(m, 0.5, spacing=spacing)
        col = _rgb(niche_color(int(k)))
        # axes: x = col, y = row, z = depth (drawn downward like the orthogonal views)
        ax.plot_trisurf(v[:, 2], v[:, 1], -v[:, 0], triangles=f, color=col, alpha=alpha, lw=0, shade=True)
        handles.append(Patch(facecolor=col, edgecolor=INK, lw=0.5, label=(names or {}).get(k, f"Niche {k}")))
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_zlabel("depth (µm)", labelpad=14)
    ax.set_box_aspect((lab.shape[2] * spacing[2], lab.shape[1] * spacing[1], lab.shape[0] * spacing[0] * z_exaggeration))
    if title:
        ax.set_title(title)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False, ncol=len(handles))


def ion_volume(ax, V, spacing, title=None, cmap="viridis", vmin=None, vmax=None, cutaway=True, smooth_px=1.0,
               cbar_label="Intensity", z_exaggeration=1.0, zsort="average"):
    """Full 3D rendering of one reconstructed ion volume V (Z, Y, X; NaN outside tissue) on a 3D axis: the outer
    surface of the tissue volume (and of the cut-away faces) coloured in the MSI colour map (viridis) by the
    reconstructed value just inside it, so values everywhere on the visible surface are shown, not a threshold.
    The surface shape comes from marching cubes on the tissue mask smoothed by smooth_px voxels (outline only; the
    colours are the reconstruction itself, nearest interior value). cutaway removes the front upper octant so the
    interior is visible. Faces are lightly shaded by orientation so cut faces read as 3D (brightness only).
    spacing = (dz, dy, dx) µm; depth drawn downward. Faces are rasterised in the SVG."""
    import matplotlib as mpl
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy import ndimage
    from skimage.measure import marching_cubes
    V = np.asarray(V, float)
    sup = np.isfinite(V)
    if cutaway:
        Z0, Y0, X0 = V.shape
        sup[: Z0 // 2, : Y0 // 2, X0 // 2:] = False            # front corner (x high, y low, top)
    # nearest tissue value for every voxel (so surface points just outside tissue take the value just inside)
    idx = ndimage.distance_transform_edt(~sup, return_distances=False, return_indices=True)
    Vf = V[tuple(idx)]
    sm = ndimage.gaussian_filter(np.pad(sup.astype(np.float32), 1),
                                 (smooth_px * spacing[1] / spacing[0], smooth_px, smooth_px))
    v, f, _, _ = marching_cubes(sm, 0.5, spacing=spacing)
    v = v - np.array(spacing)                                   # undo the padding
    cen = v[f].mean(1)
    ii = np.clip(np.round(cen / np.array(spacing)).astype(int), 0, np.array(V.shape) - 1)
    val = Vf[ii[:, 0], ii[:, 1], ii[:, 2]]
    vmin = np.nanpercentile(V, 1) if vmin is None else vmin
    vmax = np.nanpercentile(V, 99) if vmax is None else vmax
    sc = ScalarMappable(Normalize(vmin, vmax), cmap=cmap)
    tri = np.stack([v[f][:, :, 2], v[f][:, :, 1], -v[f][:, :, 0] * z_exaggeration], -1)
    rgba = sc.to_rgba(val)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])        # face normals in display coordinates
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)  # from the front, above
    shade = 0.55 + 0.45 * np.abs(nrm @ light)                          # lighting only modulates brightness
    rgba[:, :3] *= shade[:, None]
    pc = Poly3DCollection(tri, facecolors=rgba, edgecolors="none", linewidths=0, zsort=zsort)
    pc.set_rasterized(True)
    ax.add_collection3d(pc)
    Z, Y, X = V.shape
    ax.set_xlim(0, X * spacing[2])
    ax.set_ylim(0, Y * spacing[1])
    ax.set_zlim(-Z * spacing[0] * z_exaggeration, 0)
    ax.set_box_aspect((X * spacing[2], Y * spacing[1], Z * spacing[0] * z_exaggeration))
    def mm_ticks(extent_um):                                   # whole millimetres, about four ticks
        step = max(1, int(np.ceil(extent_um / 1000 / 4)))
        return np.arange(0, extent_um / 1000 + 1e-6, step)
    tx, ty, tz = mm_ticks(X * spacing[2]), mm_ticks(Y * spacing[1]), mm_ticks(Z * spacing[0])
    ax.set_xticks(tx * 1000, [f"{t:.0f}" for t in tx])
    ax.set_yticks(ty * 1000, [f"{t:.0f}" for t in ty])
    ax.set_zticks(-tz * 1000 * z_exaggeration, [f"{t:.0f}" for t in tz])
    ax.tick_params(pad=0)
    ax.set_xlabel("x (mm)", labelpad=3)
    ax.set_ylabel("y (mm)", labelpad=3)
    ax.set_zlabel("Depth (mm)", labelpad=4)
    ax.view_init(elev=24, azim=-58)
    if title:
        ax.set_title(title)
    cb = ax.figure.colorbar(sc, ax=ax, shrink=0.55, pad=0.24)
    cb.set_label(cbar_label)
    return sc


def section_planes(ax, labels, z_um, um_per_px, filled=(), highlight=None, z_exaggeration=4.0, title=None,
                   filled_alpha=1.0, elev=28, azim=-58, rgb=None):
    """Serial sections as planes in perspective (3D axis): each section's niche labels (n, Ny, Nx on a common
    registered grid, -1 outside tissue) drawn as a textured plane at its depth, niche colours as everywhere.
    Measured sections opaque with a solid frame; `filled` (indices) semi-transparent with a dashed frame;
    `highlight` (index) framed thicker. Depth drawn downward, exaggerated by z_exaggeration (stated on the axis).
    `rgb` (n, Ny, Nx, 3), optional: textures to draw instead of niche colours (e.g. H&E, MSI); `labels` then only
    gives the tissue (>= 0)."""
    from vimet.viz.images import niche_rgb
    from vimet.viz.style import INK
    L = np.asarray(labels)
    n, ny, nx = L.shape
    ax.computed_zorder = False                                    # explicit draw order by depth (no interleaving)
    yy, xx = np.mgrid[0:ny + 1, 0:nx + 1] * um_per_px / 1000.0           # mm, pixel corners
    filled = set(filled)
    for i in range(n):
        tex = niche_rgb(L[i]) if rgb is None else np.asarray(rgb[i], np.float32)
        a = np.where(L[i] >= 0, filled_alpha if i in filled else 1.0, 0.0)
        fc = np.concatenate([tex, a[..., None]], -1)
        z = -z_um[i] * z_exaggeration / 1000.0
        surf = ax.plot_surface(xx, yy, np.full_like(xx, z), facecolors=fc, rstride=1, cstride=1, shade=False,
                               linewidth=0, edgecolor="none", antialiased=False)
        surf.set_zorder(2 * (n - i))                              # viewed from above: shallower planes on top
        surf.set_rasterized(True)                                 # one embedded image per plane (SVG stays light)
        from skimage.measure import find_contours
        pad = np.pad((L[i] >= 0).astype(float), 1)
        for k, cnt in enumerate(sorted(find_contours(pad, 0.5), key=len, reverse=True)[:1]):   # tissue outline
            ln, = ax.plot((cnt[:, 1] - 0.5) * um_per_px / 1000, (cnt[:, 0] - 0.5) * um_per_px / 1000, np.full(len(cnt), z),
                          color=INK, lw=2.2 if i == highlight else 0.9, ls=(0, (3, 2)) if i in filled else "-")
            ln.set_zorder(2 * (n - i) + 1)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((nx, ny, max(n * (np.median(np.diff(z_um)) * z_exaggeration / um_per_px), 1)), zoom=0.9)
    # axes in real units: x / y in mm (ticks every 2 mm), depth in µm (true values; drawing stretched, stated)
    ax.set_xticks(np.arange(0, nx * um_per_px / 1000 + 1e-9, 2)); ax.set_yticks(np.arange(0, ny * um_per_px / 1000 + 1e-9, 2))
    dz = np.asarray(z_um, float)
    span = dz.max() - dz.min()                                   # round ticks: 100 / 200 / 500 / 1000 um steps
    stp = next((q for q in (100, 200, 500, 1000, 2000) if span / q <= 5), 5000)
    zt = np.arange(np.ceil(dz.min() / stp) * stp, dz.max() + 0.02 * stp, stp)
    ax.set_zticks(-zt * z_exaggeration / 1000.0)
    ax.set_zticklabels([f"{v:.0f}" for v in zt])
    ax.set_xlabel("x (mm)", labelpad=6, fontsize=14, fontweight="bold")
    ax.set_ylabel("y (mm)", labelpad=6, fontsize=14, fontweight="bold")
    ax.set_zlabel(f"depth (µm; drawn {z_exaggeration:.0f}x)", labelpad=20, fontsize=14, fontweight="bold")
    ax.tick_params(pad=1, labelsize=13, labelcolor=INK)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.fill = False
        a_.pane.set_edgecolor("0.85")
    ax.grid(False)
    if title:
        ax.set_title(title)




def _glyph(ax, kind, x, y, s, color=INK):
    """Small drawn modality glyph centred at (x, y), size s (data units): lipid bilayer, protein chain, RNA strand,
    nucleus, H&E swatch."""
    from matplotlib.patches import Circle, Ellipse, Rectangle
    kw = dict(color=color, lw=1.1, solid_capstyle="round")
    if kind == "lipid":
        for i in range(3):
            xi = x + (i - 1) * s * 0.32
            for sg in (1, -1):
                ax.add_patch(Circle((xi, y + sg * s * 0.3), s * 0.11, fc=color, ec="none"))
                ax.plot([xi - s * 0.04, xi - s * 0.04], [y + sg * s * 0.2, y + sg * s * 0.04], **kw)
                ax.plot([xi + s * 0.04, xi + s * 0.04], [y + sg * s * 0.2, y + sg * s * 0.04], **kw)
    elif kind == "protein":
        xs = x + np.linspace(-0.42, 0.42, 6) * s; ys = y + np.array([-1, 1, -1, 1, -1, 1]) * s * 0.16
        ax.plot(xs, ys, **kw)
        for a, b in zip(xs, ys):
            ax.add_patch(Circle((a, b), s * 0.085, fc="white", ec=color, lw=1.0, zorder=3))
    elif kind == "transcript":                                   # single strand: backbone with bases
        ax.plot([x - 0.45 * s, x + 0.45 * s], [y - 0.18 * s] * 2, **kw)
        for a, hgt in zip(np.linspace(-0.36, 0.36, 5), (0.42, 0.3, 0.42, 0.3, 0.42)):
            ax.plot([x + a * s] * 2, [y - 0.18 * s, y - 0.18 * s + hgt * s], color=color, lw=1.1)
            ax.add_patch(Rectangle((x + a * s - 0.06 * s, y - 0.18 * s + hgt * s - 0.02 * s), 0.12 * s, 0.12 * s,
                                   fc=color, ec="none"))
    elif kind == "ion":                                          # mass spectrum peaks
        ax.plot([x - 0.45 * s, x + 0.45 * s], [y - 0.3 * s] * 2, **kw)
        for a, hgt in zip((-0.3, -0.1, 0.1, 0.3), (0.35, 0.65, 0.25, 0.5)):
            ax.plot([x + a * s] * 2, [y - 0.3 * s, y - 0.3 * s + hgt * s], **kw)
    elif kind == "cells":
        ax.add_patch(Ellipse((x, y), s * 0.62, s * 0.46, fc="white", ec=color, lw=1.1))
        ax.add_patch(Ellipse((x + s * 0.03, y), s * 0.26, s * 0.2, fc=color, ec="none"))
    elif kind == "he":
        ax.add_patch(Rectangle((x - s * 0.4, y - s * 0.3), s * 0.8, s * 0.6, fc="#f3c9df", ec=color, lw=0.8))
        for a, b in ((-0.2, 0.1), (0.15, -0.1), (0.05, 0.15), (-0.1, -0.12)):
            ax.add_patch(Circle((x + a * s, y + b * s), s * 0.07, fc="#5b3f8c", ec="none"))


MODALITY_WORDS = {"lipid": ("Lipid", "Lipids"), "protein": ("Protein", "Proteins"), "transcript": ("Transcript", "Transcripts"),
                  "cells": ("Cell type", "Cell types"), "ion": ("Ion", "Ions")}


NONMEMBER = "0.9"   # strip bar of a channel that is not a barcode member (grey, not faded colour)


def modality_word(glyph, n, strip=None):
    """Modality word over the tiles; with a barcode strip, plus the number of channels of that modality in the strip
, e.g. "Lipids (184)"."""
    w = MODALITY_WORDS[glyph]
    if strip is None:
        return w[n > 1]
    mods = list(strip["modality"])
    k = sum(1 for m in mods if m == glyph) or (len(mods) if glyph == "ion" else 0)
    return f"{w[k > 1]} ({k})" if k else w[n > 1]


def niche_icons(icons, rel_stem, slots, vmax=1.5, cbar_label="Mean in niche (SD from tissue mean)", source_data=None,
                icon_w=1.9, vertical=False, grid=None, row_labels=None, col_labels=None, colorbar=True,
                mod_colors=True, shape_h=1.0):
    """Niche signature icons. Fixed skeleton per niche: number, niche shape in its colour (same scale for
    all, no background), modality glyphs over a strip of square tiles in fixed slots (diverging scale; empty slot = grey
    outline = no member), feature names under the tiles. Saves the row (with a small colour bar) and each icon bare in
    `<rel_stem>_panels/`. icons: [dict(number, color, mask (H, W) bool, values=[z|None], labels=[str|None])];
    slots: [(glyph, n)]."""
    from matplotlib.colors import to_rgb as _rgb
    from matplotlib.patches import FancyBboxPatch, Rectangle
    norm = Normalize(-vmax, vmax)
    MC = (lambda m, d=INK: ENTITY_COLORS.get(m, d)) if mod_colors else (lambda m, d=INK: "0.45" if m in ENTITY_COLORS else d)
    nslot = sum(n for _, n in slots); tw, gap = 0.34, 0.1; th = tw * 0.86
    strip_w = nslot * tw + (len(slots) - 1) * gap
    H = (3.45 if any(c.get("strip") is not None for c in icons) else 3.0) + (shape_h - 1.0); ty = 1.0   # shape_h: silhouette cap

    def draw(ax, c, cx, oy=0.0):
        ty_ = ty + oy
        col = _rgb(c["color"]); m = c["mask"]
        sw = icon_w - 0.2; sh = sw * m.shape[0] / m.shape[1]
        if sh > shape_h:                                            # tall sections: cap the height, keep the aspect
            sw, sh = sw * shape_h / sh, shape_h
        rgba = np.zeros(m.shape + (4,)); rgba[m] = (*col, 1)
        y1 = ty_ + th + (0.62 if c.get("glyphs", True) else 0.15) + (0.06 if (c.get("strip") or {}).get("ticks") is not None else 0)
        st = c.get("strip")                                         # full barcode as thin bars
        if st is not None:
            v_, m_, mem_ = np.asarray(st["values"], float), list(st["modality"]), np.asarray(st["member"], bool)
            n_ = len(v_); bw = strip_w / n_; x_ = cx - strip_w / 2; sy, sh_ = y1 + 0.02, 0.32
            for i_ in range(n_):
                ax.add_patch(Rectangle((x_ + i_ * bw, sy), bw, sh_, fc="white" if np.isnan(v_[i_]) else
                                       (DIV_CMAP(norm(v_[i_])) if mem_[i_] else NONMEMBER), ec="none"))
            if np.isnan(v_).all() and st.get("absent_text"):                 # niche not found in this stack
                ax.text(cx, sy + sh_ / 2, st["absent_text"], ha="center", va="center", fontsize=8, color="0.35", style="italic")
            for i_ in range(n_):
                ax.add_patch(Rectangle((x_ + i_ * bw, sy - 0.05), bw, 0.04, fc=MC(m_[i_]), ec="none"))
                if st.get("ticks") is not None and st["ticks"][i_]:          # channel shown as a tile: tick below
                    ax.plot([x_ + (i_ + 0.5) * bw] * 2, [sy - 0.06, sy - 0.13], color=INK, lw=0.9, solid_capstyle="butt")
                if st.get("marks") is not None and st["marks"][i_]:          # reported change: triangle above the bar
                    ax.scatter([x_ + (i_ + 0.5) * bw], [sy + sh_ + 0.05], marker="v", s=9, color=INK, zorder=6)
            y1 = sy + sh_ + (0.12 if st.get("marks") is not None else 0.08)
        ax.imshow(rgba, extent=(cx - sw / 2, cx + sw / 2, y1, y1 + sh), interpolation="nearest")
        ax.text(cx - (icon_w - 0.2) / 2, y1 + (shape_h if shape_h > 1 else sh) + 0.06, str(c["number"]), ha="left", va="bottom", fontsize=12, fontweight="bold", color=col)
        x = cx - strip_w / 2; k = 0
        for glyph, n in slots:
            mc = MC(glyph)                                          # modality colour
            gx = x + (n * tw - (tw - th)) / 2
            if c.get("glyphs", True):
                _glyph(ax, glyph, gx, ty_ + th + 0.2, 0.22, color=mc)
            if glyph in MODALITY_WORDS and c.get("glyphs", True):
                ax.text(gx, ty_ + th + 0.36, MODALITY_WORDS[glyph][n > 1], ha="center", va="bottom", fontsize=7,
                        color=mc, fontweight="bold")
            for _ in range(n):
                v = c["values"][k]; lb = c.get("labels", [None] * nslot)[k]
                if glyph == "he":                                   # share gauge: H&E pink filled to the share
                    ax.add_patch(FancyBboxPatch((x, ty_), th, th, boxstyle="round,pad=0,rounding_size=0.05",
                                                fc="none", ec="0.6", lw=0.8))
                    if v is not None and th * v > 0.03:
                        ax.add_patch(FancyBboxPatch((x, ty_), th, th * v, boxstyle="round,pad=0,rounding_size=0.03",
                                                    fc="#d98cb3", ec="none"))
                elif v is None:
                    ax.add_patch(FancyBboxPatch((x, ty_), th, th, boxstyle="round,pad=0,rounding_size=0.05", fc="none",
                                                ec="0.7", lw=0.8))
                else:
                    ax.add_patch(FancyBboxPatch((x, ty_), th, th, boxstyle="round,pad=0,rounding_size=0.05",
                                                fc=DIV_CMAP(norm(v)), ec=MC(glyph, "none"), lw=1.2))
                if lb:
                    ax.text(x + th / 2, ty_ - 0.06, lb, ha="right", va="top", rotation=55, rotation_mode="anchor",
                            fontsize=7, color="0.3")
                x += tw; k += 1
            x += gap

    n_ = len(icons)
    if grid is not None:                                            # rows x cols, filled row by row
        nr, nc = grid; lw_ = 0.3 if row_labels else 0.0; th_ = 0.35 if col_labels else 0.0
        bb = 0.1 if colorbar is True else 0.0  # key tucked into the spare space under the names                               # key band below the grid
        gl = [all(c.get("glyphs", True) for c in icons[r_ * nc:(r_ + 1) * nc]) for r_ in range(nr)]
        rh = [H - 0.8 - (0 if g else 0.47) for g in gl]             # rows without glyphs / names are shorter
        hl = [any(l for c in icons[r_ * nc:(r_ + 1) * nc] for l in (c.get("labels") or []) if l) for r_ in range(nr)]
        rh = [h_ + (0.85 if r_ > 0 and hl[r_ - 1] else 0) for r_, h_ in enumerate(rh)]   # names of the row above
        oys = [bb + sum(rh[r_ + 1:]) for r_ in range(nr)]           # bottom row keeps the space for the names
        W, HH = lw_ + icon_w * nc + 0.05 + (0.9 if colorbar == "right" else 0), bb + sum(rh[1:]) + H + th_ - (0 if gl[0] else 0.47)
        fig = plt.figure(figsize=(W * 1.15, HH * 1.15)); ax = fig.add_axes([0, 0, 1, 1])
        for j, c in enumerate(icons):
            r_, q_ = divmod(j, nc)
            draw(ax, c, lw_ + icon_w * (q_ + 0.5), oy=oys[r_])
        for q_, t_ in enumerate(col_labels or []):
            ax.text(lw_ + icon_w * (q_ + 0.5), HH - th_ + 0.05, t_, ha="center", va="bottom", fontsize=12, fontweight="bold")
        r_ = 0
        for t_ in row_labels or []:                                 # (text, n rows) spans a block of rows
            t_, n_r = t_ if isinstance(t_, tuple) else (t_, 1)
            y_ = (oys[r_] + ty + th + 0.6 + oys[r_ + n_r - 1] + ty + th + 0.6) / 2
            ax.text(0.12, y_, t_, ha="center", va="center", rotation=90, fontsize=12, fontweight="bold")
            r_ += n_r
        ax.set_xlim(0, W); ax.set_ylim(0, HH); ax.set_aspect("equal"); ax.set_axis_off()
        if colorbar == "right":                                     # one vertical bar at the right
            cax = fig.add_axes([(W - 0.75) / W, (HH / 2 - 0.6) / HH, 0.12 / W, 1.2 / HH])
            cb = fig.colorbar(ScalarMappable(norm, DIV_CMAP), cax=cax, orientation="vertical", ticks=[-vmax, 0, vmax])
            cb.set_label("SD from tissue mean", fontsize=8); cb.ax.tick_params(labelsize=7)
        elif colorbar:
            mods_ = [m for m, _ in slots if m in ENTITY_COLORS and m not in ("he", "cells", "ion")]
            kw_ = 2.0 + (0.9 * len(mods_) if mod_colors else 0)
            x_ = W / 2 - kw_ / 2
            cax = fig.add_axes([x_ / W, 0.2 / HH, 2.0 / W, 0.08 / HH])
            cb = fig.colorbar(ScalarMappable(norm, DIV_CMAP), cax=cax, orientation="horizontal", ticks=[-vmax, 0, vmax])
            cb.set_label("SD from tissue mean", fontsize=8); cb.ax.tick_params(labelsize=7)
            if mod_colors:                                          # modality bar key
                from matplotlib.patches import Rectangle as _R
                xx = x_ + 2.3
                for m in mods_:
                    ax.add_patch(_R((xx, 0.22), 0.18, 0.04, fc=ENTITY_COLORS[m], ec="none"))
                    st_ = next((c["strip"] for c in icons if c.get("strip") is not None), None)
                    k_ = sum(1 for v in st_["modality"] if v == m) if st_ is not None else 0
                    ax.text(xx + 0.22, 0.24, label(m).capitalize() + (f" ({k_})" if k_ else ""), va="center", fontsize=8, color="0.3")
                    xx += 0.9 + (0.25 if k_ else 0)
                if any(c.get("strip") is not None for c in icons):          # grey bar = channel not in the barcode
                    ax.add_patch(_R((xx, 0.2), 0.18, 0.08, fc=NONMEMBER, ec="none"))
                    ax.text(xx + 0.22, 0.24, "Not in barcode", va="center", fontsize=8, color="0.3")
        return save_figure(fig, rel_stem, source_data=source_data, crop_to_content=True)
    W, HH = (icon_w + 0.9, H * n_) if vertical else (icon_w * n_ + 0.9, H)
    fig = plt.figure(figsize=(W * 1.15, HH * 1.15))
    ax = fig.add_axes([0, 0, 1, 1])
    for j, c in enumerate(icons):
        if vertical:                                                # one icon per row, top to bottom
            draw(ax, c, icon_w / 2, oy=H * (n_ - 1 - j))
        else:
            draw(ax, c, icon_w * (j + 0.5))
    ax.set_xlim(0, W); ax.set_ylim(0, HH); ax.set_aspect("equal"); ax.set_axis_off()
    cx0 = (icon_w + 0.25) if vertical else (icon_w * n_ + 0.25)
    cax = fig.add_axes([cx0 / W, ty / HH, 0.12 / W, 1.2 / HH])
    cb = fig.colorbar(ScalarMappable(norm, DIV_CMAP), cax=cax, orientation="vertical", ticks=[-vmax, 0, vmax])
    cb.set_label("SD from tissue mean", fontsize=8); cb.ax.tick_params(labelsize=7)
    out = save_figure(fig, rel_stem, source_data=source_data, crop_to_content=True)
    for c in icons:                                                 # each icon bare, like spatial_panels
        f = plt.figure(figsize=(icon_w * 1.15, H * 1.15)); a = f.add_axes([0, 0, 1, 1])
        draw(a, c, icon_w / 2); a.set_xlim(0, icon_w); a.set_ylim(0, H); a.set_aspect("equal"); a.set_axis_off()
        save_figure(f, f"{rel_stem}_panels/{rel_stem.split('/')[-1]}_niche{c['number']}", crop_to_content=True)
    return out


def barcode_pairs(cells, rel_stem, nrows, ncols, row_labels=None, vmax=1.5, pair_labels=("Measured", "Virtual"),
                  source_data=None, strip_w=3.2, mod_colors=True, fs=8, key=False, tick_text=None, col_labels=None):
    """Grid of paired barcode strips: per cell two full-barcode strips one above the other (e.g. measured
    over virtual), one bar per channel, members full strength, others faded, modality line below.
    cells: [dict(number, color, a=values, b=values, modality=[...], member=[bool])] filled row by row."""
    from matplotlib.patches import Rectangle
    from matplotlib.colors import to_rgb as _rgb
    norm = Normalize(-vmax, vmax)
    sil = 0.95 if any(c.get("mask") is not None for c in cells) else 0.0    # niche silhouette left of the strips
    sh, gap, cw, ch_ = 0.32, 0.06, sil + strip_w + 0.66 * fs / 8 + 0.12, (1.25 if not sil else 0.98) * max(1, fs / 9)
    lw_ = 0.35 if row_labels else 0.0
    kb = 0.6 if key == "below" else 0.0                                  # key row under the grid
    th_ = 0.12 * max(1, fs / 9) if col_labels else 0.0                    # column headers
    W, H = lw_ + cw * ncols, ch_ * nrows + 0.1 + kb + th_
    fig = plt.figure(figsize=(W * 1.15, H * 1.15)); ax = fig.add_axes([0, 0, 1, 1])

    def strip(x0, y0, v, mod, mem, show_mod, ticks=None):
        n = len(v); bw = strip_w / n
        for i in range(n):
            ax.add_patch(Rectangle((x0 + i * bw, y0), bw, sh, fc="white" if np.isnan(v[i]) else
                                   (DIV_CMAP(norm(v[i])) if mem[i] else NONMEMBER), ec="none"))  # NaN = not predicted (guide)
            if show_mod:
                ax.add_patch(Rectangle((x0 + i * bw, y0 - 0.05), bw, 0.035,
                                       fc=ENTITY_COLORS.get(mod[i], INK) if mod_colors else "0.45", ec="none"))
            if show_mod and ticks is not None and ticks[i]:                 # molecule shown as an icon tile (Fig. 2b)
                ax.plot([x0 + (i + 0.5) * bw] * 2, [y0 - 0.07, y0 - 0.16], color=INK, lw=0.9, solid_capstyle="butt")

    for j, c in enumerate(cells):
        r, q = divmod(j, ncols)
        x0 = lw_ + q * cw + sil + 0.66 * fs / 8; y0 = H - th_ - (r + 1) * ch_ + 0.22
        mem = np.asarray(c["member"], bool)
        strip(x0, y0 + sh + gap, np.asarray(c["a"], float), c["modality"], mem, False)
        strip(x0, y0, np.asarray(c["b"], float), c["modality"], mem, True, c.get("ticks"))
        if c.get("mask") is not None:                                       # silhouette, niche colour, fit in sil x (2 sh + gap + 0.25)
            m_ = np.asarray(c["mask"], bool); yy_, xx_ = np.where(m_)
            if len(yy_):
                m_ = m_[yy_.min():yy_.max() + 1, xx_.min():xx_.max() + 1]
                bh, bw_ = min(2 * sh + gap + 0.35, ch_ - 0.3), sil - 0.02
                sc_ = min(bw_ / m_.shape[1], bh / m_.shape[0]); w_, h_ = m_.shape[1] * sc_, m_.shape[0] * sc_
                rgba = np.zeros(m_.shape + (4,)); rgba[m_] = (*_rgb(c["color"]), 1)
                xs_ = lw_ + q * cw + 0.02 + (bw_ - w_) / 2; ys_ = y0 - 0.1 + (bh - h_) / 2
                ax.imshow(rgba, extent=(xs_, xs_ + w_, ys_, ys_ + h_), interpolation="nearest", zorder=3)
        if q == 0 or True:
            ax.text(x0 - 0.05, y0 + sh + gap + sh / 2, pair_labels[0], ha="right", va="center", fontsize=fs, color="0.3")
            ax.text(x0 - 0.05, y0 + sh / 2, pair_labels[1], ha="right", va="center", fontsize=fs, color="0.3")
        if c.get("number") and (r == 0 or sil):
            ax.text((lw_ + q * cw + 0.02) if sil else x0, y0 + 2 * sh + gap + 0.12, str(c["number"]), ha="left", va="bottom", fontsize=fs + 4,
                    fontweight="bold", color=c["color"])
        rho = c.get("rho")
        if rho is not None:
            ax.text(x0 + strip_w, y0 + 2 * sh + gap + 0.04, f"ρ = {rho:.2f}", ha="right", va="bottom", fontsize=fs, color="0.3")
    if key == "below" or (key and len(cells) < nrows * ncols):            # colour bar + modality key
        if key == "below":
            kw = 2.4; x0 = W / 2 - (kw + 2.2) / 2; y0 = 0.05 - 2 * sh - gap + 0.42
        else:
            r, q = divmod(len(cells), ncols)
            x0 = lw_ + q * cw + 0.15; y0 = H - (r + 1) * ch_ + 0.22; kw = cw - 0.5
        cax = fig.add_axes([x0 / W, (y0 + 2 * sh + gap - 0.1) / H, kw / W, 0.09 / H])
        cb = fig.colorbar(ScalarMappable(norm, DIV_CMAP), cax=cax, orientation="horizontal", ticks=[-vmax, 0, vmax])
        cb.set_label("SD from tissue mean", fontsize=fs - 1); cb.ax.tick_params(labelsize=fs - 1)
        mods_ = list(dict.fromkeys(m for c in cells for m in c["modality"]))
        xx = x0 + kw + 0.3 if key == "below" else x0
        my_ = y0 + 2 * sh + gap - 0.06 if key == "below" else y0 + 0.145
        for m in mods_:                                                     # modality bar key
            ax.add_patch(Rectangle((xx, my_ - 0.025), 0.22, 0.05, fc=ENTITY_COLORS.get(m, INK) if mod_colors else "0.45", ec="none"))
            t_ = f"{label(m).capitalize()} ({sum(1 for v in cells[0]['modality'] if v == m)})"   # channels per modality
            ax.text(xx + 0.27, my_, t_, va="center", fontsize=fs - 1, color="0.3")
            xx += 0.32 + 0.075 * fs / 8 * len(t_)
        if tick_text:
            ax.plot([x0 + 0.11] * 2, [y0 - 0.12, y0 - 0.03], color=INK, lw=0.9)
            ax.text(x0 + 0.27, y0 - 0.075, tick_text, va="center", fontsize=fs - 1, color="0.3")
    for q, t in enumerate(col_labels or []):
        ax.text(lw_ + (q + 0.5) * cw, H - 0.05, t, ha="center", va="top", fontsize=fs + 3, fontweight="bold")
    for r, t in enumerate(row_labels or []):
        ax.text(0.15, H - (r + 0.5) * ch_ + 0.05, t, ha="center", va="center", rotation=90, fontsize=fs + 3, fontweight="bold")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.set_axis_off()
    return save_figure(fig, rel_stem, source_data=source_data, crop_to_content=True)
