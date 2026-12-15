"""Single visual style for every figure in the project.

    from vimet.viz.style import use_style, save_figure, label, color_for
    use_style()
    ...plot with vimet.viz.plots (seaborn-based); never style a plot ad hoc...
    save_figure(fig, "fig2_guide_ablation/panel_b", source_data=df)

Rules (README "Reproducibility and figures"):
- One library: seaborn (on matplotlib) via the wrappers in vimet.viz.plots. Matplotlib is used only for
  figure/axes layout and for spatial images (imshow), which seaborn does not cover.
- One palette: categorical slots in fixed order; a recurring entity (condition, dose, modality,
  guide variant, method) always gets the same color via `color_for`. Sequential = one hue
  (blue ramp), diverging = blue <-> red with gray midpoint, spatial images: vimet.viz.images.
- Large fonts, human-readable labels (`label`), PNG (300 dpi) + SVG with editable text + source CSV.
Palette validated for colour-vision deficiency (dataviz skill validator, light surface): pass.
"""
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from vimet.utils.config import paths

FONT_SIZE = 14

# --- colours -------------------------------------------------------------------------------------
INK, INK_SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
NEUTRAL = "#b5b3ab"   # "baseline / other / not significant"

# Categorical slots, fixed order (blue, orange, aqua, yellow, magenta, green, violet, red).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Fixed entity -> colour assignments. Add new entities here (never pick colours in a figure script).
ENTITY_COLORS = {
    # conditions
    "AD": PALETTE[7], "WT": PALETTE[0],
    "dose0": PALETTE[0], "dose_low": PALETTE[3], "dose_high": PALETTE[7],
    "ad1": PALETTE[7], "ad2": PALETTE[4],
    # cell-level readouts across niche boundaries
    "Nuclear density": PALETTE[0], "NF-L": PALETTE[7],
    # modalities
    "lipid": PALETTE[1], "protein": PALETTE[6], "transcript": PALETTE[3],   # off the niche / heatmap blues
    "metabolite": PALETTE[2], "imc": PALETTE[4],
    # methods: our model is always slot 1 (blue); baselines are neutral/other slots
    "pixel_regression": PALETTE[1],
    "spatial_regression": PALETTE[3], "interpolation": PALETTE[6],
    "bicubic": NEUTRAL, "nearest": MUTED, "tic_only": "#d6d4cc",
    # 3D reconstruction methods (display names)
    "3D Gaussian": PALETTE[0], "PCA linear": PALETTE[3], "Linear": PALETTE[1], "Monotone cubic": PALETTE[2],
    "Nearest section": MUTED,
    # niche smoothing variants
    "3D": PALETTE[0], "In-plane only": NEUTRAL, "Single section": NEUTRAL,
    # guide variants
    "none": NEUTRAL, "h2ax": PALETTE[0], "mbp": PALETTE[1], "h2ax_mbp": PALETTE[6],
    "he": PALETTE[4], "hematoxylin": PALETTE[6], "dna": PALETTE[0], "dna_structural": PALETTE[2],
    "imc_all": PALETTE[6], "misregistered": PALETTE[7],
    # learned models: the model is always blue, its comparator always neutral grey
    "Sub-pixel": PALETTE[0], "Bicubic": NEUTRAL, "Real": PALETTE[0], "Block-shuffled": NEUTRAL, "Shifted": MUTED,
    "Virtual": PALETTE[0], "Best baseline": NEUTRAL, "Gaussian": NEUTRAL, "Virtual without H&E": PALETTE[3],
    "Noise ceiling": PALETTE[6], "Baseline": NEUTRAL,
    "Measured lipids": NEUTRAL, "Residual": PALETTE[0],
    "Virtual lipids": PALETTE[0], "IF only": NEUTRAL,
    "With region-specific change": "#5f5d57", "Without region-specific change": NEUTRAL,   # not the model: greys
    "Shifted maps": NEUTRAL,                                       # circular-shift null (Fig. 6g)
    "All measured": NEUTRAL, "1 in 4 measured, model-filled": PALETTE[0],
    # 3D datasets
    "human_crc_desi3d": PALETTE[7], "human_livermet_desi3d": PALETTE[6],
}

NEUTRAL_LIGHT = "#e6e4de"   # niche maps: lighter background class (label -3), distinct from NEUTRAL (-2)

# Niche maps only (spatial, many categories): 8 slots (6 and 7 are magenta and cyan, not violet and red, so
# they stay distinct from blue / orange and from the red IF channel when used as outlines) + 8 lighter tints, in fixed order; "border" niches
# (edge artefact, not interpreted) are always NEUTRAL.
NICHE_PALETTE = PALETTE[:6] + ["#a3218f", "#00b8c9"] + ["#94bdee", "#f5b49a", "#8dd7bc", "#f6d07f", "#f3bdd1", "#7fc17f", "#b0a7eb", "#f1a4a3"]
EXTRA_NICHE_COLORS = {}       # label id -> colour for display-only sub-niches (register_subniche)


def niche_color(k):
    """Colour of niche label k: the palette, or a registered sub-niche shade."""
    k = int(k)
    return EXTRA_NICHE_COLORS.get(k, NICHE_PALETTE[k % len(NICHE_PALETTE)])


def register_subniche(parent, j, n):
    """Label id for sub-niche j of n within niche `parent` (a finer split of the same tissue), coloured as a shade of
    the parent (darker to lighter). Display only."""
    import numpy as np
    from matplotlib.colors import to_hex, to_rgb
    c = np.array(to_rgb(NICHE_PALETTE[int(parent) % len(NICHE_PALETTE)]))
    t = 0.0 if n == 1 else -0.35 + 0.8 * j / (n - 1)          # -: towards black, +: towards white
    c = c * (1 + t) if t < 0 else c + (1 - c) * t
    k = 1000 * (int(parent) + 1) + j
    EXTRA_NICHE_COLORS[k] = to_hex(np.clip(c, 0, 1))
    return k


def color_for(entity: str, fallback_index: int | None = None) -> str:
    """Colour of a known entity; unknown entities take categorical slot `fallback_index` (fixed order)."""
    if entity in ENTITY_COLORS:
        return ENTITY_COLORS[entity]
    if fallback_index is None:
        raise KeyError(f"no colour assigned to {entity!r}: add it to ENTITY_COLORS")
    if fallback_index >= len(PALETTE):
        raise ValueError("more than 8 categories: fold into 'Other' or use small multiples")
    return PALETTE[fallback_index]


def palette_for(entities) -> dict:
    """{entity: colour} for a list of entities, known ones fixed, unknown ones in slot order."""
    out, slot = {}, 0
    for e in entities:
        if e in ENTITY_COLORS:
            out[e] = ENTITY_COLORS[e]
        else:
            out[e] = color_for(e, slot)
            slot += 1
    return out


SEQ_CMAP = LinearSegmentedColormap.from_list(
    "vimet_seq", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV_CMAP = LinearSegmentedColormap.from_list(
    "vimet_div", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#8f1d1c"])
# Spatial images (MSI = viridis, H&E = RGB, mouse IF = red MBP / green H2A.X): see vimet.viz.images.

# One name per brain in every figure: Vehicle / Low dose / High dose, AD 1 / AD 2 / Wild type.
SAMPLE_LABELS = {"dose0": "Vehicle", "dose_low": "Low dose", "dose_high": "High dose",
                 "ad1": "AD 1", "ad2": "AD 2", "wt1": "Wild type",
                 **{f"tissue_{p.lower()}_0{r}": f"Patient {p}, region {r}" for p in "ABC" for r in (1, 2)}}   # colorectal IMC


# Series names: the same names as in the text, one per series. SERIES_QUALIFIED = the same table.
SERIES_LABELS = {"mouse_brain_ad_triomic": "Triomic series", "mouse_brain_clozapine": "Clozapine series",
                 "mouse_brain_ad_he": "Protein series", "mouse_brain_ad_reps": "Development series"}
SERIES_QUALIFIED = {**SERIES_LABELS, "mouse_brain_ad_triomic": "Triomic series"}


# Protein names on figures (channel name -> name), one table for every series. SNCA_B: matched to alpha-synuclein, to confirm.
PROTEIN_LABELS = {"pTau_S404": "Tau pS404", "AB42": "Amyloid-β42", "Amyloid-B42": "Amyloid-β42",
           "LC3A/MAP1LC3A": "LC3A", "SYN1": "Synapsin I", "TUBB3": "βIII-tubulin", "GSK3B": "GSK3β",
           "NeuN/RBFOX3": "NeuN", "SNCA_B": "α-Synuclein", "B-Actin": "β-Actin", "NCAM1 (CD56)": "NCAM1", "RAB7A": "Rab7"}


_MZ = {}


def _mz_lookup(dataset):
    """name -> m/z for one dataset: the channel table (lipids with an m/z), plus for the 3D DESI datasets the
    putative names of the annotation run (top plausible candidate)."""
    if dataset not in _MZ:
        import pandas as pd
        from vimet.utils.config import paths
        d = {}
        tsv = paths()["root"] / "config" / "channels" / f"{dataset}.tsv" if "root" in paths() else None
        if tsv is None or not tsv.exists():
            from pathlib import Path
            tsv = Path(__file__).resolve().parents[3] / "config" / "channels" / f"{dataset}.tsv"
        if tsv.exists():
            c = pd.read_csv(tsv, sep="	", dtype=str, keep_default_na=False)
            d.update({n.split(" [")[0]: float(m) for n, m in zip(c.name, c.mz) if m and not n.startswith("m/z")})
        ann = paths()["outputs"] / "runs" / "annotate_mz" / "20261111_194150_full" / "tables" / "annotations.csv"
        if ann.exists():
            a = pd.read_csv(ann)
            a = a[(a.dataset == dataset) & a.top_plausible.astype(bool) & a.top.notna()]
            for top, mz in zip(a.top, a.mz):
                d.setdefault(top.split(" [")[0], float(mz))
        _MZ[dataset] = d
    return _MZ[dataset]


def molecule_label(name, dataset=None):
    """Figure name of a molecule (format: _molecule_label). Sphingolipids in the current shorthand, as the triomic series:
    "SHexCer(d42:2)" -> "SHexCer 42:2;O2" (same species; d = two hydroxyls on the base)."""
    import re
    out = re.sub(r"(\w)\(d(\d+:\d+)\)", r"\1 \2;O2", _molecule_label(name, dataset))
    return re.sub(r"\b([A-Z][A-Za-z]*)\(((?:[OP]-)?\d+:\d+)\)", r"\1 \2", out)   # "PI(38:3)" -> "PI 38:3"


def _molecule_label(name, dataset=None):
    """One format for small-molecule names in every figure: "PE 38:4 (m/z 766.54)".
    Name first, m/z to 2 decimals, no ion-type bracket, no "?" (putative status goes in the caption).
    Accepts "PI 38:4 [M-H]- 885.5499", "m/z 766.5400 (PE 38:4?)", "m/z 744.55/m/z 744.56 (PE 36:1?)".
    Proteins, transcripts and names without an m/z pass through unchanged."""
    import re
    s = str(name)
    m = re.match(r"^(.*?)\s*\[M[^\]]*\][+-]?\s*([0-9]+\.[0-9]+)$", s)
    if m:
        return f"{m.group(1).strip()} (m/z {float(m.group(2)):.2f})"
    if s.startswith("m/z"):
        head, _, tail = s.partition(" (")
        mz = "–".join(dict.fromkeys(f"{float(x):.2f}" for x in re.findall(r"[0-9]+\.[0-9]+", head)))
        nm = tail.rstrip(")").rstrip("?").strip()
        return f"{nm} (m/z {mz})" if nm else f"m/z {mz}"
    if dataset is not None and "(m/z" not in s:
        mz = _mz_lookup(dataset).get(s)
        if mz is not None:
            return f"{s} (m/z {mz:.2f})"
    return s


def sample_label(sid):
    return SAMPLE_LABELS.get(sid, sid)


# --- labels --------------------------------------------------------------------------------------
LABELS = {
    "msi": "MSI", "maldi": "MALDI", "ihc": "IHC", "imc": "IMC", "desi": "DESI", "he": "H&E",
    "if": "IF", "mbp": "MBP", "h2ax": "H2A.X", "tic": "TIC", "rmse": "RMSE", "nrmse": "NRMSE",
    "ssim": "SSIM", "ari": "ARI", "nmi": "NMI", "auc": "AUC", "crc": "CRC", "ad": "AD", "wt": "WT",
    "dna": "DNA", "um": "µm", "pearson_r": "Pearson r", "spearman_rho": "Spearman ρ", "r2": "R²",
    "mouse_brain_ad_triomic": "Triomic series",
    "mouse_brain_clozapine": "Clozapine series",
    "mouse_brain_ad_reps": "Development series",
    "mouse_brain_ad_he": "Protein series",
    "mouse_brain_respair": "Mouse brain 20/40 µm pair",
    "human_crc_imc": "Human CRC (IMC + MALDI)",
    "human_crc_desi3d": "Colorectal adenocarcinoma",
    "human_livermet_desi3d": "Liver metastasis",
    "held_out_modality": "Held-out modality", "held_out_channel": "Held-out channel",
    "dose0": "Vehicle", "dose_low": "Low dose", "dose_high": "High dose",
    "ad1": "AD 1", "ad2": "AD 2", "wt1": "Wild type",
    "pixel_regression": "Pixel-wise regression", "tic_only": "TIC only",
    "spatial_regression": "Spatial regression", "interpolation": "Interpolation",
    "lipid_to_protein": "Lipid → protein", "lipid_to_transcript": "Lipid → transcript",
    "protein_to_lipid": "Protein → lipid", "lipid_group_kfold": "Lipid groups (5-fold)", "protein_group_kfold": "Protein groups (5-fold)",
    "lipid": "Lipid", "protein": "Protein", "transcript": "Transcript",
    "none": "No guide", "h2ax_mbp": "H2A.X + MBP", "dna_structural": "DNA + structural",
    "imc_all": "All IMC channels", "misregistered": "Misregistered guide",
}


def label(name: str) -> str:
    """Human-readable label for a code name: explicit LABELS entry, else snake_case -> 'Sentence case'
    with known acronyms kept."""
    if name in LABELS:
        return LABELS[name]
    words = [LABELS.get(w.lower(), w) for w in re.split(r"[_\s]+", str(name)) if w]
    if not words:
        return str(name)
    first = words[0]
    words[0] = first if first in LABELS.values() else first[:1].upper() + first[1:]
    return " ".join(words)


# --- style ---------------------------------------------------------------------------------------
def use_style(font_size: int = FONT_SIZE):
    import seaborn as sns
    sns.set_theme(context="notebook", style="ticks", palette=PALETTE, font="Arial")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": font_size,
        "axes.titlesize": font_size + 2,
        "axes.titleweight": "normal",
        "axes.labelsize": font_size + 1,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size - 1,
        "legend.title_fontsize": font_size,
        "legend.frameon": False,
        "figure.titlesize": font_size + 4,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "lines.linewidth": 2.0, "lines.markersize": 7,
        "image.cmap": "viridis",
        "svg.fonttype": "none",      # editable text in SVG
        "pdf.fonttype": 42,          # editable (TrueType) text in PDF
        "savefig.bbox": "tight", "savefig.dpi": 300, "figure.dpi": 100,
    })


def save_figure(fig, rel_stem: str, source_data=None, close: bool = True, crop_to_content: bool = False) -> list:
    """Save `fig` as PNG (300 dpi) and SVG (editable text) under outputs/figures/<rel_stem>.{png,svg}.
    `source_data` (DataFrame) is written next to it as <rel_stem>_source_data.csv: the exact numbers
    plotted, as journals require."""
    import sys as _sys
    if "--only" in _sys.argv:                                      # figures/<id>.py --only <part of stem>: save that panel only
        want = _sys.argv[_sys.argv.index("--only") + 1]
        if want not in rel_stem:
            plt.close(fig); return []
    from matplotlib.text import Text
    outlined = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text() and t.get_path_effects()]
    if outlined:  # text with path effects is written to SVG as outlines, not editable text
        raise ValueError(f"text with path_effects is not editable in SVG: {outlined[:5]}")
    stem = paths()["outputs"] / "figures" / rel_stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    if source_data is not None:
        p = stem.with_name(stem.name + "_source_data.csv")
        source_data.to_csv(p, index=False)
        out.append(p)
    kw = {}
    if crop_to_content:   # 3D axes: their invisible box inflates the tight bbox; crop to drawn pixels (+ small pad)
        import io
        import numpy as np
        from matplotlib.transforms import Bbox
        fig.canvas.draw()
        tb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.4)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches=tb)
        buf.seek(0)
        img = np.asarray(plt.imread(buf))[..., :3]
        ink = (img < 0.96).any(-1)
        rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
        h = ink.shape[0]
        pad = 0.08
        x0, x1 = tb.x0 + cols[0] / 100 - pad, tb.x0 + (cols[-1] + 1) / 100 + pad
        y0, y1 = tb.y0 + (h - rows[-1] - 1) / 100 - pad, tb.y0 + (h - rows[0]) / 100 + pad
        kw = dict(bbox_inches=Bbox([[x0, y0], [x1, y1]]))
    for ext in ("png", "svg"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, **kw)
        out.append(p)
    if close:
        plt.close(fig)
    print("[figure]", *out, flush=True)
    return out
