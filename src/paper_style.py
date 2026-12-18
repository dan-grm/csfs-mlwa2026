"""
Shared look of the paper figures (MLWA, single-column CAS template, text width ~17.5 cm).

One place for
  - the paper's method names (``method_label``): internal config / method ids -> names in the text,
  - figure sizes (``FULL_W`` / ``HALF_W`` ... in inches, drawn at printed size, fonts 7.5-8 pt),
  - a colour-blind-safe palette (Okabe-Ito) with a fixed colour / marker / line style per method,
  - ``use_style()`` (src/mplstyles/paper.mplstyle) and ``save()`` (vector PDF + 300 dpi PNG).

Every analysis script that draws a paper figure imports from here; do not re-define method names
or colours elsewhere.
"""

from __future__ import annotations

from pathlib import Path

STYLE = Path(__file__).resolve().parent / "mplstyles" / "paper.mplstyle"

CM = 1 / 2.54
FULL_W = 17.5 * CM          # \linewidth
HALF_W = 8.5 * CM           # subfigure 0.49\linewidth
THREE_Q_W = 13.0 * CM       # 0.75\linewidth
FOUR_FIFTH_W = 14.0 * CM    # 0.8\linewidth
CD_W = THREE_Q_W            # every critical-difference diagram (labels need the width)

# ---------------------------------------------------------------------------------------------
# Colour semantics (one meaning per colour, paper-wide):
#   * hue identifies a METHOD, and the hue family its kind:
#       cool (blue / sky / bluish green) = CSFS variants,
#       warm (vermillion / orange / reddish purple) = the wrapper and filter competitors,
#       black and earth tones (olive / brown / wine) = the literature baselines;
#   * results of CSFS itself that are not a method comparison (anchor cost, CSFS-auto kept
#     shares and keep rates) use CSFS blue or the CSFS_RAMP built on it;
#   * everything that is not a method is neutral grey: literature data (NEUTRAL), ablation arms
#     that were not adopted (ABLATION, dashed), ordinal settings such as budgets (NEUTRAL_RAMP).
# Okabe-Ito (colour-blind safe) + two Tol "muted" extras (olive, wine) for >8 categories; every
# figure that must tell methods apart also varies marker and line style (method_style).
# ---------------------------------------------------------------------------------------------
BLUE, ORANGE, GREEN, VERMILLION = "#0072B2", "#E69F00", "#009E73", "#D55E00"
PURPLE, SKY, YELLOW, BLACK, GREY = "#CC79A7", "#56B4E9", "#F0E442", "#000000", "#999999"
BROWN, WINE, OLIVE = "#8C6D31", "#882255", "#999933"
INK, MUTED, GRIDC = "#1a1a1a", "#666666", "#e3e3e3"

NEUTRAL = "#8c8c8c"      # non-method data (e.g. literature counts)
ABLATION = GREY          # CSFS ablation arms that were not adopted; draw dashed
NEUTRAL_RAMP = ["#c8c8c8", "#969696", "#636363", "#303030"]           # ordinal, light = small
CSFS_RAMP = ["#f2f2f2", "#cfe3f1", "#93c3e3", "#4a9acd", BLUE, "#00466e"]  # 0 -> 1, ends dark blue

# ---------------------------------------------------------------------------------------------
# Method names. Keys are every spelling used by the benchmark (snake_case configs) and by the
# renewables pipeline (kebab-case methods). Values are the names used in the paper text.
# ---------------------------------------------------------------------------------------------
_CANON = {
    "csfs_balanced": "CSFS",
    "csfs_quality": "CSFS (margin 0%)",
    "csfs_fast": "CSFS (margin 5%)",
    "csfs_balanced_adaptive": "CSFS-auto",
    "csfs_auto": "CSFS-auto",
    "csfs_balanced_singletons": "CSFS (singletons)",
    "csfs_quality_singletons": "CSFS (margin 0%, singletons)",
    "csfs_balanced_random": "CSFS (random blocks)",
    "csfs_balanced_tight": "CSFS (margin 1%)",
    "sfs_backward": "SFS",
    "filter_mutinfo": "Filter (MI)",
    "mutual_info": "Filter (MI)",
    "filter_fvalue": "Filter (F-value)",
    "f_value": "Filter (F-value)",
    "mrmr": "mRMR",
    "boruta": "Boruta",
    "powershap": "PowerSHAP",
    "stability": "Stability sel.",
    "allfeat": "All features",
    # RE3 clustering-ablation arms (block construction of CSFS)
    "hierarchical (default)": "hierarchical (default)",
    "hierarchical": "hierarchical (default)",
    "feature_importance": "feature importance",
    "kmedoids": "k-medoids",
    "random": "random",
    "singletons": "singletons",
}
METHOD_LABELS = {**_CANON, **{k.replace("_", "-"): v for k, v in _CANON.items()}}


def method_label(name: str) -> str:
    """Paper name of an internal method / config id (unknown ids are returned unchanged)."""
    return METHOD_LABELS.get(name, METHOD_LABELS.get(str(name).replace("-", "_"), name))


# Fixed per-method style (colour, marker, line style): wrappers solid, filters dashed,
# literature baselines dotted, so lines stay distinguishable without colour. CSFS-auto is CSFS
# with the adaptive stopping rule: same colour as CSFS, told apart by its star marker.
_STYLE = {
    "CSFS": (BLUE, "o", "-"),
    "CSFS-auto": (BLUE, "*", "-"),
    "CSFS (margin 0%)": (SKY, "^", "-"),
    "CSFS (margin 5%)": (GREEN, "v", "-"),
    "CSFS (singletons)": (ABLATION, "o", "--"),
    "CSFS (margin 0%, singletons)": (ABLATION, "^", "--"),
    "CSFS (random blocks)": (ABLATION, "s", "--"),
    "CSFS (margin 1%)": (ABLATION, "D", "--"),
    "SFS": (VERMILLION, "s", "-"),
    "Filter (F-value)": (ORANGE, "D", "--"),
    "Filter (MI)": (PURPLE, "P", "--"),
    "mRMR": (BLACK, "X", ":"),
    "Boruta": (OLIVE, "h", ":"),
    "PowerSHAP": (BROWN, "p", ":"),
    "Stability sel.": (WINE, "d", ":"),
}


def method_style(name: str) -> dict:
    """matplotlib kwargs (color, marker, linestyle) for a method id or paper name."""
    c, m, ls = _STYLE.get(method_label(name), (GREY, "o", "-"))
    return {"color": c, "marker": m, "linestyle": ls}


def method_color(name: str) -> str:
    return method_style(name)["color"]


# Sort key: the paper's method order (wrappers, filters, literature baselines).
_ORDER = ["CSFS", "CSFS-auto", "CSFS (margin 0%)", "CSFS (margin 5%)", "CSFS (singletons)",
          "CSFS (margin 0%, singletons)", "CSFS (random blocks)", "SFS", "Filter (F-value)",
          "Filter (MI)", "mRMR", "Boruta", "PowerSHAP", "Stability sel."]


def method_order(name: str) -> int:
    lab = method_label(name)
    return _ORDER.index(lab) if lab in _ORDER else len(_ORDER)


METRIC_LABELS = {"r2": "R²", "macro_f1": "macro-F1", "accuracy": "accuracy",
                 "balanced_accuracy": "balanced acc."}


def use_style() -> None:
    """Reset rcParams (dataset loaders may change them) and apply the paper style."""
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.style.use(STYLE)


def style_axes(ax, grid: str | None = "y") -> None:
    """Light grid behind the data; top/right spines are off via the style file."""
    if grid:
        ax.grid(True, axis=grid, color=GRIDC, lw=0.5)
    ax.set_axisbelow(True)


TEX_COLORS = {"csfsblue": BLUE, "neutral": NEUTRAL, "ablation": ABLATION, "ink": INK, "muted": MUTED}


def write_tex_colors(path: str | Path) -> None:
    """Write \\definecolor lines for the palette roles, so TikZ figures share the plot colours."""
    lines = ["% Generated by src/paper_style.py (write_tex_colors); do not edit by hand."]
    lines += [f"\\definecolor{{{k}}}{{HTML}}{{{v.lstrip('#').upper()}}}" for k, v in TEX_COLORS.items()]
    Path(path).write_text("\n".join(lines) + "\n")


def save(fig, path: str | Path, png: bool = True) -> None:
    """Write ``<stem>.pdf`` (vector) and ``<stem>.png`` (300 dpi) next to each other."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    fig.savefig(stem.with_suffix(".pdf"))
    if png:
        fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
