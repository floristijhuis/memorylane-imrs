"""Shared look of the paper figures: fonts, line widths, colours, mm-based placement, small drawing helpers, saving.

All figures are drawn at final print size (180 mm full width, 89 mm single column), with
positions in mm from the bottom-left corner of the canvas. Never rescale the exported files.

Used by: `memorylane_imrs.figures.rsa`, `memorylane_imrs.plotting` and the analysis notebooks.
"""

import logging

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import offset_copy
from scipy import stats

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

MM = 1 / 25.4                                  # inches per mm

# --- Fonts and lines ---
FONT_STACK = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
FONT = next(f for f in FONT_STACK if f in {font.name for font in font_manager.fontManager.ttflist})
FS = 7              # all text
FS_STAR = 8         # significance stars (optically smaller than letters, so 1 pt larger)
FS_TITLE = 8        # panel titles
FS_LETTER = 10      # panel letters (bold)
LW_AX = 0.6         # spines, ticks
LW = 0.5            # arrows, brackets, lines inside panels

# --- Colours ---
NEG = "#AA3377"     # negative memories (non-rescripted)
POS = "#228833"     # positive memories
RESC = "#DA9CA7"    # negative memories, rescripted


def set_style():
    """Matplotlib settings shared by all paper figures (7 pt Arial, thin black axes, editable text in PDF/SVG)."""
    plt.style.use("default")
    mpl.rcParams.update({
        "axes.grid": False, "axes.facecolor": "white", "axes.edgecolor": "black",
        "axes.labelcolor": "black", "text.color": "black",
        "xtick.color": "black", "ytick.color": "black",
        "font.family": "sans-serif", "font.sans-serif": FONT_STACK,
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.linewidth": LW_AX,
        "xtick.major.width": LW_AX, "ytick.major.width": LW_AX,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
        "axes.spines.top": False, "axes.spines.right": False,
        "mathtext.fontset": "custom", "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic", "mathtext.sf": FONT,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 200,
    })


# --- Placement in mm ---

def new_figure(width_mm, height_mm):
    """Apply the style and return an empty figure of the given size."""
    set_style()
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def size_mm(fig):
    """(width, height) of a figure in mm."""
    width_in, height_in = fig.get_size_inches()
    return width_in / MM, height_in / MM


def ax_mm(fig, x, y, w, h, **kwargs):
    """Axes at (x, y) with size (w, h), all in mm from the bottom-left corner."""
    width, height = size_mm(fig)
    return fig.add_axes([x / width, y / height, w / width, h / height], **kwargs)


def text_mm(fig, x, y, s, **kwargs):
    """Figure text at (x, y) mm."""
    width, height = size_mm(fig)
    return fig.text(x / width, y / height, s, **kwargs)


def panel_letter(fig, letter, x, y_top):
    """Bold panel letter with its top at y_top mm."""
    return text_mm(fig, x, y_top, letter, fontsize=FS_LETTER, fontweight="bold", ha="left", va="top")


def place_image(fig, img, x, y, w, h):
    """Place an RGBA array (e.g. a brain render) centred in a mm box, aspect ratio preserved."""
    ax = ax_mm(fig, x, y, w, h)
    ax.imshow(img, interpolation="lanczos")
    ax.set_aspect("equal")
    ax.set_anchor("C")
    ax.axis("off")
    return ax


# --- Statistics shown in panels ---

def stars(p):
    """Significance label: '***' (p < .001), '**' (< .01), '*' (< .05) or 'n.s.'."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def ci95(y):
    """Half-width of the t-based 95% confidence interval of the mean."""
    y = np.asarray(y)
    return y.std(ddof=1) / np.sqrt(len(y)) * stats.t.ppf(0.975, len(y) - 1)


# --- Drawing helpers ---

def glyph_center(label, size):
    """Vertical centre (pt above the baseline) of a text label; used to centre stars on a reference point."""
    ext = TextPath((0, 0), label, size=size, prop=FontProperties(family=FONT_STACK)).get_extents()
    return (ext.y0 + ext.y1) / 2


def bracket(ax, label, x0, x1, y, h, center_pt=3.0):
    """Significance bracket from x0 to x1 at height y (ticks of length h), label centred center_pt above it."""
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color="black", lw=LW, clip_on=False)
    size = FS if label == "n.s." else FS_STAR
    transform = offset_copy(ax.transData, fig=ax.figure, y=center_pt - glyph_center(label, size), units="points")
    ax.text((x0 + x1) / 2, y, label, ha="center", va="baseline", fontsize=size, transform=transform, clip_on=False)


def half_violin(ax, y, x0, side, color, lim, width=0.24, alpha=0.45, outline_lw=None):
    """One-sided KDE of `y` starting at x0 (side -1 = left, 1 = right), evaluated within `lim`.

    The tails are cut where the density drops below 3% of its maximum; `outline_lw` adds an outline.
    """
    grid = np.linspace(*lim, 300)
    dens = stats.gaussian_kde(y)(grid)
    keep = dens > 0.03 * dens.max()
    grid, dens = grid[keep], dens[keep]
    xc = x0 + side * dens / dens.max() * width
    ax.fill_betweenx(grid, x0, xc, color=color, alpha=alpha, lw=0, zorder=1)
    if outline_lw:
        ax.plot(xc, grid, color=color, lw=outline_lw, zorder=1.5, solid_capstyle="round")


def beeswarm(y, dy, dx):
    """x offsets for a compact beeswarm: values in the same y-bin (size dy) sit side by side, dx apart."""
    offsets = np.zeros(len(y))
    bins = np.round(np.asarray(y) / dy).astype(int)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        offsets[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * dx
    return offsets


# --- Saving ---

def save_figure(fig, out_stem):
    """Save as PDF, SVG and PNG (600 dpi for embedded renders; no tight bounding box, so the size is exact)."""
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=600)
    # mathtext glyphs are written with the resolved font name; use the full font stack instead
    svg = open(f"{out_stem}.svg").read()
    svg = svg.replace(f"font-family: '{FONT}'", f"font-family: {', '.join(repr(f) for f in FONT_STACK)}, sans-serif")
    open(f"{out_stem}.svg", "w").write(svg)
