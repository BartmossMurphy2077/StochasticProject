"""Shared "midnight" figure theme for the project's notebooks and slides.

Call :func:`apply_theme` once at the top of a notebook. The helpers draw the
recurring decorations (glowing lines, gradient fills, titles, KPI tiles) so the
notebooks only contain the data and the mathematics.

Colour roles are fixed across figures: ``CYAN`` = exact grid simulation,
``CORAL`` = Euler-Maruyama, ``MINT`` = exact one-step sampling, ``THEORY`` =
theoretical curves (always dashed). ``MAGENTA`` marks warnings such as
negative prices.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.ticker import LogLocator, NullFormatter

# ---- Palette --------------------------------------------------------------
BG = "#0b1020"          # figure and axes background
PANEL = "#121a30"       # tiles and label pills
INK = "#eef2fb"         # primary text
INK_SOFT = "#8b95b3"    # secondary text, ticks
GRID = "#1d2742"        # gridlines
CYAN = "#4cc9f0"
CORAL = "#ff7b54"
MINT = "#2ee6a6"
MAGENTA = "#f72585"
GOLD = "#ffd166"
VIOLET = "#7b5cff"
THEORY = "#f5f7ff"

# Sequential colormap for "price level" encodings (low -> high).
NEBULA = LinearSegmentedColormap.from_list("nebula", ["#3a0ca3", VIOLET, CYAN, MINT])

THEORY_STYLE = dict(color=THEORY, linestyle=(0, (4, 3)), linewidth=1.3, alpha=0.9)


def _first_font(*names):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((name for name in names if name in installed), "DejaVu Sans")


def apply_theme():
    """Set matplotlib defaults for the midnight theme."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": BG,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "font.family": _first_font("Segoe UI", "Helvetica Neue", "Helvetica", "Arial"),
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_SOFT,
            "axes.labelsize": 9.5,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": INK,
            "mathtext.fontset": "dejavusans",
        }
    )


# ---- Marks -----------------------------------------------------------------
def glow(ax, x, y, color, linewidth=2.0, layers=7, spread=1.9, strength=0.045, zorder=3, **kwargs):
    """Plot a line with a soft neon glow: wide transparent copies under a crisp core."""
    for i in range(layers, 0, -1):
        ax.plot(x, y, color=color, linewidth=linewidth + i * spread, alpha=strength,
                solid_capstyle="round", zorder=zorder - 0.1, **{k: v for k, v in kwargs.items() if k == "linestyle"})
    return ax.plot(x, y, color=color, linewidth=linewidth, zorder=zorder, **kwargs)[0]


def glow_points(ax, x, y, color, size=46, zorder=4, label=None, marker="o"):
    """Scatter points with a halo and a dark ring so they stand out on lines."""
    ax.scatter(x, y, s=size * 5, color=color, alpha=0.10, linewidths=0, zorder=zorder - 0.2, marker=marker)
    ax.scatter(x, y, s=size * 2.2, color=color, alpha=0.18, linewidths=0, zorder=zorder - 0.1, marker=marker)
    return ax.scatter(x, y, s=size, color=color, edgecolors=BG, linewidths=1.4, zorder=zorder, label=label, marker=marker)


def gradient_fill(ax, x, y, color, baseline, alpha=0.45, zorder=1):
    """Fill between a curve and a baseline with a vertical fade (linear axes only)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    top = float(np.max(y))
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = to_rgba(color)[:3]
    fade = np.linspace(0, 1, 256) ** 1.6
    rgba[:, 0, 3] = alpha * (fade if top >= baseline else fade[::-1])
    lo, hi = sorted((baseline, top))
    image = ax.imshow(rgba, extent=(x.min(), x.max(), lo, hi), origin="lower", aspect="auto", zorder=zorder)
    clip = Polygon(np.column_stack([np.r_[x[0], x, x[-1]], np.r_[baseline, y, baseline]]),
                   closed=True, facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    image.set_clip_path(clip)
    return image


def theory(ax, x, y, label=None, zorder=5):
    return ax.plot(x, y, label=label, zorder=zorder, **THEORY_STYLE)[0]


def pill(ax, x, y, text, color=INK, xytext=(10, 0), ha="left", fontsize=8.5, coords="data"):
    """A rounded label box, optionally pointing at (x, y)."""
    return ax.annotate(
        text, (x, y), xycoords=coords, xytext=xytext, textcoords="offset points", ha=ha, va="center",
        fontsize=fontsize, color=INK, zorder=10,
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.6", facecolor=PANEL, edgecolor=color, linewidth=1),
    )


# ---- Text and layout -------------------------------------------------------
def headline(ax, title, subtitle=None):
    """Bold left-aligned title with a small accent bar and an optional subtitle."""
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=8.8, color=INK_SOFT, va="bottom")


def figure_header(fig, title, subtitle=None, y=0.995):
    fig.text(0.012, y, title, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, y - 0.045, subtitle, ha="left", va="top", fontsize=10, color=INK_SOFT)


def kpi(fig, rect, value, label, accent):
    """A stat tile: an accent bar, a big value and a caption, inside rect (figure coords)."""
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.08", transform=ax.transAxes,
                                facecolor=PANEL, edgecolor=GRID, linewidth=1))
    ax.add_patch(FancyBboxPatch((0.06, 0.80), 0.16, 0.05, boxstyle="round,pad=0,rounding_size=0.02",
                                transform=ax.transAxes, facecolor=accent, edgecolor="none"))
    ax.text(0.06, 0.45, value, transform=ax.transAxes, fontsize=21, fontweight="bold", color=INK, va="center")
    ax.text(0.06, 0.16, label, transform=ax.transAxes, fontsize=8.8, color=INK_SOFT, va="center")
    return ax


def log_axes(ax, x=True, y=True):
    """Log axes with gridlines at the decades only."""
    for flag, axis in ((x, ax.xaxis), (y, ax.yaxis)):
        if flag:
            axis.set_minor_formatter(NullFormatter())
            axis.set_major_locator(LogLocator(base=10))
    ax.grid(True, which="major")
    ax.grid(False, which="minor")


def rounded_barh(ax, labels, values, colors, thickness=15):
    """Horizontal bars with a rounded, glowing end, drawn from a zero baseline.

    Each bar is a thick round-capped line; the axes clip the cap that would
    stick out left of zero, so the baseline end stays square.
    """
    for i, (value, color) in enumerate(zip(values, colors)):
        for extra, alpha in ((12, 0.07), (6, 0.14)):
            ax.plot([0, value], [i, i], color=color, linewidth=thickness + extra, alpha=alpha, solid_capstyle="round")
        ax.plot([0, value], [i, i], color=color, linewidth=thickness, solid_capstyle="round")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlim(left=0)


def legend(ax, **kwargs):
    kwargs.setdefault("loc", "upper left")
    return ax.legend(handlelength=1.8, borderaxespad=0.2, **kwargs)


def save(fig, folder: Path, name: str):
    fig.savefig(Path(folder) / f"{name}.png")
