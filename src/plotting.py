"""Shared plot style and fixed colours (one colour per model, same in every figure).
Line style encodes the sample: solid = nominal (Monash test set), dashed = shifted (CR off)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {  # fixed categorical order, never cycled
    "BDT (Nch, <pT>)": "#257de0",
    "BDT (3 obs.)": "#f47230",
    "MLP classifier": "#00b894",
    "Flow 1D": "#f2a600",
    "Flow 2D": "#ee7fac",
}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def diagonal(ax, lo, hi, label=None):
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=":", label=label, zorder=0)
