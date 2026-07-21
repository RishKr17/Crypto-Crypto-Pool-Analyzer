"""Shared matplotlib styling: validated categorical palette (blue/orange/aqua
for crypto-crypto / crypto-stable / stable-stable), muted chrome, thin marks.
"""
import matplotlib.pyplot as plt
import matplotlib as mpl

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

CATEGORY_COLOR = {
    "crypto-crypto": "#2a78d6",   # slot 1 blue
    "crypto-stable": "#eb6834",   # slot 2 orange
    "stable-stable": "#1baf7a",   # slot 3 aqua
}
CATEGORY_ORDER = ["crypto-crypto", "crypto-stable", "stable-stable"]
CATEGORY_LABEL = {
    "crypto-crypto": "Crypto-Crypto",
    "crypto-stable": "Crypto-Stable",
    "stable-stable": "Stable-Stable",
}

DIVERGING_POS = "#2a78d6"
DIVERGING_NEG = "#e34948"
DIVERGING_MID = "#f0efec"

SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_SECONDARY,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 130,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
    })


def style_axes(ax):
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_axisbelow(True)
