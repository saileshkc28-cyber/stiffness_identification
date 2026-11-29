"""Shared look for all analysis figures (slide-ready PNGs)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#0b0b0b"        # titles, values
INK_2 = "#52514e"      # axis labels, notes
GRID = "#e4e3df"
BLUE = "#2a78d6"       # posterior / inferred quantity
ORANGE = "#eb6834"     # measured data
AQUA = "#1baf7a"       # analytic check
VIOLET = "#6250d6"
ZONE = ["#2a78d6", "#eb6834", "#1baf7a"]   # zone 1, 2, 3 in every multi-zone figure

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})
