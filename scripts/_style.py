"""Shared figure style (dataviz reference palette, light mode)."""

import math

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# categorical slots in fixed order: blue, orange, aqua, yellow
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
# ordinal blue ramp (dark -> light) for ordered series such as w or gamma
ORD = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7"]
MARKERS = ["o", "s", "^", "D", "v"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.markersize": 6,
})


def ordinal(n):
    """n colors from the ordinal ramp, spread across it."""
    if n == 1:
        return [ORD[1]]
    return [ORD[round(i * (len(ORD) - 1) / (n - 1))] for i in range(n)]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def line(ax, x, y, color, marker="o", **kw):
    return ax.plot(x, y, color=color, marker=marker, markeredgecolor=SURFACE,
                   markeredgewidth=1.5, **kw)


def log_n_axis(ax, ticks=(1, 2, 3, 5, 10, 20, 35, 50)):
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [str(t) for t in ticks])
    ax.minorticks_off()


def heat(ax, fig, grid, xt, yt, fmt="{:.1f}", label=""):
    vals = [v for row in grid for v in row if not math.isnan(v)]
    vmax = max(vals) if vals and max(vals) > 0 else 1.0
    im = ax.imshow(grid, cmap=SEQ, aspect="auto", origin="lower", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(xt)), xt)
    ax.set_yticks(range(len(yt)), yt)
    ax.grid(False)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if not math.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > 0.6 * vmax else INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(label, color=INK2)
    return im
