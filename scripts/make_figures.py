"""Usage: python scripts/make_figures.py results/base_sweep [--N 20] [--beta 20]

Reads summary.csv and policies.csv from a sweep and writes PNGs next to them:
  gap_heatmap.png      welfare gap (% of optimum) over β and N
  recovery_vs_beta.png best cap vs. best fee, worst-case NE, at one N
  fee_curve.png        recovery vs. fee at one (N, β), Pigouvian fee marked
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Validated default palette (dataviz reference): categorical blue/orange,
# single-hue blue ramp for magnitude, muted ink for axes.
CAP, FEE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def num(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return math.nan


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def gap_heatmap(summary, out):
    Ns = sorted({int(r["N"]) for r in summary})
    betas = sorted({num(r["beta"]) for r in summary})
    grid = [[math.nan] * len(betas) for _ in Ns]
    for r in summary:
        grid[Ns.index(int(r["N"]))][betas.index(num(r["beta"]))] = num(r["gap_pct"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    im = ax.imshow(grid, cmap=SEQ, aspect="auto", origin="lower", vmin=0)
    ax.set_xticks(range(len(betas)), [f"{b:g}" for b in betas])
    ax.set_yticks(range(len(Ns)), [str(n) for n in Ns])
    ax.set_xlabel("β (ft of lift per acre-inch of average pumping)")
    ax.set_ylabel("Farmers N")
    ax.set_title("Welfare lost to selfish pumping (% of optimum, worst-case NE)")
    ax.grid(False)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if not math.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > 0.6 * max(max(r) for r in grid) else INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("gap, % of W_opt", color=INK2)
    fig.tight_layout()
    fig.savefig(out / "gap_heatmap.png", dpi=200)
    plt.close(fig)


def recovery_vs_beta(summary, out, N):
    rows = sorted((r for r in summary if int(r["N"]) == N), key=lambda r: num(r["beta"]))
    rows = [r for r in rows if num(r["gap"]) > 1e-9]   # recovery undefined with no gap
    if not rows:
        print(f"recovery_vs_beta: no positive gap at N={N}; skipped")
        return
    b = [num(r["beta"]) for r in rows]
    cap = [100 * num(r["cap_recovery_worst"]) for r in rows]
    fee = [100 * num(r["fee_recovery_worst"]) for r in rows]
    # Recovery is a ratio; when the gap is tiny a bad policy can score -1000%.
    # Clip the axis and label those points rather than let them flatten the plot.
    LO, HI = -60, 110
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for ys, color, marker, label in [(cap, CAP, "o", "Best cap"), (fee, FEE, "s", "Best fee")]:
        clipped = [min(max(y, LO + 4), HI) for y in ys]
        ax.plot(b, clipped, color=color, lw=2, marker=marker, ms=6, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        for x, y in zip(b, ys):
            if y < LO + 4:
                ax.annotate(f"{y:,.0f}%", (x, LO + 4), xytext=(6, -2), textcoords="offset points",
                            color=INK2, fontsize=8, va="center")
    ax.set_ylim(LO, HI)
    ax.axhline(100, color=MUTED, lw=1, ls="--")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("β (only values with a positive gap; off-scale values labeled)")
    ax.set_ylabel("Gap recovered (%)")
    ax.set_title(f"Share of the welfare gap each policy recovers, N = {N}")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "recovery_vs_beta.png", dpi=200)
    plt.close(fig)


def fee_curve(policies, summary, out, N, beta):
    rows = [r for r in policies if int(r["N"]) == N and num(r["beta"]) == beta and r["policy"] == "fee"]
    if not rows:
        print(f"fee_curve: no rows at N={N}, beta={beta}; skipped")
        return
    rows.sort(key=lambda r: num(r["value"]))
    tau = [num(r["value"]) for r in rows]
    worst = [100 * num(r["recovery_worst"]) for r in rows]
    best = [100 * num(r["recovery_best"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.fill_between(tau, worst, best, color=FEE, alpha=0.18, lw=0, label="range across pure NE")
    ax.plot(tau, worst, color=FEE, lw=2, label="worst-case NE")
    s = next(r for r in summary if int(r["N"]) == N and num(r["beta"]) == beta)
    pig = num(s["pigouvian_fee"])
    if not math.isnan(pig):
        ax.axvline(pig, color=INK2, lw=1, ls=":")
        ax.text(pig, ax.get_ylim()[1], " Pigouvian", color=INK2, va="top", fontsize=9)
    ax.axhline(100, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("Fee τ ($ per acre-inch, rebated)")
    ax.set_ylabel("Gap recovered (%)")
    ax.set_title(f"Fee schedule, N = {N}, β = {beta:g}")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fee_curve.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--N", type=int, default=None, help="N for the 1-D plots (default: largest)")
    ap.add_argument("--beta", type=float, default=None, help="beta for the fee curve (default: largest)")
    a = ap.parse_args()
    out = Path(a.results)
    summary, policies = read(out / "summary.csv"), read(out / "policies.csv")
    N = a.N or max(int(r["N"]) for r in summary)
    beta = a.beta if a.beta is not None else max(num(r["beta"]) for r in summary)
    gap_heatmap(summary, out)
    recovery_vs_beta(summary, out, N)
    fee_curve(policies, summary, out, N, beta)
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
