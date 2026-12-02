"""Spec A figures. Usage:

    python scripts/make_compact_figures.py results/compact [--two results/compact_two_types]
        [--P 100] [--theta 1.0] [--beta 0.1]

Writes PNGs into the results folder:
  A1_poa_pos_vs_N.png     PoA and PoS vs N, one line per w            (headline)
  A2_n_ne_vs_N.png        number of pure NE vs N
  A3_recovery_vs_N.png    cap vs fee recovery vs N, worst-NE baseline
  A4_gap_heatmap.png      gap % over (P, theta) at N = 20, w = 0.5
  A5_br_worst_share.png   share of BR runs ending at the worst NE
  A6_incidence.png        two-type welfare change by type, cap vs fee (needs --two)
Both choice grids ({6,12,18} and {6,9,12,15,18}) are shown side by side.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import CAT, INK2, MARKERS, MUTED, heat, line, log_n_axis, num, ordinal  # noqa: E402

GRIDS = [("False", "Levels {6, 12, 18}"), ("True", "Levels {6, 9, 12, 15, 18}")]
NT = (2, 3, 5, 10, 20, 35, 50)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pick(rows, **kw):
    def ok(r):
        for k, v in kw.items():
            if isinstance(v, str):
                if r[k] != v:
                    return False
            elif abs(num(r[k]) - v) > 1e-9:
                return False
        return True
    return sorted((r for r in rows if ok(r)), key=lambda r: int(r["N"]))


def sl(a):
    return dict(P=a.P, theta=a.theta, beta=a.beta)


def title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold")


def fig_poa(rows, out, a):
    ws = sorted({num(r["w"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (g, name) in zip(axes, GRIDS):
        for w, c, m in zip(ws, ordinal(len(ws)), MARKERS):
            rs = pick(rows, fine_grid=g, w=w, **sl(a))
            N = [int(r["N"]) for r in rs]
            line(ax, N, [num(r["PoA"]) for r in rs], c, m,
                 label=f"w = {w:g}" + (" (hard)" if w == 0 else ""))
            ax.plot(N, [num(r["PoS"]) for r in rs], color=c, ls="--", lw=1.2)
        log_n_axis(ax, NT)
        ax.set_xlabel("Farmers N")
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("W_opt / W_NE\n(solid: PoA, worst NE; dashed: PoS, best NE)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=len(l))
    title(fig, f"Price of Anarchy and Stability, P = ${a.P:g}/acre, theta = {a.theta:g}, beta = {a.beta:g}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "A1_poa_pos_vs_N.png", dpi=200)
    plt.close(fig)


def fig_nne(rows, out, a):
    ws = sorted({num(r["w"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (g, name) in zip(axes, GRIDS):
        for w, c, m in zip(ws, ordinal(len(ws)), MARKERS):
            rs = pick(rows, fine_grid=g, w=w, **sl(a))
            line(ax, [int(r["N"]) for r in rs], [int(r["n_ne"]) for r in rs], c, m, label=f"w = {w:g}")
        log_n_axis(ax, NT)
        ax.set_xlabel("Farmers N")
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("Pure Nash equilibria (count states)")
    axes[1].legend(frameon=False)
    title(fig, f"Number of pure NE, P = ${a.P:g}/acre, theta = {a.theta:g}, beta = {a.beta:g}")
    fig.tight_layout()
    fig.savefig(out / "A2_n_ne_vs_N.png", dpi=200)
    plt.close(fig)


def fig_recovery(rows, out, a):
    LO, HI = -60, 115
    series = [("cap9_rec_worst", "Cap 9 in"), ("cap12.5_rec_worst", "Cap 12.5 in"),
              ("fee_rec_worst", "Best fee")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    for i, w in enumerate([0.0, 0.5]):
        for j, (g, name) in enumerate(GRIDS):
            ax = axes[i, j]
            rs = pick(rows, fine_grid=g, w=w, **sl(a))
            N = [int(r["N"]) for r in rs]
            for (col, lab), c, m in zip(series, CAT, MARKERS):
                ys = [100 * num(r[col]) for r in rs]
                line(ax, N, [min(max(y, LO + 4), HI) for y in ys], c, m, label=lab)
                for x, y in zip(N, ys):
                    if y < LO + 4:
                        ax.annotate(f"{y:,.0f}%", (x, LO + 4), xytext=(3, 6),
                                    textcoords="offset points", color=INK2, fontsize=7)
            ax.axhline(100, color=MUTED, lw=1, ls="--")
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.set_ylim(LO, HI)
            log_n_axis(ax, NT)
            ax.set_title(f"{name}, w = {w:g}", fontsize=10)
            if j == 0:
                ax.set_ylabel("Gap recovered, worst NE (%)")
            if i == 1:
                ax.set_xlabel("Farmers N")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=len(l))
    title(fig, f"Cap vs fee: worst-NE gap recovered, P = ${a.P:g}, theta = {a.theta:g}, "
               f"beta = {a.beta:g} (off-scale values labeled)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "A3_recovery_vs_N.png", dpi=200)
    plt.close(fig)


def fig_heat(rows, out, a, N=20, w=0.5):
    Ps = sorted({num(r["P"]) for r in rows})
    ths = sorted({num(r["theta"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (g, name) in zip(axes, GRIDS):
        grid = [[math.nan] * len(Ps) for _ in ths]
        for r in pick(rows, fine_grid=g, N=float(N), w=w, beta=a.beta):
            grid[ths.index(num(r["theta"]))][Ps.index(num(r["P"]))] = num(r["gap_pct_worst"])
        heat(ax, fig, grid, [f"{p:g}" for p in Ps], [f"{t:g}" for t in ths], label="gap, % of W_opt")
        ax.set_xlabel("Penalty P ($/acre per farmer)")
        ax.set_ylabel("theta (threshold / 12.5 in)")
        ax.set_title(name, fontsize=10)
    title(fig, f"Welfare gap at the worst NE (% of optimum), N = {N}, w = {w:g}, beta = {a.beta:g}")
    fig.tight_layout()
    fig.savefig(out / "A4_gap_heatmap.png", dpi=200)
    plt.close(fig)


def fig_br(rows, out, a):
    ws = sorted({num(r["w"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (g, name) in zip(axes, GRIDS):
        for w, c, m in zip(ws, ordinal(len(ws)), MARKERS):
            rs = pick(rows, fine_grid=g, w=w, **sl(a))
            N = [int(r["N"]) for r in rs]
            line(ax, N, [100 * num(r["br18_worst_share"]) for r in rs], c, m, label=f"w = {w:g}")
            ax.plot(N, [100 * num(r["br12_worst_share"]) for r in rs], color=c, ls=":", lw=1.5)
        log_n_axis(ax, NT)
        ax.set_ylim(-5, 105)
        ax.set_xlabel("Farmers N")
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("BR runs ending at the worst NE (%)")
    axes[1].legend(frameon=False, loc="center right", fontsize=8)
    title(fig, "Best-response dynamics, 50 random orders "
               f"(solid: all start at 18, dotted: at 12), P = ${a.P:g}, theta = {a.theta:g}")
    fig.tight_layout()
    fig.savefig(out / "A5_br_worst_share.png", dpi=200)
    plt.close(fig)


def fig_incidence(rows, out, a, N=20, w=0.5):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    pols = [("cap9", "Cap 9 in"), ("cap12.5", "Cap 12.5 in"), ("fee", "Best fee (rebated)")]
    for ax, (g, name) in zip(axes, GRIDS):
        rs = pick(rows, fine_grid=g, N=float(N), w=w, **sl(a))
        if not rs:
            ax.set_title(f"{name}: no data", fontsize=10)
            continue
        r = rs[0]
        types = [k[4:-3] for k in r if k.startswith("wpa_") and k.endswith("_ne")]
        width = 0.8 / len(pols)
        for k, ((tag, lab), c) in enumerate(zip(pols, CAT)):
            ys = [num(r[f"wpa_{t}_{tag}"]) - num(r[f"wpa_{t}_ne"]) for t in types]
            xs = [i + (k - 1) * width for i in range(len(types))]
            ax.bar(xs, ys, width * 0.92, color=c, label=lab)
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:+.0f}", ha="center", va="bottom" if y >= 0 else "top",
                        fontsize=8, color=INK2)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(types)), [t.replace("_", " ") for t in types])
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("Change vs worst no-policy NE ($/acre)")
    axes[1].legend(frameon=False, fontsize=8)
    title(fig, f"Who gains: two soil types, N = {N}, P = ${a.P:g}, theta = {a.theta:g}, w = {w:g}")
    fig.tight_layout()
    fig.savefig(out / "A6_incidence.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--two", default=None, help="two-type results folder, for figure 6")
    ap.add_argument("--P", type=float, default=100.0)
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    a = ap.parse_args()
    out = Path(a.results)
    rows = read(out / "summary.csv")
    fig_poa(rows, out, a)
    fig_nne(rows, out, a)
    fig_recovery(rows, out, a)
    fig_heat(rows, out, a)
    fig_br(rows, out, a)
    if a.two:
        fig_incidence(read(Path(a.two) / "summary.csv"), out, a)
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
