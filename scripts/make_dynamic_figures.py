"""Spec B figures. Usage:

    python scripts/make_dynamic_figures.py results/dynamic [--types single] [--span 40]
        [--shape linear] [--traj-gamma 0.12] [--traj-headroom 20] [--cap-headroom 0]

Writes PNGs into the results folder:
  B1_gap_vs_N.png         planner - MPE gap (% of planner) vs N, one line per gamma (headline)
  B2_trajectories.png     b_t and qbar_t under planner, MPE and myopic play at N = 20
  B3_welfare_vs_cap.png   welfare vs constant cap, 12.5 marked, one panel per gamma
  B4_recovery_vs_N.png    best cap vs best fee recovery vs N
  B5_gap_heatmap.png      gap % over (headroom, gamma) at N = 20
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _style import CAT, INK2, MARKERS, MUTED, heat, line, log_n_axis, num, ordinal  # noqa: E402
from wellgame.capacity_sweep import trajectories  # noqa: E402
from wellgame.sweep import load_config  # noqa: E402

NT = (1, 2, 5, 10, 20, 50)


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


def title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold")


def base(a):
    return dict(types=a.types, span=a.span, shape=a.shape)


def fig_gap(rows, out, a, headroom=50.0, delta=0.95):
    gs = sorted({num(r["gamma"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6.8, 4))
    for g, c, m in zip(gs, ordinal(len(gs)), MARKERS):
        rs = pick(rows, gamma=g, headroom=headroom, delta=delta, **base(a))
        N = [int(r["N"]) for r in rs]
        line(ax, N, [num(r["gap_pct_pess"]) for r in rs], c, m, label=f"gamma = {g:g} (MPE)")
        ax.plot(N, [num(r["gap_pct_myopic"]) for r in rs], color=c, ls=":", lw=1.5)
    log_n_axis(ax, NT)
    ax.set_xlabel("Farmers N")
    ax.set_ylabel("Planner - MPE, % of planner welfare")
    ax.legend(frameon=False, fontsize=8)
    title(fig, f"Welfare gap vs N (dotted: myopic), headroom {headroom:g} ft, delta {delta:g}")
    ax.set_title(f"{a.types} type, span {a.span:g} ft, {a.shape} capacity", fontsize=9,
                 fontweight="normal", color=INK2)
    fig.tight_layout()
    fig.savefig(out / "B1_gap_vs_N.png", dpi=200)
    plt.close(fig)


def fig_traj(cfg, out, a, N=20, delta=0.95):
    key = (a.types, N, a.traj_gamma, a.traj_headroom, a.span, delta, a.shape)
    tr = trajectories(cfg, key)
    labels = {"planner": "Planner", "mpe_pess": "MPE (pessimistic)", "myopic": "Myopic"}
    styles = {"planner": "-", "mpe_pess": "-", "myopic": "--"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (m, d), c in zip(tr.items(), CAT):
        axes[0].plot(range(len(d["b"])), d["b"], color=c, ls=styles[m], label=labels[m])
        axes[1].step(range(len(d["qbar"])), d["qbar"], where="post", color=c, ls=styles[m], label=labels[m])
    span = a.span
    axes[0].axhline(span, color=MUTED, lw=1, ls=":")
    axes[0].text(0, span, " b_full", color=INK2, va="bottom", fontsize=8)
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Saturated thickness above b_min (ft)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Average pumping (in/season)")
    axes[1].legend(frameon=False, fontsize=8)
    title(fig, f"Trajectories, N = {N}, gamma = {a.traj_gamma:g}, headroom {a.traj_headroom:g} ft, "
               f"delta {delta:g} ({a.types} type, {a.shape})")
    fig.tight_layout()
    fig.savefig(out / "B2_trajectories.png", dpi=200)
    plt.close(fig)


def fig_cap(rows, pol, out, a, N=20, delta=0.95):
    gs = sorted({num(r["gamma"]) for r in rows})
    fig, axes = plt.subplots(1, len(gs), figsize=(4 * len(gs), 3.8))
    for ax, g in zip(axes, gs):
        sel = dict(gamma=g, headroom=a.cap_headroom, delta=delta, N=float(N), **base(a))
        s = pick(rows, **sel)
        ps = sorted(pick(pol, policy="cap", **sel), key=lambda r: num(r["value"]))
        if not s or not ps:
            continue
        s = s[0]
        Wp, Wm = num(s["W_planner"]), num(s["W_mpe_pess"])
        x = [num(r["value"]) for r in ps]
        line(ax, x, [num(r["W_pess"]) - Wm for r in ps], CAT[0], "o", label="cap, MPE (pess.)")
        ax.axhline(Wp - Wm, color=CAT[1], lw=1.5, ls="--", label="planner")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(12.5, color=INK2, lw=1, ls=":")
        ax.text(12.5, ax.get_ylim()[1], " 12.5 (URNRD)", color=INK2, va="top", fontsize=8)
        ax.set_xlabel("Constant cap c (in/season)")
        ax.set_title(f"gamma = {g:g}", fontsize=10)
    axes[0].set_ylabel("Welfare vs no-policy MPE ($/acre, lifetime)")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    title(fig, f"Welfare vs constant cap, N = {N}, headroom {a.cap_headroom:g} ft, delta {delta:g} "
               f"({a.types} type, span {a.span:g}, {a.shape})")
    fig.tight_layout()
    fig.savefig(out / "B3_welfare_vs_cap.png", dpi=200)
    plt.close(fig)


def fig_recovery(rows, out, a, delta=0.95):
    gs = sorted({num(r["gamma"]) for r in rows})
    fig, axes = plt.subplots(1, len(gs), figsize=(4 * len(gs), 3.8), sharey=True)
    for ax, g in zip(axes, gs):
        rs = [r for r in pick(rows, gamma=g, headroom=a.cap_headroom, delta=delta, **base(a))
              if num(r["gap_pct_pess"]) > 1e-6]
        N = [int(r["N"]) for r in rs]
        line(ax, N, [100 * num(r["best_cap_rec"]) for r in rs], CAT[0], "o", label="best cap")
        line(ax, N, [100 * num(r.get("cap12_5_rec")) for r in rs], CAT[2], "^", label="cap 12.5")
        line(ax, N, [100 * num(r["best_fee_rec"]) for r in rs], CAT[1], "s", label="best fee")
        ax.axhline(100, color=MUTED, lw=1, ls="--")
        ax.axhline(0, color=MUTED, lw=0.8)
        log_n_axis(ax, NT)
        ax.set_xlabel("Farmers N (only N with a positive gap)")
        ax.set_title(f"gamma = {g:g}", fontsize=10)
    axes[0].set_ylabel("Gap recovered, pessimistic MPE (%)")
    axes[-1].legend(frameon=False, fontsize=8)
    title(fig, f"Cap vs fee recovery, headroom {a.cap_headroom:g} ft, delta {delta:g} "
               f"({a.types} type, span {a.span:g}, {a.shape})")
    fig.tight_layout()
    fig.savefig(out / "B4_recovery_vs_N.png", dpi=200)
    plt.close(fig)


def fig_heat(rows, out, a, N=20, delta=0.95):
    hs = sorted({num(r["headroom"]) for r in rows})
    gs = sorted({num(r["gamma"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, shape in zip(axes, ["linear", "quadratic"]):
        grid = [[math.nan] * len(hs) for _ in gs]
        for r in pick(rows, N=float(N), delta=delta, types=a.types, span=a.span, shape=shape):
            grid[gs.index(num(r["gamma"]))][hs.index(num(r["headroom"]))] = num(r["gap_pct_pess"])
        heat(ax, fig, grid, [f"{h:g}" for h in hs], [f"{g:g}" for g in gs], fmt="{:.2f}",
             label="gap, % of planner")
        ax.set_xlabel("Headroom b_0 - b_full (ft)")
        ax.set_ylabel("gamma (ft per inch)")
        ax.set_title(f"{shape} capacity", fontsize=10)
    title(fig, f"Planner - MPE gap, N = {N}, delta {delta:g}, span {a.span:g} ft ({a.types} type)")
    fig.tight_layout()
    fig.savefig(out / "B5_gap_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--types", default="single")
    ap.add_argument("--span", type=float, default=40.0)
    ap.add_argument("--shape", default="linear")
    ap.add_argument("--traj-gamma", type=float, default=0.12)
    ap.add_argument("--traj-headroom", type=float, default=20.0)
    ap.add_argument("--cap-headroom", type=float, default=0.0)
    a = ap.parse_args()
    out = Path(a.results)
    rows, pol = read(out / "summary.csv"), read(out / "policies.csv")
    cfg = load_config(out / "config.toml")
    fig_gap(rows, out, a)
    fig_traj(cfg, out, a)
    fig_cap(rows, pol, out, a)
    fig_recovery(rows, out, a)
    fig_heat(rows, out, a)
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
