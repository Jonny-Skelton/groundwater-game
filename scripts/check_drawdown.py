"""Sanity report for the Theis drawdown matrix. Prints; asserts nothing.

Usage: python scripts/check_drawdown.py [configs/spatial.toml]
           [--wells data/processed/wells_upper_republican.csv] [--T 8000] [--r-eff 10]

Reports the truncation cutoff, the lift error truncation really causes, and
the model's own-drawdown beside the registry's pumping_wl_ft - static_wl_ft.

Read the own-drawdown rows with care. The registry value is a level measured
while pumping at pump_gpm, for an unstated time, and includes well losses. The
season row spreads a season's volume evenly over t_p days, which is a far lower
rate, so only the pump-rate row is like for like with the registry.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from wellgame.spatial.drawdown import FT3_PER_ACRE_INCH, beta_matrix, unit_drawdown
from wellgame.sweep import load_config

ROOT = Path(__file__).resolve().parents[1]
FT3_DAY_PER_GPM = 192.5
PERCENTILES = [5, 25, 50, 75, 95]
ROWS_SAMPLED = 200


def column(rows, name):
    return np.array([float(r[name]) if r[name] else np.nan for r in rows])


def show(label, values):
    cells = "".join(f"{v:10.1f}" for v in np.percentile(values, PERCENTILES))
    print(f"  {label:<34}{cells}   n={len(values)}")


def report_truncation(m, xy, V, *, T, S, t_p, r_eff, rng):
    """Exact dropped lift at a sample of wells, everyone pumping V."""
    sample = rng.choice(len(xy), min(ROWS_SAMPLED, len(xy)), replace=False)
    dropped, kept = [], []
    for i in sample:
        r = np.maximum(np.linalg.norm(xy - xy[i], axis=1), r_eff)
        g = unit_drawdown(r, T=T, S=S, t_p=t_p)
        g[i] = 0.0
        row = m.G[:, [i]].toarray().ravel()
        row[i] = 0.0
        far = row == 0.0
        dropped.append(g[far] @ V[far])
        kept.append(row @ V)
    dropped, kept = np.array(dropped), np.array(kept)
    print(f"\nTruncation error, {len(sample)} sampled wells, all pumping the season depth")
    print(f"  {'':<34}" + "".join(f"{'p' + str(p):>10}" for p in PERCENTILES))
    show("lift from kept neighbors (ft)", kept)
    cells = "".join(f"{v:10.3f}" for v in np.percentile(dropped, PERCENTILES))
    print(f"  {'lift dropped (ft)':<34}{cells}")
    print(f"  worst dropped lift: {dropped.max():.3f} ft; worst share of neighbor lift: "
          f"{(dropped / (dropped + kept)).max():.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=ROOT / "configs/spatial.toml")
    ap.add_argument("--wells", default=ROOT / "data/processed/wells_upper_republican.csv")
    ap.add_argument("--T", type=float, help="override transmissivity (ft2/day)")
    ap.add_argument("--r-eff", type=float, help="override effective radius (ft)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    T = args.T or cfg["aquifer"]["T_ft2_day"]
    S = cfg["aquifer"]["S"]
    t_p, depth = cfg["season"]["t_p_days"], cfg["season"]["depth_in"]
    r_eff, eps = args.r_eff or cfg["kernel"]["r_eff_ft"], cfg["kernel"]["eps"]

    with open(args.wells, newline="") as f:
        rows = list(csv.DictReader(f))
    xy = np.column_stack([column(rows, "x_ft"), column(rows, "y_ft")])
    acres = column(rows, "acres")

    start = time.perf_counter()
    m = beta_matrix(xy, T=T, S=S, t_p=t_p, r_eff=r_eff, eps=eps)
    elapsed = time.perf_counter() - start
    N = len(xy)
    print(f"T = {T:g} ft2/day, S = {S:g}, t_p = {t_p:g} d, r_eff = {r_eff:g} ft, eps = {eps:g}")
    print(f"{N} wells, built in {elapsed:.1f}s")
    print(f"  median nearest neighbor   {m.median_nn_ft:10.0f} ft")
    print(f"  G at that distance        {m.threshold / eps:10.3e} ft per acre-inch")
    print(f"  G on the diagonal         {m.G[0, 0]:10.3e} ft per acre-inch")
    print(f"  truncation threshold      {m.threshold:10.3e} ft per acre-inch")
    print(f"  implied cutoff radius     {m.cutoff_ft:10.0f} ft ({m.cutoff_ft / 5280:.1f} mi)")
    print(f"  neighbors per well        {(m.G.nnz - N) / N:10.0f} mean, "
          f"density {m.G.nnz / N / N:.2%}")

    V = acres * depth
    report_truncation(m, xy, V, T=T, S=S, t_p=t_p, r_eff=r_eff,
                      rng=np.random.default_rng(0))

    gpm = column(rows, "pump_gpm")
    observed = column(rows, "pumping_wl_ft") - column(rows, "static_wl_ft")
    has_level = np.isfinite(observed)
    usable = has_level & (observed > 0) & np.isfinite(gpm)
    G_ii = m.G.diagonal()
    season_gpm = FT3_PER_ACRE_INCH * V / t_p / FT3_DAY_PER_GPM
    at_pump_rate = G_ii * gpm * FT3_DAY_PER_GPM * t_p / FT3_PER_ACRE_INCH

    print(f"\nOwn-drawdown check ({N - has_level.sum()} wells lack a level, "
          f"{(has_level & (observed <= 0)).sum()} report no drawdown; both excluded)")
    print(f"  {'':<34}" + "".join(f"{'p' + str(p):>10}" for p in PERCENTILES))
    show("registry drawdown (ft)", observed[usable])
    show("model at pump_gpm (ft)", at_pump_rate[usable])
    show(f"model at {depth:g} in over season (ft)", (G_ii * V)[usable])
    show("reported pump rate (gpm)", gpm[usable])
    show("season-average rate (gpm)", season_gpm[usable])
    show("model at pump_gpm / registry", at_pump_rate[usable] / observed[usable])


if __name__ == "__main__":
    main()
