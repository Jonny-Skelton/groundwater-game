"""Spec B sweep: [sweep_dynamic] config -> summary.csv and policies.csv.

summary.csv   one row per (types, N, gamma, headroom, span, delta, shape):
              planner / MPE (both selections) / myopic welfare, gaps, best
              constant cap, the 12.5 cap, best fee, year-0 pumping
policies.csv  one row per point x policy (each cap, each fee)
"""

from __future__ import annotations

import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .capacity import DType, DynParams, fee_grid, recovery, simulate, solve_dynamic
from .sweep import split_counts


def build(cfg: dict, types: str, N: int, gamma: float, headroom: float, span: float,
          delta: float, shape: str, **over) -> DynParams:
    m, sw = cfg["model"], cfg["sweep_dynamic"]
    tcfg = cfg["types"][:1] if types == "single" else cfg["types"]
    shares = [1.0] if types == "single" else [t["share"] for t in tcfg]
    counts = split_counts(N, shares)
    ts = tuple(
        DType(t["name"], n, {float(q): float(r) for q, r in t["revenue"].items()},
              m["price"] * t["dryland_bu"])
        for t, n in zip(tcfg, counts) if n > 0
    )
    kw = dict(k=m["k"], L0=m["L0"], gamma=gamma, span=span, headroom=headroom,
              delta=delta, T=sw.get("T", 50), capacity_shape=shape,
              levels=tuple(float(x) for x in sw.get("levels", [6, 9, 12, 15, 18])),
              db=sw.get("db", 0.5), action_rule=sw.get("action_rule", "clip"),
              terminal=sw.get("terminal", "stationary"))
    kw.update(over)
    return DynParams(ts, **kw)


def _f(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else x


def point(cfg: dict, key: tuple):
    types, N, gamma, headroom, span, delta, shape = key
    sw = cfg["sweep_dynamic"]
    p = build(cfg, *key)
    keyd = dict(types=types, N=N, gamma=gamma, headroom=headroom, span=span,
                delta=delta, shape=shape)

    sols = {m: solve_dynamic(p, m) for m in ("planner", "mpe_pess", "mpe_opt", "myopic")}
    W = {m: s.W for m, s in sols.items()}
    Wp, Wm = W["planner"], W["mpe_pess"]

    def pct(x):
        return 100 * x / Wp if Wp else float("nan")

    row = dict(keyd, W_planner=Wp, W_mpe_pess=Wm, W_mpe_opt=W["mpe_opt"], W_myopic=W["myopic"],
               gap_pct_pess=pct(Wp - Wm), gap_pct_opt=pct(Wp - W["mpe_opt"]),
               gap_pct_myopic=pct(Wp - W["myopic"]),
               selections_differ=int(abs(Wm - W["mpe_opt"]) > 1e-9),
               n_failed_pess=sols["mpe_pess"].n_failed, n_failed_opt=sols["mpe_opt"].n_failed,
               n_multi_ne_states=int((sols["mpe_pess"].n_ne > 1).sum()),
               terminal_fallbacks=sum(s.stationary_iters < 0 for s in sols.values()))
    for m, s in sols.items():
        tr = simulate(s)
        row[f"q0_{m}"] = float(tr["qbar"][0])
        row[f"bT_{m}"] = float(tr["b"][-1])
        for h, t in enumerate(p.types):
            row[f"V0_{t.name}_{m}"] = s.V0(h)

    prows = []
    caps = sw.get("caps", [])
    cap_res = []
    for c in caps:
        pc = p.with_policy(cap=c)
        a, b = solve_dynamic(pc, "mpe_pess").W, solve_dynamic(pc, "mpe_opt").W
        cap_res.append((c, a, b))
        prows.append(dict(keyd, policy="cap", value=c, W_pess=a, W_opt=b,
                          rec_pess=recovery(a, Wm, Wp), rec_opt=recovery(b, W["mpe_opt"], Wp)))
    if cap_res:
        c, a, _ = max(cap_res, key=lambda x: (round(x[1], 9), x[0]))   # ties -> loosest cap
        row.update(best_cap=c, best_cap_W=a, best_cap_rec=recovery(a, Wm, Wp))
        for c2, a2, b2 in cap_res:
            if abs(c2 - 12.5) < 1e-9:
                row.update(cap12_5_W=a2, cap12_5_rec=recovery(a2, Wm, Wp))
    fees = fee_grid(p, sw.get("fee_points", 21)) if sw.get("fees", "auto") == "auto" else sw["fees"]
    fee_res = []
    for f in fees:
        pf = p.with_policy(tau=f)
        a, b = solve_dynamic(pf, "mpe_pess").W, solve_dynamic(pf, "mpe_opt").W
        fee_res.append((f, a, b))
        prows.append(dict(keyd, policy="fee", value=f, W_pess=a, W_opt=b,
                          rec_pess=recovery(a, Wm, Wp), rec_opt=recovery(b, W["mpe_opt"], Wp)))
    if fee_res:
        f, a, _ = max(fee_res, key=lambda x: (round(x[1], 9), -x[0]))  # ties -> smallest fee
        row.update(best_fee=f, best_fee_W=a, best_fee_rec=recovery(a, Wm, Wp))
    return row, prows


POLICY_FIELDS = ["types", "N", "gamma", "headroom", "span", "delta", "shape",
                 "policy", "value", "W_pess", "W_opt", "rec_pess", "rec_opt"]


def keys(cfg: dict):
    sw = cfg["sweep_dynamic"]
    out = []
    for types, N, g, hr, sp, d, sh in product(sw["types"], sw["N"], sw["gamma"], sw["headroom"],
                                              sw["span"], sw["delta"], sw["capacity_shape"]):
        if types == "two" and not (2 <= N <= sw.get("two_type_max_N", 20)):
            continue
        out.append((types, N, g, hr, sp, d, sh))
    return sorted(out, key=lambda k: (k[0] != "two", -k[1]))   # slow ones first


def run_dynamic(cfg: dict, outdir: str | Path, workers: int | None = None,
                verbose: bool = True) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ks = keys(cfg)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    results = []
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    it = pool.map(point, [cfg] * len(ks), ks, chunksize=2) if pool else (point(cfg, k) for k in ks)
    try:
        for i, r in enumerate(it, 1):
            results.append(r)
            if verbose and (i % 50 == 0 or i == len(ks)):
                print(f"{i}/{len(ks)} points  ({time.time() - t0:6.1f}s)", flush=True)
    finally:
        if pool:
            pool.shutdown()
    order = ("types", "N", "gamma", "headroom", "span", "delta", "shape")
    results.sort(key=lambda r: tuple(r[0][k] for k in order))
    fields = []
    for row, _ in results:
        fields += [k for k in row if k not in fields]
    with open(outdir / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        for row, _ in results:
            wr.writerow({k: _f(v) for k, v in row.items()})
    with open(outdir / "policies.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, POLICY_FIELDS)
        wr.writeheader()
        for _, prows in results:
            for r in prows:
                wr.writerow({k: _f(v) for k, v in r.items()})
    return outdir


def trajectories(cfg: dict, key: tuple) -> dict[str, dict[str, np.ndarray]]:
    """b_t and qbar_t under each mode at one sweep point (for the figures)."""
    p = build(cfg, *key)
    return {m: simulate(solve_dynamic(p, m)) for m in ("planner", "mpe_pess", "myopic")}
