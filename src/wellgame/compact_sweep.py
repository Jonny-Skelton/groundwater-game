"""Spec A sweep: [sweep_compact] config -> summary.csv and policies.csv.

summary.csv   one row per (N, P, theta, w, beta, fine_grid): equilibria, PoA,
              PoS, gaps, caps, the best fee, BR dynamics and per-type welfare
policies.csv  one row per point x policy (no policy, each cap, each fee)

Points are independent, so they run in a process pool.
"""

from __future__ import annotations

import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from .compact import CompactParams, br_endpoints, evaluate_compact, fee_grid
from .params import FarmerType
from .sweep import split_counts


def build(cfg: dict, N: int, P: float, theta: float, w: float, beta: float,
          fine: bool) -> CompactParams:
    m = cfg["model"]
    counts = split_counts(N, [t["share"] for t in cfg["types"]])
    types = tuple(
        FarmerType(t["name"], n, {float(q): float(r) for q, r in t["revenue"].items()})
        for t, n in zip(cfg["types"], counts) if n > 0
    )
    p = CompactParams(types=types, k=m["k"], L0=m["L0"], beta=beta, P=P, theta=theta, w=w,
                      beta_scaling=m.get("beta_scaling", "fixed_total"),
                      rebate_fee=m.get("rebate_fee", True),
                      allocation=m.get("allocation", 12.5))
    return p.fine() if fine else p


def _f(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _pct(gap, W):
    return 100 * gap / W if W else float("nan")


def point(cfg: dict, key: tuple) -> tuple[dict, list[dict]]:
    N, P, theta, w, beta, fine = key
    sw = cfg["sweep_compact"]
    p = build(cfg, N, P, theta, w, beta, fine)
    caps = sw.get("caps", [])
    fees = fee_grid(p, sw.get("fee_points", 41)) if sw.get("fees", "auto") == "auto" else sw["fees"]
    base, outs = evaluate_compact(p, caps=caps, fees=fees)
    keyd = dict(N=N, P=P, theta=theta, w=w, beta=beta, fine_grid=fine)

    names = [t.name for t in p.types]
    counts = {t.name: t.count for t in p.types}

    def per_acre(state):
        return {n: v / counts[n] for n, v in zip(names, state.welfare_by_type)}

    row = dict(keyd, n_states=base.n_states, n_ne=base.n_ne,
               W_opt=base.W_opt, W_ne_worst=base.W_ne_worst, W_ne_best=base.W_ne_best,
               PoA=base.poa(), PoS=base.pos(),
               gap_pct_worst=_pct(base.W_opt - base.W_ne_worst, base.W_opt),
               gap_pct_best=_pct(base.W_opt - base.W_ne_best, base.W_opt),
               qbar_opt=base.optimum.qbar, qbar_ne_worst=base.worst.qbar,
               qbar_ne_best=base.best.qbar,
               qbars_ne=";".join(f"{q:g}" for q in sorted({round(e.qbar, 6) for e in base.equilibria})),
               max_mec=p.max_mec(), fee_max=max(fees) if fees else 0.0)

    wpa = {"opt": per_acre(base.optimum), "ne": per_acre(base.worst)}
    for o in outs:
        if o.policy == "cap":
            tag = f"cap{o.value:g}"
            row.update({f"{tag}_n_ne": o.sol.n_ne, f"{tag}_W_worst": o.sol.W_ne_worst,
                        f"{tag}_W_best": o.sol.W_ne_best,
                        f"{tag}_PoA": base.W_opt / o.sol.W_ne_worst,
                        f"{tag}_rec_worst": o.rec_worst, f"{tag}_rec_best": o.rec_best,
                        f"{tag}_rec_worst_opt": o.rec_worst_opt})
            wpa[tag] = per_acre(o.sol.worst)
    fee_outs = [o for o in outs if o.policy == "fee"]
    if fee_outs:
        best = max(fee_outs, key=lambda o: (round(o.sol.W_ne_worst, 9), -o.value))
        row.update(best_fee=best.value, fee_n_ne=best.sol.n_ne,
                   fee_W_worst=best.sol.W_ne_worst, fee_W_best=best.sol.W_ne_best,
                   fee_PoA=base.W_opt / best.sol.W_ne_worst,
                   fee_rec_worst=best.rec_worst, fee_rec_best=best.rec_best,
                   fee_rec_worst_opt=best.rec_worst_opt)
        wpa["fee"] = per_acre(best.sol.worst)

    seeds = sw.get("br_seeds", 50)
    for start in sw.get("br_starts", [18.0, 12.0]):
        hits, share = br_endpoints(base, float(start), seeds)
        row[f"br{start:g}_worst_share"] = share
        row[f"br{start:g}_hits"] = ";".join(map(str, hits))

    for tag, d in wpa.items():
        for n, v in d.items():
            row[f"wpa_{n}_{tag}"] = v

    prow = []
    for o in outs:
        s = o.sol
        prow.append(dict(keyd, policy=o.policy, value=o.value, n_ne=s.n_ne,
                         W_worst=s.W_ne_worst, W_best=s.W_ne_best,
                         PoA=base.W_opt / s.W_ne_worst, PoS=base.W_opt / s.W_ne_best,
                         rec_worst=o.rec_worst, rec_best=o.rec_best,
                         rec_worst_opt=o.rec_worst_opt, qbar_worst=s.worst.qbar))
    return row, prow


POLICY_FIELDS = ["N", "P", "theta", "w", "beta", "fine_grid", "policy", "value", "n_ne",
                 "W_worst", "W_best", "PoA", "PoS", "rec_worst", "rec_best",
                 "rec_worst_opt", "qbar_worst"]


def keys(cfg: dict):
    sw = cfg["sweep_compact"]
    fine = sw.get("fine_grid", [False])
    fine = fine if isinstance(fine, list) else [fine]
    ks = list(product(sw["N"], sw["P"], sw["theta"], sw["w"], sw["beta"], fine))
    return sorted(ks, key=lambda k: (-k[0], not k[5]))   # biggest first, for load balance


def run_compact(cfg: dict, outdir: str | Path, workers: int | None = None,
                verbose: bool = True) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ks = keys(cfg)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    results = []
    if workers == 1:
        it = (point(cfg, k) for k in ks)
        pool = None
    else:
        pool = ProcessPoolExecutor(workers)
        it = pool.map(point, [cfg] * len(ks), ks, chunksize=4)
    try:
        for i, r in enumerate(it, 1):
            results.append(r)
            if verbose and (i % 100 == 0 or i == len(ks)):
                print(f"{i}/{len(ks)} points  ({time.time() - t0:6.1f}s)", flush=True)
    finally:
        if pool:
            pool.shutdown()

    results.sort(key=lambda r: tuple(r[0][k] for k in ("fine_grid", "N", "P", "theta", "w", "beta")))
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
        for _, prow in results:
            for r in prow:
                wr.writerow({k: _f(v) for k, v in r.items()})
    return outdir
