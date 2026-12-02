"""Run a parameter sweep from a TOML config and write CSVs.

Two outputs per run:
  summary.csv   one row per (N, β): gap, best cap, best fee, Pigouvian fee
  policies.csv  one row per (N, β, policy, value): full fee and cap curves
"""

from __future__ import annotations

import csv
import math
import time
import tomllib
from pathlib import Path

from .params import FarmerType, GameParams
from .policies import evaluate, fee_grid, pigouvian_fee
from .solver import lift


def load_config(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def split_counts(N: int, shares: list[float]) -> list[int]:
    """Split N farmers by shares, keeping the total exact and each type >= 1."""
    raw = [s * N for s in shares]
    counts = [max(1, math.floor(r)) for r in raw]
    while sum(counts) < N:
        i = max(range(len(raw)), key=lambda j: raw[j] - counts[j])
        counts[i] += 1
    while sum(counts) > N:
        i = max(range(len(counts)), key=lambda j: counts[j])
        counts[i] -= 1
    return counts


def build_params(cfg: dict, N: int, beta: float) -> GameParams:
    m = cfg["model"]
    shares = [t["share"] for t in cfg["types"]]
    counts = split_counts(N, shares)
    types = tuple(
        FarmerType(t["name"], n, {float(q): float(r) for q, r in t["revenue"].items()})
        for t, n in zip(cfg["types"], counts) if n > 0
    )
    return GameParams(types=types, k=m["k"], L0=m["L0"], beta=beta,
                      beta_scaling=m.get("beta_scaling", "absolute"),
                      rebate_fee=m.get("rebate_fee", True))


SUMMARY_FIELDS = [
    "N", "beta", "beta_eff", "n_states", "W_opt", "W_ne_worst", "W_ne_best", "n_ne",
    "gap", "gap_pct", "Q_ne", "Q_opt", "lift_ne", "lift_opt",
    "best_cap", "cap_recovery_worst", "cap_recovery_best",
    "best_fee", "fee_recovery_worst", "fee_recovery_best", "pigouvian_fee",
]
POLICY_FIELDS = ["N", "beta", "policy", "value", "W_worst", "W_best",
                 "recovery_worst", "recovery_best", "n_ne", "Q_worst"]


def run(cfg: dict, outdir: str | Path, verbose: bool = True) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sw = cfg["sweep"]
    t0 = time.time()

    with open(outdir / "summary.csv", "w", newline="") as fs, \
         open(outdir / "policies.csv", "w", newline="") as fp:
        ws = csv.DictWriter(fs, SUMMARY_FIELDS)
        wp = csv.DictWriter(fp, POLICY_FIELDS)
        ws.writeheader()
        wp.writeheader()

        for N in sw["N"]:
            for beta in sw["beta"]:
                p = build_params(cfg, N, beta)
                fees = (fee_grid(p, sw.get("fee_points", 41)) if sw["fees"] == "auto"
                        else list(sw["fees"]))
                ev = evaluate(p, caps=sw.get("caps", []), fees=fees)
                base = ev.base
                ne = min(base.equilibria, key=lambda s: s.welfare)
                cap = ev.best("cap")
                fee = ev.best("fee")
                ws.writerow(dict(
                    N=N, beta=beta, beta_eff=p.beta_eff, n_states=base.n_states,
                    W_opt=base.W_opt, W_ne_worst=base.W_ne_worst, W_ne_best=base.W_ne_best,
                    n_ne=len(base.equilibria), gap=ev.gap,
                    gap_pct=100 * ev.gap / base.W_opt if base.W_opt else float("nan"),
                    Q_ne=ne.Q, Q_opt=base.optimum.Q,
                    lift_ne=lift(p, ne.Q), lift_opt=lift(p, base.optimum.Q),
                    best_cap=cap.value if cap else None,
                    cap_recovery_worst=cap.recovery_worst if cap else None,
                    cap_recovery_best=cap.recovery_best if cap else None,
                    best_fee=fee.value if fee else None,
                    fee_recovery_worst=fee.recovery_worst if fee else None,
                    fee_recovery_best=fee.recovery_best if fee else None,
                    pigouvian_fee=pigouvian_fee(p, base),
                ))
                for r in ev.results:
                    wp.writerow(dict(N=N, beta=beta, policy=r.policy, value=r.value,
                                     W_worst=r.W_worst, W_best=r.W_best,
                                     recovery_worst=r.recovery_worst,
                                     recovery_best=r.recovery_best,
                                     n_ne=r.n_ne, Q_worst=r.Q_worst))
                if verbose:
                    print(f"N={N:>3} beta={beta:>5}: gap={ev.gap:9.2f}  "
                          f"states={base.n_states:>7}  ({time.time() - t0:5.1f}s)")
    return outdir
