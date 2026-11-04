"""Policy evaluation: caps, fees, and how much of the welfare gap each recovers.

The benchmark is always the *no-policy* game:

    gap      = W_opt - W_NE(no policy)
    recovery = (W_policy - W_NE(no policy)) / gap

W_opt is computed without fees or caps. With rebate_fee=True the fee is a
transfer, so it does not change W_opt; with rebate_fee=False fee revenue is
lost and recovery can go negative.

Equilibrium selection matters, so every result reports the worst and the best
pure NE ("pessimistic" and "optimistic").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import GameParams
from .solver import Solution, solve


@dataclass
class PolicyResult:
    policy: str
    value: float | None
    W_worst: float
    W_best: float
    recovery_worst: float
    recovery_best: float
    n_ne: int
    Q_worst: float


def _recovery(W, W_ne0, W_opt):
    gap = W_opt - W_ne0
    if gap <= 1e-9:
        return float("nan")      # nothing to recover
    return (W - W_ne0) / gap


def _result(name, value, sol: Solution, W_ne0, W_opt) -> PolicyResult:
    worst = min(sol.equilibria, key=lambda s: s.welfare)
    return PolicyResult(
        name, value, sol.W_ne_worst, sol.W_ne_best,
        _recovery(sol.W_ne_worst, W_ne0, W_opt),
        _recovery(sol.W_ne_best, W_ne0, W_opt),
        len(sol.equilibria), worst.Q,
    )


@dataclass
class Evaluation:
    base: Solution
    results: list[PolicyResult]

    @property
    def gap(self) -> float:
        return self.base.W_opt - self.base.W_ne_worst

    def best(self, policy: str, which: str = "worst") -> PolicyResult | None:
        rs = [r for r in self.results if r.policy == policy]
        if not rs:
            return None
        key = (lambda r: r.W_worst) if which == "worst" else (lambda r: r.W_best)
        return max(rs, key=key)


def evaluate(p: GameParams, caps=None, fees=None) -> Evaluation:
    """Solve the no-policy game, then every cap and fee given."""
    p0 = p.baseline()
    base = solve(p0)
    W_ne0, W_opt = base.W_ne_worst, base.W_opt

    results = [_result("none", None, base, W_ne0, W_opt)]
    for c in caps or []:
        results.append(_result("cap", c, solve(p0.with_policy(cap=c)), W_ne0, W_opt))
    for f in fees or []:
        results.append(_result("fee", f, solve(p0.with_policy(tau=f)), W_ne0, W_opt))
    return Evaluation(base, results)


def pigouvian_fee(p: GameParams, sol: Solution | None = None) -> float | None:
    """Uniform fee equal to the marginal external cost at a symmetric optimum.

    One extra acre-inch by farmer i raises everyone else's lift by β_eff, so it
    costs the others k·β_eff·(Q - q_i). This is a single number only when all
    farmers pump the same amount at the optimum; otherwise returns None.
    """
    sol = sol or solve(p.baseline())
    occupied = {lv for pay in sol.optimum.payoff_by_type for lv in pay}
    if len(occupied) != 1:
        return None
    q = occupied.pop()
    return p.k * p.beta_eff * (sol.optimum.Q - q)


def fee_grid(p: GameParams, n: int = 41, upper: float | None = None) -> list[float]:
    """Fees from 0 to a bit past the largest marginal external cost."""
    if upper is None:
        qmax = max(max(t.revenue) for t in p.types)
        upper = 1.5 * p.k * p.beta_eff * (p.N - 1) * qmax
        upper = max(upper, 1.0)
    return list(np.linspace(0.0, upper, n))
