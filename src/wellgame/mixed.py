"""Symmetric mixed equilibria for the single-type, non-spatial game.

When every other farmer independently plays mixed strategy σ, the expected
payoff of level ℓ depends on σ only through its mean μ, because the payoff is
linear in others' pumping:

    f_ℓ(μ) = R(ℓ) - τℓ - kℓ(L0 + β_eff·ℓ + β_eff·(N-1)·μ)

Each f_ℓ is linear in μ, so with three or more levels a generic symmetric
mixed equilibrium mixes exactly two levels a < b: solve f_a(μ) = f_b(μ) and
check that μ lies in (a, b) and no third level does better.

For heterogeneous types or asymmetric mixed equilibria, use the Gambit
cross-check (tests/test_gambit_crosscheck.py) on small N.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .params import GameParams


@dataclass
class MixedNE:
    support: tuple[float, float]
    prob: dict[float, float]
    mean: float
    expected_payoff: float
    expected_welfare: float


def _f(p: GameParams, R, lv: float, mu: float) -> float:
    b = p.beta_eff
    return R[lv] - p.tau * lv - p.k * lv * (p.L0 + b * lv + b * (p.N - 1) * mu)


def symmetric_mixed(p: GameParams) -> list[MixedNE]:
    if len(p.types) != 1:
        raise ValueError("symmetric_mixed needs a single farmer type")
    t = p.types[0]
    R, lvs = t.revenue, p.levels(t)
    b, N, k = p.beta_eff, p.N, p.k
    out = []
    for a, c in combinations(lvs, 2):
        # f_a(μ) = f_c(μ):  (R_a - R_c) - τ(a-c) - k L0 (a-c) - k b (a²-c²) = k b (N-1) μ (a-c)
        slope = k * b * (N - 1) * (a - c)
        if abs(slope) < 1e-12:
            continue
        lhs = (R[a] - R[c]) - p.tau * (a - c) - k * p.L0 * (a - c) - k * b * (a * a - c * c)
        mu = lhs / slope
        if not (a < mu < c):
            continue
        val = _f(p, R, a, mu)
        if any(_f(p, R, d, mu) > val + 1e-9 for d in lvs if d not in (a, c)):
            continue
        pc = (mu - a) / (c - a)
        EW = N * val + (p.tau * N * mu if p.rebate_fee else 0.0)
        out.append(MixedNE((a, c), {a: 1 - pc, c: pc}, mu, val, EW))
    return out
