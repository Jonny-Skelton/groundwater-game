"""Exact solver for the non-spatial model.

Farmers of one type are interchangeable and everyone shares one lift, so a
state is fully described by how many farmers of each type pick each level.
With T types of sizes n_t and m levels there are Π_t C(n_t + m - 1, m - 1)
states, e.g. 1,326 for one type, N = 50, m = 3. We enumerate all of them:

* social optimum: argmax of W over states (exact, may be asymmetric)
* pure Nash equilibria: states where no farmer gains by switching levels

Both are exact. Nothing is sampled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from .params import GameParams


def compositions(n: int, m: int):
    """All ways to split n identical farmers into m ordered bins."""
    if m == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in compositions(n - first, m - 1):
            yield (first,) + rest


@dataclass
class State:
    counts: tuple[tuple[int, ...], ...]   # counts[t][l] = farmers of type t at level l
    Q: float                              # total pumping
    welfare: float
    payoff_by_type: tuple[dict[float, float], ...]  # payoff of each occupied level

    def profile(self, p: GameParams) -> list[tuple[str, float, int]]:
        out = []
        for t, c in zip(p.types, self.counts):
            for lv, n in zip(p.levels(t), c):
                if n:
                    out.append((t.name, lv, n))
        return out


@dataclass
class Solution:
    params: GameParams
    optimum: State
    equilibria: list[State] = field(default_factory=list)
    n_states: int = 0

    @property
    def W_opt(self) -> float:
        return self.optimum.welfare

    @property
    def W_ne_worst(self) -> float:
        return min(s.welfare for s in self.equilibria)

    @property
    def W_ne_best(self) -> float:
        return max(s.welfare for s in self.equilibria)


def _unit_payoff(p: GameParams, t, q: float, Q: float) -> float:
    return t.revenue[q] - p.tau * q - p.k * q * (p.L0 + p.beta_eff * Q)


def solve(p: GameParams) -> Solution:
    level_sets = [p.levels(t) for t in p.types]
    per_type = [list(compositions(t.count, len(lv))) for t, lv in zip(p.types, level_sets)]

    best: State | None = None
    equilibria: list[State] = []
    n_states = 0

    for counts in product(*per_type):
        n_states += 1
        Q = sum(n * lv for c, lvs in zip(counts, level_sets) for n, lv in zip(c, lvs))

        W = 0.0
        pay_by_type = []
        stable = True
        for t, c, lvs in zip(p.types, counts, level_sets):
            pay = {}
            for n, lv in zip(c, lvs):
                if n == 0:
                    continue
                u = _unit_payoff(p, t, lv, Q)
                pay[lv] = u
                W += n * u
                # unilateral deviation by one farmer at lv
                if stable:
                    for alt in lvs:
                        if alt != lv and _unit_payoff(p, t, alt, Q - lv + alt) > u + 1e-9:
                            stable = False
                            break
            pay_by_type.append(pay)
        if p.rebate_fee:
            W += p.tau * Q

        s = State(counts, Q, W, tuple(pay_by_type))
        if best is None or W > best.welfare + 1e-9:
            best = s
        if stable:
            equilibria.append(s)

    if not equilibria:
        # Cannot happen for an exact potential game; if it does, the model was edited.
        raise RuntimeError("no pure Nash equilibrium found — check the payoff structure")
    return Solution(p, best, equilibria, n_states)


def lift(p: GameParams, Q: float) -> float:
    return p.L0 + p.beta_eff * Q
