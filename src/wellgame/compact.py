"""Spec A: the Compact threshold game (Result 2).

Payoff for farmer i of type h (see model-a-compact-threshold-game.md):

    pi_i = R_h(q_i) - tau*q_i - k * L(qbar) * q_i - P * phi(z)

    qbar = Q / N,   L(qbar) = L0 + beta_eff * Q     (fixed_total: L0 + beta*qbar)
    z    = (qbar - theta*allocation) / w
    phi  = logistic(z)                 if w > 0
    phi  = 1[qbar > theta*allocation]  if w = 0   (strict)

The penalty P*phi(qbar) is paid by every farmer, so it is a common-interest
term. Adding it keeps the game an exact potential game (potential gains +
(-P*phi)), which guarantees a pure NE and convergence of best response.

Like solver.py, a state is the number of farmers of each type at each level.
This module enumerates the states with numpy, so N = 50 on five levels
(316,251 states) solves in well under a second.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import product

import numpy as np

from .params import BetaScaling, FarmerType, GameParams

TOL = 1e-9                     # a deviation must gain more than this to count
DEFAULT_LEVELS = (6.0, 12.0, 18.0)
FINE_LEVELS = (6.0, 9.0, 12.0, 15.0, 18.0)
ALLOCATION = 12.5              # URNRD allocation, in/yr


# ---------------------------------------------------------------- revenue grids
def interp_revenue(table: dict[float, float], q: float) -> float:
    """Piecewise-linear revenue through the table points (no extrapolation)."""
    xs = sorted(table)
    if q < xs[0] - 1e-12 or q > xs[-1] + 1e-12:
        raise ValueError(f"q = {q} is outside the revenue table {xs}")
    return float(np.interp(q, xs, [table[x] for x in xs]))


def regrid(t: FarmerType, levels) -> FarmerType:
    """Same type with revenue interpolated onto a new set of levels."""
    return FarmerType(t.name, t.count, {float(q): interp_revenue(t.revenue, q) for q in levels})


def truncate(t: FarmerType, cap: float, rule: str = "remove") -> FarmerType:
    """Apply cap c to a type's choice set.

    rule = "remove" (default, matches the paper's A(c) = {a in A : a <= c}):
        levels above c are dropped. 12.5 on {6, 12, 18} gives {6, 12}.
    rule = "replace" (Spec A's original "Q truncated at c"):
        levels above c are replaced by c itself. 12.5 on {6, 12, 18} gives
        {6, 12, 12.5}, which adds a level the uncapped game lacks, so cap
        recovery can exceed 100%.
    """
    if rule == "remove":
        lv = [q for q in sorted(t.revenue) if q <= cap + 1e-12]
    elif rule == "replace":
        lv = [q for q in sorted(t.revenue) if q < cap - 1e-12]
        if cap <= max(t.revenue) + 1e-12:
            lv.append(float(cap))
        else:
            lv = sorted(t.revenue)
    else:
        raise ValueError(f"unknown cap rule {rule!r}")
    if not lv:
        raise ValueError(f"cap {cap} leaves type {t.name!r} with no actions")
    return FarmerType(t.name, t.count, {q: interp_revenue(t.revenue, q) for q in lv})


# ---------------------------------------------------------------- parameters
@dataclass(frozen=True)
class CompactParams:
    types: tuple[FarmerType, ...]
    k: float
    L0: float
    beta: float
    P: float = 0.0             # $/acre penalty paid by every farmer on overshoot
    theta: float = 1.0         # threshold = theta * allocation (average in/farmer)
    w: float = 0.0             # logistic width, inches of qbar; 0 = hard threshold
    tau: float = 0.0           # fee, $/acre-inch
    beta_scaling: BetaScaling = "fixed_total"
    rebate_fee: bool = True
    allocation: float = ALLOCATION

    @property
    def N(self) -> int:
        return sum(t.count for t in self.types)

    @property
    def beta_eff(self) -> float:
        if self.beta_scaling == "absolute":
            return self.beta
        if self.beta_scaling == "fixed_total":
            return self.beta / self.N
        raise ValueError(f"unknown beta_scaling {self.beta_scaling!r}")

    @property
    def threshold(self) -> float:
        return self.theta * self.allocation

    def levels(self, t: FarmerType) -> list[float]:
        return sorted(t.revenue)

    # policies return new params; the choice set lives in the types
    def with_fee(self, tau: float) -> "CompactParams":
        return replace(self, tau=float(tau))

    def with_cap(self, cap: float, rule: str = "remove") -> "CompactParams":
        return replace(self, types=tuple(truncate(t, cap, rule) for t in self.types))

    def fine(self) -> "CompactParams":
        return replace(self, types=tuple(regrid(t, FINE_LEVELS) for t in self.types))

    def lift_only(self) -> GameParams:
        """The Result 1 game (no threshold) with the same types."""
        return GameParams(types=self.types, k=self.k, L0=self.L0, beta=self.beta,
                          tau=self.tau, beta_scaling=self.beta_scaling,
                          rebate_fee=self.rebate_fee)

    # ---- the penalty --------------------------------------------------------
    def phi(self, Q):
        """phi as a function of total pumping Q (scalar or array)."""
        qbar = np.asarray(Q, dtype=float) / self.N
        if self.w > 0:
            z = (qbar - self.threshold) / self.w
            out = 0.5 * (1.0 + np.tanh(0.5 * z))     # logistic, overflow-safe
        else:
            out = (qbar > self.threshold + TOL).astype(float)
        return out if out.ndim else float(out)

    def dphi_dqbar_max(self) -> float:
        return math.inf if self.w == 0 else 0.25 / self.w

    def max_mec(self) -> float:
        """Largest marginal external cost of one acre-inch, over qbar in range.

        (N-1)/N * P * phi'(z)/w + (N-1)/N * k * beta * qbar, with phi' <= 1/4.
        Infinite for a hard threshold with P > 0.
        """
        f = (self.N - 1) / self.N
        qmax = max(max(t.revenue) for t in self.types)
        pen = 0.0 if self.P == 0 else self.P * self.dphi_dqbar_max()
        beta_total = self.beta_eff * self.N       # beta as a per-qbar slope
        return f * pen + f * self.k * beta_total * qmax


def unit_payoff(p: CompactParams, t: FarmerType, q: float, Q: float) -> float:
    """Scalar payoff of one farmer of type t at level q when total pumping is Q."""
    u = t.revenue[q] - p.tau * q - p.k * q * (p.L0 + p.beta_eff * Q)
    if p.P:
        u -= p.P * p.phi(Q)
    return u


# ---------------------------------------------------------------- enumeration
@lru_cache(maxsize=64)
def _compositions(n: int, m: int) -> np.ndarray:
    """All ways to put n identical farmers into m bins, as an (S, m) int array."""
    if m == 1:
        return np.array([[n]], dtype=np.int32)
    rows = []
    for first in range(n + 1):
        rest = _compositions(n - first, m - 1)
        rows.append(np.hstack([np.full((len(rest), 1), first, dtype=np.int32), rest]))
    return np.vstack(rows)


@dataclass
class CState:
    counts: tuple[tuple[int, ...], ...]
    Q: float
    welfare: float
    welfare_by_type: tuple[float, ...]   # total welfare of each type, rebate shared per capita

    @property
    def qbar(self) -> float:
        return self.Q / sum(sum(c) for c in self.counts)


@dataclass
class CSolution:
    params: CompactParams
    optimum: CState
    equilibria: list[CState] = field(default_factory=list)
    n_states: int = 0

    @property
    def W_opt(self): return self.optimum.welfare
    @property
    def worst(self): return min(self.equilibria, key=lambda s: s.welfare)
    @property
    def best(self): return max(self.equilibria, key=lambda s: s.welfare)
    @property
    def W_ne_worst(self): return self.worst.welfare
    @property
    def W_ne_best(self): return self.best.welfare
    @property
    def n_ne(self): return len(self.equilibria)

    def poa(self):
        return _ratio(self.W_opt, self.W_ne_worst)

    def pos(self):
        return _ratio(self.W_opt, self.W_ne_best)


def _ratio(a, b):
    return a / b if b > 0 else float("nan")


def _vec_payoff(p: CompactParams, t: FarmerType, q: float, Q: np.ndarray, pen: np.ndarray | None):
    u = t.revenue[q] - p.tau * q - p.k * q * (p.L0 + p.beta_eff * Q)
    return u if pen is None else u - p.P * pen


def solve_compact(p: CompactParams) -> CSolution:
    """Social optimum and every pure NE, by exhaustive enumeration of count states."""
    level_sets = [np.array(p.levels(t)) for t in p.types]
    comps = [_compositions(t.count, len(lv)) for t, lv in zip(p.types, level_sets)]

    # Cartesian product of per-type compositions
    sizes = [len(c) for c in comps]
    idx = np.indices(sizes).reshape(len(sizes), -1)          # (n_types, S)
    C = [c[i] for c, i in zip(comps, idx)]                    # each (S, m_t)
    S = idx.shape[1]

    Q = sum(c @ lv for c, lv in zip(C, level_sets)).astype(float)
    # Every payoff and every deviation test depends on the state only through
    # Q, so evaluate them once per distinct Q and look them up.
    Qu, inv = np.unique(Q, return_inverse=True)
    pen = p.phi(Qu) if p.P else None

    W_type = []
    stable = np.ones(S, dtype=bool)
    for t, c, lv in zip(p.types, C, level_sets):
        pay = [_vec_payoff(p, t, q, Qu, pen) for q in lv]
        wt = sum(c[:, a] * pay[a][inv] for a in range(len(lv)))
        W_type.append(wt)
        for a, qa in enumerate(lv):
            bad = np.zeros(len(Qu), dtype=bool)        # someone at qa wants to move
            for b, qb in enumerate(lv):
                if a == b:
                    continue
                Qd = Qu - qa + qb
                pd = p.phi(Qd) if p.P else None
                bad |= _vec_payoff(p, t, qb, Qd, pd) > pay[a] + TOL
            if bad.any():
                stable &= ~((c[:, a] > 0) & bad[inv])

    rebate = p.tau * Q if p.rebate_fee else np.zeros(S)
    W = sum(W_type) + rebate
    # rebate split per capita across types
    W_type = [wt + rebate * t.count / p.N for wt, t in zip(W_type, p.types)]

    def state(i):
        return CState(tuple(tuple(int(x) for x in c[i]) for c in C), float(Q[i]),
                      float(W[i]), tuple(float(wt[i]) for wt in W_type))

    i_opt = int(np.argmax(W))
    eq = [state(i) for i in np.flatnonzero(stable)]
    if not eq:
        raise RuntimeError("no pure NE: the game should be an exact potential game")
    return CSolution(p, state(i_opt), eq, S)


# ---------------------------------------------------------------- certificates
def expand(p: CompactParams, counts) -> list[tuple[int, float]]:
    """Explicit profile [(type index, level), ...] from a count state."""
    out = []
    for ti, (t, c) in enumerate(zip(p.types, counts)):
        for q, n in zip(p.levels(t), c):
            out += [(ti, q)] * n
    return out


def profile_payoffs(p: CompactParams, profile) -> list[float]:
    """Payoffs of an explicit profile, computed from scratch."""
    Q = sum(q for _, q in profile)
    return [unit_payoff(p, p.types[ti], q, Q) for ti, q in profile]


def max_deviation_gain(p: CompactParams, profile) -> float:
    """Largest gain any single farmer gets from switching level (independent check)."""
    base = profile_payoffs(p, profile)
    best = -math.inf
    for i, (ti, q) in enumerate(profile):
        for alt in p.levels(p.types[ti]):
            if alt == q:
                continue
            prof = list(profile)
            prof[i] = (ti, alt)
            best = max(best, profile_payoffs(p, prof)[i] - base[i])
    return best


# ---------------------------------------------------------------- BR dynamics
def br_dynamics(p: CompactParams, start_level: float, rng, max_passes: int = 10_000):
    """Sequential best response in random order from everyone at start_level.

    Returns the endpoint count state. Each pass visits every farmer once in a
    fresh random order; a farmer moves only for a gain above TOL. Stops after a
    pass with no move, which is exactly the solver's NE condition.
    """
    level_sets = [p.levels(t) for t in p.types]
    who = [ti for ti, t in enumerate(p.types) for _ in range(t.count)]
    q = []
    for ti in who:
        lv = level_sets[ti]
        q.append(start_level if start_level in lv else min(lv, key=lambda x: abs(x - start_level)))
    Q = float(sum(q))
    for _ in range(max_passes):
        moved = False
        for i in rng.permutation(len(who)):
            t, qi = p.types[who[i]], q[i]
            cur = unit_payoff(p, t, qi, Q)
            best_q, best_u = qi, cur + TOL
            for alt in level_sets[who[i]]:
                if alt != qi:
                    u = unit_payoff(p, t, alt, Q - qi + alt)
                    if u > best_u:
                        best_q, best_u = alt, u
            if best_q != qi:
                Q += best_q - qi
                q[i] = best_q
                moved = True
        if not moved:
            counts = []
            for ti, lv in enumerate(level_sets):
                mine = [x for x, w in zip(q, who) if w == ti]
                counts.append(tuple(mine.count(x) for x in lv))
            return tuple(counts)
    raise RuntimeError("best-response dynamics did not converge")


def br_endpoints(sol: CSolution, start_level: float, seeds: int = 50, seed0: int = 0):
    """Map BR endpoints from `seeds` random orders onto the solver's NE list.

    Returns (hits, share_at_worst) where hits[j] counts runs ending at equilibrium j.
    """
    index = {s.counts: j for j, s in enumerate(sol.equilibria)}
    hits = [0] * len(sol.equilibria)
    for s in range(seeds):
        end = br_dynamics(sol.params, start_level, np.random.default_rng(seed0 + s))
        if end not in index:
            raise RuntimeError(f"BR endpoint {end} is not in the solver's NE set")
        hits[index[end]] += 1
    w_worst = sol.W_ne_worst
    at_worst = sum(h for h, e in zip(hits, sol.equilibria) if e.welfare <= w_worst + 1e-9)
    return hits, at_worst / seeds


# ---------------------------------------------------------------- policies
def fee_grid(p: CompactParams, n: int = 41) -> list[float]:
    """Fees from 0 to 1.5 x the largest MEC, truncated where fees stop mattering.

    Past the steepest revenue slope between adjacent levels, every farmer
    already pumps the minimum, so higher fees change nothing. A hard threshold
    has an unbounded MEC, so it always uses that saturation bound.
    """
    sat = max(
        max((t.revenue[b] - t.revenue[a]) / (b - a) for a, b in zip(lv, lv[1:]))
        for t in p.types for lv in [p.levels(t)] if len(lv) > 1
    ) if any(len(t.revenue) > 1 for t in p.types) else 1.0
    upper = min(1.5 * p.max_mec(), 1.1 * sat)
    upper = max(upper, 1.0)
    return [float(x) for x in np.linspace(0.0, upper, n)]


def recovery(W_policy: float, W_ne: float, W_opt: float) -> float:
    gap = W_opt - W_ne
    if gap <= 1e-9:
        return float("nan")
    return (W_policy - W_ne) / gap


@dataclass
class PolicyOutcome:
    policy: str
    value: float | None
    sol: CSolution
    rec_worst: float      # policy worst NE vs no-policy worst NE
    rec_best: float       # policy worst NE vs no-policy best NE
    rec_worst_opt: float  # policy best NE vs no-policy worst NE


def evaluate_compact(p: CompactParams, caps=(), fees=()):
    base = solve_compact(replace(p, tau=0.0))
    Wo, Ww, Wb = base.W_opt, base.W_ne_worst, base.W_ne_best

    def outcome(name, v, s):
        return PolicyOutcome(name, v, s, recovery(s.W_ne_worst, Ww, Wo),
                             recovery(s.W_ne_worst, Wb, Wo), recovery(s.W_ne_best, Ww, Wo))

    out = [outcome("none", None, base)]
    for c in caps:
        out.append(outcome("cap", c, solve_compact(replace(p, tau=0.0).with_cap(c))))
    for f in fees:
        out.append(outcome("fee", f, solve_compact(replace(p, tau=f))))
    return base, out
