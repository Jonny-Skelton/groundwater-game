"""Spec B: the well-capacity dynamic game (Result 3).

See model-b-well-capacity-dynamic-game.md. One shared aquifer cell:

    b_{t+1} = b_t - gamma * qbar_t                    saturated thickness, ft
    q_max(b) = 18 * clip((b - b_min)/(b_full - b_min), 0, 1)      ("linear")
             = 18 * clip(...)**2                                  ("quadratic")
    pi_{i,t} = R_h(q) - tau*q - k * (L0 + b_0 - b_t) * q

Farmers choose from Q ∩ [0, q_max(b)]; if no level fits, they pump q_max(b).
R_h is piecewise linear through (0, R_dry), (6, R_6), (12, R_12), (18, R_18).

Solved by backward induction on a b grid (b_min to b_0 + 5 ft), with values
interpolated linearly between grid points and V_T = 0. Four solution modes:

    planner    max of average welfare over per-type symmetric actions
    mpe_pess   symmetric Markov-perfect equilibrium, lowest-welfare NE each state
    mpe_opt    the same with the highest-welfare NE
    myopic     each farmer maximizes this year's payoff only

Fees are rebated lump sum: they change choices but cancel in welfare, so a
farmer's private value V_h excludes the rebate while welfare S includes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product
from typing import Literal

import numpy as np

TOL = 1e-9
Mode = Literal["planner", "mpe_pess", "mpe_opt", "myopic"]
MODES: tuple[Mode, ...] = ("planner", "mpe_pess", "mpe_opt", "myopic")


@dataclass(frozen=True)
class DType:
    name: str
    count: int
    revenue: dict[float, float]   # $/acre at the irrigated table points (6, 12, 18)
    R_dry: float                  # $/acre with no irrigation

    def R(self, q):
        xs = sorted(self.revenue)
        return np.interp(q, [0.0] + xs, [self.R_dry] + [self.revenue[x] for x in xs])


@dataclass(frozen=True)
class DynParams:
    types: tuple[DType, ...]
    k: float = 0.025
    L0: float = 125.0
    gamma: float = 0.08           # ft of decline per inch of average pumping
    span: float = 40.0            # b_full - b_min, ft
    headroom: float = 50.0        # b_0 - b_full, ft
    b_min: float = 0.0
    delta: float = 0.95
    T: int = 50
    levels: tuple[float, ...] = (6.0, 9.0, 12.0, 15.0, 18.0)
    q_full: float = 18.0
    capacity_shape: Literal["linear", "quadratic"] = "linear"
    db: float = 0.5               # b-grid spacing, ft
    pad: float = 5.0              # grid runs to b_0 + pad
    cap: float | None = None      # constant cap: Q truncated at c
    tau: float = 0.0              # constant fee, $/acre-inch, rebated
    # "intersect": choose from Q ∩ [0, q_max] (the spec); "clip": choose any
    # level q in Q and pump min(q, q_max). See actions().
    action_rule: Literal["intersect", "clip"] = "intersect"
    # "zero": V_T = 0 (the spec's base case). "stationary": V_T is the
    # infinite-horizon (steady-state) value of the same mode, found by policy
    # iteration, so results no longer depend on T. See stationary_values().
    terminal: Literal["zero", "stationary"] = "zero"

    @property
    def N(self) -> int:
        return sum(t.count for t in self.types)

    @property
    def shares(self) -> np.ndarray:
        return np.array([t.count / self.N for t in self.types])

    @property
    def b_full(self) -> float:
        return self.b_min + self.span

    @property
    def b0(self) -> float:
        return self.b_full + self.headroom

    def grid(self) -> np.ndarray:
        n = int(round((self.b0 + self.pad - self.b_min) / self.db))
        return self.b_min + self.db * np.arange(n + 1)

    def action_levels(self) -> np.ndarray:
        lv = sorted(self.levels)
        if self.cap is not None and self.cap < max(lv) - 1e-12:
            lv = [q for q in lv if q < self.cap - 1e-12] + [float(self.cap)]
        return np.array(lv, dtype=float)

    def qmax(self, b):
        x = np.clip((np.asarray(b, dtype=float) - self.b_min) / self.span, 0.0, 1.0)
        if self.capacity_shape == "quadratic":
            x = x * x
        return self.q_full * x

    def lift(self, b):
        return self.L0 + (self.b0 - np.asarray(b, dtype=float))

    def with_policy(self, *, cap=None, tau=None) -> "DynParams":
        return replace(self, cap=cap, tau=0.0 if tau is None else float(tau))


# --------------------------------------------------------------------- actions
def actions(p: DynParams, b: np.ndarray):
    """Action values and availability at each b.

    intersect: columns 0..m-1 are the levels, available where they fit under
        q_max(b); column m is "pump q_max(b)", available only where no level
        fits. The action set jumps as q_max crosses a level, so V(b) is
        discontinuous there.
    clip: column j pumps min(level_j, q_max(b)); levels that clip to the same
        amount are duplicates, so only the first is kept. The action set moves
        continuously with b.
    """
    lv = p.action_levels()
    qm = p.qmax(b)
    A = np.empty((len(b), len(lv) + 1))
    ok = np.empty_like(A, dtype=bool)
    if p.action_rule == "clip":
        A[:, :-1] = np.minimum(lv[None, :], qm[:, None])
        A[:, -1] = qm
        fits = lv[None, :] <= qm[:, None] + 1e-12
        ok[:, :-1] = fits
        first_clipped = np.argmin(fits, axis=1)            # first level that does not fit
        any_clipped = ~fits.all(axis=1)
        ok[np.flatnonzero(any_clipped), first_clipped[any_clipped]] = True
        ok[:, -1] = False
        return A, ok
    A[:, :-1] = lv
    A[:, -1] = qm
    ok[:, :-1] = lv[None, :] <= qm[:, None] + 1e-12
    ok[:, -1] = ~ok[:, :-1].any(axis=1)
    return A, ok


@dataclass
class Stage:
    """Everything about the stage game at a set of b values, given next-year values."""
    cands: list[tuple[int, ...]]
    valid: np.ndarray       # (C, nb)
    act: np.ndarray         # (C, H, nb) action of each type
    qbar: np.ndarray        # (C, nb)
    V: np.ndarray           # (C, H, nb) private value of each type
    S: np.ndarray           # (C, nb) average welfare (stage + continuation)
    gain: np.ndarray        # (C, nb) largest unilateral deviation gain


def stage(p: DynParams, b: np.ndarray, grid: np.ndarray, Vn: np.ndarray, Sn: np.ndarray,
          need_gain: bool = True) -> Stage:
    """Evaluate every per-type-symmetric candidate profile at states b.

    Vn (H, ngrid) and Sn (ngrid) are next year's private and social values on
    the grid; they are interpolated at b' = b - gamma*qbar.
    """
    H, N, s = len(p.types), p.N, p.shares
    A, ok = actions(p, b)
    ncol = A.shape[1]
    L = p.lift(b)
    # private and social stage payoffs of type h at each column
    priv = np.stack([[t.R(A[:, j]) - (p.tau + p.k * L) * A[:, j] for j in range(ncol)]
                     for t in p.types])                                    # (H, ncol, nb)
    soc = priv + p.tau * A[None, :, :].transpose(0, 2, 1)                   # add the fee back

    cands = list(product(range(ncol), repeat=H))
    C, nb = len(cands), len(b)
    valid = np.zeros((C, nb), dtype=bool)
    act = np.zeros((C, H, nb))
    qbar = np.zeros((C, nb))
    V = np.zeros((C, H, nb))
    S = np.zeros((C, nb))
    gain = np.full((C, nb), -np.inf)
    d = p.delta
    for c, cand in enumerate(cands):
        valid[c] = np.logical_and.reduce([ok[:, j] for j in cand])
        if not valid[c].any():
            continue
        for h, j in enumerate(cand):
            act[c, h] = A[:, j]
        qb = (s[:, None] * act[c]).sum(axis=0)
        qbar[c] = qb
        bn = b - p.gamma * qb
        S[c] = sum(s[h] * soc[h, j] for h, j in enumerate(cand)) + d * np.interp(bn, grid, Sn)
        for h, j in enumerate(cand):
            V[c, h] = priv[h, j] + d * np.interp(bn, grid, Vn[h])
            if not need_gain:
                continue
            for j2 in range(ncol):
                if j2 == j:
                    continue
                qd = qb + (A[:, j2] - A[:, j]) / N
                dev = priv[h, j2] + d * np.interp(b - p.gamma * qd, grid, Vn[h])
                g = np.where(ok[:, j2], dev - V[c, h], -np.inf)
                gain[c] = np.maximum(gain[c], g)
    return Stage(cands, valid, act, qbar, V, S, gain)


def select(p: DynParams, st: Stage, mode: Mode, b: np.ndarray):
    """Index of the chosen candidate at each b, plus diagnostics.

    Returns (choice, n_ne, failed) where n_ne is the number of symmetric NE
    (MPE modes) and failed marks states with no symmetric pure NE (the
    candidate with the smallest deviation gain is used there).
    """
    C, nb = st.valid.shape
    if mode == "planner":
        score = np.where(st.valid, st.S, -np.inf)
        return score.argmax(axis=0), np.ones(nb, int), np.zeros(nb, bool)
    if mode == "myopic":
        # each type independently maximizes its stage payoff (ignoring the future)
        A, ok = actions(p, b)
        L = p.lift(b)
        best = []
        for t in p.types:
            u = np.stack([t.R(A[:, j]) - (p.tau + p.k * L) * A[:, j] for j in range(A.shape[1])])
            u = np.where(ok.T, u, -np.inf)
            best.append(u.argmax(axis=0))            # ties -> lowest level
        index = {c: i for i, c in enumerate(st.cands)}
        choice = np.array([index[tuple(int(x[i]) for x in best)] for i in range(nb)])
        return choice, np.ones(nb, int), np.zeros(nb, bool)
    stable = st.valid & (st.gain <= TOL)
    n_ne = stable.sum(axis=0)
    failed = n_ne == 0
    if mode == "mpe_pess":
        score = np.where(stable, -st.S, np.inf)
        choice = score.argmin(axis=0)
    elif mode == "mpe_opt":
        score = np.where(stable, st.S, -np.inf)
        choice = score.argmax(axis=0)
    else:
        raise ValueError(mode)
    if failed.any():
        fallback = np.where(st.valid, st.gain, np.inf).argmin(axis=0)
        choice = np.where(failed, fallback, choice)
    return choice, n_ne, failed


@dataclass
class DynSolution:
    params: DynParams
    mode: Mode
    grid: np.ndarray
    S: np.ndarray            # (T+1, nb) average welfare per farmer
    V: np.ndarray            # (T+1, H, nb) private value per type
    act: np.ndarray          # (T, H, nb) chosen action
    n_ne: np.ndarray         # (T, nb)
    n_failed: int
    i0: int = field(default=0)
    stationary_iters: int = 0      # policy-iteration steps; -1 = long-horizon fallback

    @property
    def W(self) -> float:
        """Lifetime average welfare per acre from b_0 at t = 0."""
        return float(self.S[0, self.i0])

    def V0(self, h: int) -> float:
        return float(self.V[0, h, self.i0])


def solve_dynamic(p: DynParams, mode: Mode) -> DynSolution:
    grid = p.grid()
    nb, H, T = len(grid), len(p.types), p.T
    S = np.zeros((T + 1, nb))
    V = np.zeros((T + 1, H, nb))
    act = np.zeros((T, H, nb))
    n_ne = np.zeros((T, nb), dtype=int)
    n_failed = 0
    cols = np.arange(nb)
    stationary_iters = 0
    if p.terminal == "stationary":
        try:
            V[T], S[T], stationary_iters = stationary_values(p, mode, grid)
        except RuntimeError:
            V[T], S[T] = long_horizon_values(p, mode, grid)
            stationary_iters = -1          # flags the fallback
    for t in range(T - 1, -1, -1):
        st = stage(p, grid, grid, V[t + 1], S[t + 1], need_gain=mode.startswith("mpe"))
        choice, nn, failed = select(p, st, mode, grid)
        S[t] = st.S[choice, cols]
        V[t] = st.V[choice, :, cols].T
        act[t] = st.act[choice, :, cols].T
        n_ne[t] = nn
        n_failed += int(failed.sum())
    i0 = int(np.argmin(np.abs(grid - p.b0)))
    return DynSolution(p, mode, grid, S, V, act, n_ne, n_failed, i0, stationary_iters)


def interp_matrix(grid: np.ndarray, x: np.ndarray) -> np.ndarray:
    """M with (M @ f) == np.interp(x, grid, f) for any f on the grid."""
    nb = len(grid)
    xc = np.clip(x, grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, xc, side="right") - 1, 0, nb - 2)
    w = (xc - grid[i]) / (grid[i + 1] - grid[i])
    M = np.zeros((len(x), nb))
    rows = np.arange(len(x))
    M[rows, i] = 1 - w
    M[rows, i + 1] += w
    return M


def stationary_values(p: DynParams, mode: Mode, grid: np.ndarray, max_iter: int = 200):
    """Infinite-horizon values for `mode`, by policy iteration.

    Given values, pick each state's action profile with the same rule as the
    finite-horizon solver (planner argmax, NE selection, or myopic); evaluate
    that stationary policy exactly by solving (I - delta*M) v = payoff, where
    M interpolates next year's state. Stop when the policy repeats: it is then
    a stationary equilibrium (or optimum) of the infinite-horizon game.
    Returns (V, S, iterations); raises if the policy never settles.
    """
    H, nb = len(p.types), len(grid)
    V, S = np.zeros((H, nb)), np.zeros(nb)
    cols = np.arange(nb)
    prev = None
    L = p.lift(grid)
    for it in range(1, max_iter + 1):
        st = stage(p, grid, grid, V, S, need_gain=mode.startswith("mpe"))
        choice = select(p, st, mode, grid)[0]
        if prev is not None and np.array_equal(choice, prev):
            return V, S, it
        prev = choice
        act = st.act[choice, :, cols].T                       # (H, nb)
        qbar = st.qbar[choice, cols]
        A = np.eye(nb) - p.delta * interp_matrix(grid, grid - p.gamma * qbar)
        priv = np.stack([t.R(act[h]) - (p.tau + p.k * L) * act[h] for h, t in enumerate(p.types)])
        soc = sum(p.shares[h] * (t.R(act[h]) - p.k * L * act[h]) for h, t in enumerate(p.types))
        sol = np.linalg.solve(A, np.column_stack([*priv, soc]))
        V, S = sol[:, :H].T.copy(), sol[:, H].copy()
    raise RuntimeError(f"policy iteration for {mode} did not settle in {max_iter} steps")


LONG_HORIZON = 500


def long_horizon_values(p: DynParams, mode: Mode, grid: np.ndarray, years: int = LONG_HORIZON):
    """Fallback terminal value: backward induction over `years` from V = 0.

    Used when policy iteration cycles (NE selection can flip between two
    equilibria from one iterate to the next). delta**500 is below 1e-11 at
    delta = 0.95, so the truncation is negligible, though a cycling selection
    may leave the policy itself non-stationary.
    """
    H, nb = len(p.types), len(grid)
    V, S = np.zeros((H, nb)), np.zeros(nb)
    cols = np.arange(nb)
    for _ in range(years):
        st = stage(p, grid, grid, V, S, need_gain=mode.startswith("mpe"))
        choice = select(p, st, mode, grid)[0]
        V, S = st.V[choice, :, cols].T.copy(), st.S[choice, cols].copy()
    return V, S


def simulate(sol: DynSolution, b_start: float | None = None):
    """Forward path from b_0: re-solves the stage game at the actual b each year.

    Returns dict with arrays b (T+1), qbar (T), act (T, H), welfare (T, stage
    average welfare including the rebate).
    """
    p, grid = sol.params, sol.grid
    b = p.b0 if b_start is None else b_start
    bs, qs, acts, ws = [b], [], [], []
    for t in range(p.T):
        bb = np.array([b])
        st = stage(p, bb, grid, sol.V[t + 1], sol.S[t + 1], need_gain=sol.mode.startswith("mpe"))
        c = int(select(p, st, sol.mode, bb)[0][0])
        a = st.act[c, :, 0]
        q = float(st.qbar[c, 0])
        L = float(p.lift(b))
        ws.append(float(sum(sh * (t_.R(x) - p.k * L * x) for sh, t_, x in zip(p.shares, p.types, a))))
        acts.append(a.copy())
        qs.append(q)
        b = b - p.gamma * q
        bs.append(b)
    return dict(b=np.array(bs), qbar=np.array(qs), act=np.array(acts), welfare=np.array(ws))


def deviation_gain_scalar(sol: DynSolution, t: int, ib: int) -> float:
    """Largest unilateral deviation gain at grid state (t, b_ib), from scratch.

    Recomputes the chosen profile's value and every single-farmer deviation with
    scalar arithmetic, using only next year's stored values.
    """
    p, grid = sol.params, sol.grid
    b = float(grid[ib])
    lv = list(p.action_levels())
    qm = float(p.qmax(b))
    if p.action_rule == "clip":
        avail = sorted({min(q, qm) for q in lv})
    else:
        avail = [q for q in lv if q <= qm + 1e-12] or [qm]
    a = [float(x) for x in sol.act[t, :, ib]]
    qbar = sum(t_.count * x for t_, x in zip(p.types, a)) / p.N
    L = p.L0 + p.b0 - b
    best = -np.inf
    for h, t_ in enumerate(p.types):
        def value(q, qb):
            return (float(t_.R(q)) - (p.tau + p.k * L) * q
                    + p.delta * float(np.interp(b - p.gamma * qb, grid, sol.V[t + 1, h])))
        here = value(a[h], qbar)
        for q in avail:
            if q != a[h]:
                best = max(best, value(q, qbar + (q - a[h]) / p.N) - here)
    return best


# --------------------------------------------------------------------- policies
def recovery(W_policy: float, W_mpe: float, W_planner: float) -> float:
    gap = W_planner - W_mpe
    if gap <= 1e-9:
        return float("nan")
    return (W_policy - W_mpe) / gap


def fee_grid(p: DynParams, n: int = 21) -> list[float]:
    """0 to 1.1 x the steepest revenue slope between adjacent levels.

    Past that slope every farmer already pumps the minimum level, so higher
    fees change nothing.
    """
    lv = p.action_levels()
    sat = max(float(np.max(np.diff(t.R(lv)) / np.diff(lv))) for t in p.types)
    return [float(x) for x in np.linspace(0.0, 1.1 * sat, n)]
