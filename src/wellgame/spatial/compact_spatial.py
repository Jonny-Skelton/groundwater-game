"""Spatial Compact game (Spec C): real Upper Republican wells, stream depletion
weighted by distance to the nearest perennial stream.

Each well i irrigates A_i acres at depth q_i from a level set (inches). Its
pumping depletes streamflow by d_i * A_i * q_i acre-inches over the Compact
accounting horizon, where d_i is the Glover-Balmer (1954) depleted-volume
fraction for a well a_i ft from the stream. Basin depletion is

    D(q) = sum_i d_i A_i q_i.

The threshold is the depletion if every well pumped kappa x the allocation:
Dbar = kappa * allocation * sum_i d_i A_i. When D > Dbar (hard) every acre in
the basin pays P; with w > 0 the penalty phases in, phi = logistic((D - Dbar)
/ (w * sum_i d_i A_i)), so w is in inches of depletion-weighted average
pumping, the same units as Spec A.

Per-acre payoff of well i:

    v_i = R(q_i) - tau_i q_i - k q_i L_i - P phi(D),
    L_i = L0 + sum_j G_ij A_j q_j           (Theis lift; G may be None)

Welfare W = sum_i A_i [R(q_i) - k q_i L_i] - P phi(D) sum_i A_i  (fees rebated).

Without the lift cross-terms (G None or diagonal), v_i is an exact potential
game with Psi(q) = sum_i [R(q_i) - (tau_i + k L0) q_i - k G_ii A_i q_i^2]
- P phi(D): the penalty is one common function of D, so best-response
dynamics terminate. With the (tiny) Theis cross-terms that guarantee is lost,
so every reported equilibrium carries a deviation certificate instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import erfc

FT_PER_M = 3.2808333333  # US survey foot
ALLOCATION = 12.5


# ------------------------------------------------------------------ streams
def stream_points(geojson_path, spacing_ft: float = 100.0) -> np.ndarray:
    """Densified stream vertices in Nebraska State Plane (EPSG:32104), ft.

    The well file uses EPSG:32104 in US survey feet (checked against the
    registry's lat/long to the foot)."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 32104, always_xy=True)
    with open(geojson_path) as f:
        gj = json.load(f)
    out = []
    for feat in gj["features"]:
        geom = feat["geometry"]
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        for line in lines:
            lon, lat = np.asarray(line, dtype=float).T[:2]
            x, y = tr.transform(lon, lat)
            xy = np.c_[x, y] * FT_PER_M
            for a, b in zip(xy[:-1], xy[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing_ft)))
                out.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
            out.append(xy[-1:])
    return np.vstack(out)


def distance_to_stream(xy: np.ndarray, pts: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    return cKDTree(pts).query(xy)[0]


def glover_volume_fraction(a_ft, T: float, S: float, t_days: float) -> np.ndarray:
    """Share of the volume pumped over [0, t] that has come out of the stream by t.

    Glover and Balmer (1954) depletion rate fraction is erfc(u),
    u = sqrt(a^2 S / (4 T t)); integrating over time gives the volume fraction
    (1 + 2u^2) erfc(u) - 2u exp(-u^2) / sqrt(pi)."""
    u = np.sqrt(np.asarray(a_ft, float) ** 2 * S / (4.0 * T * t_days))
    return (1 + 2 * u**2) * erfc(u) - 2 * u * np.exp(-u**2) / np.sqrt(np.pi)


# ------------------------------------------------------------------ the game
@dataclass
class SpatialCompact:
    acres: np.ndarray                 # A_i
    d: np.ndarray                     # depletion fraction d_i
    revenue: dict[float, float]       # $/acre at each level (one soil type)
    k: float
    L0: float
    P: float = 0.0
    kappa: float = 1.0
    w: float = 0.0
    tau: np.ndarray | float = 0.0     # $/acre-inch, scalar or per well
    G: object = None                  # sparse symmetric Theis matrix (ft per acre-inch) or None
    cap: float | None = None          # uniform cap, paper rule: drop levels above it
    allocation: float = ALLOCATION
    d_floor: float = 1e-6             # d below this counts as 0 (see __post_init__)
    levels: np.ndarray = field(init=False)
    R: np.ndarray = field(init=False)

    def __post_init__(self):
        self.acres = np.asarray(self.acres, float)
        # Far wells have d ~ 1e-10 at short horizons. Left in, best response
        # fills the last sliver of slack under a hard threshold with them until
        # D sits within float rounding of Dbar, and whether that profile is
        # over or under then depends on summation order. Their depletion is
        # economically nil, so treat it as zero.
        self.d = np.where(np.asarray(self.d, float) < self.d_floor, 0.0, np.asarray(self.d, float))
        lv = sorted(self.revenue)
        if self.cap is not None:
            lv = [q for q in lv if q <= self.cap + 1e-12]
            if not lv:
                raise ValueError("cap removes every level")
        self.levels = np.array(lv, float)
        self.R = np.array([self.revenue[q] for q in lv], float)
        self.tau_i = np.broadcast_to(np.asarray(self.tau, float), self.acres.shape).copy()
        self.dA = self.d * self.acres
        self.Dbar = self.kappa * self.allocation * self.dA.sum()
        self.scale = self.dA.sum()            # converts D to depletion-weighted inches
        if self.G is not None:
            self.Gdiag = np.asarray(self.G.diagonal(), float)
            self.Gcsc = self.G.tocsc()
        else:
            self.Gdiag = np.zeros_like(self.acres)

    @property
    def N(self):
        return len(self.acres)

    def with_(self, **kw) -> "SpatialCompact":
        base = dict(acres=self.acres, d=self.d, revenue=self.revenue, k=self.k, L0=self.L0,
                    P=self.P, kappa=self.kappa, w=self.w, tau=self.tau, G=self.G,
                    cap=self.cap, allocation=self.allocation, d_floor=self.d_floor)
        base.update(kw)
        return SpatialCompact(**base)

    # ---- pieces
    def phi(self, D):
        D = np.asarray(D, float)
        if self.w == 0:   # relative tolerance, so float noise in D can't flip phi
            return (D > self.Dbar * (1 + 1e-9) + 1e-9).astype(float)
        z = (D - self.Dbar) / (self.w * self.scale)
        return 0.5 * (1 + np.tanh(z / 2))          # logistic, overflow-safe

    def depletion(self, q):
        return float(self.dA @ q)

    def drawdown(self, q):
        """sum_j G_ij A_j q_j for every i (0 if no G)."""
        if self.G is None:
            return np.zeros(self.N)
        return np.asarray(self.G @ (self.acres * q)).ravel()

    def rev(self, q):
        return np.interp(q, self.levels, self.R) if len(self.levels) > 1 else np.full_like(q, self.R[0])

    def welfare(self, q) -> float:
        q = np.asarray(q, float)
        L = self.L0 + self.drawdown(q)
        return float(self.acres @ (self.rev(q) - self.k * q * L) - self.P * self.phi(self.depletion(q)) * self.acres.sum())

    def per_acre_payoffs(self, q):
        q = np.asarray(q, float)
        L = self.L0 + self.drawdown(q)
        return self.rev(q) - self.tau_i * q - self.k * q * L - self.P * self.phi(self.depletion(q))

    # ---- one well's options, holding the others fixed
    def _options(self, i, q, D, h):
        """Per-acre payoff of well i at every level, others fixed.
        h is the drawdown vector at q (from everyone, incl. i)."""
        a = self.levels
        own_now = self.Gdiag[i] * self.acres[i] * q[i]
        L = self.L0 + (h[i] - own_now) + self.Gdiag[i] * self.acres[i] * a
        Dn = D + self.dA[i] * (a - q[i])
        return self.R - self.tau_i[i] * a - self.k * a * L - self.P * self.phi(Dn)

    def _move(self, i, q, new, D, h):
        dV = self.acres[i] * (new - q[i])
        D += self.dA[i] * (new - q[i])
        if self.G is not None and dV != 0:
            col = self.Gcsc.getcol(i)
            h[col.indices] += col.data * dV
        q[i] = new
        return D

    def best_response_dynamics(self, start, seed=0, max_sweeps=200, tol=1e-9):
        rng = np.random.default_rng(seed)
        q = self.snap(start)
        D, h = self.depletion(q), self.drawdown(q)
        for sweep in range(max_sweeps):
            moved = 0
            for i in rng.permutation(self.N):
                v = self._options(i, q, D, h)
                cur = int(np.searchsorted(self.levels, q[i]))
                b = int(np.argmax(v))
                if v[b] > v[cur] + tol:
                    D = self._move(i, q, self.levels[b], D, h)
                    moved += 1
            D = self.depletion(q)          # resync: no drift from incremental updates
            if moved == 0:
                return q, sweep
        raise RuntimeError("best-response dynamics did not converge")

    def snap(self, start):
        q = np.broadcast_to(np.asarray(start, float), self.acres.shape).copy()
        idx = np.clip(np.searchsorted(self.levels, q - 1e-9), 0, len(self.levels) - 1)
        lo = self.levels[np.maximum(idx - 1, 0)]
        hi = self.levels[idx]
        return np.where(np.abs(hi - q) <= np.abs(lo - q), hi, lo)  # nearest allowed level

    def max_deviation_gain(self, q) -> float:
        """Largest per-acre gain any well gets by deviating alone (certificate)."""
        q = np.asarray(q, float).copy()
        D, h = self.depletion(q), self.drawdown(q)
        best = -np.inf
        for i in range(self.N):
            v = self._options(i, q, D, h)
            cur = int(np.searchsorted(self.levels, q[i]))
            best = max(best, float(v.max() - v[cur]))
        return best

    # ---- planner
    def optimum(self, extra_starts=()):
        """Social optimum.

        Hard threshold: the best of (a) a multiple-choice knapsack that keeps
        D <= Dbar, solved exactly as a MILP with the own-lift terms, and (b)
        every well at its no-penalty best with the penalty paid. Lift
        cross-terms (Theis, < $1/acre for 95% of wells) are left out of the
        MILP and then added back exactly, followed by planner coordinate ascent
        on the true W. Smooth threshold: phi depends on q only through D, so
        solve the knapsack at a grid of depletion budgets B and keep the best
        V*(B) - P phi(D) sum A, again polished by coordinate ascent."""
        if self.w == 0:
            budgets = [self.Dbar]
        else:   # phi depends only on D: scan depletion budgets around the threshold
            span = self.w * self.scale
            budgets = list(self.Dbar + span * np.linspace(-8, 8, 33))
        cands = [self._milp_under_threshold(B) for B in budgets]
        cands.append(np.full(self.N, self.levels.max()))
        cands += [self.snap(s) for s in extra_starts]
        best_q, best_W = None, -np.inf
        for c in cands:
            if c is None:
                continue
            q = self._planner_ascent(c)
            Wq = self.welfare(q)
            if Wq > best_W:
                best_q, best_W = q, Wq
        return best_q, best_W

    def _milp_under_threshold(self, budget=None):
        """Best own-value profile with D <= budget.

        Exact MILP (HiGHS) for small N. For large N the MILP can stall for
        minutes on instances with many zero-depletion wells, so use the
        greedy LP solution of the multiple-choice knapsack instead: start at
        the top level and buy depletion cuts in order of value lost per unit
        of depletion saved (on each well's convex hull). The LP optimum has at
        most one fractional well; taking that well's whole step keeps the
        profile feasible and loses at most one well-step of value (well under
        0.01% of W here). Coordinate ascent then polishes the result."""
        if self.N > 200:
            return self._greedy_under_threshold(budget)
        return self._milp_exact(budget)

    def _own_values(self):
        a = self.levels
        return self.acres[:, None] * (self.R[None, :] - self.k * a[None, :] *
                                      (self.L0 + self.Gdiag[:, None] * self.acres[:, None] * a[None, :]))

    def _greedy_under_threshold(self, budget=None):
        B = self.Dbar if budget is None else budget
        a, val = self.levels, self._own_values()
        m = len(a)
        top = np.argmax(val, axis=1)                    # each well's no-penalty best level
        q_idx = top.copy()
        D = float(self.dA @ a[q_idx])
        if D <= B + 1e-9:
            return a[q_idx]
        # lower convex hull steps for each well, from its best level downward
        steps = []                                      # (ratio, well, to_level_index)
        for i in range(self.N):
            if self.dA[i] <= 0:
                continue
            cur = top[i]
            while True:
                best, bj = np.inf, None
                for j in range(cur):                    # lower levels only
                    dD = self.dA[i] * (a[cur] - a[j])
                    r = (val[i, cur] - val[i, j]) / dD
                    if r < best - 1e-15:
                        best, bj = r, j
                if bj is None:
                    break
                steps.append((best, i, bj))
                cur = bj
        steps.sort(key=lambda s: s[0])
        for _, i, j in steps:
            if D <= B + 1e-9:
                break
            if j < q_idx[i]:                            # hull steps arrive in order per well
                D -= self.dA[i] * (a[q_idx[i]] - a[j])
                q_idx[i] = j
        if D > B + 1e-9:
            return None                                 # budget infeasible even at the lowest levels
        # fill the slack left by the rounded last step: raise wells whose next
        # level up still fits, best value per unit depletion first
        for _ in range(m):
            cand = []
            for i in np.nonzero(q_idx < top)[0]:
                for j in range(q_idx[i] + 1, top[i] + 1):
                    dD = self.dA[i] * (a[j] - a[q_idx[i]])
                    gain = val[i, j] - val[i, q_idx[i]]
                    if gain > 0 and dD <= B - D + 1e-9:
                        cand.append((gain / max(dD, 1e-12), gain, i, j, dD))
            if not cand:
                break
            cand.sort(key=lambda c: (-c[0], -c[1]))
            for _, _, i, j, dD in cand:
                if j > q_idx[i] and dD <= B - D + 1e-9 and self.dA[i] * (a[j] - a[q_idx[i]]) == dD:
                    D += dD
                    q_idx[i] = j
        return a[q_idx]

    def _milp_exact(self, budget=None):
        from scipy.optimize import LinearConstraint, milp
        from scipy.sparse import coo_matrix
        N, m, a = self.N, len(self.levels), self.levels
        val = self._own_values()       # maximize -> minimize negative
        c = -val.ravel()
        rows = np.repeat(np.arange(N), m)
        one = LinearConstraint(coo_matrix((np.ones(N * m), (rows, np.arange(N * m))), shape=(N, N * m)), 1, 1)
        dep = LinearConstraint((self.dA[:, None] * a[None, :]).ravel()[None, :], -np.inf,
                               self.Dbar if budget is None else budget)
        res = milp(c, constraints=[one, dep], integrality=np.ones(N * m), bounds=(0, 1),
                   options={"time_limit": 120, "mip_rel_gap": 1e-7})
        if res.x is None:
            return None
        pick = res.x.reshape(N, m).argmax(1)
        return a[pick]

    def _planner_ascent(self, q, max_sweeps=50, tol=1e-6):
        """Single-well moves that raise true W, using incremental Delta W."""
        q = np.asarray(q, float).copy()
        D, h = self.depletion(q), self.drawdown(q)
        Atot = self.acres.sum()
        for _ in range(max_sweeps):
            improved = False
            for i in range(self.N):
                Ai, gii = self.acres[i], self.Gdiag[i]
                a = self.levels
                own_now = gii * Ai * q[i]
                L_other = self.L0 + h[i] - own_now          # lift at i from everyone else
                # sum_{j != i} G_ji A_j q_j  (others' exposure to i's volume)
                if self.G is not None:
                    col = self.Gcsc.getcol(i)
                    expo = float(col.data @ (self.acres[col.indices] * q[col.indices])) - gii * Ai * q[i]
                else:
                    expo = 0.0
                own = Ai * (self.R - self.k * a * (L_other + gii * Ai * a))
                cross = -self.k * expo * Ai * a              # extra lift cost on others (linear in a)
                pen = -self.P * Atot * self.phi(D + self.dA[i] * (a - q[i]))
                tot = own + cross + pen
                cur = int(np.searchsorted(a, q[i]))
                b = int(np.argmax(tot))
                if tot[b] > tot[cur] + tol:
                    D = self._move(i, q, a[b], D, h)
                    improved = True
            if not improved:
                break
        return q
