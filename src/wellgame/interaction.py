"""Profile-level game: the general form both models share.

Farmer i irrigates A_i acres at depth q_i, so pumps volume V_i = A_i q_i. Lift
is L_i = L0_i + Σ_j G_ij V_j, and the farm payoff is

    U_i = A_i R_i(q_i) - τ V_i - k V_i L_i.

Welfare is Σ_i U_i, plus τ Σ_i V_i if the fee is rebated.

* Non-spatial model: A_i = 1, L0_i = L0, G_ij = β_eff for all i, j (everyone
  shares one lift).
* Spatial model (later): G_ij from a drawdown model on real well locations.
  G may be a scipy.sparse matrix.

If G is symmetric, the game is an exact potential game with

    Φ(q) = Σ_i [A_i R_i(q_i) - (τ + k L0_i) V_i - k G_ii V_i²]
           - k Σ_{i<j} G_ij V_i V_j.

Enumeration (all_profiles, brute_force) is exponential in N: use it for
small-N checks and as the reference the fast solvers are tested against.
best_deviation and apply_move share a drawdown vector, so a best-response step
costs O(levels) plus one column of G rather than a full recompute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .params import GameParams

try:
    from scipy import sparse as _sparse
except ImportError:  # scipy is optional: only the `spatial` extra needs it
    _sparse = None


def _per_farmer(x, N: int, name: str) -> np.ndarray:
    """A length-N float vector from a vector or a scalar to broadcast."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return np.full(N, float(x))
    if x.shape != (N,):
        raise ValueError(f"{name} must be a scalar or length-{N} vector, got shape {x.shape}")
    return x


@dataclass
class InteractionGame:
    revenue: list[dict[float, float]]   # one per-acre revenue curve per farmer
    actions: list[list[float]]          # available levels per farmer
    G: np.ndarray                       # N x N drawdown per unit volume (dense or sparse)
    k: float
    L0: float | np.ndarray              # scalar broadcasts; stored as a length-N vector
    tau: float = 0.0
    rebate_fee: bool = True
    acres: np.ndarray | None = None     # default ones; stored as a length-N vector
    _is_sparse: bool = field(init=False, repr=False, compare=False)
    _diag: np.ndarray = field(init=False, repr=False, compare=False)
    _symmetric: bool | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        N = self.N
        self.acres = _per_farmer(1.0 if self.acres is None else self.acres, N, "acres")
        self.L0 = _per_farmer(self.L0, N, "L0")
        self._is_sparse = _sparse is not None and _sparse.issparse(self.G)
        if self._is_sparse:
            # CSC so apply_move can read column i directly. Duplicates must go
            # because apply_move's fancy-indexed += would drop all but one.
            self.G = self.G.tocsc().astype(float)
            self.G.sum_duplicates()
        else:
            self.G = np.asarray(self.G, dtype=float)
        if self.G.shape != (N, N):
            raise ValueError(f"G must be {N} x {N}, got shape {self.G.shape}")
        self._diag = self.G.diagonal()

    @property
    def N(self) -> int:
        return len(self.revenue)

    @property
    def B(self):
        """Former name of G; the two coincide when acres are 1."""
        return self.G

    @property
    def is_symmetric(self) -> bool:
        """Whether G is symmetric, relative to its largest entry.

        np.allclose's absolute tolerance would wave through any asymmetry
        below 1e-8, which is the scale of far-field per-volume drawdown.
        """
        if self._symmetric is None:
            scale = abs(self.G).max()
            self._symmetric = bool(abs(self.G - self.G.T).max() <= 1e-9 * scale)
        return self._symmetric

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_params(cls, p: GameParams) -> "InteractionGame":
        revenue, actions = [], []
        for t in p.types:
            for _ in range(t.count):
                revenue.append(t.revenue)
                actions.append(p.levels(t))
        N = len(revenue)
        G = np.full((N, N), p.beta_eff)
        return cls(revenue, actions, G, p.k, p.L0, p.tau, p.rebate_fee)

    # ---- payoffs ------------------------------------------------------------
    def volumes(self, q) -> np.ndarray:
        return self.acres * np.asarray(q, dtype=float)

    def drawdown(self, q) -> np.ndarray:
        """Σ_j G_ij V_j for each i: the lift above L0_i."""
        return self.G @ self.volumes(q)

    def lifts(self, q) -> np.ndarray:
        return self.L0 + self.drawdown(q)

    def _farm_revenue(self, q) -> np.ndarray:
        return self.acres * np.array([self.revenue[i][q[i]] for i in range(self.N)])

    def payoffs(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        V = self.volumes(q)
        return self._farm_revenue(q) - self.tau * V - self.k * V * self.lifts(q)

    def welfare(self, q) -> float:
        w = float(self.payoffs(q).sum())
        if self.rebate_fee:
            w += self.tau * float(self.volumes(q).sum())
        return w

    def potential(self, q) -> float:
        if not self.is_symmetric:
            raise ValueError("potential only defined for symmetric G")
        q = np.asarray(q, dtype=float)
        V = self.volumes(q)
        R = float(self._farm_revenue(q).sum())
        lin = float((self.tau + self.k * self.L0) @ V)
        # G symmetric: V'GV = Σ G_ii V_i² + 2 Σ_{i<j} G_ij V_i V_j, so this is
        # the diagonal and i<j terms of Φ without materializing triu(G).
        quad = 0.5 * self.k * float(V @ (self.G @ V) + self._diag @ (V * V))
        return R - lin - quad

    # ---- equilibrium checks -------------------------------------------------
    def best_deviation(self, q, i, drawdown=None) -> tuple[float, float]:
        """(best level for i given others, gain over current level).

        Pass the current self.drawdown(q) as `drawdown` to skip recomputing it.
        apply_move keeps that vector up to date as q changes.
        """
        D = self.drawdown(q) if drawdown is None else drawdown
        A, G_ii, rev = self.acres[i], self._diag[i], self.revenue[i]
        # Lift i faces from everything but its own pumping.
        base = self.L0[i] + D[i] - G_ii * A * q[i]

        def payoff(a):
            V = A * a
            return A * rev[a] - self.tau * V - self.k * V * (base + G_ii * V)

        cur = payoff(q[i])
        best_a, best_gain = q[i], 0.0
        for a in self.actions[i]:
            if a == q[i]:
                continue
            gain = payoff(a) - cur
            if gain > best_gain + 1e-9:
                best_a, best_gain = a, gain
        return best_a, best_gain

    def apply_move(self, q, i, a, drawdown) -> None:
        """Set q[i] = a, updating `drawdown` in place for i's neighbors only.

        i's pumping reaches j through G_ji, so this reads column i of G.
        """
        dV = self.acres[i] * (a - q[i])
        if self._is_sparse:
            col = slice(self.G.indptr[i], self.G.indptr[i + 1])
            drawdown[self.G.indices[col]] += self.G.data[col] * dV
        else:
            drawdown += self.G[:, i] * dV
        q[i] = a

    def is_nash(self, q) -> bool:
        D = self.drawdown(q)
        return all(self.best_deviation(q, i, D)[1] <= 1e-9 for i in range(self.N))

    def all_profiles(self):
        return product(*self.actions)

    def brute_force(self):
        """Enumerate every profile. Returns (opt_profile, W_opt, [(NE, W)])."""
        best_W, best_q, ne = -np.inf, None, []
        for q in self.all_profiles():
            W = self.welfare(q)
            if W > best_W + 1e-9:
                best_W, best_q = W, q
            if self.is_nash(q):
                ne.append((q, W))
        return best_q, best_W, ne
