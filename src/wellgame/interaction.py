"""Profile-level game: the general form both models share.

Each farmer i has a lift L_i = L0 + Σ_j B_ij q_j. The payoff is

    u_i = R_i(q_i) - τ q_i - k q_i L_i.

* Non-spatial model: B_ij = β_eff for all i, j (everyone shares one lift).
* Spatial model (later): B_ij from a drawdown model on real well locations.

If B is symmetric, the game is an exact potential game with

    Φ(q) = Σ_i [R_i(q_i) - (τ + k L0) q_i - k B_ii q_i²] - k Σ_{i<j} B_ij q_i q_j.

This module works on explicit profiles, so it is exponential in N. Use it
for small-N checks and as the reference the fast solvers are tested against.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .params import GameParams


@dataclass
class InteractionGame:
    revenue: list[dict[float, float]]   # one revenue curve per farmer
    actions: list[list[float]]          # available levels per farmer
    B: np.ndarray                       # N x N drawdown interaction matrix
    k: float
    L0: float
    tau: float = 0.0
    rebate_fee: bool = True

    @property
    def N(self) -> int:
        return len(self.revenue)

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_params(cls, p: GameParams) -> "InteractionGame":
        revenue, actions = [], []
        for t in p.types:
            for _ in range(t.count):
                revenue.append(t.revenue)
                actions.append(p.levels(t))
        N = len(revenue)
        B = np.full((N, N), p.beta_eff)
        return cls(revenue, actions, B, p.k, p.L0, p.tau, p.rebate_fee)

    # ---- payoffs ------------------------------------------------------------
    def lifts(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        return self.L0 + self.B @ q

    def payoffs(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        L = self.lifts(q)
        R = np.array([self.revenue[i][q[i]] for i in range(self.N)])
        return R - self.tau * q - self.k * q * L

    def welfare(self, q) -> float:
        w = float(self.payoffs(q).sum())
        if self.rebate_fee:
            w += self.tau * float(np.sum(q))
        return w

    def potential(self, q) -> float:
        if not np.allclose(self.B, self.B.T):
            raise ValueError("potential only defined for symmetric B")
        q = np.asarray(q, dtype=float)
        R = sum(self.revenue[i][q[i]] for i in range(self.N))
        lin = (self.tau + self.k * self.L0) * q.sum()
        diag = self.k * float(np.sum(np.diag(self.B) * q * q))
        off = self.k * float(q @ np.triu(self.B, 1) @ q)
        return R - lin - diag - off

    # ---- equilibrium checks -------------------------------------------------
    def best_deviation(self, q, i) -> tuple[float, float]:
        """(best level for i given others, gain over current level)."""
        q = list(q)
        cur = self.payoffs(q)[i]
        best_a, best_gain = q[i], 0.0
        for a in self.actions[i]:
            if a == q[i]:
                continue
            q2 = q.copy()
            q2[i] = a
            gain = self.payoffs(q2)[i] - cur
            if gain > best_gain + 1e-9:
                best_a, best_gain = a, gain
        return best_a, best_gain

    def is_nash(self, q) -> bool:
        return all(self.best_deviation(q, i)[1] <= 1e-9 for i in range(self.N))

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
