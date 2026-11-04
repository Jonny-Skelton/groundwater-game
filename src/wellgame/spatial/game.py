"""Spatial game construction and large-N solvers.

The payoff model is InteractionGame with a non-uniform B, so payoffs,
welfare, the potential, the NE check and best-response dynamics all work
already. What enumeration can't do at N in the hundreds:

* Nash equilibria: run best_response_dynamics from many random starts and
  keep the distinct endpoints (each is a pure NE, guaranteed by the potential).
* Social optimum: W(q) is quadratic in q with discrete q, i.e. a small
  integer quadratic program. Encode each farmer's level as one-hot binaries
  and hand it to a MIQP solver (e.g. OR-Tools CP-SAT with scaled integer
  coefficients, or Gurobi if licensed). Check against brute force for N ≤ 8.
* Policies: uniform cap, uniform fee, and per-well Pigouvian fee
  τ_i = k Σ_{j≠i} B_ji q_j at the optimum.
"""

from __future__ import annotations

import numpy as np

from ..interaction import InteractionGame


def build_spatial_game(revenue: list[dict[float, float]], actions: list[list[float]],
                       B: np.ndarray, k: float, L0: float, tau=0.0,
                       rebate_fee: bool = True) -> InteractionGame:
    if not np.allclose(B, B.T):
        raise ValueError("B must be symmetric for the potential-game guarantees")
    return InteractionGame(revenue, actions, B, k, L0, tau, rebate_fee)


def solve_spatial(game: InteractionGame, n_starts: int = 50, seed: int = 0):
    """TODO(spatial): BR dynamics for NE + MIQP for the optimum (see module doc)."""
    raise NotImplementedError("spatial solver not implemented yet")
