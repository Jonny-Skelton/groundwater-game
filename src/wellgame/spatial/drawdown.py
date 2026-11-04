"""Pairwise drawdown matrix B_ij for the spatial model.

B_ij = feet of extra lift at well i per acre-inch pumped at well j.

Planned approach: Theis (or Cooper–Jacob) drawdown from each well over one
irrigation season, converted to ft per acre-inch per acre irrigated. Theis
drawdown depends only on distance, so B is symmetric and the game stays an
exact potential game (see interaction.py).

Inputs to calibrate, each with a cited source:
    T   transmissivity (ft²/day)
    S   storativity / specific yield (dimensionless)
    t   pumping duration (days per season)
    A   irrigated acres per well (to convert acre-inches to volume)
"""

from __future__ import annotations

import numpy as np


def pairwise_distances(xy: np.ndarray) -> np.ndarray:
    """Euclidean distances (ft) between well coordinates, shape (N, 2)."""
    d = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def beta_matrix(xy: np.ndarray, *, T: float, S: float, t_days: float,
                acres: float, r_well: float = 1.0) -> np.ndarray:
    """Return the N x N symmetric drawdown matrix B.

    TODO(spatial): implement with the Theis well function
        s(r, t) = Q / (4πT) · W(u),   u = r² S / (4 T t)
    (scipy.special.exp1 gives W(u)). Use r_well on the diagonal so B_ii is the
    farmer's own drawdown. Unit-test against a hand calculation for two wells.
    """
    raise NotImplementedError("spatial drawdown model not implemented yet")
