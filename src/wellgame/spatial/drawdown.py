"""Pairwise drawdown matrix G_ij for the spatial model.

G_ij = season-averaged feet of extra lift at well i per acre-inch pumped at
well j. It is per unit of volume: InteractionGame applies V_j = A_j q_j itself,
so acres must not be folded in here.

Pumping V acre-inches evenly over t_p days is a rate Q = 3630 V / t_p (ft³/day).
Theis gives the drawdown at distance r after time t,

    s(r, t) = Q / (4πT) · E1(u),   u = r² S / (4 T t),

and G(r) is the average of s over t in (0, t_p] for V = 1. With u_p the value
of u at t = t_p,

    G(r) = 3630 / (4πT t_p) · W̄(u_p),   W̄(u) = ∫_0^1 E1(u/τ) dτ.

G depends only on distance, so the matrix is symmetric and the game stays an
exact potential game (see interaction.py). The model covers one season of
pumping from a static start: carryover between seasons belongs in L0.

Inputs, each needing a source before results are quoted (configs/spatial.toml):
    T      transmissivity (ft²/day)
    S      specific yield (dimensionless)
    t_p    pumping duration (days per season)
    r_eff  effective radius (ft) for the diagonal
    eps    truncation tolerance (see beta_matrix)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FT3_PER_ACRE_INCH = 3630.0

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
_E1_NEGLIGIBLE_AT = 40.0    # E1(u + 40) / E1(u) < e^-40
_CHUNK = 1 << 16            # bounds the (chunk x nodes) quadrature temporaries


def pairwise_distances(xy: np.ndarray) -> np.ndarray:
    """Euclidean distances (ft) between well coordinates, shape (N, 2)."""
    d = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def theis_drawdown(r, t, Q, *, T: float, S: float):
    """Theis drawdown (ft) at distance r (ft) after t days of pumping Q ft³/day."""
    from scipy.special import exp1

    u = np.asarray(r, dtype=float) ** 2 * S / (4.0 * T * np.asarray(t, dtype=float))
    return Q / (4.0 * np.pi * T) * exp1(u)


def season_mean_well_function(u) -> np.ndarray:
    """W̄(u) = ∫_0^1 E1(u/τ) dτ, the time average of E1 over a season, for u > 0.

    Quadrature runs in y = -ln τ, where the integrand E1(u e^y) e^-y is smooth.
    Stopping where E1 is negligible, at x = u + 40, keeps the nodes on the part
    of the range that matters for both tiny and large u.
    """
    from scipy.special import exp1

    u = np.asarray(u, dtype=float)
    if np.any(u <= 0):
        raise ValueError("u must be positive: E1 diverges at r = 0")
    flat = u.ravel()
    out = np.empty_like(flat)
    for start in range(0, flat.size, _CHUNK):
        block = flat[start:start + _CHUNK, None]
        y_max = np.log1p(_E1_NEGLIGIBLE_AT / block)
        y = 0.5 * y_max * (1.0 + _GL_NODES)
        out[start:start + _CHUNK] = (
            0.5 * y_max[:, 0] * ((exp1(block * np.exp(y)) * np.exp(-y)) @ _GL_WEIGHTS))
    return out.reshape(u.shape)


def unit_drawdown(r, *, T: float, S: float, t_p: float) -> np.ndarray:
    """G(r): season-averaged drawdown (ft) at r (ft) per acre-inch pumped."""
    u = np.asarray(r, dtype=float) ** 2 * S / (4.0 * T * t_p)
    return FT3_PER_ACRE_INCH / (4.0 * np.pi * T * t_p) * season_mean_well_function(u)


def cutoff_radius(threshold: float, r_start: float, *, T: float, S: float,
                  t_p: float) -> float:
    """The r (ft) beyond r_start where G(r) falls to threshold."""
    from scipy.optimize import brentq

    def excess(log_r):
        return float(unit_drawdown(np.exp(log_r), T=T, S=S, t_p=t_p)) - threshold

    lo = hi = np.log(r_start)
    while excess(hi) > 0:
        lo, hi = hi, hi + np.log(2.0)
    return float(np.exp(brentq(excess, lo, hi, xtol=1e-10)))


@dataclass
class DrawdownMatrix:
    G: object               # N x N symmetric scipy.sparse CSC matrix, ft per acre-inch
    median_nn_ft: float     # median nearest-neighbor distance
    threshold: float        # eps · G(median_nn_ft): every dropped entry is below this
    cutoff_ft: float        # distance at which G falls to threshold


def beta_matrix(xy: np.ndarray, *, T: float, S: float, t_p: float, r_eff: float,
                eps: float) -> DrawdownMatrix:
    """Build the truncated, symmetric drawdown matrix for wells at xy (ft).

    The diagonal is G(r_eff). Pairs closer than r_eff are also evaluated at
    r_eff: E1 diverges as r -> 0, and two wells that close draw from the same
    cone, so neither should affect the other more than it affects itself.

    Pairs with G_ij < threshold = eps · G(median nearest-neighbor distance) are
    dropped. Every dropped entry is below threshold, so the lift error at well
    i is at most threshold · Σ_j V_j over its dropped wells. That sum runs over
    many wells, so a small eps does not by itself mean a small lift error:
    scripts/check_drawdown.py measures the real one.
    """
    from scipy import sparse
    from scipy.spatial import cKDTree

    xy = np.asarray(xy, dtype=float)
    N = len(xy)
    if N < 2:
        raise ValueError("need at least two wells to define a nearest neighbor")
    if not 0.0 < eps < 1.0:
        raise ValueError("eps must be in (0, 1)")

    def G_of(r):
        return unit_drawdown(r, T=T, S=S, t_p=t_p)

    tree = cKDTree(xy)
    nn = tree.query(xy, k=2)[0][:, 1]
    median_nn = float(np.median(np.maximum(nn, r_eff)))
    threshold = eps * float(G_of(median_nn))
    cutoff = cutoff_radius(threshold, median_nn, T=T, S=S, t_p=t_p)

    # query_pairs, not sparse_distance_matrix: the latter loses zero distances.
    # The margin covers cutoff_radius's root tolerance, so that everything
    # beyond it really is below threshold.
    i, j = tree.query_pairs(cutoff * (1 + 1e-9), output_type="ndarray").T
    g = G_of(np.maximum(np.linalg.norm(xy[i] - xy[j], axis=1), r_eff))

    diag = np.arange(N)
    G = sparse.coo_matrix(
        (np.concatenate([g, g, np.full(N, float(G_of(r_eff)))]),
         (np.concatenate([i, j, diag]), np.concatenate([j, i, diag]))),
        shape=(N, N)).tocsc()
    return DrawdownMatrix(G, median_nn, threshold, cutoff)
