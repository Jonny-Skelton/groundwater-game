"""Theis drawdown matrix: hand calculation, symmetry, monotonicity, truncation."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from scipy.integrate import quad  # noqa: E402
from scipy.special import exp1  # noqa: E402

from wellgame import best_response_dynamics  # noqa: E402
from wellgame.spatial import beta_matrix, build_spatial_game  # noqa: E402
from wellgame.spatial.drawdown import (  # noqa: E402
    pairwise_distances, season_mean_well_function, theis_drawdown, unit_drawdown)

AQ = dict(T=10_000.0, S=0.16, t_p=90.0)
R_EFF = 1.0


def _wells(rng, N=300):
    """Clustered wells: spacing spans well below and above the cutoff."""
    centers = rng.uniform(0, 200_000, (N // 10, 2))
    return np.repeat(centers, 10, axis=0) + rng.normal(0, 3000, (N, 2))


def _untruncated(xy):
    """Off-diagonal G with no truncation, evaluated pair by pair."""
    r = np.maximum(pairwise_distances(xy), R_EFF)
    G = unit_drawdown(r, **AQ)
    np.fill_diagonal(G, 0.0)
    return G


def _closed_form(u):
    return (1 + u) * exp1(u) - np.exp(-u)


# ---- the kernel -------------------------------------------------------------
def test_theis_formula():
    # r = 1000, t = 30: u = 1e6 * 0.16 / 1.2e6 = 2/15.
    Q = 50_000.0
    expected = Q / (4 * np.pi * 10_000.0) * exp1(2 / 15)
    assert theis_drawdown(1000.0, 30.0, Q, T=10_000.0, S=0.16) == pytest.approx(expected)


def test_two_well_hand_calculation():
    # r = 2640 ft: u_p = 2640² · 0.16 / (4 · 10000 · 90) = 0.30976.
    m = beta_matrix(np.array([[0.0, 0.0], [2640.0, 0.0]]), r_eff=R_EFF, eps=1e-3, **AQ)
    prefactor = 3630.0 / (4 * np.pi * 10_000.0 * 90.0)
    assert m.G[0, 1] == pytest.approx(prefactor * _closed_form(0.30976), rel=1e-9)
    u_eff = R_EFF ** 2 * 0.16 / (4 * 10_000.0 * 90.0)
    assert m.G[0, 0] == pytest.approx(prefactor * _closed_form(u_eff), rel=1e-9)
    assert m.median_nn_ft == 2640.0


@pytest.mark.parametrize("r", [1.0, 500.0, 2640.0, 20_000.0])
def test_G_is_the_time_average_of_theis(r):
    # Straight from the definition: pump 1 acre-inch evenly, average s over t.
    t_p = AQ["t_p"]
    Q = 3630.0 * 1.0 / t_p
    total, _ = quad(lambda t: float(theis_drawdown(r, t, Q, T=AQ["T"], S=AQ["S"])),
                    0, t_p, points=[min(t_p / 2, 1e-3), t_p / 10], limit=500,
                    epsabs=0, epsrel=1e-10)
    assert unit_drawdown(r, **AQ) == pytest.approx(total / t_p, rel=1e-8)


def test_quadrature_matches_closed_form_over_the_whole_range():
    u = np.logspace(-12, 2, 400)
    assert season_mean_well_function(u) == pytest.approx(_closed_form(u), rel=1e-9)


def test_quadrature_handles_more_points_than_one_chunk():
    u = np.linspace(0.01, 5.0, 70_000)
    assert season_mean_well_function(u) == pytest.approx(_closed_form(u), rel=1e-9)


def test_zero_distance_is_rejected_by_the_kernel():
    with pytest.raises(ValueError):
        unit_drawdown(0.0, **AQ)


def test_monotone_decrease_with_distance():
    g = unit_drawdown(np.logspace(0, 4.7, 2000), **AQ)
    assert np.all(g > 0) and np.all(np.diff(g) < 0)


def test_matrix_entries_decrease_with_distance():
    xy = _wells(np.random.default_rng(0))
    G, d = beta_matrix(xy, r_eff=R_EFF, eps=1e-3, **AQ).G.toarray(), pairwise_distances(xy)
    for i in range(0, len(xy), 30):
        near = np.flatnonzero(G[i])
        near = near[near != i]
        order = np.argsort(d[i, near])
        assert np.all(np.diff(G[i, near][order]) <= 0)


# ---- the matrix -------------------------------------------------------------
def test_symmetric_and_accepted_by_the_game():
    rng = np.random.default_rng(1)
    N = 300
    m = beta_matrix(_wells(rng, N), r_eff=R_EFF, eps=1e-3, **AQ)
    assert abs(m.G - m.G.T).max() == 0
    rev = {6.0: 500.0, 12.0: 750.0, 18.0: 850.0}
    g = build_spatial_game([rev] * N, [[6.0, 12.0, 18.0]] * N, m.G, 0.1, 100.0,
                           acres=rng.uniform(40, 320, N))
    assert g.is_nash(best_response_dynamics(g, rng=rng).profile)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("eps", [1e-1, 1e-2, 1e-4])
def test_truncation_error_below_stated_bound(seed, eps):
    rng = np.random.default_rng(seed)
    xy = _wells(rng)
    m = beta_matrix(xy, r_eff=R_EFF, eps=eps, **AQ)
    full = _untruncated(xy)
    kept = m.G.toarray()
    np.fill_diagonal(kept, 0.0)
    dropped = full - kept

    assert np.count_nonzero(dropped) > 0  # the bound must not hold vacuously
    assert dropped[kept != 0] == pytest.approx(0.0, abs=1e-15)
    assert dropped.max() < m.threshold
    assert kept[kept != 0].min() >= m.threshold * (1 - 1e-6)

    V = rng.uniform(100, 5000, len(xy))
    bound = m.threshold * ((dropped > 0) @ V)
    assert np.all(dropped @ V <= bound)


def test_threshold_and_cutoff_definitions():
    xy = _wells(np.random.default_rng(2))
    m = beta_matrix(xy, r_eff=R_EFF, eps=1e-3, **AQ)
    d = pairwise_distances(xy)
    np.fill_diagonal(d, np.inf)
    assert m.median_nn_ft == pytest.approx(np.median(d.min(axis=1)))
    assert m.threshold == pytest.approx(1e-3 * unit_drawdown(m.median_nn_ft, **AQ))
    assert unit_drawdown(m.cutoff_ft, **AQ) == pytest.approx(m.threshold, rel=1e-6)
    assert m.cutoff_ft > m.median_nn_ft


def test_smaller_eps_keeps_more_and_reaches_further():
    xy = _wells(np.random.default_rng(3))
    loose = beta_matrix(xy, r_eff=R_EFF, eps=1e-1, **AQ)
    tight = beta_matrix(xy, r_eff=R_EFF, eps=1e-4, **AQ)
    assert tight.cutoff_ft > loose.cutoff_ft and tight.G.nnz > loose.G.nnz


@pytest.mark.parametrize("gap", [0.0, 0.13, 0.9])
def test_wells_closer_than_r_eff_share_the_diagonal_value(gap):
    # Registry data has pairs 0.1 ft apart; exact ties must survive too.
    xy = np.array([[0.0, 0.0], [gap, 0.0], [2600.0, 0.0], [0.0, 2600.0]])
    G = beta_matrix(xy, r_eff=R_EFF, eps=1e-3, **AQ).G
    assert np.isfinite(G.data).all()
    assert G[0, 1] == G[0, 0]
    assert G.toarray().max() == G[0, 0]


@pytest.mark.parametrize("kw", [dict(eps=0.0), dict(eps=1.0), dict(eps=-1e-3)])
def test_rejects_bad_eps(kw):
    with pytest.raises(ValueError):
        beta_matrix(np.array([[0.0, 0.0], [1000.0, 0.0]]), r_eff=R_EFF, **kw, **AQ)


def test_rejects_a_single_well():
    with pytest.raises(ValueError):
        beta_matrix(np.array([[0.0, 0.0]]), r_eff=R_EFF, eps=1e-3, **AQ)
