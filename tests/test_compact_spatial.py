"""Spec C checks on small synthetic instances, against brute force."""
from itertools import product

import numpy as np
import pytest
from scipy import sparse

from wellgame.spatial.compact_spatial import SpatialCompact, glover_volume_fraction

REV = {6.0: 735.0, 12.0: 966.0, 18.0: 1029.0}


def game(n=6, seed=0, G=True, **kw):
    rng = np.random.default_rng(seed)
    A = rng.uniform(80, 160, n)
    d = rng.uniform(0.05, 0.9, n)
    Gm = None
    if G:
        M = rng.uniform(0, 2e-3, (n, n)); M = (M + M.T) / 2
        Gm = sparse.csr_matrix(M)
    return SpatialCompact(acres=A, d=d, revenue=REV, k=0.025, L0=125, G=Gm, **kw)


def brute(g):
    best = (-np.inf, None)
    ne = []
    for prof in product(g.levels, repeat=g.N):
        q = np.array(prof)
        W = g.welfare(q)
        if W > best[0]:
            best = (W, q)
        if g.max_deviation_gain(q) <= 1e-9:
            ne.append(q)
    return best, ne


def test_glover_limits():
    assert glover_volume_fraction(0.0, 1e4, 0.1, 365) == pytest.approx(1.0)
    f = glover_volume_fraction(np.array([100, 1000, 10000, 1e5]), 1e4, 0.13, 365 * 5)
    assert np.all(np.diff(f) < 0) and f[-1] < 1e-3


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("P,kappa,w", [(100, 1.0, 0), (300, 0.9, 0), (100, 1.0, 0.5), (0, 1.0, 0)])
def test_optimum_matches_brute_force(seed, P, kappa, w):
    g = game(6, seed, P=P, kappa=kappa, w=w)
    (Wb, _), _ = brute(g)
    _, Wo = g.optimum(extra_starts=[6, 12])
    assert Wo == pytest.approx(Wb, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_br_endpoints_are_ne(seed):
    g = game(6, seed, P=200, kappa=1.0)
    _, ne = brute(g)
    for start in (18, 12, 6):
        q, _ = g.best_response_dynamics(start, seed=seed)
        assert g.max_deviation_gain(q) <= 1e-9
        assert any(np.array_equal(q, e) for e in ne)


def test_cap_paper_rule_and_rebate():
    g = game(4, 1, P=100, cap=12.5)
    assert list(g.levels) == [6.0, 12.0]
    g2 = game(4, 1, P=100, tau=5.0)
    q = np.array([18, 12, 6, 18.0])
    assert g2.welfare(q) == pytest.approx(game(4, 1, P=100).welfare(q))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("frac", [0.6, 0.8, 0.95])
def test_greedy_knapsack_close_to_milp(seed, frac):
    """Large-N path: greedy LP rounding within 0.05% of the exact MILP value."""
    rng = np.random.default_rng(seed)
    n = 300
    d = rng.uniform(0, 0.9, n); d[rng.random(n) < 0.25] = 0.0   # many zero-depletion wells
    g = SpatialCompact(acres=rng.uniform(60, 160, n), d=d, revenue=REV, k=0.025, L0=125)
    B = frac * g.dA.sum() * 18
    val = g._own_values()
    def V(q):
        return float(val[np.arange(n), np.searchsorted(g.levels, q)].sum())
    qg, qm = g._greedy_under_threshold(B), g._milp_exact(B)
    assert g.depletion(qg) <= B + 1e-6
    assert V(qg) >= V(qm) * (1 - 5e-4)


def test_hard_threshold_certificates_with_near_zero_depletion():
    """Regression: far wells (d ~ 1e-10) used to park D within float noise of
    Dbar, so BR endpoints failed their own deviation certificate."""
    rng = np.random.default_rng(7)
    n = 400
    d = np.where(rng.random(n) < 0.4, rng.uniform(1e-14, 1e-8, n), rng.uniform(0.01, 0.9, n))
    g = SpatialCompact(acres=rng.uniform(60, 160, n), d=d, revenue=REV, k=0.025, L0=125, P=100, kappa=1.0)
    for start in (18, 12):
        q, _ = g.best_response_dynamics(start, seed=1)
        assert g.max_deviation_gain(q) <= 1e-9
