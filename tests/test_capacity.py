"""Spec B validation (model-b-well-capacity-dynamic-game.md, "Validation").

These must pass before any dynamic-game figure is made. Unless a test says
otherwise it uses the sweep defaults: action_rule = "clip" and a stationary
(steady-state) terminal value. See the README for why.
"""

from itertools import product

import numpy as np
import pytest

from wellgame import solve
from wellgame.capacity import (DType, DynParams, deviation_gain_scalar, interp_matrix,
                               simulate, solve_dynamic)
from wellgame.params import GameParams, FarmerType

GOOD = {6.0: 735.0, 12.0: 966.0, 18.0: 1029.0}
SANDY = {6.0: 504.0, 12.0: 756.0, 18.0: 840.0}
R_DRY_GOOD, R_DRY_SANDY = 4.2 * 130, 4.2 * 100


def mk(N, two=False, **kw):
    if two:
        ts = (DType("good", N // 2, GOOD, R_DRY_GOOD), DType("sandy", N - N // 2, SANDY, R_DRY_SANDY))
    else:
        ts = (DType("good", N, GOOD, R_DRY_GOOD),)
    kw = {"action_rule": "clip", "terminal": "stationary", **kw}
    return DynParams(ts, **kw)


STRESS = dict(gamma=0.12, headroom=0.0)          # capacity binds early: the hard case
VARIANTS = [dict(), dict(capacity_shape="quadratic"), STRESS,
            dict(STRESS, capacity_shape="quadratic"), dict(STRESS, terminal="zero"),
            dict(STRESS, action_rule="intersect", terminal="zero")]


# 1. N = 1: one owner, no externality -------------------------------------------
@pytest.mark.parametrize("kw", VARIANTS)
def test_single_owner_mpe_equals_planner(kw):
    p = mk(1, **kw)
    plan = solve_dynamic(p, "planner")
    for mode in ("mpe_pess", "mpe_opt"):
        mpe = solve_dynamic(p, mode)
        assert mpe.n_failed == 0
        np.testing.assert_allclose(mpe.S, plan.S, atol=1e-7)
        np.testing.assert_array_equal(mpe.act, plan.act)


# 2. delta = 0: MPE is myopic play ---------------------------------------------------
@pytest.mark.parametrize("kw", VARIANTS)
@pytest.mark.parametrize("N,two", [(2, False), (20, False), (10, True)])
def test_no_discounting_future_means_myopic(kw, N, two):
    p = mk(N, two, delta=0.0, **kw)
    my = solve_dynamic(p, "myopic")
    for mode in ("mpe_pess", "mpe_opt"):
        mpe = solve_dynamic(p, mode)
        np.testing.assert_array_equal(mpe.act, my.act)
        np.testing.assert_allclose(mpe.S, my.S, atol=1e-9)


# 3. gamma = 0: every year is the Result 1 static game ---------------------------------
@pytest.mark.parametrize("N,two", [(1, False), (5, False), (20, False), (4, True), (10, True)])
@pytest.mark.parametrize("shape", ["linear", "quadratic"])
def test_no_decline_reproduces_static_game(N, two, shape):
    p = mk(N, two, gamma=0.0, capacity_shape=shape, headroom=20.0)
    lv = p.action_levels()
    static = solve(GameParams(
        types=tuple(FarmerType(t.name, t.count, {float(q): float(t.R(q)) for q in lv}) for t in p.types),
        k=p.k, L0=p.L0, beta=0.0))
    assert static.W_opt == pytest.approx(static.W_ne_worst)
    occupied = [lvl for pay in static.equilibria[0].payoff_by_type for lvl in pay]
    for mode in ("planner", "mpe_pess", "mpe_opt", "myopic"):
        tr = simulate(solve_dynamic(p, mode))
        assert np.allclose(tr["b"], p.b0)
        for h in range(len(p.types)):
            assert np.all(tr["act"][:, h] == occupied[h])
    gap = solve_dynamic(p, "planner").W - solve_dynamic(p, "mpe_pess").W
    assert gap == pytest.approx(0, abs=1e-7)


# 4. Deviation certificate --------------------------------------------------------------
@pytest.mark.parametrize("N,two,kw", [
    (5, False, {}), (20, False, STRESS), (50, False, dict(STRESS, capacity_shape="quadratic")),
    (10, True, STRESS), (20, True, dict(headroom=20.0, delta=0.97)),
    (20, False, dict(STRESS, terminal="zero", action_rule="intersect")),
    (2, False, STRESS),
])
@pytest.mark.parametrize("mode", ["mpe_pess", "mpe_opt"])
def test_deviation_certificate(N, two, kw, mode):
    sol = solve_dynamic(mk(N, two, **kw), mode)
    rng = np.random.default_rng(42)
    checked = 0
    while checked < 200:
        t, ib = int(rng.integers(sol.params.T)), int(rng.integers(len(sol.grid)))
        if sol.n_ne[t, ib] == 0:
            continue          # no symmetric pure NE here (only happens at N = 2); see below
        assert deviation_gain_scalar(sol, t, ib) <= 1e-9
        checked += 1
    if N >= 5:
        assert sol.n_failed == 0


# 5. Grid convergence ---------------------------------------------------------------------
@pytest.mark.parametrize("gamma", [0.04, 0.08, 0.12])
@pytest.mark.parametrize("N", [5, 20, 50])
@pytest.mark.parametrize("span", [40.0, 80.0])
def test_headline_gap_converges_in_grid(gamma, N, span):
    """Headline slice: headroom 50, delta 0.95. Halving db moves the gap < 1%.

    Gaps below 0.01% of welfare are treated as zero (the 1% rule would ask for
    accuracy of a few cents on ~$17,000).
    """
    gaps = []
    for db in (0.5, 0.25):
        p = mk(N, gamma=gamma, span=span, headroom=50.0, delta=0.95, db=db)
        Wp = solve_dynamic(p, "planner").W
        gaps.append((Wp - solve_dynamic(p, "mpe_pess").W, Wp))
    (g0, W), (g1, _) = gaps
    assert abs(g0 - g1) <= 0.01 * max(abs(g1), 1e-4 * W)


# 6. Horizon check --------------------------------------------------------------------------
@pytest.mark.parametrize("N,two,kw", [(20, False, {}), (20, False, STRESS),
                                      (5, False, dict(STRESS, delta=0.97)), (10, True, STRESS)])
@pytest.mark.parametrize("mode", ["planner", "mpe_pess", "mpe_opt", "myopic"])
def test_horizon_does_not_drive_years_0_to_30(N, two, kw, mode):
    a = solve_dynamic(mk(N, two, T=50, **kw), mode)
    b = solve_dynamic(mk(N, two, T=75, **kw), mode)
    np.testing.assert_array_equal(a.act[:31], b.act[:31])


def test_zero_terminal_value_fails_the_horizon_check():
    """Why the sweep uses a stationary terminal value: with V_T = 0 the end
    game reaches back into years 0-30 (documented, not desired)."""
    kw = dict(N=20, gamma=0.12, headroom=0.0, delta=0.97, terminal="zero")
    a = solve_dynamic(mk(**kw, T=50), "planner")
    b = solve_dynamic(mk(**kw, T=75), "planner")
    assert not np.array_equal(a.act[:31], b.act[:31])


# 7. Monotonicity ------------------------------------------------------------------------------
@pytest.mark.parametrize("N,two,kw", [(1, False, {}), (5, False, STRESS), (20, False, STRESS),
                                      (50, False, dict(STRESS, capacity_shape="quadratic")),
                                      (10, True, STRESS), (20, True, dict(gamma=0.08))])
@pytest.mark.parametrize("mode", ["planner", "mpe_pess", "mpe_opt"])
def test_value_nondecreasing_in_thickness(N, two, kw, mode):
    sol = solve_dynamic(mk(N, two, **kw), mode)
    assert np.all(np.diff(sol.S, axis=1) >= -1e-9)
    assert np.all(np.diff(sol.V, axis=2) >= -1e-9)


# Plumbing -----------------------------------------------------------------------------------
def test_interp_matrix_matches_np_interp():
    g = np.linspace(0, 10, 21)
    x = np.array([-1.0, 0.0, 0.3, 4.75, 9.99, 10.0, 12.0])
    f = np.sin(g)
    np.testing.assert_allclose(interp_matrix(g, x) @ f, np.interp(x, g, f))


def test_capacity_and_actions():
    p = mk(3, span=40.0, headroom=10.0)
    assert p.qmax(p.b0) == 18 and p.qmax(p.b_min) == 0
    assert p.qmax(p.b_min + 20) == pytest.approx(9)
    assert mk(3, capacity_shape="quadratic", span=40.0).qmax(20.0) == pytest.approx(4.5)
    assert list(p.with_policy(cap=12.5).action_levels()) == [6, 9, 12, 12.5]
    assert list(p.with_policy(cap=10).action_levels()) == [6, 9, 10]
    assert p.types[0].R(9.0) == pytest.approx((735 + 966) / 2)
    assert p.types[0].R(3.0) == pytest.approx((R_DRY_GOOD + 735) / 2)


def test_rebated_fee_cancels_in_welfare_at_fixed_policy():
    """A fee that changes no choices leaves welfare unchanged."""
    p = mk(5, gamma=0.08)
    a, b = solve_dynamic(p, "planner"), solve_dynamic(p.with_policy(tau=0.01), "planner")
    np.testing.assert_array_equal(a.act, b.act)
    assert a.W == pytest.approx(b.W)
