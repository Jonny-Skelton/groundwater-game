"""Limit cases the model must get right."""

import pytest

from wellgame import solve


def test_no_externality_means_no_gap(three_level):
    # β = 0: nobody affects anyone, so NE = optimum (Gisser–Sánchez limit).
    sol = solve(three_level(N=6, beta=0.0))
    assert sol.W_opt == pytest.approx(sol.W_ne_worst)


def test_single_farmer_has_no_gap(three_level):
    sol = solve(three_level(N=1, beta=5.0))
    assert sol.W_opt == pytest.approx(sol.W_ne_worst)


def test_gap_grows_with_beta(three_level):
    gaps = []
    for b in [0.0, 0.5, 1.0, 2.0, 4.0]:
        sol = solve(three_level(N=6, beta=b))
        gaps.append(sol.W_opt - sol.W_ne_worst)
    assert all(g >= -1e-9 for g in gaps)
    assert gaps[0] == pytest.approx(0)
    assert gaps[-1] > 0


def test_optimum_never_below_any_ne(two_types):
    for b in [0.5, 2.0, 5.0]:
        sol = solve(two_types(beta=b))
        assert sol.W_opt >= sol.W_ne_best - 1e-9


def test_fixed_total_scaling_keeps_lift_bounded(three_level):
    # With fixed_total, everyone at 18 in gives lift L0 + β·18 regardless of N.
    for N in [2, 10, 40]:
        p = three_level(N=N, beta=2.0, scaling="fixed_total")
        assert p.L0 + p.beta_eff * 18 * N == pytest.approx(100 + 2.0 * 18)


def test_cap_removes_levels(three_level):
    p = three_level(N=3, beta=1.0, cap=12.0)
    assert p.levels(p.types[0]) == [6.0, 12.0]
