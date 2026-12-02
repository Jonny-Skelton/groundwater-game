"""Spec A validation (model-a-compact-threshold-game.md, "Validation").

These must pass before any Compact figure is made.
"""

from collections import Counter
from itertools import permutations, product

import numpy as np
import pytest

from wellgame import solve
from wellgame.compact import (CompactParams, br_endpoints, expand, fee_grid,
                              max_deviation_gain, profile_payoffs, solve_compact,
                              unit_payoff)
from wellgame.params import FarmerType

GOOD = {6.0: 735.0, 12.0: 966.0, 18.0: 1029.0}
SANDY = {6.0: 504.0, 12.0: 756.0, 18.0: 840.0}
PLAUSIBLE_BETA = [0.04, 0.1, 0.25, 0.5, 1.0]


def one(N, **kw):
    kw = {"k": 0.025, "L0": 125.0, "beta": 0.1, **kw}
    return CompactParams(types=(FarmerType("good", N, GOOD),), **kw)


def two(ng, ns, **kw):
    kw = {"k": 0.025, "L0": 125.0, "beta": 0.1, **kw}
    return CompactParams(types=(FarmerType("good", ng, GOOD), FarmerType("sandy", ns, SANDY)), **kw)


# 1. Regression to Result 1 ---------------------------------------------------
@pytest.mark.parametrize("N", [2, 5, 10, 20])
@pytest.mark.parametrize("beta", [0.0] + PLAUSIBLE_BETA + [20.0])
@pytest.mark.parametrize("tau", [0.0, 2.0])
def test_zero_penalty_matches_result1(N, beta, tau):
    for p in [one(N, beta=beta, tau=tau), two(N // 2, N - N // 2, beta=beta, tau=tau)]:
        new, old = solve_compact(p), solve(p.lift_only())
        assert new.W_opt == old.W_opt
        assert {s.counts for s in new.equilibria} == {s.counts for s in old.equilibria}
        assert new.W_ne_worst == old.W_ne_worst and new.W_ne_best == old.W_ne_best


@pytest.mark.parametrize("beta", PLAUSIBLE_BETA)
@pytest.mark.parametrize("fine", [False, True])
def test_zero_penalty_has_no_gap_on_plausible_beta(beta, fine):
    for N in [2, 10, 20]:
        for p in [one(N, beta=beta), two(N // 2, N - N // 2, beta=beta)]:
            p = p.fine() if fine else p
            s = solve_compact(p)
            assert s.W_opt - s.W_ne_worst == pytest.approx(0, abs=1e-9)
            # everyone pumps 18 in
            assert s.worst.qbar == 18.0


# 2. N = 2 hand case ----------------------------------------------------------
def test_two_farmer_hand_case():
    """Single type (good soil), Q = {6, 12, 18}, hard threshold at 12, P = 100.

    beta = 0, so the lift is 125 ft and the cost is 3.125 $/inch:
        u(6)  = 735  - 18.75 = 716.25
        u(12) = 966  - 37.50 = 928.50
        u(18) = 1029 - 56.25 = 972.75
    The basin overshoots when q1 + q2 > 24, i.e. at (12,18), (18,12), (18,18).
    Row payoffs (row = me, column = the other farmer):

                 6         12        18
        6     716.25    716.25    716.25
        12    928.50    928.50    828.50
        18    972.75    872.75    872.75

    Best replies: to 6 -> 18, to 12 -> 12, to 18 -> 18.
    Pure NE: (12, 12) with W = 1857 and (18, 18) with W = 1745.5.
    (6, 18) is not one: 6 is not a best reply to 18.
    Optimum: (12, 12), W = 1857.  PoA = 1857 / 1745.5, PoS = 1.
    """
    p = one(2, beta=0.0, P=100.0, theta=12 / 12.5, w=0.0)
    s = solve_compact(p)
    assert {e.counts for e in s.equilibria} == {((0, 2, 0),), ((0, 0, 2),)}
    assert s.optimum.counts == ((0, 2, 0),)
    assert s.W_opt == pytest.approx(1857.0)
    assert s.W_ne_worst == pytest.approx(1745.5)
    assert s.poa() == pytest.approx(1857 / 1745.5)
    assert s.pos() == pytest.approx(1.0)


# 3. Deviation certificate ----------------------------------------------------
CERT_CASES = [
    one(2, P=100, theta=0.96), one(5, P=50, theta=0.9, w=0.5), one(7, P=400, theta=1.0).fine(),
    one(10, P=200, theta=1.1, w=0.25, beta=0.5), one(20, P=100, theta=1.0).fine(),
    one(6, P=100, theta=1.0, tau=3.0), one(6, P=100, theta=1.0).with_cap(12.5),
    one(6, P=100, theta=1.0).fine().with_cap(9.0),
    two(2, 2, P=100, theta=1.0), two(3, 3, P=50, theta=0.9, w=0.5).fine(),
    two(5, 5, P=200, theta=1.0, tau=5.0), two(4, 4, P=100, theta=1.0).with_cap(12.5),
]


@pytest.mark.parametrize("p", CERT_CASES)
def test_deviation_certificate(p):
    s = solve_compact(p)
    for e in s.equilibria:
        assert max_deviation_gain(p, expand(p, e.counts)) <= 1e-9


def _counts(p, prof):
    out = []
    for ti, t in enumerate(p.types):
        c = Counter(q for tj, q in prof if tj == ti)
        out.append(tuple(c.get(lv, 0) for lv in p.levels(t)))
    return tuple(out)


@pytest.mark.parametrize("p", [one(3, P=100, theta=0.96), one(4, P=100, theta=1.0, w=0.5).fine(),
                               two(2, 2, P=100, theta=1.0), two(2, 1, P=200, theta=0.9, tau=4.0)])
def test_ne_set_is_complete(p):
    """Brute force over every explicit profile finds exactly the solver's NE."""
    who = [ti for ti, t in enumerate(p.types) for _ in range(t.count)]
    found, W_opt = set(), -np.inf
    for qs in product(*[p.levels(p.types[ti]) for ti in who]):
        prof = list(zip(who, qs))
        W = sum(profile_payoffs(p, prof)) + (p.tau * sum(qs) if p.rebate_fee else 0)
        W_opt = max(W_opt, W)
        if max_deviation_gain(p, prof) <= 1e-9:
            found.add(_counts(p, prof))
    s = solve_compact(p)
    assert {e.counts for e in s.equilibria} == found
    assert s.W_opt == pytest.approx(W_opt)


# 4. Limit check: w -> 0 ------------------------------------------------------
@pytest.mark.parametrize("N", [2, 3, 5, 10])
@pytest.mark.parametrize("theta", [0.9, 1.0, 1.1])
@pytest.mark.parametrize("P", [50.0, 100.0, 400.0])
@pytest.mark.parametrize("fine", [False, True])
def test_smooth_converges_to_hard(N, theta, P, fine):
    hard, smooth = one(N, P=P, theta=theta, w=0.0), one(N, P=P, theta=theta, w=1e-3)
    if fine:
        hard, smooth = hard.fine(), smooth.fine()
    # skip exact ties: some reachable qbar (or one-step deviation) equals the threshold
    step = 3.0 if fine else 6.0
    reachable = {k * step / N for k in range(int(18 * N / step) + 1)}
    if any(abs(q - hard.threshold) < 1e-9 for q in reachable):
        pytest.skip("threshold sits exactly on a reachable qbar (tie)")
    a, b = solve_compact(hard), solve_compact(smooth)
    assert {e.counts for e in a.equilibria} == {e.counts for e in b.equilibria}
    assert a.W_opt == pytest.approx(b.W_opt, abs=1e-6)


# 5. Symmetry ------------------------------------------------------------------
@pytest.mark.parametrize("p", [one(4, P=100, theta=1.0, w=0.5), two(2, 3, P=100, theta=0.9)])
def test_permuting_within_a_type(p):
    rng = np.random.default_rng(1)
    who = [ti for ti, t in enumerate(p.types) for _ in range(t.count)]
    for _ in range(20):
        prof = [(ti, float(rng.choice(p.levels(p.types[ti])))) for ti in who]
        base = profile_payoffs(p, prof)
        for perm in list(permutations(range(len(prof))))[:50]:
            if any(who[i] != who[j] for i, j in zip(perm, range(len(prof)))):
                continue                       # only permute within a type
            permuted = [prof[i] for i in perm]
            assert profile_payoffs(p, permuted) == pytest.approx([base[i] for i in perm])


# 6. Welfare accounting -----------------------------------------------------------
@pytest.mark.parametrize("tau", [1.0, 5.0, 20.0])
def test_rebated_fee_is_a_transfer(tau):
    p0 = two(3, 3, P=100, theta=1.0, w=0.5)
    p1 = p0.with_fee(tau)
    rng = np.random.default_rng(2)
    who = [ti for ti, t in enumerate(p0.types) for _ in range(t.count)]
    for _ in range(50):
        prof = [(ti, float(rng.choice([6.0, 12.0, 18.0]))) for ti in who]
        Q = sum(q for _, q in prof)
        assert sum(profile_payoffs(p1, prof)) + tau * Q == pytest.approx(sum(profile_payoffs(p0, prof)))
    assert solve_compact(p1).W_opt == pytest.approx(solve_compact(p0).W_opt)


# Best-response dynamics and policies ---------------------------------------------
@pytest.mark.parametrize("p", [one(10, P=100, theta=1.0), one(20, P=100, theta=1.0, w=0.5).fine(),
                               two(5, 5, P=100, theta=1.0)])
def test_br_endpoints_are_solver_equilibria(p):
    s = solve_compact(p)
    for start in (18.0, 12.0):
        hits, share = br_endpoints(s, start, seeds=20)   # raises if an endpoint is not a NE
        assert sum(hits) == 20 and 0 <= share <= 1


def test_cap_truncates_choice_set():
    p = one(3, P=100)

    def lv(q):
        return q.levels(q.types[0])
    # paper rule (default): drop levels above the cap
    assert lv(p.with_cap(12.5)) == [6.0, 12.0]
    assert lv(p.with_cap(9.0)) == [6.0]
    assert lv(p.with_cap(18.0)) == [6.0, 12.0, 18.0]
    assert lv(p.fine().with_cap(12.5)) == [6.0, 9.0, 12.0]
    # Spec A rule: replace levels above the cap with the cap
    assert lv(p.with_cap(12.5, "replace")) == [6.0, 12.0, 12.5]
    assert lv(p.with_cap(9.0, "replace")) == [6.0, 9.0]
    assert lv(p.fine().with_cap(12.5, "replace")) == [6.0, 9.0, 12.0, 12.5]
    assert p.fine().types[0].revenue[9.0] == pytest.approx((735 + 966) / 2)


def test_fee_grid_bounds():
    smooth = one(10, P=100, w=0.5, beta=0.1)
    g = fee_grid(smooth, 41)
    assert len(g) == 41 and g[0] == 0
    mec = 0.9 * 100 * 0.25 / 0.5 + 0.9 * 0.025 * 0.1 * 18
    assert smooth.max_mec() == pytest.approx(mec)
    assert g[-1] == pytest.approx(min(1.5 * mec, 1.1 * (966 - 735) / 6))


def test_scalar_and_vector_payoffs_agree():
    p = two(3, 4, P=100, theta=1.0, w=0.25, tau=2.0, beta=0.5).fine()
    s = solve_compact(p)
    for e in s.equilibria + [s.optimum]:
        prof = expand(p, e.counts)
        assert sum(profile_payoffs(p, prof)) + p.tau * e.Q == pytest.approx(e.welfare)
        assert unit_payoff(p, p.types[0], 6.0, e.Q) == pytest.approx(
            GOOD[6.0] - p.tau * 6 - p.k * 6 * (p.L0 + p.beta_eff * e.Q) - p.P * p.phi(e.Q))
