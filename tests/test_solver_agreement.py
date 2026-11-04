"""The fast count-based solver must agree with brute force over profiles."""

from collections import Counter

import numpy as np
import pytest

from wellgame import InteractionGame, best_response_dynamics, solve


def _counts_from_profile(p, profile):
    out, i = [], 0
    for t in p.types:
        c = Counter(profile[i:i + t.count])
        out.append(tuple(c.get(lv, 0) for lv in p.levels(t)))
        i += t.count
    return tuple(out)


CASES = [
    dict(beta=0.5), dict(beta=2.0), dict(beta=4.0, tau=3.0),
    dict(beta=2.0, cap=12.0), dict(beta=1.0, rebate_fee=False, tau=2.0),
]


@pytest.mark.parametrize("kw", CASES)
def test_single_type_agrees(three_level, kw):
    p = three_level(N=4, **kw)
    _compare(p)


@pytest.mark.parametrize("kw", CASES)
def test_two_types_agree(two_types, kw):
    p = two_types(n_good=2, n_sandy=2, **kw)
    _compare(p)


def _compare(p):
    sol = solve(p)
    g = InteractionGame.from_params(p)
    _, W_opt, ne = g.brute_force()
    assert sol.W_opt == pytest.approx(W_opt)
    fast = {s.counts for s in sol.equilibria}
    slow = {_counts_from_profile(p, q) for q, _ in ne}
    assert fast == slow


def test_best_response_lands_on_solver_ne(two_types):
    p = two_types(n_good=3, n_sandy=3, beta=1.5)
    ne_counts = {s.counts for s in solve(p).equilibria}
    g = InteractionGame.from_params(p)
    rng = np.random.default_rng(0)
    for _ in range(30):
        res = best_response_dynamics(g, rng=rng)
        assert g.is_nash(res.profile)
        assert _counts_from_profile(p, res.profile) in ne_counts
        # potential never decreases along the path
        assert all(b >= a - 1e-9 for a, b in zip(res.potential_path, res.potential_path[1:]))
