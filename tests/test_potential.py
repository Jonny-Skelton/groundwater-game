"""Exact potential property: ΔΦ equals the deviator's Δu for every deviation.

This is the check that the code matches the potential-game claim on the
slides. It also runs on a random symmetric B, which is the spatial case.
"""

import numpy as np
import pytest

from wellgame import InteractionGame


def _check(game, rng, trials=300):
    for _ in range(trials):
        q = [rng.choice(a) for a in game.actions]
        i = rng.integers(game.N)
        alt = rng.choice(game.actions[i])
        q2 = list(q)
        q2[i] = alt
        du = game.payoffs(q2)[i] - game.payoffs(q)[i]
        dphi = game.potential(q2) - game.potential(q)
        assert dphi == pytest.approx(du, abs=1e-8)


@pytest.mark.parametrize("tau", [0.0, 3.0])
def test_potential_uniform_beta(three_level, tau):
    g = InteractionGame.from_params(three_level(N=5, beta=3.0, tau=tau))
    _check(g, np.random.default_rng(0))


def test_potential_two_types(two_types):
    g = InteractionGame.from_params(two_types(beta=1.5, tau=2.0))
    _check(g, np.random.default_rng(1))


def test_potential_random_symmetric_B():
    rng = np.random.default_rng(2)
    N = 6
    A = rng.uniform(0, 3, (N, N))
    B = (A + A.T) / 2
    rev = {6.0: 500.0, 12.0: 750.0, 18.0: 850.0}
    g = InteractionGame([rev] * N, [[6.0, 12.0, 18.0]] * N, B, k=0.1, L0=100.0, tau=1.0)
    _check(g, rng)


def test_potential_rejects_asymmetric_B():
    B = np.array([[1.0, 2.0], [0.0, 1.0]])
    g = InteractionGame([{6.0: 1.0}] * 2, [[6.0]] * 2, B, k=0.1, L0=100.0)
    with pytest.raises(ValueError):
        g.potential([6.0, 6.0])
