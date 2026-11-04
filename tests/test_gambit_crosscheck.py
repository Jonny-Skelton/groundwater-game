"""Independent cross-check with Gambit (skipped if pygambit isn't installed).

Gambit doesn't know anything about our model: we hand it the raw payoff
tables and compare its equilibria with ours.
"""

import numpy as np
import pytest

gbt = pytest.importorskip("pygambit")

from wellgame import InteractionGame, solve, symmetric_mixed  # noqa: E402


def _tables(g: InteractionGame):
    shape = [len(a) for a in g.actions]
    tables = [np.zeros(shape) for _ in range(g.N)]
    for idx in np.ndindex(*shape):
        q = [g.actions[i][j] for i, j in enumerate(idx)]
        u = g.payoffs(q)
        for i in range(g.N):
            tables[i][idx] = u[i]
    return tables


def _pure_profiles(eqs, g):
    out = set()
    for eq in eqs:
        prof = []
        for i, player in enumerate(eq.game.players):
            probs = [float(eq[s]) for s in player.strategies]
            j = int(np.argmax(probs))
            if probs[j] < 1 - 1e-9:
                break
            prof.append(g.actions[i][j])
        else:
            out.add(tuple(prof))
    return out


@pytest.mark.parametrize("N,beta,tau", [(2, 10.0, 0.0), (2, 10.0, 5.0), (3, 2.0, 0.0), (3, 4.0, 3.0)])
def test_pure_ne_match(three_level, worked_example, N, beta, tau):
    p = worked_example.with_policy(tau=tau) if N == 2 else three_level(N=N, beta=beta, tau=tau)
    g = InteractionGame.from_params(p)
    game = gbt.Game.from_arrays(*_tables(g))
    theirs = _pure_profiles(gbt.nash.enumpure_solve(game).equilibria, g)
    _, _, ne = g.brute_force()
    assert theirs == {tuple(q) for q, _ in ne}
    assert len(solve(p).equilibria) >= 1


def test_mixed_ne_matches_two_player(worked_example):
    p = worked_example.with_policy(tau=5.0)
    g = InteractionGame.from_params(p)
    game = gbt.Game.from_arrays(*_tables(g))
    eqs = gbt.nash.enummixed_solve(game, rational=False).equilibria
    fully_mixed = []
    for eq in eqs:
        first = next(iter(game.players))
        probs = [float(eq[s]) for s in first.strategies]
        if min(probs) > 1e-6:
            fully_mixed.append(probs[1])  # prob of Heavy
    (ours,) = symmetric_mixed(p)
    assert any(abs(x - ours.prob[12.0]) < 1e-6 for x in fully_mixed)
