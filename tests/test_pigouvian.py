"""The analytic Pigouvian fee must make a symmetric optimum a Nash equilibrium.

Why: with the fee rebated, a deviation by i changes W by exactly i's own
fee-inclusive payoff change when τ = k·β·(Q - q_i). At the optimum no
deviation raises W, so none raises i's payoff.
"""

import pytest

from wellgame import InteractionGame, pigouvian_fee, solve


@pytest.mark.parametrize("N,beta", [(3, 0.5), (4, 1.0), (6, 0.3), (5, 2.0)])
def test_pigouvian_fee_supports_optimum(three_level, N, beta):
    p = three_level(N=N, beta=beta)
    sol = solve(p)
    tau = pigouvian_fee(p, sol)
    if tau is None:
        pytest.skip("optimum is asymmetric; no single uniform Pigouvian fee")
    opt_profile = []
    for lv, n in zip(p.levels(p.types[0]), sol.optimum.counts[0]):
        opt_profile += [lv] * n
    g = InteractionGame.from_params(p.with_policy(tau=tau))
    assert g.is_nash(opt_profile)


def test_some_case_is_actually_symmetric(three_level):
    # Guard against the parametrized test silently skipping everything.
    hits = 0
    for N, beta in [(3, 0.5), (4, 1.0), (6, 0.3), (5, 2.0)]:
        p = three_level(N=N, beta=beta)
        if pigouvian_fee(p) is not None:
            hits += 1
    assert hits >= 1
