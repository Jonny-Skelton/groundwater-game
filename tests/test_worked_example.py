"""The solver must reproduce the hand-worked numbers on the slides."""

import pytest

from wellgame import InteractionGame, evaluate, solve, symmetric_mixed


def test_payoff_matrix(worked_example):
    g = InteractionGame.from_params(worked_example)
    assert list(g.payoffs((6.0, 6.0))) == pytest.approx([368, 368])
    assert list(g.payoffs((6.0, 12.0))) == pytest.approx([332, 414])
    assert list(g.payoffs((12.0, 12.0))) == pytest.approx([342, 342])


def test_nash_optimum_and_gap(worked_example):
    sol = solve(worked_example)
    assert len(sol.equilibria) == 1
    assert sol.equilibria[0].counts == ((0, 2),)          # (Heavy, Heavy)
    assert sol.W_ne_worst == pytest.approx(684)
    assert sol.W_opt == pytest.approx(746)                 # one Heavy, one Light
    assert sol.optimum.counts == ((1, 1),)


def test_cap_recovers_84_percent(worked_example):
    ev = evaluate(worked_example, caps=[6.0])
    cap = ev.best("cap")
    assert cap.W_worst == pytest.approx(736)
    assert cap.recovery_worst == pytest.approx(52 / 62)


def test_fee_5_recovers_100_percent_in_pure_ne(worked_example):
    ev = evaluate(worked_example, fees=[5.0])
    fee = ev.best("fee")
    # One count state = one Heavy, one Light. As profiles that is (H, L) and (L, H).
    assert fee.n_ne == 1
    assert fee.recovery_worst == pytest.approx(1.0)
    _, _, ne = InteractionGame.from_params(worked_example.with_policy(tau=5.0)).brute_force()
    assert {q for q, _ in ne} == {(6.0, 12.0), (12.0, 6.0)}


@pytest.mark.parametrize("tau,is_ne", [(1.5, False), (2.0, True), (7.5, True), (8.0, False)])
def test_fee_window_1p67_to_7p67(worked_example, tau, is_ne):
    g = InteractionGame.from_params(worked_example.with_policy(tau=tau))
    assert g.is_nash((12.0, 6.0)) is is_ne


def test_mixed_ne_recovers_about_75_percent(worked_example):
    (m,) = symmetric_mixed(worked_example.with_policy(tau=5.0))
    assert m.mean == pytest.approx(26 / 3)
    assert m.expected_welfare == pytest.approx(730 + 2 / 3)
    rec = (m.expected_welfare - 684) / 62
    assert rec == pytest.approx(0.753, abs=1e-3)
