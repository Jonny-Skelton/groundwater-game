"""The generalized game: acres, per-farmer L0, sparse G, incremental drawdown."""

import numpy as np
import pytest

from wellgame import InteractionGame, best_response_dynamics
from wellgame.spatial import build_spatial_game

REV = {6.0: 500.0, 12.0: 750.0, 18.0: 850.0}
LEVELS = [6.0, 12.0, 18.0]


def _heterogeneous(rng, N, G, tau=1.5, rebate_fee=True):
    """Random acres and L0, with revenue curves that differ across farmers."""
    scale = rng.uniform(0.8, 1.2, N)
    revenue = [{q: s * r for q, r in REV.items()} for s in scale]
    return InteractionGame(revenue, [LEVELS] * N, G, k=0.1, L0=rng.uniform(50, 200, N),
                           tau=tau, rebate_fee=rebate_fee, acres=rng.uniform(40, 320, N))


def _sparse_symmetric(rng, N, density=0.2, fmt="csr"):
    sp = pytest.importorskip("scipy.sparse")
    M = sp.random(N, N, density=density, random_state=rng, format="csr") * 1e-3
    G = (M + M.T) / 2 + sp.diags(rng.uniform(1e-3, 5e-3, N))
    assert G.nnz < N * N  # actually sparse, with a non-trivial diagonal
    return G.asformat(fmt)


def _reference_deviation(game, q, i):
    """The pre-incremental definition: full payoff recompute per candidate."""
    q = list(q)
    cur = game.payoffs(q)[i]
    best_a, best_gain = q[i], 0.0
    for a in game.actions[i]:
        if a == q[i]:
            continue
        q2 = q.copy()
        q2[i] = a
        gain = game.payoffs(q2)[i] - cur
        if gain > best_gain + 1e-9:
            best_a, best_gain = a, gain
    return best_a, best_gain


def _assert_incremental_matches(game, rng, moves=200):
    q = [rng.choice(a) for a in game.actions]
    D = game.drawdown(q)
    for _ in range(moves):
        i = int(rng.integers(game.N))
        a, gain = game.best_deviation(q, i, D)
        ref_a, ref_gain = _reference_deviation(game, q, i)
        assert a == ref_a
        assert gain == pytest.approx(ref_gain, abs=1e-7)
        game.apply_move(q, i, rng.choice(game.actions[i]), D)
        assert D == pytest.approx(game.drawdown(q), rel=1e-10)


# ---- payoffs ----------------------------------------------------------------
def test_hand_calculation():
    # V = (12, 36). L = (100 + 1.2 + 7.2, 50 + 2.4 + 10.8) = (108.4, 63.2).
    # U = (1000 - 12 - 130.08, 2250 - 36 - 227.52).
    G = np.array([[0.1, 0.2], [0.2, 0.3]])
    rev = {6.0: 500.0, 12.0: 750.0}
    kw = dict(k=0.1, L0=[100.0, 50.0], tau=1.0, acres=[2.0, 3.0])
    g = InteractionGame([rev, rev], [[6.0, 12.0]] * 2, G, **kw)
    assert list(g.lifts((6.0, 12.0))) == pytest.approx([108.4, 63.2])
    assert list(g.payoffs((6.0, 12.0))) == pytest.approx([857.92, 1986.48])
    assert g.welfare((6.0, 12.0)) == pytest.approx(2844.4 + 48.0)  # τ Σ V rebated
    no_rebate = InteractionGame([rev, rev], [[6.0, 12.0]] * 2, G, rebate_fee=False, **kw)
    assert no_rebate.welfare((6.0, 12.0)) == pytest.approx(2844.4)


def test_defaults_equal_explicit_ones_and_broadcast_L0():
    rng = np.random.default_rng(0)
    N = 4
    G = rng.uniform(0, 2, (N, N))
    G = (G + G.T) / 2
    a = InteractionGame([REV] * N, [LEVELS] * N, G, k=0.1, L0=100.0, tau=2.0)
    b = InteractionGame([REV] * N, [LEVELS] * N, G, k=0.1, L0=np.full(N, 100.0), tau=2.0,
                        acres=np.ones(N))
    for q in a.all_profiles():
        assert np.array_equal(a.payoffs(q), b.payoffs(q))
        assert a.potential(q) == b.potential(q)
    assert a.B is a.G


@pytest.mark.parametrize("kw", [dict(L0=[1.0, 2.0, 3.0]), dict(L0=1.0, acres=[1.0, 2.0, 3.0]),
                                dict(L0=1.0, G=np.eye(3))])
def test_rejects_wrong_shapes(kw):
    kw = dict(G=np.eye(2), **kw) if "G" not in kw else kw
    with pytest.raises(ValueError):
        InteractionGame([REV] * 2, [LEVELS] * 2, k=0.1, **kw)


# ---- potential --------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_potential_sparse_acres_L0(seed, fmt):
    rng = np.random.default_rng(seed)
    g = _heterogeneous(rng, 15, _sparse_symmetric(rng, 15, fmt=fmt))
    for _ in range(300):
        q = [rng.choice(a) for a in g.actions]
        i = rng.integers(g.N)
        q2 = list(q)
        q2[i] = rng.choice(g.actions[i])
        du = g.payoffs(q2)[i] - g.payoffs(q)[i]
        assert g.potential(q2) - g.potential(q) == pytest.approx(du, abs=1e-7)


def test_potential_matches_the_written_formula():
    rng = np.random.default_rng(1)
    N = 6
    G = _sparse_symmetric(rng, N, density=0.5).toarray()
    g = _heterogeneous(rng, N, G)
    q = [rng.choice(a) for a in g.actions]
    V = g.acres * np.array(q)
    phi = sum(g.acres[i] * g.revenue[i][q[i]] - (g.tau + g.k * g.L0[i]) * V[i]
              - g.k * G[i, i] * V[i] ** 2 for i in range(N))
    phi -= g.k * sum(G[i, j] * V[i] * V[j] for i in range(N) for j in range(i + 1, N))
    assert g.potential(q) == pytest.approx(phi)


def test_sparse_and_dense_agree():
    rng = np.random.default_rng(2)
    G = _sparse_symmetric(rng, 12)
    state = rng.bit_generator.state
    s = _heterogeneous(rng, 12, G)
    rng.bit_generator.state = state
    d = _heterogeneous(rng, 12, G.toarray())
    for _ in range(50):
        q = [rng.choice(a) for a in s.actions]
        assert s.payoffs(q) == pytest.approx(d.payoffs(q))
        assert s.welfare(q) == pytest.approx(d.welfare(q))
        assert s.potential(q) == pytest.approx(d.potential(q))
        assert s.is_nash(q) == d.is_nash(q)


def test_asymmetry_rejected_at_any_scale():
    # Entries this small sit inside np.allclose's default atol.
    G = np.array([[0.0, 2e-9], [1e-9, 0.0]])
    g = InteractionGame([{6.0: 1.0}] * 2, [[6.0]] * 2, G, k=0.1, L0=100.0)
    with pytest.raises(ValueError):
        g.potential([6.0, 6.0])


def test_build_spatial_game_sparse():
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(3)
    g = build_spatial_game([REV] * 8, [LEVELS] * 8, _sparse_symmetric(rng, 8), 0.1,
                           rng.uniform(50, 200, 8), acres=rng.uniform(40, 320, 8))
    assert sp.issparse(g.G)
    bad = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError):
        build_spatial_game([REV] * 2, [LEVELS] * 2, bad, 0.1, 100.0)


# ---- incremental drawdown ---------------------------------------------------
@pytest.mark.parametrize("seed", range(3))
def test_incremental_matches_recompute_sparse(seed):
    rng = np.random.default_rng(seed)
    _assert_incremental_matches(_heterogeneous(rng, 15, _sparse_symmetric(rng, 15)), rng)


@pytest.mark.parametrize("seed", range(3))
def test_incremental_matches_recompute_dense(seed):
    rng = np.random.default_rng(seed)
    _assert_incremental_matches(
        _heterogeneous(rng, 15, _sparse_symmetric(rng, 15).toarray()), rng)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_incremental_uses_columns_on_asymmetric_G(as_sparse):
    # On symmetric G a row/column mix-up in apply_move is invisible.
    rng = np.random.default_rng(4)
    G = _sparse_symmetric(rng, 15)
    G = (G + _sparse_symmetric(rng, 15) @ G).tocsr()
    assert abs(G - G.T).max() > 0
    _assert_incremental_matches(_heterogeneous(rng, 15, G if as_sparse else G.toarray()), rng)


def test_duplicate_coo_entries_are_summed():
    sp = pytest.importorskip("scipy.sparse")
    rows, cols, vals = [0, 0, 1, 1], [1, 1, 0, 0], [1e-3, 2e-3, 1e-3, 2e-3]
    coo = sp.coo_matrix((vals, (rows, cols)), shape=(2, 2))
    csc = sp.csc_matrix((vals, [1, 1, 0, 0], [0, 2, 4]), shape=(2, 2))  # unsummed CSC
    for G in (coo, csc):
        rng = np.random.default_rng(5)
        _assert_incremental_matches(_heterogeneous(rng, 2, G), rng, moves=20)


def test_best_deviation_works_without_a_drawdown_vector():
    rng = np.random.default_rng(6)
    g = _heterogeneous(rng, 10, _sparse_symmetric(rng, 10))
    q = tuple(rng.choice(a) for a in g.actions)
    for i in range(g.N):
        assert g.best_deviation(q, i) == g.best_deviation(q, i, g.drawdown(q))


@pytest.mark.parametrize("seed", range(5))
def test_best_response_on_sparse_game(seed):
    rng = np.random.default_rng(seed)
    g = _heterogeneous(rng, 40, _sparse_symmetric(rng, 40, density=0.1))
    res = best_response_dynamics(g, rng=rng)
    assert g.is_nash(res.profile)
    assert all(_reference_deviation(g, res.profile, i)[1] <= 1e-9 for i in range(g.N))
    # The path is accumulated from gains, so tie it back to Φ itself.
    assert res.potential_path[-1] == pytest.approx(g.potential(res.profile), rel=1e-12)
    assert all(b > a for a, b in zip(res.potential_path, res.potential_path[1:]))


def test_brute_force_nash_set_matches_reference():
    rng = np.random.default_rng(7)
    g = _heterogeneous(rng, 4, _sparse_symmetric(rng, 4, density=0.5) * 30)
    _, _, ne = g.brute_force()
    ref = [q for q in g.all_profiles()
           if all(_reference_deviation(g, q, i)[1] <= 1e-9 for i in range(g.N))]
    assert ne and [q for q, _ in ne] == ref
