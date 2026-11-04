import pytest

from wellgame import FarmerType, GameParams, single_type


@pytest.fixture
def worked_example() -> GameParams:
    """The 2-farmer, 2-level example from the Model Spec and slides.

    Light = 6 in ($500/acre), Heavy = 12 in ($750/acre).
    k = 0.10, L0 = 100 ft, β = 10, so the cost per inch is 10 + Q.
    """
    return single_type(2, {6.0: 500.0, 12.0: 750.0}, k=0.10, L0=100.0, beta=10.0)


@pytest.fixture
def three_level():
    """Stylized three-level game (placeholder revenues, NOT calibrated)."""
    def make(N=4, beta=2.0, scaling="absolute", **kw):
        return single_type(N, {6.0: 500.0, 12.0: 750.0, 18.0: 850.0},
                           k=0.10, L0=100.0, beta=beta, beta_scaling=scaling, **kw)
    return make


@pytest.fixture
def two_types():
    def make(n_good=2, n_sandy=2, beta=2.0, **kw):
        return GameParams(
            types=(FarmerType("good", n_good, {6.0: 520.0, 12.0: 800.0, 18.0: 920.0}),
                   FarmerType("sandy", n_sandy, {6.0: 450.0, 12.0: 640.0, 18.0: 700.0})),
            k=0.10, L0=100.0, beta=beta, **kw)
    return make
