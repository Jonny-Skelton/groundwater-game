"""Spatial extension (the solver is not yet implemented).

The spatial model reuses InteractionGame unchanged; only the interaction
matrix G and the large-N solvers are new. See spatial/README.md for the plan.
"""

from .drawdown import beta_matrix  # noqa: F401
from .game import build_spatial_game, solve_spatial  # noqa: F401
