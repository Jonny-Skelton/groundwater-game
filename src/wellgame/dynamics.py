"""Best-response dynamics.

In an exact potential game every improving move raises Φ by the mover's gain,
so asynchronous best response must stop at a pure Nash equilibrium. We use it

* as a cross-check on the exact solver (endpoints must be in its NE set), and
* as the equilibrium finder for the spatial model, where enumeration is out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interaction import InteractionGame


@dataclass
class BRResult:
    profile: tuple[float, ...]
    steps: int
    potential_path: list[float]


def best_response_dynamics(game: InteractionGame, start=None, rng=None,
                           max_steps: int = 100_000) -> BRResult:
    rng = rng or np.random.default_rng()
    q = list(start) if start is not None else [rng.choice(a) for a in game.actions]
    drawdown = game.drawdown(q)
    path = [game.potential(q)]
    steps = 0
    while steps < max_steps:
        moved = False
        for i in rng.permutation(game.N):
            a, gain = game.best_deviation(q, i, drawdown)
            if gain > 1e-9:
                game.apply_move(q, i, a, drawdown)
                steps += 1
                path.append(path[-1] + gain)  # ΔΦ equals the mover's gain
                moved = True
        if not moved:
            return BRResult(tuple(q), steps, path)
    raise RuntimeError("best-response dynamics did not converge")
