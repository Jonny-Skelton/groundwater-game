"""Model parameters.

Everything the solver needs is in a GameParams object. Units follow the
Model Spec: inches/acre/season for pumping, feet for lift, $/acre for money.

Payoff for farmer i (non-spatial model):

    u_i = R_{θ_i}(q_i) - τ·q_i - k·q_i·(L0 + β_eff·Q),     Q = Σ_j q_j

where R_θ(q) = p·Y_θ(q) is crop revenue for a farmer of type θ.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

BetaScaling = Literal["absolute", "fixed_total"]


@dataclass(frozen=True)
class FarmerType:
    """A group of interchangeable farmers who share a revenue curve.

    revenue maps each pumping level (inches) to p·Y_θ(q) in $/acre.
    Levels missing from the dict are not available to this type.
    """

    name: str
    count: int
    revenue: dict[float, float]


@dataclass(frozen=True)
class GameParams:
    types: tuple[FarmerType, ...]
    k: float          # $ per (acre-inch · ft) to lift water
    L0: float         # starting depth to water, ft
    beta: float       # extra lift per acre-inch pumped, ft/acre-inch (see beta_scaling)
    tau: float = 0.0  # pumping fee, $/acre-inch
    cap: float | None = None  # allocation cap: levels above this are removed
    beta_scaling: BetaScaling = "absolute"
    rebate_fee: bool = True   # fee revenue returned to farmers (counted in W)

    # ---- derived quantities -------------------------------------------------
    @property
    def N(self) -> int:
        return sum(t.count for t in self.types)

    @property
    def beta_eff(self) -> float:
        """β actually used in the lift.

        absolute    : β as given. Lift grows with N, so large-N sweeps blow up.
        fixed_total : β / N. Lift = L0 + β·(average pumping), so changing N
                      does not change the physical scale of drawdown. Use this
                      when sweeping N.
        """
        if self.beta_scaling == "absolute":
            return self.beta
        if self.beta_scaling == "fixed_total":
            return self.beta / self.N
        raise ValueError(f"unknown beta_scaling {self.beta_scaling!r}")

    def levels(self, t: FarmerType) -> list[float]:
        """Actions available to type t after the cap is applied."""
        lv = sorted(t.revenue)
        if self.cap is not None:
            lv = [q for q in lv if q <= self.cap + 1e-12]
        if not lv:
            raise ValueError(f"cap {self.cap} leaves type {t.name!r} with no actions")
        return lv

    def with_policy(self, *, tau: float | None = None, cap: float | None = None,
                    clear_cap: bool = False) -> "GameParams":
        kw = {}
        if tau is not None:
            kw["tau"] = tau
        if clear_cap:
            kw["cap"] = None
        elif cap is not None:
            kw["cap"] = cap
        return replace(self, **kw)

    def baseline(self) -> "GameParams":
        """Same game with no fee and no cap."""
        return replace(self, tau=0.0, cap=None)


def single_type(N: int, revenue: dict[float, float], **kw) -> GameParams:
    """Convenience constructor for identical farmers."""
    return GameParams(types=(FarmerType("all", N, dict(revenue)),), **kw)


def revenue_from_quadratic(levels, price: float, a: float, b: float, c: float) -> dict[float, float]:
    """R(q) = price · (a + b·q + c·q²). Helper for calibrated yield curves.

    Use c < 0 for diminishing returns. Coefficients must come from a cited
    yield-response source (see configs/calibration.toml).
    """
    return {float(q): price * (a + b * q + c * q * q) for q in levels}
