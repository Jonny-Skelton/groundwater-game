# Spatial extension (planned)

The non-spatial model gives everyone the same lift: `L = L0 + β·Q`. The spatial
model gives each well its own lift, `L_i = L0 + Σ_j B_ij q_j`, where `B_ij`
comes from well locations and a drawdown model.

## What already works

`InteractionGame` (in `../interaction.py`) takes any matrix `B`. Payoffs,
welfare, the potential function, the Nash check, brute force for small N, and
best-response dynamics all run on a spatial `B` today. The non-spatial model
is the special case `B = β·11ᵀ`, and `tests/test_solver_agreement.py` checks
that the two code paths agree on it.

## What's left

1. **Well data.** Registered irrigation-well locations for one NRD or county
   (Nebraska DNR registered-wells data). Save raw downloads under `data/raw/`
   and the cleaned table (id, x_ft, y_ft, acres) under `data/processed/`.
2. **`drawdown.beta_matrix`.** Theis drawdown → `B`. Aquifer parameters (T, S)
   need cited sources for the study area.
3. **`game.solve_spatial`.** Best-response dynamics from many starts for NE;
   an integer quadratic program for the optimum.
4. **Policies.** Uniform cap and fee (existing code), plus a per-well
   Pigouvian fee and well-spacing rules.
5. **Tests.** Two-well hand calculation for `B`; MIQP optimum equals brute
   force for N ≤ 8; with `B` uniform, spatial results equal `solver.solve`.

## Research question it answers

Single-cell models (and our non-spatial model) average the externality over
the basin. Does the welfare gap, and the ranking of caps vs. fees, change
when the externality is concentrated where wells actually cluster?
