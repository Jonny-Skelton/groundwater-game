# Spatial extension (planned)

The non-spatial model gives everyone the same lift: `L = L0 + β·Q`. The spatial
model gives each well its own lift, `L_i = L0_i + Σ_j G_ij V_j` with volume
`V_i = A_i q_i`, where `G_ij` comes from well locations and a drawdown model.

## What already works

`InteractionGame` (in `../interaction.py`) takes any matrix `G`, dense or
scipy.sparse, plus per-farmer acres and `L0`. Payoffs, welfare, the potential
function, the Nash check, brute force for small N, and best-response dynamics
all run on a spatial `G` today. The non-spatial model is the special case
`G = β·11ᵀ` with unit acres, and `tests/test_solver_agreement.py` checks that
the two code paths agree on it.

## What's left

1. ~~**Well data.**~~ Done: `scripts/prepare_wells.py` turns the Nebraska DNR
   registered-wells export into `data/processed/wells_<nrd_slug>.csv`. Upper
   Republican gives 3,265 pumping locations over 513,559 irrigated acres. Read
   the caveats in `data/README.md` first — a handful of locations double-count
   acreage, and 22 sit close enough together to blow up a `log(1/r)` kernel.
2. ~~**`drawdown.beta_matrix`.**~~ Done: season-averaged Theis drawdown → sparse
   `G`, per acre-inch. `scripts/check_drawdown.py` reports the cutoff radius and
   compares own-drawdown with the registry. T, t_p, r_eff and eps in
   `configs/spatial.toml` are still placeholders and need cited sources.
3. **`game.solve_spatial`.** Best-response dynamics from many starts for NE;
   an integer quadratic program for the optimum.
4. **Policies.** Uniform cap and fee (existing code), plus a per-well
   Pigouvian fee and well-spacing rules.
5. **Tests.** MIQP optimum equals brute force for N ≤ 8; with `G` uniform,
   spatial results equal `solver.solve`.

## Research question it answers

Single-cell models (and our non-spatial model) average the externality over
the basin. Does the welfare gap, and the ranking of caps vs. fees, change
when the externality is concentrated where wells actually cluster?
