# WELL: Welfare Effects of Limits and Levies

Code for the groundwater pumping game: N farmers share an aquifer, each picks
how much to irrigate, and every acre-inch pumped deepens the water everyone
lifts. We compute the Nash equilibria, the social optimum, the welfare lost
between them, and how much of that loss an allocation cap or a pumping fee
wins back.

Everything here is solved **exactly**. Nothing is sampled or simulated.

## Quick start

```bash
pip install -e ".[test]"          # add [gambit] for the cross-check tests
pytest                             # all tests should pass before you trust a figure
python scripts/run_sweep.py configs/worked_example.toml
python scripts/run_sweep.py configs/base_sweep.toml
python scripts/make_figures.py results/base_sweep --N 20 --beta 20
```

Results land in `results/<config name>/`: `summary.csv` (one row per N, β),
`policies.csv` (every cap and fee tried), a copy of the config, and figures.

## The model

Farmer *i* of type θ picks a level q_i (6, 12, or 18 inches). Their payoff is

    u_i = R_θ(q_i) − τ·q_i − k·q_i·(L0 + β·Q),      Q = Σ_j q_j

R_θ is crop revenue, k the cost of lifting an acre-inch one foot, L0 the
starting depth, β the drawdown per acre-inch, τ a pumping fee. A cap removes
the levels above it. Fee revenue is rebated, so it counts as a transfer.

It is an exact potential game, which guarantees a pure equilibrium and lets
best-response dynamics find one.

## How it's solved

Farmers of one type are interchangeable and all share one lift, so a state is
just *how many farmers of each type sit at each level*. One type, N = 50,
three levels: 1,326 states. We check every one.

| Module | What it does |
|---|---|
| `params.py` | Parameters, farmer types, β scaling, policies |
| `solver.py` | Count-based enumeration: optimum and every pure NE |
| `policies.py` | Caps, fees, recovery, the Pigouvian fee |
| `mixed.py` | Symmetric mixed equilibria (one type) |
| `interaction.py` | The same game on explicit profiles, any interaction matrix G, acres, per-farmer L0 |
| `dynamics.py` | Best-response dynamics |
| `sweep.py` | Config → CSV |
| `spatial/` | Spatial extension: Theis drawdown matrix done, solver still to come |

## How we know it's right

| Test file | Checks |
|---|---|
| `test_worked_example.py` | The slide numbers: $62 gap, 84% cap, 100% fee, ~75% mixed, fee window 1.67–7.67 |
| `test_potential.py` | ΔΦ = Δu for every deviation, including random acres, L0 and sparse symmetric G |
| `test_solver_agreement.py` | Count solver = brute force; BR dynamics land on solver NE |
| `test_pigouvian.py` | The analytic Pigouvian fee makes a symmetric optimum a NE |
| `test_limits.py` | β = 0 and N = 1 give no gap; optimum ≥ every NE |
| `test_gambit_crosscheck.py` | Gambit, given only raw payoff tables, finds the same equilibria |
| `test_general_game.py` | Acres, per-farmer L0, sparse G, incremental best response |
| `test_drawdown.py` | Theis G: two-well hand calculation, symmetry, monotonicity, truncation bound |

## Decisions to keep in mind

**β scaling.** With `beta_scaling = "absolute"`, lift grows with N: fifty
farmers at 18 inches and β = 10 means 9,000 ft of lift. The sweep configs use
`"fixed_total"` (β/N), so lift is L0 + β × average pumping and N can be swept
fairly. The worked example uses `"absolute"` to match the slides.

**Three levels make the results jumpy.** The gap is zero whenever the
equilibrium and the optimum land on the same level, and positive only when a
level boundary falls between them. That is why the base-sweep heatmap is
striped in β rather than smooth. Report it as a feature of discrete choice,
or add levels: the solver takes any number, but states grow as
C(N + m − 1, m − 1), so seven levels is comfortable at N ≈ 15, not N = 50.

**Recovery is a ratio.** When the gap is tiny, a blunt cap can "recover"
−1,000%. Read recovery alongside the gap itself.

**Equilibrium selection.** Every result reports the worst and best pure NE.

## Calibration

The revenues in `configs/base_sweep.toml` and `configs/two_types.toml` are
**placeholders**. Fill in `configs/calibration.toml`, with a source for every
number, before any result goes in the paper.

## Spatial extension

See `src/wellgame/spatial/README.md`. The payoff code already accepts a
pairwise drawdown matrix; what remains is the well data, the drawdown model,
and a solver that scales past enumeration.

## Who owns what

| Piece | Owner | Done when |
|---|---|---|
| Solver and tests | | `pytest` passes |
| Calibration | | every value in `calibration.toml` has a source |
| Gambit cross-check | | `test_gambit_crosscheck.py` runs, not skipped |
| Figures | | built from `results/` CSVs by `make_figures.py` |
