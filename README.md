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
python scripts/run_sweep.py configs/calibrated.toml   # values from calibration.toml
python scripts/make_figures.py results/base_sweep --N 20 --beta 20

# Result 2: Compact threshold game (Spec A)
python scripts/run_compact.py configs/compact.toml                # one type, ~3 min on 15 cores
python scripts/run_compact.py configs/compact_two_types.toml      # two types, reduced grid
python scripts/make_compact_figures.py results/compact --two results/compact_two_types

# Result 3: well-capacity dynamic game (Spec B)
python scripts/run_dynamic.py configs/dynamic.toml
python scripts/make_dynamic_figures.py results/dynamic
```

The specs are `model-a-compact-threshold-game.md` and
`model-b-well-capacity-dynamic-game.md`. Run `pytest` first: their validation
checks live in `tests/test_compact.py` and `tests/test_capacity.py`.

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
| `compact.py` | Spec A: shared Compact-threshold penalty, vectorized count solver, BR dynamics, caps and fees |
| `compact_sweep.py` | Spec A config → CSV, in a process pool |
| `capacity.py` | Spec B: well-capacity dynamic game; planner, MPE (both selections), myopic, by backward induction |
| `capacity_sweep.py` | Spec B config → CSV, in a process pool |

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
| `test_compact.py` | Spec A validation 1–6: P = 0 equals Result 1, the N = 2 hand case, deviation certificates, brute-force completeness, w → 0 limit, symmetry, rebate accounting |
| `test_capacity.py` | Spec B validation 1–7: N = 1, δ = 0, γ = 0, deviation certificates, grid convergence, horizon, monotonicity |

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

## Spec A and Spec B: decisions and departures

**Spec A: caps add a level.** "Q truncated at c" replaces the levels above c
with c itself, so a 12.5 cap on {6, 12, 18} gives {6, 12, 12.5}. The capped
game can then beat the no-policy optimum (which has no 12.5 level), so cap
recovery can exceed 100%. That is a real gain from the finer choice, not a bug.

**Spec A: fee range.** Fees run from 0 to 1.5 × max MEC, but never past
1.1 × the steepest revenue slope between adjacent levels; past that everyone
already pumps 6 in. A hard threshold (w = 0) has an unbounded MEC, so it
always uses that bound.

**Spec A: vectorized solver.** Every payoff and deviation test depends on the
state only through total pumping Q, so `compact.py` evaluates them once per
distinct Q. N = 50 on five levels (316,251 states) takes about 0.3 s. With
P = 0 it reproduces `solver.py` exactly (tested).

**Spec B: two departures, each forced by a failed validation check.** The spec
said to switch if the checks failed, and to say so. They failed, so:

1. *Action rule: `clip`, not `intersect`.* Under the spec's Q ∩ [0, q_max(b)]
   the action set jumps whenever q_max crosses a level. That makes V(b)
   discontinuous, and linear interpolation across a jump has an error that does
   not shrink with the grid. Halving db moved headline gaps by 60–120%
   (check 5). With `clip`, a farmer picks a level and pumps
   min(level, q_max(b)), so the action set moves continuously and the headline
   gaps move by < 1%. The spec's rule is still available as
   `action_rule = "intersect"`.
2. *Terminal value: `stationary`, not V_T = 0.* With V_T = 0 the end game
   reached back into years 0–30 in about 14% of runs (check 6). The terminal
   value is now the infinite-horizon value of the same mode, found by policy
   iteration (≤ 12 steps in testing). The T = 50 and T = 75 policies then agree
   exactly. If policy iteration cycles, which can happen when NE selection flips,
   the code falls back to 500 years of backward induction; `terminal_fallbacks`
   in summary.csv counts these.

**Spec B: N = 2 can lack a symmetric pure NE.** At some states no per-type
symmetric profile is an equilibrium. The solver then uses the candidate with
the smallest deviation gain and counts these states in `n_failed_pess` /
`n_failed_opt`. It never happened for N ≥ 5 in testing.

**Spec B: placeholders.** Sandy-soil dryland yield (100 bu) is unsourced; see
`calibration.toml [dryland_yield]`. Single-type runs use good soil.

## First results (Specs A and B, calibrated base values)

Hypotheses from the specs, checked against the sweeps. These are first reads,
not claims; see the figures in `results/compact/` and `results/dynamic/`.

**Spec A (Compact threshold).**
- *PoA rises with N:* weakly. Across all (P > 0, θ, β, grid) slices, PoA at
  N = 50 is above N = 2 in 102/150 hard-threshold slices and never below it.
  At the headline slice (P = 100, θ = 1, β = 0.1) it is almost flat:
  1.064 → 1.068.
- *Pivotality disappears with N:* **not under a hard threshold.** A profile that
  sits within one step of the threshold stays an equilibrium at every N, so
  multiple NE persist to N = 50 (93/150 slices). Under a smooth threshold
  (w = 0.5) multiplicity is gone by N = 50 in every slice.
- *Caps beat fees under multiplicity:* mixed. At multi-NE points with a gap,
  the 12.5 cap matches or beats the best fee in 909 of 1,441. A 9-in cap
  overshoots badly (recovery −83% to −1,100%). Both policies leave multiple NE
  at some points.
- The everyone-at-18 status quo is always a NE, and best response never leaves
  it. From everyone at 12, runs reach the worst NE once N is large enough for
  the threshold width.
- Two types (N = 20, P = 100, w = 0.5): the best fee raises both types' welfare
  (+$29 good, +$8 sandy per acre); the 12.5 cap helps good soil (+$10) and
  hurts sandy soil (−$9).

**Spec B (well capacity).**
- Gaps are small: at most 2.1% of planner welfare across the whole sweep, and
  0, 0.07 and 0.37% at γ = 0.04, 0.08, 0.12 on the headline slice.
- *MPE converges to myopic play as N grows:* faster than expected. The MPE
  equals myopic play at every point with N ≥ 5, so the gap plateaus by N = 5.
- *With little headroom the planner pumps less early:* yes. The planner's
  year-0 pumping is below 18 in at 37% of zero-headroom points and at none
  with 100 ft.
- *Best constant cap near 12.5:* where capping helps at all, the best cap is
  12 in (230 points); otherwise no cap (18) is best (459). The 12.5 cap's
  median recovery is negative, and the best fee's median recovery is 76%.
- Pessimistic and optimistic MPE selections never differ.

## Calibration

`configs/calibrated.toml` (two soil types) and `configs/spatial.toml` use the
values in `configs/calibration.toml`; change a value there first, then copy it.
The revenues in `configs/base_sweep.toml` and `configs/two_types.toml` are
**placeholders**, kept as stylized methods demos.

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
