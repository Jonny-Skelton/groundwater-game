# Spec A: Compact Threshold Game (Result 2)

**Status:** ready to implement · **Owner:** Jonny · **Target:** week 1

## Why this model exists

Result 1 (the existing lift-cost model with calibrated k, L0, price and yields) shows the pumping-cost externality is negligible. Everyone pumps 18 in., and the welfare gap is 0 across the plausible β range [0.04, 1.0]. That matches Gisser–Sanchez (1980).

The externality the Upper Republican NRD actually manages is **streamflow depletion against the Republican River Compact**. If basin pumping pushes Nebraska past its Compact allowance, every irrigator bears the consequences: curtailment, augmentation assessments or a Compact Call. This spec adds that as a shared threshold penalty. The result is a threshold public-goods game with multiple equilibria, which is the content Result 1 lacks.

## Model

N farmers, one per field. Each farmer chooses q_i ∈ Q (inches/season). Types h (good soil, sandy soil) with shares as in the existing configs.

Payoff for farmer i of type h:

```
π_i = R_h(q_i) − k · L(q̄) · q_i − P · φ(z)

q̄ = (1/N) Σ_j q_j                    # average pumping per farmer
L(q̄) = L0 + β · q̄                    # existing fixed_total lift; keep it
z = (q̄ − θ · 12.5) / w              # threshold in average inches/farmer
φ(z) = 1 / (1 + exp(−z))   if w > 0  # smoothed step
φ    = 1[q̄ > θ · 12.5]     if w = 0  # hard threshold (strict >)
```

Notes on the parameterization:

- **The threshold is in average inches per farmer.** That keeps it consistent with `fixed_total`. A threshold on total pumping would make large N overshoot trivially.
- **The stream depletion factor d cancels.** Basin depletion is d·q̄·(area), and the allowance can be written as d·θ·12.5·(area), so d only matters for interpreting P in $ per acre-ft of depletion. The solver doesn't need d. Record it in calibration only.
- **θ is the Compact slack relative to the current allocation.** θ = 1 means the threshold sits exactly at the URNRD allocation of 12.5 in/yr. θ < 1 means the current allocation already overshoots.
- **P is the per-farmer penalty in $/acre**, paid by every farmer when the basin overshoots. Interpretation: the value of next year's forced curtailment, or a per-acre augmentation assessment.

Social welfare: W = Σ_i π_i. With `rebate_fee = true`, fees cancel in W, the same as the existing code.

### Choice set

- Default: Q = {6, 12, 18}, the existing revenue points.
- Option flag `fine_grid = true`: Q = {6, 9, 12, 15, 18}, with R_h at 9 and 15 from linear interpolation of the revenue table. This is needed because the hard threshold at θ·12.5 often falls between grid points, and a coarse grid makes the equilibrium structure an artifact of the grid. Run the headline figures on both grids and report whether conclusions change.

### Marginal external cost (for setting fees)

With smooth φ, the marginal external cost of farmer i's pumping on everyone else is:

```
MEC_i = (N − 1)/N · P · φ'(z) / w  +  (existing lift term) (N − 1)/N · k · β · q̄
```

Each farmer internalizes only P·φ'(z)/(N·w) of the penalty. **The share each farmer internalizes shrinks like 1/N while the total externality stays fixed.** That's the mechanism behind the expected result.

## Solution concepts and what to compute

Reuse the existing state-count enumeration: a profile is summarized by counts per (type, level).

1. **All pure Nash equilibria.** For each count profile, check every type × level × possible deviation. Store all equilibria, not the first one found.
2. **Social optimum.** Maximize W over count profiles.
3. **Price of Anarchy (PoA)** = W_opt / W_worst NE. **Price of Stability (PoS)** = W_opt / W_best NE. Also report the gap as a % of W_opt, matching Result 1's metric.
4. **Number of equilibria** at each parameter point.
5. **Best-response dynamics.** Sequential best response with random order, 50 seeds each, from two starts: everyone at 18 (status quo) and everyone at 12. Report the distribution of endpoints mapped to the equilibria found in (1), and the share of runs that end at the worst equilibrium.
6. **Policies:**
   - Cap c ∈ {9, 12.5} with Q truncated at c. Report the resulting equilibria, PoA and PoS.
   - Fee τ per inch, swept from 0 to 1.5 × max MEC, with 41 points and rebate on. Same outputs.
   - **Recovery ratio** = (W_policy − W_NE) / (W_opt − W_NE), computed for both the worst and the best no-policy equilibrium.

## Sweep

```toml
[sweep_compact]
N      = [2, 3, 5, 10, 20, 35, 50]      # single type; two-type N <= 20
P      = [0, 25, 50, 100, 200, 400]     # $/acre per farmer; 12→18 gain is $63–84/acre
theta  = [0.8, 0.9, 1.0, 1.1, 1.2]
w      = [0.0, 0.25, 0.5, 1.0, 2.0]     # inches of q̄; 0 = hard threshold
beta   = [0.0, 0.1, 0.5]                # keep the lift channel, plausible range only
caps   = [9.0, 12.5]
fees   = "auto"
fee_points = 41
fine_grid = [false, true]
```

Calibrated base values from Result 1 stay fixed: k = 0.025, L0 = 125, price = 4.20, yields per the calibration worksheet.

That's 7 × 6 × 5 × 5 × 3 × 2 ≈ 6,300 points. If it's slow, run the full grid for one type and a reduced grid (θ ∈ {0.9, 1.0, 1.1}, w ∈ {0, 0.5}) for two types.

## Figures

1. **PoA and PoS vs N**, one line per w, at P = 100 and θ = 1.0. Headline figure.
2. **Number of pure NE vs N**, same slice.
3. **Cap vs fee recovery ratio vs N**, worst-NE baseline.
4. **Heatmap of gap % over (P, θ)** at N = 20, w = 0.5.
5. **Best-response dynamics:** share of runs ending at the worst NE vs N, from the status-quo start.
6. **Two-type incidence:** change in welfare by type under the cap vs the fee at N = 20. This links back to the existing heterogeneous-farmer question.

## Expected results (hypotheses, not claims)

- **Hard threshold:** for small N, one farmer is often pivotal, so an equilibrium sitting just under the threshold exists. As N grows, a single deviation moves q̄ by only Δq/N, pivotality disappears, and everyone at 18 (overshoot) becomes the only stable outcome once P is below the private gain. Expect PoA to rise with N.
- **Smooth threshold:** a unique interior-ish equilibrium whose overshoot grows with N.
- **Caps beat fees under multiplicity:** a cap at or below θ·12.5 removes the bad equilibrium outright. A fee shifts incentives but may leave multiple equilibria.

If the results contradict these, that's a finding. Don't tune parameters until the hypotheses hold.

## Validation (must pass before any figure is made)

1. **Regression to Result 1:** with P = 0, every output matches the current lift-only model exactly, including gap = 0 on the plausible-β grid.
2. **N = 2 hand case:** single type, Q = {6, 12, 18}, hard threshold, θ·12.5 = 12, P = 100. Solve the 3×3 game on paper and check the solver's equilibrium set against it. Put the hand solution in the test file.
3. **Deviation certificate:** for every reported equilibrium, recompute all unilateral deviations from scratch, independently of the enumeration code, and assert none is profitable by more than 1e-9.
4. **Limit check:** as w → 0 (try 1e-3), the smooth-threshold equilibria converge to hard-threshold equilibria, except exactly at ties.
5. **Symmetry:** permuting farmers within a type leaves payoffs unchanged.
6. **Welfare accounting:** with rebates, W under a fee equals W without the fee at the same profile.

## Calibration still needed (does not block implementation, since P and θ are swept)

| Item | Where to look | Use |
|---|---|---|
| Stream depletion factor d for the study area | RRCA groundwater model documentation; Nebraska DNR depletion maps for the URNRD | Converting P to $/acre-ft |
| Compact allowance and recent balances | Nebraska DNR annual RRCA forecast reports (e.g. the 2023 and 2033 forecast) | Plausible θ |
| Penalty precedent | Kansas v. Nebraska (2015); NCORPE augmentation project costs; URNRD Compact Call curtailment rules | Plausible P |

## Out of scope

Multi-year dynamics (Spec B), spatial heterogeneity in d (wells near streams deplete more), and the lag between pumping and streamflow depletion. Mention these in limitations.
