# Spec B: Well-Capacity Dynamic Game (Result 3)

**Status:** ready to implement after Spec A · **Owner:** Jonny · **Target:** week 2

## Why this model exists

In southwest Nebraska, what actually hurts farmers as the aquifer declines isn't higher lift cost (Result 1 shows that's negligible). It's that **wells can no longer deliver enough water** once the saturated thickness gets thin, which forces deficit irrigation. Today's pumping reduces everyone's future capacity. That's a stock externality across years, and the static models can't capture it.

## Model

### State

- b_t: saturated thickness in ft, shared by all farmers (one representative aquifer cell).
- t = 0, …, T−1.

### Transition

```
b_{t+1} = b_t − γ · q̄_t
q̄_t = (1/N) Σ_j q_{j,t}
```

- γ is the net decline in ft per inch of average pumping per year. It's the same quantity as β_basin from the calibration: **0.04–0.12, nominal 0.08**. That range already nets out recharge and capture, using storage change ≈ 30% of pumpage from USGS WRI 87-4044. Don't add a separate recharge term in the base case.
- Sanity check: q̄ = 18 at γ = 0.08 gives 1.44 ft/yr, or about 58 ft over 40 years. Reported declines in Chase County reach roughly 100 ft since the 1950s, so this is the right order.

### Well capacity

```
q_max(b) = 18 · clip( (b − b_min) / (b_full − b_min), 0, 1 )
```

- Above b_full, the well can deliver a full 18 in. At or below b_min it delivers nothing, and the field reverts to dryland.
- Piecewise linear is a deliberate simplification. Physically, unconfined well yield scales roughly with b², so add an option `capacity_shape = "linear" | "quadratic"` and report whether it matters.

### Choice and payoff in year t

Farmer i chooses q_{i,t} from Q ∩ [0, q_max(b_t)]. If q_max(b_t) falls below the smallest grid level, the farmer pumps q_max(b_t) exactly.

```
π_i,t = R_h(q_i,t) − k · L_t · q_i,t
L_t = L0 + (b_0 − b_t)               # lift rises as the water table falls
```

**Revenue at any q:** piecewise-linear interpolation through (0, R_dry), (6, R_6), (12, R_12), (18, R_18) using the calibrated yields × price. R_dry = price × dryland yield. Provisional: 130 bu/acre, from the UNL Southwest dryland corn budget; it's an ecofallow system, so flag it.

Lifetime payoff: Σ_t δ^t π_i,t. Discount δ = 0.95 (sweep 0.90–0.97).

**Terminal value:** V_T = 0. Check that results are insensitive to the horizon by comparing T = 50 and T = 75 (see validation).

## Solution concepts

Discretize b on a grid from b_min to b_0 + 5 ft at 0.5-ft spacing, and interpolate V linearly between grid points.

### 1. Symmetric Markov-perfect equilibrium (MPE)

Backward induction from t = T−1 to 0. At each (t, b):

- Stage payoff for farmer i: π(q_i, q̄) + δ · V(t+1, b − γ·q̄).
- Candidate profiles: all farmers within a type play the same level. A one-type run is fully symmetric; with two types, use a (q_good, q_sandy) pair.
- A candidate is an equilibrium if no single farmer gains by deviating. One deviation from q to q′ shifts q̄ by (q′ − q)/N, which moves both the shared penalty channel (lift) and the next-period state.
- **Multiple symmetric equilibria are possible.** Compute all of them at each state and run two selection rules: pessimistic (lowest-welfare NE) and optimistic (highest-welfare NE). Report both. If they never differ, say so.

### 2. Social planner

Dynamic programming: V*(t, b) = max over symmetric (per-type) q of [Σ_i π_i + δ · V*(t+1, b′)]. Restricting the planner to symmetric actions within a type is an assumption; note it.

### 3. Myopic benchmark

Each year, each farmer maximizes π_i,t alone (δ = 0 in the decisions). Then evaluate welfare with the true δ. This is "nobody accounts for the future" and brackets the MPE.

### 4. Policies

- **Constant cap c** for all years, with c ∈ {9, 10, 11, 12, 12.5, 13, 14, 15, 18}. Find the welfare-maximizing constant cap and compare it to 12.5. This ties straight back to URNRD's actual allocation.
- **Constant fee τ** with rebate, swept as in Spec A.
- **Recovery ratio** = (W_policy − W_MPE) / (W_planner − W_MPE).

## Sweep

```toml
[sweep_dynamic]
N        = [1, 2, 5, 10, 20, 50]
gamma    = [0.04, 0.08, 0.12]
headroom = [0, 20, 50, 100]      # b_0 − b_full, ft
span     = [40, 80]              # b_full − b_min, ft (placeholder; see calibration)
delta    = [0.90, 0.95, 0.97]
T        = 50
capacity_shape = ["linear", "quadratic"]
types    = ["single", "two"]     # two-type runs: N <= 20
```

Base values from Result 1 stay fixed: k = 0.025, L0 = 125, price = 4.20, yields per the worksheet.

## Figures

1. **Welfare gap (planner − MPE) as % of planner welfare vs N**, one line per γ, with headroom = 50 and δ = 0.95. Headline figure.
2. **Trajectories:** b_t and q̄_t over 50 years under planner, MPE and myopic play, at N = 20.
3. **Welfare vs constant cap c**, with a vertical line at 12.5.
4. **Cap vs fee recovery ratio vs N.**
5. **Heatmap of gap % over (headroom, γ)** at N = 20.

## Expected results (hypotheses, not claims)

- Each farmer's own effect on the stock is γ/N, so **the MPE converges toward myopic play as N grows**, and the gap rises with N.
- With little headroom, the planner pumps less early to keep capacity above b_full longer.
- The welfare-maximizing constant cap may land near 12.5 for some (γ, headroom) combinations. That would be a nice external-validity check, but don't tune parameters to get it.

## Validation (must pass before any figure is made)

1. **N = 1:** a single owner has no externality, so the MPE must equal the planner exactly.
2. **δ = 0:** the MPE must equal myopic play.
3. **γ = 0:** no dynamics; every year must equal the Result 1 static equilibrium, with a gap of 0.
4. **Deviation certificate:** at 200 randomly sampled (t, b) states, recompute every unilateral deviation from scratch and assert none is profitable by more than 1e-9.
5. **Grid convergence:** halve the b-grid spacing to 0.25 ft. Headline gaps must change by less than 1% of their value.
6. **Horizon check:** year-0 to year-30 policies at T = 50 and T = 75 must agree. If they don't, the terminal value is driving the results; switch to a steady-state terminal value and say so.
7. **Monotonicity:** V(t, b) is non-decreasing in b under both the planner and the MPE.

## Calibration still needed

| Item | Where to look | Use |
|---|---|---|
| Current saturated thickness in Chase, Perkins and Dundy | UNL Conservation and Survey Division groundwater reports; USGS High Plains aquifer water-level and storage reports | b_0, headroom |
| Saturated thickness or well yield needed for full corn irrigation (gpm/acre) | Foster, Brozović and Butler on well yield and saturated thickness; Kansas Geological Survey usable-lifetime work. Verify exact citations. | b_full, b_min |
| Dryland corn yield, study area | NASS county dryland yields for Chase, Perkins, Dundy; UNL SW dryland budget (130 bu) | R_dry |

Until these are sourced, present the headroom and span results as sweeps, not point estimates.

## Out of scope

Spatial heterogeneity across wells, crop switching (e.g. to wheat or sorghum as capacity falls), land retirement and price uncertainty. Mention these in limitations.
