# TemperatureProofs

Lean 4 / Mathlib formalization of the propositions of the paper "What Does a Fitted Temperature Measure?".
Numbers below refer to the paper; LaTeX labels are given in parentheses so that the correspondence survives renumbering.

## Build

```bash
lake exe cache get
lake build
lake env lean Check.lean   # prints the axioms used by the main theorems
```

- Lean: `leanprover/lean4:v4.37.0-rc1`
- Mathlib: `v4.37.0-rc1` (pinned in `lean-toolchain` and `lake-manifest.json`)

## Correspondence with the paper

| Paper | Lean | File |
|---|---|---|
| Proposition 1 (`prop:teff`): for μ=0 the map coincides with the correction by the temperature `T_eff` | `prop1_temperature` | Prop1.lean |
| Proposition 1: reduces to `√(1+πτ²/8)` as `s²→∞` | `prop1_flat_limit` | Prop1.lean |
| Remark 2 (`rem:platt`): the calibration map is of Platt type | `rem2_platt_form` | Prop1.lean |
| Corollary 3 (`cor:est`): unique solution when `T_eff>1` | `cor3_existsUnique` (monotonicity `Tcor_strictMonoOn`) | Cor3.lean |
| Corollary 3: no solution when `T_eff≤1` | `cor3_no_solution` | Cor3.lean |
| Eq. (6) (`eq:deficit`): the remainder ε is uncorrelated with θ* | `residual_orthogonal` | Decomposition.lean |
| Eq. (7) (`eq:oracle`): `τ²_oracle = (1-α)²s² + τ²` | `oracle_decomposition` | Decomposition.lean |
| `V = α²s² + τ²` | `variance_decomposition` | Decomposition.lean |
| Gini–Frisch bound `αβ ≤ 1` (no distributional assumption) | `alpha_mul_beta_le_one`, `alpha_le_inv_beta` | Decomposition.lean |
| Proposition 5 (`prop:bounds`): points on the curve are consistent with the observables (converse direction) | `idset_consistent` | Prop5.lean |
| Proposition 5: configurations consistent with the observables lie on the curve (forward direction) | `idset_complete` | Prop5.lean |
| Proposition 5 (i): α is strictly decreasing | `alphaC_strictAntiOn` | Prop5.lean |
| Proposition 5 (i): `α ≤ 1/a = T_eff` | `alphaC_le_inv_a` | Prop5.lean |
| Proposition 5 (i): the range is `(0, 1/a]` | `alphaC_surjOn` (`alphaC_pos`, `alphaC_zero`) | Prop5.lean |
| Proposition 5 (ii): `τ²_oracle = V(1-β)² + v²` | `oracleC_eq` | Prop5.lean |
| Eq. (9) (`eq:fdiff`) in the proof of Proposition 5: `f(u)-f(w) = (u-w) h(u,w)` | `oracleC_sub` | Prop5.lean |
| Proof of Proposition 5 (iv): `h = 1/(1+πτ²A/8)` at the point α=1 | `slope_at_alpha_one` | Prop5.lean |
| Proposition 5 (ii): convexity | `oracleC_convexOn` | Prop5.lean |
| Proposition 5 (ii): the minimum L exists | `oracleC_exists_min` | Prop5.lean |
| Proposition 5 (ii): `L = V(1-a)²` iff `πVa(1-a)/8 ≤ 1` | `oracleC_min_at_zero_iff` | Prop5.lean |
| Proposition 5 (ii): no upper bound | `oracleC_unbounded` | Prop5.lean |
| Proposition 5 (iii): the point α=1 satisfies the equations of Corollary 3 | `tau2C_solves_cor3` | Prop5.lean |
| Proposition 5 (iii): estimator = `τ²_oracle` at the point α=1 | `estimator_eq_oracle_at_alpha_one` | Prop5.lean |
| Proposition 5 (iii): the point α=1 exists iff `T_eff ≥ 1` | `exists_alpha_one_iff` | Prop5.lean |
| Proposition 5 (iv): underestimation when `T_eff>1` and α<1 | `underestimate_of_alpha_lt_one` | Prop5.lean |
| Proposition 5 (iv): overestimation for every α>1 when `πVa(1-a)/8 ≤ 1` | `overestimate_of_alpha_gt_one` | Prop5.lean |
| Proposition 5 (iv): overestimation when α is sufficiently close to one | `overestimate_near_alpha_one` | Prop5.lean |
| Platt intercept formula in Appendix B | `platt_intercept` | Inversion.lean |
| Inversion formula of route (L2) in Section VII-D | `L2_inversion` | Inversion.lean |
| Numerical illustration for the configurations of Table 3 (`tab:ident`; V=3, a≈0.592): condition value 0.285, upper bound 1/a≈1.69, lower bound L≈0.50 | `numeric_condition`, `numeric_upper`, `numeric_lower` | Numerics.lean |

## Scope of the verification

Taken as premises (not formalized):
- The formula for the conditional distribution of a Gaussian. The posterior mean `μ + A(θ̂-μ)` and variance `τ²A` (Proposition 1), and the reverse-regression slope `β = αs²/V` and posterior variance `v² = s²τ²/V` (Proposition 5), are given as definitions.
- The probit approximation itself. In Proposition 1 the argument of σ in the calibration map is set to `(μ + A(θ̂-μ))/√(1+πτ²A/8)`, and in Proposition 5 the Platt slope is set to `a = β/√(1+πv²/8)`.
- For Eqs. (6)(7) and the Gini–Frisch bound, centered random variables are treated as vectors in a real inner product space (variance = squared norm, covariance = inner product).

Out of scope: Remark 4 (Reiersøl) and Schennach–Hu in Section VII-D (theorems of others cited in the paper), the required sample sizes for L1 and L3 (numerical experiments), and the experimental results of Sections V–VIII.
