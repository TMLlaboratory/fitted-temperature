/-
Formalization of Eqs. (6)(7) in Section 7.1 and of the Gini–Frisch bound after Proposition 5 (`α β = Corr² ≤ 1`).

Random variables are represented as vectors in a real inner product space `E`, viewed as elements of the space of centered square-integrable random variables
(variance = squared norm, covariance = inner product). No distributional assumption is used.
* `X = θ* - E θ*`, `Y = θ̂ - E θ̂`
* `α = Cov(θ̂, θ*) / Var(θ*)` (the least-squares coefficient of θ̂ on θ*)
* `ε = Y - α X` (the remainder, uncorrelated with θ*)
* `β = Cov(θ*, θ̂) / Var(θ̂)` (the reverse-regression slope)
-/
import Mathlib

namespace TemperatureProofs

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The least-squares coefficient `α = ⟪Y, X⟫ / ‖X‖²`. -/
noncomputable def alphaLS (X Y : E) : ℝ := ⟪Y, X⟫ / ‖X‖ ^ 2

/-- The reverse-regression slope `β = ⟪X, Y⟫ / ‖Y‖²`. -/
noncomputable def betaLS (X Y : E) : ℝ := ⟪X, Y⟫ / ‖Y‖ ^ 2

/-- **Eq. (6)**: the remainder `ε = Y - α X` is uncorrelated with `X` (this follows from defining `α` as the least-squares coefficient). -/
theorem residual_orthogonal {X : E} (hX : X ≠ 0) (Y : E) :
    ⟪Y - alphaLS X Y • X, X⟫ = 0 := by
  have hX2 : ‖X‖ ^ 2 ≠ 0 := by positivity
  unfold alphaLS
  rw [inner_sub_left, inner_smul_left, real_inner_self_eq_norm_sq]
  simp only [conj_trivial]
  field_simp
  ring

/-- **Eq. (7)**: `Var(θ̂ - θ*) = (1 - α)² Var(θ*) + Var(ε)`. It holds as is for `α > 1`. -/
theorem oracle_decomposition {X : E} (hX : X ≠ 0) (Y : E) :
    ‖Y - X‖ ^ 2 = (1 - alphaLS X Y) ^ 2 * ‖X‖ ^ 2 + ‖Y - alphaLS X Y • X‖ ^ 2 := by
  set α := alphaLS X Y
  set ε := Y - α • X
  have horth : ⟪ε, X⟫ = 0 := residual_orthogonal hX Y
  have hY : Y - X = ε - (1 - α) • X := by simp only [ε, sub_smul, one_smul]; abel
  rw [hY, norm_sub_sq_real, inner_smul_right, horth, norm_smul, Real.norm_eq_abs, mul_pow,
    sq_abs]
  ring

/-- **Generalization of Eq. (5)**: `Var(θ̂) = α² Var(θ*) + Var(ε)`. -/
theorem variance_decomposition {X : E} (hX : X ≠ 0) (Y : E) :
    ‖Y‖ ^ 2 = alphaLS X Y ^ 2 * ‖X‖ ^ 2 + ‖Y - alphaLS X Y • X‖ ^ 2 := by
  set α := alphaLS X Y
  have horth : ⟪Y - α • X, X⟫ = 0 := residual_orthogonal hX Y
  have hY : Y = (Y - α • X) + α • X := by abel
  conv_lhs => rw [hY]
  rw [norm_add_sq_real, inner_smul_right, horth, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

/-- **Gini–Frisch bound** (the step underlying Proposition 5 (i)): `α β = Corr(θ*, θ̂)² ≤ 1`. No distributional assumption is needed. -/
theorem alpha_mul_beta_le_one {X Y : E} (hX : X ≠ 0) (hY : Y ≠ 0) :
    alphaLS X Y * betaLS X Y ≤ 1 := by
  have hX2 : 0 < ‖X‖ ^ 2 := by positivity
  have hY2 : 0 < ‖Y‖ ^ 2 := by positivity
  unfold alphaLS betaLS
  rw [real_inner_comm X Y, div_mul_div_comm, div_le_one (by positivity)]
  have := abs_real_inner_le_norm X Y
  have h0 : 0 ≤ |⟪X, Y⟫| := abs_nonneg _
  calc ⟪X, Y⟫ * ⟪X, Y⟫ = |⟪X, Y⟫| ^ 2 := by rw [sq_abs]; ring
    _ ≤ (‖X‖ * ‖Y‖) ^ 2 := by gcongr
    _ = ‖X‖ ^ 2 * ‖Y‖ ^ 2 := by ring

/-- If `α > 0`, then `α ≤ 1 / β` (the bound `α ≤ 1/β` underlying Proposition 5 (i)). -/
theorem alpha_le_inv_beta {X Y : E} (hX : X ≠ 0) (hY : Y ≠ 0) (hβ : 0 < betaLS X Y) :
    alphaLS X Y ≤ 1 / betaLS X Y := by
  rw [le_div_iff₀ hβ]; exact alpha_mul_beta_le_one hX hY

end TemperatureProofs
