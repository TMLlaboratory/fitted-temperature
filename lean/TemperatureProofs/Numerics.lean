/-
Numerical illustration from the closed forms, for the observables of the configurations of Table 3 (`tab:ident`): `V = 3`, `a = 0.592`.
* the value of the condition of Proposition 5 (ii), `π V a (1 - a) / 8 ≈ 0.285` (≤ 1, so the lower bound has the closed form)
* the upper bound `1/a ≈ 1.69` and the lower bound `L = V (1 - a)² ≈ 0.50`
-/
import TemperatureProofs.Defs

namespace TemperatureProofs

/-- The value of the condition lies between `0.28` and `0.29` (hence `≤ 1`). -/
theorem numeric_condition :
    0.28 < cP * 3 * 0.592 * (1 - 0.592) ∧ cP * 3 * 0.592 * (1 - 0.592) < 0.29 := by
  have h1 := Real.pi_gt_three
  have h2 := Real.pi_lt_four
  have hlo : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
  have hhi : Real.pi < (3.15 : ℝ) := Real.pi_lt_d2
  unfold cP
  constructor <;> nlinarith

/-- The upper bound `1/a` lies between `1.68` and `1.70`. -/
theorem numeric_upper : (1.68 : ℝ) < 1 / 0.592 ∧ (1 : ℝ) / 0.592 < 1.70 := by
  constructor <;> norm_num

/-- The lower bound `L = V (1 - a)²` lies between `0.49` and `0.51`. -/
theorem numeric_lower : (0.49 : ℝ) < 3 * (1 - 0.592) ^ 2 ∧ (3 : ℝ) * (1 - 0.592) ^ 2 < 0.51 := by
  constructor <;> norm_num

end TemperatureProofs
