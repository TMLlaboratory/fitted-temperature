/-
Formalization (algebra) of the inversion formula of route (L2) "Location: imposing δ = 0" in Section 7.4 and of the Platt intercept formula in Section 8.5.

Taken as premises: under the probit approximation, the Platt slope and intercept are
`a = β / k` and `b = (μ (1 - α β) - β δ) / k` (with `k = √(1 + (π/8) v²)`).
Here `β = α s² / V`, `v² = s² τ² / V`, `V = α² s² + τ²`, and the observed mean is `m̄ = α μ + δ`.
-/
import TemperatureProofs.Defs

namespace TemperatureProofs

/-- **Platt intercept of Section 8.5**: the intercept of the map obtained by dividing the posterior mean `μ + β (θ̂ - (α μ + δ))` by `k` is
`(μ (1 - α β) - β δ) / k`, which also depends on `α`. -/
theorem platt_intercept (α β μ δ k θ : ℝ) (hk : k ≠ 0) :
    (μ + β * (θ - (α * μ + δ))) / k = (β / k) * θ + (μ * (1 - α * β) - β * δ) / k := by
  field_simp; ring

/-- **Inversion for (L2)**: when `δ = 0` and `μ ≠ 0`, `c₁ = m̄ / (m̄ + b/a)` equals `α β`, and
`τ² = V (1 - c₁)` and `α² = c₁² / a² - (π/8) V c₁ (1 - c₁)` hold. -/
theorem L2_inversion {α s2 t2 V μ : ℝ} (hα : 0 < α) (hs : 0 < s2) (ht : 0 ≤ t2) (hμ : μ ≠ 0)
    (hVdef : V = α ^ 2 * s2 + t2) :
    let β := α * s2 / V
    let k := kfac (s2 * t2 / V)
    let a := β / k
    let b := μ * (1 - α * β) / k
    let mbar := α * μ
    let c₁ := mbar / (mbar + b / a)
    c₁ = α * β ∧ t2 = V * (1 - c₁) ∧ α ^ 2 = c₁ ^ 2 / a ^ 2 - cP * V * c₁ * (1 - c₁) := by
  intro β k a b mbar c₁
  have hV : 0 < V := by rw [hVdef]; positivity
  have hu : 0 ≤ s2 * t2 / V := by positivity
  have hk : 0 < k := kfac_pos hu
  have hβ : 0 < β := by positivity
  have hksq : k ^ 2 = 1 + cP * (s2 * t2 / V) := kfac_sq hu
  have hc1 : c₁ = α * β := by
    simp only [c₁, mbar, b, a]
    have : α * μ + μ * (1 - α * β) / k / (β / k) = μ / β := by
      field_simp; ring
    rw [this]; field_simp
  refine ⟨hc1, ?_, ?_⟩
  · rw [hc1]; simp only [β]; field_simp; rw [hVdef]; ring
  · rw [hc1]; simp only [a]
    have : (α * β) ^ 2 / (β / k) ^ 2 = α ^ 2 * k ^ 2 := by field_simp
    rw [this, hksq]; simp only [β]; field_simp; rw [hVdef]; ring

end TemperatureProofs
