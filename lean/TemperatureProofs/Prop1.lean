/-
Formalization of Proposition 1 (`prop:teff`) and Remark 2 (`rem:platt`) in Section 3 of the paper.

Taken as premises: the probit approximation `E[σ(z)] ≈ σ(z̄ / √(1 + π Var(z)/8))`, and
the posterior mean `μ + A(θ̂ - μ)` and variance `v² = τ² A` under Assumption 1 (Gaussian prior `N(μ, s²)`, Gaussian noise `N(0, τ²)`).
We write `bayesLogit` for the "logit" (the argument of σ) of the resulting calibration map and study its form.
-/
import TemperatureProofs.Cor3

namespace TemperatureProofs

/-- The shrinkage factor `A = s² / (s² + τ²)`. -/
noncomputable def Ashr (s2 t2 : ℝ) : ℝ := s2 / (s2 + t2)

/-- The fitted temperature of Proposition 1, `T_eff = √(1 + (π/8) v²) / A` with `v² = τ² A`. -/
noncomputable def Teff (s2 t2 : ℝ) : ℝ := kfac (t2 * Ashr s2 t2) / Ashr s2 t2

/-- The argument of σ in Eq. (3): `(μ + A (θ̂ - μ)) / √(1 + (π/8) τ² A)`. -/
noncomputable def bayesLogit (μ s2 t2 θ : ℝ) : ℝ :=
  (μ + Ashr s2 t2 * (θ - μ)) / kfac (t2 * Ashr s2 t2)

lemma Ashr_pos {s2 t2 : ℝ} (hs : 0 < s2) (ht : 0 ≤ t2) : 0 < Ashr s2 t2 := by
  unfold Ashr; positivity

/-- **Proposition 1**: when `μ = 0`, the Bayes-optimal calibration map (probit approximation) coincides with
the correction `θ̂ / T_eff` by the temperature `T_eff`. -/
theorem prop1_temperature {s2 t2 : ℝ} (hs : 0 < s2) (ht : 0 ≤ t2) (θ : ℝ) :
    bayesLogit 0 s2 t2 θ = θ / Teff s2 t2 := by
  have hA := Ashr_pos hs ht
  have hk := kfac_pos (mul_nonneg ht hA.le)
  unfold bayesLogit Teff
  field_simp
  ring

/-- **Remark 2**: for general `μ`, the calibration map is affine in `θ̂` (of Platt type `a θ̂ + b`),
with slope `1 / T_eff` and intercept `μ (1 - A) / √(1 + (π/8) τ² A)`. -/
theorem rem2_platt_form {s2 t2 : ℝ} (hs : 0 < s2) (ht : 0 ≤ t2) (μ θ : ℝ) :
    bayesLogit μ s2 t2 θ
      = (1 / Teff s2 t2) * θ + μ * (1 - Ashr s2 t2) / kfac (t2 * Ashr s2 t2) := by
  have hA := Ashr_pos hs ht
  have hk := kfac_pos (mul_nonneg ht hA.le)
  unfold bayesLogit Teff
  field_simp
  ring

/-- `T_eff` of Proposition 1 coincides with `Tcor` of Corollary 3 after substituting `s² = V - τ²`. -/
lemma Teff_eq_Tcor (V t2 : ℝ) : Teff (V - t2) t2 = Tcor V t2 := by
  unfold Teff Tcor Ashr Acor kfac
  have : V - t2 + t2 = V := by ring
  rw [this, mul_assoc]

/-- **Proposition 1 (flat-prior limit)**: as `s² → ∞`, `T_eff → √(1 + π τ² / 8)`. -/
theorem prop1_flat_limit (t2 : ℝ) :
    Filter.Tendsto (fun s2 => Teff s2 t2) Filter.atTop (nhds (kfac t2)) := by
  -- A = s²/(s²+τ²) → 1
  have hA : Filter.Tendsto (fun s2 => Ashr s2 t2) Filter.atTop (nhds 1) := by
    have h1 : Filter.Tendsto (fun s2 : ℝ => t2 / s2) Filter.atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop Filter.tendsto_id
    have h2 : Filter.Tendsto (fun s2 : ℝ => 1 / (1 + t2 / s2)) Filter.atTop (nhds (1 / (1 + 0))) :=
      tendsto_const_nhds.div (tendsto_const_nhds.add h1) (by norm_num)
    simp only [add_zero, div_one] at h2
    apply h2.congr'
    filter_upwards [Filter.eventually_gt_atTop 0] with s2 hs2
    unfold Ashr
    field_simp
  have hk : Filter.Tendsto (fun s2 => kfac (t2 * Ashr s2 t2)) Filter.atTop (nhds (kfac t2)) := by
    have := (kfac_continuous.tendsto (t2 * 1)).comp (tendsto_const_nhds.mul hA)
    rw [mul_one] at this
    exact this
  have := hk.div hA one_ne_zero
  rw [div_one] at this
  exact this

end TemperatureProofs
