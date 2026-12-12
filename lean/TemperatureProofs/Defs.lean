/-
Formalization of the temperature paper ("What Does a Fitted Temperature Measure?", v3.4): common definitions.

Correspondence with the paper
* `kfac u` is the probit-approximation factor `√(1 + π u / 8)` (the paper's `√(1+πv²/8)`).
* We write `c = π/8` as `cP`.
-/
import Mathlib

namespace TemperatureProofs

/-- The probit-approximation coefficient `π/8`. -/
noncomputable def cP : ℝ := Real.pi / 8

lemma cP_pos : 0 < cP := by unfold cP; positivity

lemma cP_lt_one : cP < 1 := by
  unfold cP; have := Real.pi_lt_four; linarith

/-- The probit-approximation factor `√(1 + (π/8) u)`. -/
noncomputable def kfac (u : ℝ) : ℝ := Real.sqrt (1 + cP * u)

lemma one_add_cP_mul_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ 1 + cP * u := by
  have := cP_pos; positivity

lemma kfac_sq {u : ℝ} (hu : 0 ≤ u) : kfac u ^ 2 = 1 + cP * u := by
  unfold kfac; rw [Real.sq_sqrt (one_add_cP_mul_nonneg hu)]

lemma one_le_kfac {u : ℝ} (hu : 0 ≤ u) : 1 ≤ kfac u := by
  unfold kfac
  have h : (1 : ℝ) ≤ 1 + cP * u := by have := mul_nonneg cP_pos.le hu; linarith
  simpa using Real.sqrt_le_sqrt h

lemma kfac_pos {u : ℝ} (hu : 0 ≤ u) : 0 < kfac u := lt_of_lt_of_le one_pos (one_le_kfac hu)

lemma one_lt_kfac {u : ℝ} (hu : 0 < u) : 1 < kfac u := by
  unfold kfac
  have h : (1 : ℝ) < 1 + cP * u := by have := mul_pos cP_pos hu; linarith
  simpa using Real.sqrt_lt_sqrt (by norm_num) h

lemma kfac_zero : kfac 0 = 1 := by simp [kfac]

lemma kfac_strictMonoOn : StrictMonoOn kfac (Set.Ici 0) := by
  intro x hx y _ hxy
  unfold kfac
  exact Real.sqrt_lt_sqrt (one_add_cP_mul_nonneg hx)
    (by have := mul_lt_mul_of_pos_left hxy cP_pos; linarith)

/-- `kfac u - kfac w = c (u - w) / (kfac u + kfac w)` (the difference with the square roots rationalized). -/
lemma kfac_sub {u w : ℝ} (hu : 0 ≤ u) (hw : 0 ≤ w) :
    kfac u - kfac w = cP * (u - w) / (kfac u + kfac w) := by
  have hpos : 0 < kfac u + kfac w := by linarith [kfac_pos hu, kfac_pos hw]
  rw [eq_div_iff hpos.ne']
  have h1 := kfac_sq hu; have h2 := kfac_sq hw
  have : (kfac u - kfac w) * (kfac u + kfac w) = kfac u ^ 2 - kfac w ^ 2 := by ring
  rw [this, h1, h2]; ring

/-- `kfac u ≤ 1 + c u / 2`。 -/
lemma kfac_le {u : ℝ} (hu : 0 ≤ u) : kfac u ≤ 1 + cP * u / 2 := by
  have hc := cP_pos
  have hcu : 0 ≤ cP * u := mul_nonneg hc.le hu
  calc kfac u = Real.sqrt (1 + cP * u) := rfl
    _ ≤ Real.sqrt ((1 + cP * u / 2) ^ 2) :=
        Real.sqrt_le_sqrt (by nlinarith [sq_nonneg (cP * u)])
    _ = 1 + cP * u / 2 := Real.sqrt_sq (by positivity)

lemma kfac_continuous : Continuous kfac := by
  unfold kfac; fun_prop

/-- `kfac` is concave on `[0, ∞)`. -/
lemma kfac_concaveOn : ConcaveOn ℝ (Set.Ici 0) kfac := by
  refine ⟨convex_Ici 0, ?_⟩
  intro x hx y hy p q hp hq hpq
  have hsq := Real.strictConcaveOn_sqrt.concaveOn
  have hx' : (1 + cP * x) ∈ Set.Ici (0 : ℝ) := one_add_cP_mul_nonneg hx
  have hy' : (1 + cP * y) ∈ Set.Ici (0 : ℝ) := one_add_cP_mul_nonneg hy
  have key := hsq.2 hx' hy' hp hq hpq
  simp only [smul_eq_mul] at key ⊢
  unfold kfac
  have : 1 + cP * (p * x + q * y) = p * (1 + cP * x) + q * (1 + cP * y) := by
    have : p + q = 1 := hpq
    linear_combination (-(1 : ℝ)) * this
  rw [this]; exact key

end TemperatureProofs
