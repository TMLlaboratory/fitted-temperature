/-
Formalization of Proposition 5 (identified set, `prop:bounds`) in Section 7.3 of the paper.

Taken as premises (relations derived from (R1)–(R3) of the paper; the probabilistic part is not formalized):
* under `θ̂ = α θ* + δ + ε`, `V = α² s² + τ²` (the decomposition of `Var(θ̂)`)
* the reverse-regression slope `β = α s² / V` and the posterior variance `v² = s² τ² / V`
* the Platt slope from the probit approximation, `a = β / √(1 + (π/8) v²)`

The identified set is the curve parametrized by `u = v² ≥ 0` (Eq. (8) of the paper):
`β(u) = a √(1 + c u)`, `s²(u) = u + β² V`, `α(u) = β V / s²`, `τ²(u) = V u / s²`.
-/
import TemperatureProofs.Cor3

namespace TemperatureProofs

variable (V a : ℝ)

/-- `β(u) = a √(1 + c u)` of Eq. (8). -/
noncomputable def betaC (u : ℝ) : ℝ := a * kfac u
/-- `s²(u) = u + β(u)² V` of Eq. (8). -/
noncomputable def s2C (u : ℝ) : ℝ := u + betaC a u ^ 2 * V
/-- `α(u) = β(u) V / s²(u)` of Eq. (8). -/
noncomputable def alphaC (u : ℝ) : ℝ := betaC a u * V / s2C V a u
/-- `τ²(u) = V u / s²(u)` of Eq. (8). -/
noncomputable def tau2C (u : ℝ) : ℝ := V * u / s2C V a u
/-- The logit-error variance `τ²_oracle = (1 - α)² s² + τ²` (Eq. (7)) evaluated on the curve. -/
noncomputable def oracleC (u : ℝ) : ℝ := (1 - alphaC V a u) ^ 2 * s2C V a u + tau2C V a u

variable {V a}

section basic
variable (hV : 0 < V) (ha : 0 < a)
include hV ha

lemma betaC_pos {u : ℝ} (hu : 0 ≤ u) : 0 < betaC a u := mul_pos ha (kfac_pos hu)

lemma s2C_pos {u : ℝ} (hu : 0 ≤ u) : 0 < s2C V a u := by
  unfold s2C; have := betaC_pos hV ha hu; positivity

lemma alphaC_pos {u : ℝ} (hu : 0 ≤ u) : 0 < alphaC V a u := by
  unfold alphaC; have := betaC_pos hV ha hu; have := s2C_pos hV ha hu; positivity

/-- `τ²_oracle = V (1 - β)² + u` (the formula in Proposition 5 (ii) of the paper). -/
lemma oracleC_eq {u : ℝ} (hu : 0 ≤ u) :
    oracleC V a u = V * (1 - betaC a u) ^ 2 + u := by
  have hs := s2C_pos hV ha hu
  unfold oracleC alphaC tau2C
  field_simp
  unfold s2C
  ring

/-- `τ²_oracle` written with `kfac`: `(V + V a²) + (V a² c + 1) u - 2 V a kfac u`. -/
lemma oracleC_eq' {u : ℝ} (hu : 0 ≤ u) :
    oracleC V a u = (V + V * a ^ 2) + (V * a ^ 2 * cP + 1) * u - 2 * V * a * kfac u := by
  rw [oracleC_eq hV ha hu]; unfold betaC
  have := kfac_sq hu
  linear_combination (V * a ^ 2) * this

end basic

/-! ### The curve is exactly the set of configurations consistent with the observables (both directions) -/

/-- **Proposition 5 (converse direction)**: every point on the curve reproduces the observables `(V, a)`:
`α² s² + τ² = V`, the curve parameter equals the posterior variance `s² τ² / V`, and
the Platt slope `β / √(1 + c v²)` equals `a`. -/
theorem idset_consistent {u : ℝ} (hV : 0 < V) (ha : 0 < a) (hu : 0 ≤ u) :
    alphaC V a u ^ 2 * s2C V a u + tau2C V a u = V ∧
    s2C V a u * tau2C V a u / V = u ∧
    alphaC V a u * s2C V a u / V = betaC a u ∧
    (alphaC V a u * s2C V a u / V) / kfac (s2C V a u * tau2C V a u / V) = a := by
  have hs := s2C_pos hV ha hu
  have hk := kfac_pos hu
  have h1 : alphaC V a u ^ 2 * s2C V a u + tau2C V a u = V := by
    unfold alphaC tau2C; field_simp; unfold s2C; ring
  have h2 : s2C V a u * tau2C V a u / V = u := by
    unfold tau2C; field_simp
  have h3 : alphaC V a u * s2C V a u / V = betaC a u := by
    unfold alphaC; field_simp
  refine ⟨h1, h2, h3, ?_⟩
  rw [h2, h3]; unfold betaC; field_simp

/-- **Proposition 5 (forward direction)**: a configuration `(α, s², τ²)` consistent with the observables `(V, a)`
(`V = α² s² + τ²`, `a = (α s² / V) / √(1 + c s² τ² / V)`) is the point of the curve at `u = s² τ² / V`. -/
theorem idset_complete {α s2 t2 : ℝ} (hV : 0 < V) (hs : 0 < s2) (ht : 0 ≤ t2)
    (hVdef : V = α ^ 2 * s2 + t2) (hadef : a = (α * s2 / V) / kfac (s2 * t2 / V)) :
    let u := s2 * t2 / V
    betaC a u = α * s2 / V ∧ s2C V a u = s2 ∧ alphaC V a u = α ∧ tau2C V a u = t2 := by
  intro u
  have hu : 0 ≤ u := by positivity
  have hk := kfac_pos hu
  have hb : betaC a u = α * s2 / V := by
    unfold betaC; rw [hadef]; simp only [u]; field_simp
    exact mul_div_cancel_right₀ α hk.ne'
  have hs2 : s2C V a u = s2 := by
    unfold s2C; rw [hb]; simp only [u]
    field_simp
    rw [hVdef]; ring
  refine ⟨hb, hs2, ?_, ?_⟩
  · unfold alphaC; rw [hb, hs2]; field_simp
  · unfold tau2C; rw [hs2]; simp only [u]; field_simp

/-! ### (i) `α` is strictly decreasing in `v²`, with range `(0, 1/a]` -/

section part_i
variable (hV : 0 < V) (ha : 0 < a)
include hV ha

lemma alphaC_zero : alphaC V a 0 = 1 / a := by
  unfold alphaC s2C betaC; rw [kfac_zero]; field_simp; ring

omit hV ha in
lemma tau2C_zero : tau2C V a 0 = 0 := by unfold tau2C; simp

/-- `1/α = β + u / (β V)`。 -/
lemma inv_alphaC {u : ℝ} (hu : 0 ≤ u) :
    1 / alphaC V a u = betaC a u + u / (betaC a u * V) := by
  have hb := betaC_pos hV ha hu
  unfold alphaC s2C; field_simp; ring

omit hV ha in
/-- `u / kfac u` is strictly increasing on `[0, ∞)`. -/
lemma div_kfac_strictMonoOn : StrictMonoOn (fun u => u / kfac u) (Set.Ici 0) := by
  intro u hu w hw huw
  have hu0 : 0 ≤ u := hu
  have hw0 : 0 ≤ w := hw
  have hku := kfac_pos hu0; have hkw := kfac_pos hw0
  simp only
  rw [div_lt_div_iff₀ hku hkw]
  -- compare u kfac w < w kfac u via squares
  have hsq : (u * kfac w) ^ 2 < (w * kfac u) ^ 2 := by
    rw [mul_pow, mul_pow, kfac_sq hu0, kfac_sq hw0]
    have hc := cP_pos
    nlinarith [mul_pos (mul_pos hc (show 0 < w by linarith)) (show 0 < w - u by linarith),
      mul_nonneg (mul_nonneg hc.le hu0) hw0]
  have hrhs : 0 ≤ w * kfac u := by positivity
  exact lt_of_pow_lt_pow_left₀ 2 hrhs hsq

/-- **Proposition 5 (i) (monotonicity)**: `α` is strictly decreasing in `v² = u`. -/
theorem alphaC_strictAntiOn : StrictAntiOn (alphaC V a) (Set.Ici 0) := by
  intro u hu w hw huw
  have hu0 : 0 ≤ u := hu
  have hw0 : 0 ≤ w := hw
  have hau := alphaC_pos hV ha hu0
  have haw := alphaC_pos hV ha hw0
  -- show that 1/α is strictly increasing
  have hbuw : betaC a u < betaC a w := by
    unfold betaC; exact mul_lt_mul_of_pos_left (kfac_strictMonoOn hu hw huw) ha
  have hdiv : u / (betaC a u * V) < w / (betaC a w * V) := by
    have h := div_kfac_strictMonoOn hu hw huw
    simp only at h
    unfold betaC
    have hku := kfac_pos hu0; have hkw := kfac_pos hw0
    rw [show u / (a * kfac u * V) = (u / kfac u) / (a * V) by field_simp,
        show w / (a * kfac w * V) = (w / kfac w) / (a * V) by field_simp]
    exact div_lt_div_of_pos_right h (by positivity)
  have hinv : 1 / alphaC V a u < 1 / alphaC V a w := by
    rw [inv_alphaC hV ha hu0, inv_alphaC hV ha hw0]; linarith
  rwa [one_div_lt_one_div hau haw] at hinv

/-- **Proposition 5 (i) (upper bound)**: on the curve, `α ≤ 1/a = T_eff`. -/
theorem alphaC_le_inv_a {u : ℝ} (hu : 0 ≤ u) : alphaC V a u ≤ 1 / a := by
  rw [← alphaC_zero hV ha]
  rcases eq_or_lt_of_le hu with h | h
  · rw [h]
  · exact ((alphaC_strictAntiOn hV ha) (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 hu) h).le

lemma alphaC_continuousOn : ContinuousOn (alphaC V a) (Set.Ici 0) := by
  unfold alphaC s2C betaC
  apply ContinuousOn.div
  · exact (continuous_const.mul kfac_continuous).mul continuous_const |>.continuousOn
  · exact (continuous_id.add ((continuous_const.mul kfac_continuous).pow 2 |>.mul
      continuous_const)).continuousOn
  · intro u hu
    have := s2C_pos hV ha (u := u) hu
    unfold s2C betaC at this; exact this.ne'

/-- An explicit `u` with `α(u) < x` (`u = V / x²`). -/
lemma alphaC_lt_of_large {x : ℝ} (hx : 0 < x) : alphaC V a (V / x ^ 2) < x := by
  set u := V / x ^ 2 with hudef
  have hu : 0 ≤ u := by positivity
  have hb := betaC_pos hV ha hu
  have hs := s2C_pos hV ha hu
  unfold alphaC
  rw [div_lt_iff₀ hs]
  unfold s2C
  -- x V β² - V β + x u > 0 (negative discriminant)
  have hxu : x * u = V / x := by rw [hudef]; field_simp
  have key : x * V * (betaC a u - 1 / (2 * x)) ^ 2 + 3 * V / (4 * x) > 0 := by positivity
  have : x * (u + betaC a u ^ 2 * V) - betaC a u * V
      = x * V * (betaC a u - 1 / (2 * x)) ^ 2 + 3 * V / (4 * x) := by
    rw [mul_add, hxu]; field_simp; ring
  linarith

/-- **Proposition 5 (i) (range)**: every value in `(0, 1/a]` occurs as `α` on the curve. -/
theorem alphaC_surjOn {x : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1 / a) :
    ∃ u, 0 ≤ u ∧ alphaC V a u = x := by
  set u₁ := V / x ^ 2
  have hu₁ : 0 ≤ u₁ := by positivity
  have hcont : ContinuousOn (alphaC V a) (Set.Icc 0 u₁) :=
    (alphaC_continuousOn hV ha).mono (fun y hy => Set.mem_Ici.2 hy.1)
  have hlt := alphaC_lt_of_large hV ha hx0
  have hmem : x ∈ Set.Icc (alphaC V a u₁) (alphaC V a 0) := by
    rw [alphaC_zero hV ha]; exact ⟨hlt.le, hx1⟩
  obtain ⟨u, hu, hux⟩ := intermediate_value_Icc' hu₁ hcont hmem
  exact ⟨u, hu.1, hux⟩

end part_i

/-! ### (ii) `τ²_oracle` is convex, has a lower bound `L`, and has no upper bound -/

section part_ii
variable (hV : 0 < V) (ha : 0 < a)
include hV ha

/-- **Proposition 5 (ii) (convexity)**: `τ²_oracle` is convex in `v² = u`. -/
theorem oracleC_convexOn : ConvexOn ℝ (Set.Ici 0) (oracleC V a) := by
  have hlin : ConvexOn ℝ (Set.Ici 0)
      (fun u : ℝ => (V + V * a ^ 2) + (V * a ^ 2 * cP + 1) * u) :=
    (convexOn_const _ (convex_Ici 0)).add
      ((LinearMap.mulLeft ℝ (V * a ^ 2 * cP + 1)).convexOn (convex_Ici 0))
  have hk : ConvexOn ℝ (Set.Ici 0) (fun u => -(2 * V * a * kfac u)) := by
    have h := (kfac_concaveOn.smul (show (0 : ℝ) ≤ 2 * V * a by positivity)).neg
    exact h.congr (fun u _ => by simp [smul_eq_mul])
  have hsum := hlin.add hk
  refine hsum.congr ?_
  intro u hu
  simp only [Pi.add_apply]
  rw [oracleC_eq' hV ha hu]; ring

lemma oracleC_zero : oracleC V a 0 = V * (1 - a) ^ 2 := by
  rw [oracleC_eq hV ha le_rfl]; unfold betaC; rw [kfac_zero]; ring

/-- `f(u) - f(0) = (V a² c + 1) u - 2 V a (kfac u - 1)`。 -/
lemma oracleC_sub_zero {u : ℝ} (hu : 0 ≤ u) :
    oracleC V a u - oracleC V a 0 = (V * a ^ 2 * cP + 1) * u - 2 * V * a * (kfac u - 1) := by
  rw [oracleC_eq' hV ha hu, oracleC_eq' hV ha le_rfl, kfac_zero]; ring

/-- **Proposition 5 (ii) (condition for the lower bound at the endpoint)**:
the minimum of `τ²_oracle` is at `v² = 0` (so that `L = V (1 - a)²`)
if and only if `π V a (1 - a) / 8 ≤ 1`. -/
theorem oracleC_min_at_zero_iff :
    (∀ u, 0 ≤ u → oracleC V a 0 ≤ oracleC V a u) ↔ cP * V * a * (1 - a) ≤ 1 := by
  have hc := cP_pos
  constructor
  · intro hmin
    by_contra hcon
    push_neg at hcon
    set D := cP * V * a * (1 - a) - 1 with hD
    have hDpos : 0 < D := by rw [hD]; linarith
    set E := V * a ^ 2 * cP + 1 with hE
    have hEpos : 0 < E := by rw [hE]; positivity
    set u := 2 * D / (E * cP) with hu
    have hu0 : 0 < u := by rw [hu]; positivity
    have hk1 := kfac_le hu0.le
    have hkpos := kfac_pos hu0.le
    have hdiff := oracleC_sub_zero hV ha hu0.le
    have hm := hmin u hu0.le
    -- kfac u - 1 = c u / (kfac u + 1) ≥ c u / (2 + c u / 2)
    have hsub : kfac u - 1 = cP * u / (kfac u + 1) := by
      have := kfac_sub hu0.le (le_refl 0); rw [kfac_zero] at this; simpa using this
    have hkp1 : 0 < kfac u + 1 := by linarith
    have hlow : cP * u / (2 + cP * u / 2) ≤ kfac u - 1 := by
      rw [hsub]; apply div_le_div_of_nonneg_left (by positivity) hkp1; linarith
    -- (E) show u - 2 V a (kfac u - 1) < 0 for a contradiction
    have hneg : E * u - 2 * V * a * (cP * u / (2 + cP * u / 2)) < 0 := by
      have h2 : 0 < 2 + cP * u / 2 := by positivity
      rw [show E * u - 2 * V * a * (cP * u / (2 + cP * u / 2))
          = u * (E * (2 + cP * u / 2) - 2 * V * a * cP) / (2 + cP * u / 2) by
            field_simp]
      apply div_neg_of_neg_of_pos _ h2
      apply mul_neg_of_pos_of_neg hu0
      have hEu : E * (cP * u / 2) = D := by rw [hu]; field_simp
      have : E * 2 - 2 * V * a * cP = -2 * D := by rw [hE, hD]; ring
      nlinarith
    have : oracleC V a u - oracleC V a 0 < 0 := by
      rw [hdiff]
      have hVa : 0 ≤ 2 * V * a := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hlow hVa]
    linarith
  · intro hcond u hu
    have hdiff := oracleC_sub_zero hV ha hu
    have hk := kfac_le hu
    have hVa : 0 ≤ 2 * V * a := by positivity
    have : (V * a ^ 2 * cP + 1) * u - 2 * V * a * (kfac u - 1)
        ≥ u * (1 - cP * V * a * (1 - a)) := by
      nlinarith [mul_le_mul_of_nonneg_left (show kfac u - 1 ≤ cP * u / 2 by linarith) hVa]
    have : 0 ≤ u * (1 - cP * V * a * (1 - a)) := mul_nonneg hu (by linarith)
    linarith

/-- **Proposition 5 (ii) (lower bound)**: `τ²_oracle` is bounded below on the curve (the lower bound `L` of a convex function).
Here we show that it is nonnegative. -/
lemma oracleC_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ oracleC V a u := by
  rw [oracleC_eq hV ha hu]; positivity

lemma oracleC_continuousOn : ContinuousOn (oracleC V a) (Set.Ici 0) := by
  have hf : Continuous (fun u : ℝ =>
      (V + V * a ^ 2) + (V * a ^ 2 * cP + 1) * u - 2 * V * a * kfac u) := by
    have := kfac_continuous; fun_prop
  exact hf.continuousOn.congr (fun u hu => oracleC_eq' hV ha hu)

/-- **Proposition 5 (ii) (the lower bound `L` is attained as a minimum)**:
`L(V, a) = min_{v² ≥ 0} τ²_oracle` exists. -/
theorem oracleC_exists_min : ∃ u₀, 0 ≤ u₀ ∧ ∀ u, 0 ≤ u → oracleC V a u₀ ≤ oracleC V a u := by
  set M := oracleC V a 0 + 1
  have hM : 0 ≤ M := by have := oracleC_nonneg hV ha (le_refl 0); linarith
  have hcont : ContinuousOn (oracleC V a) (Set.Icc 0 M) :=
    (oracleC_continuousOn hV ha).mono (fun x hx => Set.mem_Ici.2 hx.1)
  obtain ⟨u₀, hu₀, hmin⟩ :=
    (isCompact_Icc).exists_isMinOn (Set.nonempty_Icc.2 hM) hcont
  refine ⟨u₀, hu₀.1, fun u hu => ?_⟩
  by_cases huM : u ≤ M
  · exact hmin ⟨hu, huM⟩
  · push_neg at huM
    have h0 : oracleC V a u₀ ≤ oracleC V a 0 := hmin ⟨le_refl 0, hM⟩
    have hge : u ≤ oracleC V a u := by
      rw [oracleC_eq hV ha hu]
      have : 0 ≤ V * (1 - betaC a u) ^ 2 := by positivity
      linarith
    linarith

/-- **Proposition 5 (ii) (no upper bound)**. -/
theorem oracleC_unbounded (M : ℝ) : ∃ u, 0 ≤ u ∧ M < oracleC V a u := by
  refine ⟨max M 0 + 1, by positivity, ?_⟩
  rw [oracleC_eq hV ha (by positivity)]
  have : 0 ≤ V * (1 - betaC a (max M 0 + 1)) ^ 2 := by positivity
  have := le_max_left M 0
  linarith

end part_ii

/-! ### (iii) The point `α = 1` and the estimator of Corollary 3 -/

section part_iii
variable (hV : 0 < V) (ha : 0 < a)
include hV ha

/-- If `α(u) = 1`, the shrinkage factor `A = (V - τ²)/V` equals `β`. -/
lemma Acor_eq_betaC_of_alpha_one {u : ℝ} (hu : 0 ≤ u) (h1 : alphaC V a u = 1) :
    Acor V (tau2C V a u) = betaC a u := by
  have hs := s2C_pos hV ha hu
  have hbs : betaC a u * V = s2C V a u := by
    unfold alphaC at h1; rw [div_eq_one_iff_eq hs.ne'] at h1; exact h1
  have hb := betaC_pos hV ha hu
  -- u = β V - β² V
  have hu' : u = betaC a u * V - betaC a u ^ 2 * V := by unfold s2C at hbs; linarith
  unfold Acor tau2C
  rw [← hbs]
  rw [show V * u / (betaC a u * V) = u / betaC a u by field_simp]
  rw [div_eq_iff hV.ne', sub_eq_iff_eq_add]
  have : u / betaC a u = V - betaC a u * V := by
    rw [div_eq_iff hb.ne']; linear_combination hu'
  rw [this]; ring

/-- **Proposition 5 (iii)**: at the point `u` with `α = 1` on the curve, `τ²(u)` satisfies the equation of Corollary 3
`T_eff(τ²) = 1/a` (that is, it is the value returned by the estimator `τ̂²`). -/
theorem tau2C_solves_cor3 {u : ℝ} (hu : 0 ≤ u) (h1 : alphaC V a u = 1) :
    Tcor V (tau2C V a u) = 1 / a := by
  have hA := Acor_eq_betaC_of_alpha_one hV ha hu h1
  have hb := betaC_pos hV ha hu
  have hs := s2C_pos hV ha hu
  have htA : tau2C V a u * Acor V (tau2C V a u) = u := by
    rw [hA]; unfold tau2C
    have hbs : betaC a u * V = s2C V a u := by
      unfold alphaC at h1; rwa [div_eq_one_iff_eq hs.ne'] at h1
    rw [← hbs]; field_simp
  unfold Tcor
  rw [mul_assoc, htA, hA]
  unfold betaC
  have hk := kfac_pos hu
  unfold kfac at hk ⊢
  field_simp

omit hV ha in
/-- **Proposition 5 (iii)**: at the point `α = 1`, `τ²_oracle = τ²` (the scale-mismatch term vanishes). -/
lemma oracleC_eq_tau2C_of_alpha_one {u : ℝ} (h1 : alphaC V a u = 1) :
    oracleC V a u = tau2C V a u := by
  unfold oracleC; rw [h1]; ring

/-- **Proposition 5 (iii)**: the point `α = 1` lies on the curve if and only if `T_eff = 1/a ≥ 1`. -/
theorem exists_alpha_one_iff : (∃ u, 0 ≤ u ∧ alphaC V a u = 1) ↔ 1 ≤ 1 / a := by
  constructor
  · rintro ⟨u, hu, h1⟩
    have := alphaC_le_inv_a hV ha hu
    rwa [h1] at this
  · intro h; exact alphaC_surjOn hV ha one_pos h

/-- **Proposition 5 (iii)**: if `T_eff > 1` (`a < 1`), the estimator of Corollary 3 (the unique solution of the equation) equals
`τ²_oracle` at the point `α = 1` of the curve. -/
theorem estimator_eq_oracle_at_alpha_one (ha1 : a < 1) {u t : ℝ} (hu : 0 ≤ u)
    (h1 : alphaC V a u = 1) (ht : t ∈ Set.Ioo 0 V) (hteq : Tcor V t = 1 / a) :
    t = oracleC V a u := by
  rw [oracleC_eq_tau2C_of_alpha_one h1]
  have hT : 1 < 1 / a := by rw [lt_div_iff₀ ha]; linarith
  obtain ⟨t', _, huniq⟩ := cor3_existsUnique hV hT
  have hu0 : 0 < u := by
    rcases eq_or_lt_of_le hu with h | h
    · rw [← h, alphaC_zero hV ha] at h1; rw [h1] at hT; exact absurd hT (lt_irrefl 1)
    · exact h
  have hs := s2C_pos hV ha hu
  have htau_mem : tau2C V a u ∈ Set.Ioo 0 V := by
    refine ⟨by unfold tau2C; positivity, ?_⟩
    have hA := Acor_eq_betaC_of_alpha_one hV ha hu h1
    have hApos : 0 < Acor V (tau2C V a u) := by rw [hA]; exact betaC_pos hV ha hu
    unfold Acor at hApos; rw [div_pos_iff_of_pos_right hV] at hApos; linarith
  rw [huniq t ⟨ht, hteq⟩, huniq _ ⟨htau_mem, tau2C_solves_cor3 hV ha hu h1⟩]

end part_iii

/-! ### (iv) The sign of the bias -/

section part_iv
variable (hV : 0 < V) (ha : 0 < a)
include hV ha

/-- `f(u) - f(w) = (u - w) [ (V a² c + 1) - 2 V a c / (kfac u + kfac w) ]`。 -/
lemma oracleC_sub {u w : ℝ} (hu : 0 ≤ u) (hw : 0 ≤ w) :
    oracleC V a u - oracleC V a w
      = (u - w) * ((V * a ^ 2 * cP + 1) - 2 * V * a * cP / (kfac u + kfac w)) := by
  have hpos : 0 < kfac u + kfac w := by linarith [kfac_pos hu, kfac_pos hw]
  rw [oracleC_eq' hV ha hu, oracleC_eq' hV ha hw]
  have hk : kfac u - kfac w = cP * (u - w) / (kfac u + kfac w) := kfac_sub hu hw
  have : (V + V * a ^ 2) + (V * a ^ 2 * cP + 1) * u - 2 * V * a * kfac u
      - ((V + V * a ^ 2) + (V * a ^ 2 * cP + 1) * w - 2 * V * a * kfac w)
      = (V * a ^ 2 * cP + 1) * (u - w) - 2 * V * a * (kfac u - kfac w) := by ring
  rw [this, hk]
  ring

/-- The slope at the point `u₁` with `α = 1`: `(V a² c + 1) - V a c / kfac u₁ = 1 / kfac u₁²` (> 0). -/
lemma slope_at_alpha_one {u₁ : ℝ} (hu : 0 ≤ u₁) (h1 : alphaC V a u₁ = 1) :
    (V * a ^ 2 * cP + 1) - V * a * cP / kfac u₁ = 1 / kfac u₁ ^ 2 := by
  have hk := kfac_pos hu
  have hs := s2C_pos hV ha hu
  have hbs : betaC a u₁ * V = s2C V a u₁ := by
    unfold alphaC at h1; rwa [div_eq_one_iff_eq hs.ne'] at h1
  unfold s2C betaC at hbs
  have hksq := kfac_sq hu
  field_simp
  linear_combination (-cP) * hbs + hksq

/-- **Proposition 5 (iv) (underestimation)**: when `T_eff > 1`, at points of the curve with `α < 1`
the estimator `τ̂²` (the value at the point `α = 1`) is smaller than `τ²_oracle`. -/
theorem underestimate_of_alpha_lt_one {u₁ u : ℝ} (hu₁ : 0 ≤ u₁) (h1 : alphaC V a u₁ = 1)
    (hu : 0 ≤ u) (hlt : alphaC V a u < 1) : oracleC V a u₁ < oracleC V a u := by
  -- α is strictly decreasing, so u₁ < u
  have hu₁u : u₁ < u := by
    by_contra h; push_neg at h
    rcases eq_or_lt_of_le h with h' | h'
    · rw [h'] at hlt; linarith
    · have := (alphaC_strictAntiOn hV ha) (Set.mem_Ici.2 hu) (Set.mem_Ici.2 hu₁) h'; linarith
  have hsub := oracleC_sub hV ha hu hu₁
  have hk1 := kfac_pos hu₁
  have hku : kfac u₁ < kfac u := kfac_strictMonoOn (Set.mem_Ici.2 hu₁) (Set.mem_Ici.2 hu) hu₁u
  have hslope := slope_at_alpha_one hV ha hu₁ h1
  have hc := cP_pos
  -- the bracket is larger than the slope 1/kfac u₁²
  have hbr : 2 * V * a * cP / (kfac u + kfac u₁) < V * a * cP / kfac u₁ := by
    rw [div_lt_div_iff₀ (by linarith) hk1]
    have : 0 < V * a * cP := by positivity
    nlinarith
  have hpos : 0 < (V * a ^ 2 * cP + 1) - 2 * V * a * cP / (kfac u + kfac u₁) := by
    have : 0 < 1 / kfac u₁ ^ 2 := by positivity
    linarith
  have : 0 < oracleC V a u - oracleC V a u₁ := by
    rw [hsub]; exact mul_pos (by linarith) hpos
  linarith

/-- **Proposition 5 (iv) (sufficient condition for overestimation)**: if `π V a (1 - a) / 8 ≤ 1`,
the estimator is larger than `τ²_oracle` at every point of the curve with `α > 1`. -/
theorem overestimate_of_alpha_gt_one (hcond : cP * V * a * (1 - a) ≤ 1)
    {u₁ u : ℝ} (hu₁ : 0 ≤ u₁) (h1 : alphaC V a u₁ = 1)
    (hu : 0 ≤ u) (hgt : 1 < alphaC V a u) : oracleC V a u < oracleC V a u₁ := by
  have huu₁ : u < u₁ := by
    by_contra h; push_neg at h
    rcases eq_or_lt_of_le h with h' | h'
    · rw [← h'] at hgt; linarith
    · have := (alphaC_strictAntiOn hV ha) (Set.mem_Ici.2 hu₁) (Set.mem_Ici.2 hu) h'; linarith
  have hu₁pos : 0 < u₁ := lt_of_le_of_lt hu huu₁
  have hsub := oracleC_sub hV ha hu₁ hu
  have hk1 := one_lt_kfac hu₁pos
  have hk := one_le_kfac hu
  have hc := cP_pos
  have hsum : 2 < kfac u₁ + kfac u := by linarith
  have hbr : 2 * V * a * cP / (kfac u₁ + kfac u) < V * a * cP := by
    rw [div_lt_iff₀ (by linarith)]
    have : 0 < V * a * cP := by positivity
    nlinarith
  have hpos : 0 < (V * a ^ 2 * cP + 1) - 2 * V * a * cP / (kfac u₁ + kfac u) := by
    nlinarith
  have : 0 < oracleC V a u₁ - oracleC V a u := by
    rw [hsub]; exact mul_pos (by linarith) hpos
  linarith

/-- **Proposition 5 (iv) (overestimation when `α` is sufficiently close to one, regardless of the condition)**. -/
theorem overestimate_near_alpha_one {u₁ : ℝ} (hu₁ : 0 < u₁) (h1 : alphaC V a u₁ = 1) :
    ∃ ε > 0, ∀ u, 0 ≤ u → u₁ - ε < u → u < u₁ → oracleC V a u < oracleC V a u₁ := by
  have hk1 := kfac_pos hu₁.le
  have hslope := slope_at_alpha_one hV ha hu₁.le h1
  -- the bracket g(u) = E - 2 V a c / (kfac u + kfac u₁) is continuous at u₁, where it equals 1/kfac u₁² > 0
  set g : ℝ → ℝ := fun u => (V * a ^ 2 * cP + 1) - 2 * V * a * cP / (kfac u + kfac u₁)
  have hg1 : g u₁ = 1 / kfac u₁ ^ 2 := by
    simp only [g]; rw [← hslope]
    have : 2 * V * a * cP / (kfac u₁ + kfac u₁) = V * a * cP / kfac u₁ := by
      rw [div_eq_div_iff (add_pos hk1 hk1).ne' hk1.ne']; ring
    rw [this]
  have hgcont : ContinuousAt g u₁ := by
    simp only [g]
    apply ContinuousAt.sub continuousAt_const
    apply ContinuousAt.div continuousAt_const
    · exact (kfac_continuous.add continuous_const).continuousAt
    · exact (add_pos hk1 hk1).ne'
  have hgpos : 0 < g u₁ := by rw [hg1]; positivity
  have hev := hgcont.eventually (lt_mem_nhds hgpos)
  rw [Metric.eventually_nhds_iff] at hev
  obtain ⟨ε, hε, hball⟩ := hev
  refine ⟨ε, hε, fun u hu hlo hhi => ?_⟩
  have hdist : dist u u₁ < ε := by
    rw [Real.dist_eq, abs_sub_lt_iff]; constructor <;> linarith
  have hgu : 0 < g u := hball hdist
  have hsub := oracleC_sub hV ha hu₁.le hu
  have : 0 < oracleC V a u₁ - oracleC V a u := by
    rw [hsub]
    have : (V * a ^ 2 * cP + 1) - 2 * V * a * cP / (kfac u₁ + kfac u) = g u := by
      simp only [g]; rw [add_comm (kfac u₁)]
    rw [this]; exact mul_pos (by linarith) hgu
  linarith

end part_iv

end TemperatureProofs
