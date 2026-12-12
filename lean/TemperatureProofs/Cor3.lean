/-
Corollary 3 of the paper, Section 4 (`cor:est`): for fixed `V = Var(θ̂)`, the fitted temperature
`T_eff(τ²) = √(1 + (π/8) τ² A) / A`, `A = (V - τ²)/V`, is strictly increasing on `τ² ∈ (0, V)`;
if `T_eff > 1`, the equation `T_eff(τ²) = T` has a unique solution in `(0, V)`, and if `T ≤ 1` it has none.
(This is Eq. (4) of Proposition 1 with `s² = V - τ²` substituted; see `Tcor_eq_prop1`.)
-/
import TemperatureProofs.Defs

namespace TemperatureProofs

/-- The shrinkage factor `A = (V - t)/V` (with `t = τ²`). -/
noncomputable def Acor (V t : ℝ) : ℝ := (V - t) / V

/-- The fitted temperature of Corollary 3, `T_eff = √(1 + c t A) / A`. -/
noncomputable def Tcor (V t : ℝ) : ℝ := Real.sqrt (1 + cP * t * Acor V t) / Acor V t

lemma Acor_pos {V t : ℝ} (hV : 0 < V) (ht : t < V) : 0 < Acor V t := by
  unfold Acor; exact div_pos (by linarith) hV

lemma Acor_le_one {V t : ℝ} (hV : 0 < V) (ht : 0 ≤ t) : Acor V t ≤ 1 := by
  unfold Acor; rw [div_le_one hV]; linarith

lemma Tcor_zero {V : ℝ} (hV : 0 < V) : Tcor V 0 = 1 := by
  unfold Tcor Acor; simp [hV.ne']

lemma Tcor_nonneg {V t : ℝ} (hV : 0 < V) (ht : t < V) : 0 ≤ Tcor V t := by
  unfold Tcor; exact div_nonneg (Real.sqrt_nonneg _) (Acor_pos hV ht).le

/-- `T_eff² = 1/A² + c t / A`。 -/
lemma Tcor_sq {V t : ℝ} (hV : 0 < V) (ht0 : 0 ≤ t) (ht : t < V) :
    Tcor V t ^ 2 = 1 / Acor V t ^ 2 + cP * t / Acor V t := by
  have hA := Acor_pos hV ht
  have hnn : 0 ≤ 1 + cP * t * Acor V t := by have := cP_pos; positivity
  unfold Tcor
  rw [div_pow, Real.sq_sqrt hnn]
  field_simp

/-- `T_eff > 1` on `(0, V)`. -/
lemma one_lt_Tcor {V t : ℝ} (hV : 0 < V) (ht0 : 0 < t) (ht : t < V) : 1 < Tcor V t := by
  have hA := Acor_pos hV ht
  have hA1 : Acor V t < 1 := by unfold Acor; rw [div_lt_one hV]; linarith
  have hsq := Tcor_sq hV ht0.le ht
  have h1 : 1 < 1 / Acor V t ^ 2 := by
    rw [lt_div_iff₀ (by positivity)]; nlinarith
  have h2 : 0 < cP * t / Acor V t := by have := cP_pos; positivity
  have hT := Tcor_nonneg hV ht
  nlinarith

/-- Monotonicity in Corollary 3: `T_eff` is strictly increasing on `[0, V)`. -/
lemma Tcor_strictMonoOn {V : ℝ} (hV : 0 < V) : StrictMonoOn (Tcor V) (Set.Ico 0 V) := by
  intro t ht w hw htw
  obtain ⟨ht0, htV⟩ := ht
  obtain ⟨hw0, hwV⟩ := hw
  have hAt := Acor_pos hV htV
  have hAw := Acor_pos hV hwV
  have hAlt : Acor V w < Acor V t := by
    unfold Acor; exact div_lt_div_of_pos_right (by linarith) hV
  have h1 : 1 / Acor V t ^ 2 < 1 / Acor V w ^ 2 := by
    apply one_div_lt_one_div_of_lt (by positivity); nlinarith
  have h2 : cP * t / Acor V t < cP * w / Acor V w := by
    have hc := cP_pos
    rw [div_lt_div_iff₀ hAt hAw]
    have k1 : t * Acor V w ≤ t * Acor V t := mul_le_mul_of_nonneg_left hAlt.le ht0
    have k2 : t * Acor V t < w * Acor V t := mul_lt_mul_of_pos_right htw hAt
    have key := mul_lt_mul_of_pos_left (lt_of_le_of_lt k1 k2) hc
    linarith
  have hsq : Tcor V t ^ 2 < Tcor V w ^ 2 := by
    rw [Tcor_sq hV ht0 htV, Tcor_sq hV hw0 hwV]; linarith
  exact lt_of_pow_lt_pow_left₀ 2 (Tcor_nonneg hV hwV) hsq

lemma Acor_continuous (V : ℝ) : Continuous (Acor V) :=
  (continuous_const.sub continuous_id).div_const V

lemma Tcor_continuousOn {V : ℝ} (hV : 0 < V) : ContinuousOn (Tcor V) (Set.Ico 0 V) := by
  have hA := Acor_continuous V
  have hnum : Continuous (fun t => Real.sqrt (1 + cP * t * Acor V t)) :=
    Real.continuous_sqrt.comp (continuous_const.add ((continuous_const.mul continuous_id).mul hA))
  exact hnum.continuousOn.div hA.continuousOn (fun t ht => (Acor_pos hV ht.2).ne')

/-- `1/A ≤ T_eff` (used as an upper bound in the existence proof). -/
lemma inv_Acor_le_Tcor {V t : ℝ} (hV : 0 < V) (ht0 : 0 ≤ t) (ht : t < V) :
    1 / Acor V t ≤ Tcor V t := by
  have hA := Acor_pos hV ht
  unfold Tcor
  apply div_le_div_of_nonneg_right _ hA.le
  have h : (1 : ℝ) ≤ 1 + cP * t * Acor V t := by
    have := mul_nonneg (mul_nonneg cP_pos.le ht0) hA.le; linarith
  simpa using Real.sqrt_le_sqrt h

/-- **Corollary 3 (existence and uniqueness)**: if `T > 1`, `T_eff(t) = T` has a unique solution in `(0, V)`. -/
theorem cor3_existsUnique {V T : ℝ} (hV : 0 < V) (hT : 1 < T) :
    ∃! t, t ∈ Set.Ioo 0 V ∧ Tcor V t = T := by
  -- at t₀ = V (1 - 1/T) we have 1/A = T, hence T_eff ≥ T
  set t₀ := V * (1 - 1 / T) with ht₀
  have hT0 : 0 < T := by linarith
  have ht₀pos : 0 < t₀ := by
    rw [ht₀]; apply mul_pos hV; rw [sub_pos, div_lt_one hT0]; exact hT
  have ht₀V : t₀ < V := by
    rw [ht₀]; have : 0 < 1 / T := by positivity
    nlinarith
  have hA₀ : Acor V t₀ = 1 / T := by
    unfold Acor; rw [ht₀]; field_simp; ring
  have hge : T ≤ Tcor V t₀ := by
    have := inv_Acor_le_Tcor hV ht₀pos.le ht₀V
    rwa [hA₀, one_div_one_div] at this
  -- intermediate value theorem on [0, t₀]
  have hcont : ContinuousOn (Tcor V) (Set.Icc 0 t₀) :=
    (Tcor_continuousOn hV).mono (fun x hx => ⟨hx.1, lt_of_le_of_lt hx.2 ht₀V⟩)
  have hmem : T ∈ Set.Icc (Tcor V 0) (Tcor V t₀) := by
    rw [Tcor_zero hV]; exact ⟨hT.le, hge⟩
  obtain ⟨t, htI, hteq⟩ := intermediate_value_Icc ht₀pos.le hcont hmem
  have ht0 : 0 < t := by
    rcases eq_or_lt_of_le htI.1 with h | h
    · rw [← h, Tcor_zero hV] at hteq; linarith
    · exact h
  refine ⟨t, ⟨⟨ht0, lt_of_le_of_lt htI.2 ht₀V⟩, hteq⟩, ?_⟩
  rintro w ⟨⟨hw0, hwV⟩, hweq⟩
  exact (Tcor_strictMonoOn hV).injOn ⟨hw0.le, hwV⟩ ⟨ht0.le, lt_of_le_of_lt htI.2 ht₀V⟩
    (by rw [hweq, hteq])

/-- **Corollary 3 (no solution)**: if `T ≤ 1`, there is no solution in `(0, V)`. -/
theorem cor3_no_solution {V T : ℝ} (hV : 0 < V) (hT : T ≤ 1) :
    ¬ ∃ t ∈ Set.Ioo 0 V, Tcor V t = T := by
  rintro ⟨t, ⟨ht0, htV⟩, hteq⟩
  have := one_lt_Tcor hV ht0 htV
  linarith

end TemperatureProofs
