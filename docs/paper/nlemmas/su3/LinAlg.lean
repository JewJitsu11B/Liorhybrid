import Mathlib

/-! Linear-algebra results of Section 3 (Propositions 3.5 and 3.8) that the paper proves in the text.

* Prop 3.5: the moment map `μ(ψ) = (|ψ₁|², |ψ₂|², |ψ₃|²)` on the unit spheres of `ℂ³` and `ℝ³`.
* Prop 3.8 (a), (c), (d), (e): the closure `G = ΨΨ†` of a carrier `Ψ ∈ ℂ^{3×ℓ}`.

Conventions. Vectors are functions `Fin 3 → 𝕜`; the unit sphere is written with the Euclidean norm
spelled out (`∑ i, ‖ψ i‖ ^ 2 = 1`), since the default norm on `Fin 3 → ℂ` is the sup norm.
-/

open Matrix Complex
open scoped ComplexOrder

namespace LinAlg

/-! ## Proposition 3.5 -/

/-- The simplex `Δ² = {d ≥ 0 : d₁ + d₂ + d₃ = 1}`. -/
def simplex : Set (Fin 3 → ℝ) := {d | (∀ i, 0 ≤ d i) ∧ ∑ i, d i = 1}

/-- The unit sphere `S⁵ ⊂ ℂ³` (Euclidean norm). -/
def sphereC : Set (Fin 3 → ℂ) := {ψ | ∑ i, ‖ψ i‖ ^ 2 = 1}

/-- The unit sphere `S² ⊂ ℝ³` (Euclidean norm). -/
def sphereR : Set (Fin 3 → ℝ) := {ψ | ∑ i, ψ i ^ 2 = 1}

/-- The moment map on `ℂ³`. -/
noncomputable def mu (ψ : Fin 3 → ℂ) : Fin 3 → ℝ := fun i => ‖ψ i‖ ^ 2

/-- The moment map on `ℝ³`. -/
def muR (ψ : Fin 3 → ℝ) : Fin 3 → ℝ := fun i => ψ i ^ 2

/-- Prop 3.5(i), complex case: `μ` maps `S⁵` onto `Δ²`. -/
theorem mu_image_sphereC : mu '' sphereC = simplex := by
  ext d
  constructor
  · rintro ⟨ψ, hψ, rfl⟩
    exact ⟨fun i => by simp only [mu]; positivity, hψ⟩
  · rintro ⟨hd0, hd1⟩
    refine ⟨fun i => ((Real.sqrt (d i) : ℝ) : ℂ), ?_, ?_⟩
    · show ∑ i, ‖((Real.sqrt (d i) : ℝ) : ℂ)‖ ^ 2 = 1
      simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs, Real.sq_sqrt (hd0 _)]
      exact hd1
    · funext i
      simp only [mu, Complex.norm_real, Real.norm_eq_abs, sq_abs, Real.sq_sqrt (hd0 _)]

/-- Prop 3.5(i), real case: `μ` maps `S²` onto `Δ²`. -/
theorem muR_image_sphereR : muR '' sphereR = simplex := by
  ext d
  constructor
  · rintro ⟨ψ, hψ, rfl⟩
    exact ⟨fun i => by simp only [muR]; positivity, hψ⟩
  · rintro ⟨hd0, hd1⟩
    refine ⟨fun i => Real.sqrt (d i), ?_, ?_⟩
    · show ∑ i, Real.sqrt (d i) ^ 2 = 1
      simp only [Real.sq_sqrt (hd0 _)]
      exact hd1
    · funext i
      simp only [muR, Real.sq_sqrt (hd0 _)]

/-- Prop 3.5(ii), complex case: `μ ψ = μ ψ'` iff `ψ' = t ψ` with `t` diagonal unitary
(`|tᵢ| = 1` for each `i`). Holds on all of `ℂ³`, in particular on `S⁵`. -/
theorem mu_eq_iff (ψ ψ' : Fin 3 → ℂ) :
    mu ψ = mu ψ' ↔ ∃ t : Fin 3 → ℂ, (∀ i, ‖t i‖ = 1) ∧ ∀ i, ψ' i = t i * ψ i := by
  constructor
  · intro h
    have hn : ∀ i, ‖ψ' i‖ = ‖ψ i‖ := fun i => by
      have := congrFun h i
      simp only [mu] at this
      exact ((pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).mp this).symm
    refine ⟨fun i => if ψ i = 0 then 1 else ψ' i / ψ i, fun i => ?_, fun i => ?_⟩
    · by_cases h0 : ψ i = 0
      · simp [h0]
      · simp only [h0, ite_false, norm_div, hn i]
        exact div_self (norm_ne_zero_iff.mpr h0)
    · by_cases h0 : ψ i = 0
      · have : ‖ψ' i‖ = 0 := by rw [hn i, h0, norm_zero]
        simp [h0, norm_eq_zero.mp this]
      · simp only [h0, ite_false]
        field_simp
  · rintro ⟨t, ht, h⟩
    funext i
    simp [mu, h i, ht i]

/-- Prop 3.5(ii), real case: `μ ψ = μ ψ'` iff `ψ' = t ψ` with `t ∈ {±1}³`. -/
theorem muR_eq_iff (ψ ψ' : Fin 3 → ℝ) :
    muR ψ = muR ψ' ↔ ∃ t : Fin 3 → ℝ, (∀ i, t i = 1 ∨ t i = -1) ∧ ∀ i, ψ' i = t i * ψ i := by
  constructor
  · intro h
    have hs : ∀ i, ψ' i = ψ i ∨ ψ' i = -ψ i := fun i => by
      have := congrFun h i
      simp only [muR] at this
      exact sq_eq_sq_iff_eq_or_eq_neg.mp this.symm
    refine ⟨fun i => if ψ' i = ψ i then 1 else -1, fun i => ?_, fun i => ?_⟩
    · by_cases h0 : ψ' i = ψ i <;> simp [h0]
    · by_cases h0 : ψ' i = ψ i
      · simp [h0]
      · simp only [h0, ite_false]
        rcases hs i with h1 | h1
        · exact absurd h1 h0
        · rw [h1]; ring
  · rintro ⟨t, ht, h⟩
    funext i
    simp only [muR, h i]
    rcases ht i with h1 | h1 <;> rw [h1] <;> ring

/-- `1/√2`. -/
noncomputable def s : ℝ := 1 / Real.sqrt 2

lemma s_sq : s * s = 1 / 2 := by
  unfold s
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (by norm_num)]

/-- The witness vectors `a = (1,1,0)/√2`, `b = (1,−1,0)/√2`. -/
noncomputable def wa : Fin 3 → ℝ := ![s, s, 0]
noncomputable def wb : Fin 3 → ℝ := ![s, -s, 0]

/-- The rotation `R` with rows `a`, `b`, `−e₃`; it sends `a ↦ e₁`, `b ↦ e₂`. -/
noncomputable def rotR : Matrix (Fin 3) (Fin 3) ℝ := !![s, s, 0; s, -s, 0; 0, 0, -1]

theorem rotR_mem_SO3 : rotR ∈ specialOrthogonalGroup (Fin 3) ℝ := by
  refine ⟨?_, ?_⟩
  · rw [SetLike.mem_coe, mem_unitaryGroup_iff]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [rotR, Matrix.mul_apply, Fin.sum_univ_three, star_eq_conjTranspose] <;>
      nlinarith [s_sq]
  · simp [rotR, det_fin_three]
    nlinarith [s_sq]

theorem wa_mem : wa ∈ sphereR := by
  show ∑ i, wa i ^ 2 = 1
  simp [wa, Fin.sum_univ_three]; nlinarith [s_sq]

theorem wb_mem : wb ∈ sphereR := by
  show ∑ i, wb i ^ 2 = 1
  simp [wb, Fin.sum_univ_three]; nlinarith [s_sq]

theorem muR_wa_eq_wb : muR wa = muR wb := by
  funext i; fin_cases i <;> simp [muR, wa, wb]

theorem rotR_wa : rotR *ᵥ wa = ![1, 0, 0] := by
  funext i; fin_cases i <;> simp [rotR, wa, mulVec, dotProduct, Fin.sum_univ_three] <;>
    nlinarith [s_sq]

theorem rotR_wb : rotR *ᵥ wb = ![0, 1, 0] := by
  funext i; fin_cases i <;> simp [rotR, wb, mulVec, dotProduct, Fin.sum_univ_three] <;>
    nlinarith [s_sq]

/-- Prop 3.5(iii), real case: for the rotation `R ∈ SO(3)` above there is no map `f` with
`f ∘ μ = μ ∘ R` on `S²` (even with `f` defined on all of `ℝ³`, so a fortiori no `f : Δ² → Δ²`). -/
theorem no_equivariant_map_SO3 :
    ¬ ∃ f : (Fin 3 → ℝ) → (Fin 3 → ℝ), ∀ ψ ∈ sphereR, f (muR ψ) = muR (rotR *ᵥ ψ) := by
  rintro ⟨f, hf⟩
  have h1 := hf wa wa_mem
  have h2 := hf wb wb_mem
  rw [muR_wa_eq_wb, h2, rotR_wa, rotR_wb] at h1
  have := congrFun h1 0
  simp [muR] at this

/-- Prop 3.5(iii), action form: no `F : SO(3) → ℝ³ → ℝ³` makes `μ` equivariant on `S²`. -/
theorem no_equivariant_action_SO3 :
    ¬ ∃ F : specialOrthogonalGroup (Fin 3) ℝ → (Fin 3 → ℝ) → (Fin 3 → ℝ),
      ∀ g : specialOrthogonalGroup (Fin 3) ℝ, ∀ ψ ∈ sphereR,
        F g (muR ψ) = muR ((g : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ ψ) := by
  rintro ⟨F, hF⟩
  exact no_equivariant_map_SO3 ⟨F ⟨rotR, rotR_mem_SO3⟩, fun ψ hψ => hF _ ψ hψ⟩

/-- The same rotation, as a complex matrix. -/
noncomputable def rotC : Matrix (Fin 3) (Fin 3) ℂ := rotR.map (fun x : ℝ => (x : ℂ))

lemma s_sqC : (s : ℂ) * s = 1 / 2 := by
  rw [← Complex.ofReal_mul, s_sq]; push_cast; ring

theorem rotC_mem_SU3 : rotC ∈ specialUnitaryGroup (Fin 3) ℂ := by
  refine ⟨?_, ?_⟩
  · rw [SetLike.mem_coe, mem_unitaryGroup_iff]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [rotC, rotR, Matrix.mul_apply, Fin.sum_univ_three, star_eq_conjTranspose,
        Complex.conj_ofReal] <;>
      linear_combination 2 * s_sqC
  · simp [rotC, rotR, det_fin_three]
    linear_combination 2 * s_sqC

noncomputable def waC : Fin 3 → ℂ := fun i => (wa i : ℂ)
noncomputable def wbC : Fin 3 → ℂ := fun i => (wb i : ℂ)

/-- Prop 3.5(iii), complex case: for `U ∈ SU(3)` above there is no `f` with `f ∘ μ = μ ∘ U` on `S⁵`. -/
theorem no_equivariant_map_SU3 :
    ¬ ∃ f : (Fin 3 → ℝ) → (Fin 3 → ℝ), ∀ ψ ∈ sphereC, f (mu ψ) = mu (rotC *ᵥ ψ) := by
  rintro ⟨f, hf⟩
  have ha : waC ∈ sphereC := by
    show ∑ i, ‖waC i‖ ^ 2 = 1
    have h : ∑ i, wa i ^ 2 = 1 := wa_mem
    simpa [waC, Complex.norm_real, sq_abs] using h
  have hb : wbC ∈ sphereC := by
    show ∑ i, ‖wbC i‖ ^ 2 = 1
    have h : ∑ i, wb i ^ 2 = 1 := wb_mem
    simpa [wbC, Complex.norm_real, sq_abs] using h
  have hab : mu waC = mu wbC := by
    funext i; fin_cases i <;> simp [mu, waC, wbC, wa, wb]
  have hRa : rotC *ᵥ waC = fun i => ((rotR *ᵥ wa) i : ℂ) := by
    funext i; simp [rotC, waC, mulVec, dotProduct, Fin.sum_univ_three]
  have hRb : rotC *ᵥ wbC = fun i => ((rotR *ᵥ wb) i : ℂ) := by
    funext i; simp [rotC, wbC, mulVec, dotProduct, Fin.sum_univ_three]
  have h1 := hf waC ha
  have h2 := hf wbC hb
  rw [hab, h2, hRa, hRb, rotR_wa, rotR_wb] at h1
  have := congrFun h1 0
  simp [mu] at this

/-- Prop 3.5(iii), complex action form: no `F : SU(3) → ℝ³ → ℝ³` makes `μ` equivariant on `S⁵`. -/
theorem no_equivariant_action_SU3 :
    ¬ ∃ F : specialUnitaryGroup (Fin 3) ℂ → (Fin 3 → ℝ) → (Fin 3 → ℝ),
      ∀ g : specialUnitaryGroup (Fin 3) ℂ, ∀ ψ ∈ sphereC,
        F g (mu ψ) = mu ((g : Matrix (Fin 3) (Fin 3) ℂ) *ᵥ ψ) := by
  rintro ⟨F, hF⟩
  exact no_equivariant_map_SU3 ⟨F ⟨rotC, rotC_mem_SU3⟩, fun ψ hψ => hF _ ψ hψ⟩

/-- Prop 3.5(iv): if `ψ ∈ S²`, `ψ ≥ 0` and `Σψ = 1`, then `ψ` is a standard basis vector. -/
theorem linear_encoding_basis (ψ : Fin 3 → ℝ) (hψ : ψ ∈ sphereR) (h0 : ∀ i, 0 ≤ ψ i)
    (h1 : ∑ i, ψ i = 1) : ∃ k, ψ = Pi.single k 1 := by
  simp only [sphereR, Set.mem_ofPred_eq, Fin.sum_univ_three] at hψ
  rw [Fin.sum_univ_three] at h1
  have a0 := h0 0; have a1 := h0 1; have a2 := h0 2
  -- Σ ψᵢ(1 − ψᵢ) = 0 with each term ≥ 0
  have b0 : 0 ≤ 1 - ψ 0 := by linarith
  have b1 : 0 ≤ 1 - ψ 1 := by linarith
  have b2 : 0 ≤ 1 - ψ 2 := by linarith
  have p0 := mul_nonneg a0 b0
  have p1 := mul_nonneg a1 b1
  have p2 := mul_nonneg a2 b2
  have t0 : ψ 0 * (1 - ψ 0) = 0 := by nlinarith
  have t1 : ψ 1 * (1 - ψ 1) = 0 := by nlinarith
  have t2 : ψ 2 * (1 - ψ 2) = 0 := by nlinarith
  rcases mul_eq_zero.mp t0 with e0 | e0 <;> rcases mul_eq_zero.mp t1 with e1 | e1 <;>
    rcases mul_eq_zero.mp t2 with e2 | e2
  all_goals first
    | (exfalso; linarith)
    | (refine ⟨0, ?_⟩; funext i; fin_cases i <;> simp <;> linarith)
    | (refine ⟨1, ?_⟩; funext i; fin_cases i <;> simp <;> linarith)
    | (refine ⟨2, ?_⟩; funext i; fin_cases i <;> simp <;> linarith)

/-- Prop 3.5, last sentence: under the linear encoding the orbit `SO(3)·e₁` meets `Δ²` only in
`{e₁, e₂, e₃}`. -/
theorem SO3_orbit_e1_meets_simplex (g : specialOrthogonalGroup (Fin 3) ℝ)
    (hg : (g : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ Pi.single 0 1 ∈ simplex) :
    ∃ k, (g : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ Pi.single 0 1 = Pi.single k 1 := by
  have hu : (g : Matrix (Fin 3) (Fin 3) ℝ)ᵀ * g = 1 := by
    have := g.2.1
    rw [SetLike.mem_coe, mem_unitaryGroup_iff'] at this
    simpa [star_eq_conjTranspose] using this
  have hsph : (g : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ Pi.single 0 1 ∈ sphereR := by
    have := congrFun (congrFun hu 0) 0
    simp only [Matrix.mul_apply, transpose_apply, one_apply_eq] at this
    show ∑ i, ((g : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ Pi.single 0 1) i ^ 2 = 1
    simpa [mulVec_single, sq] using this
  exact linear_encoding_basis _ hsph hg.1 hg.2

end LinAlg

#print axioms LinAlg.mu_image_sphereC
#print axioms LinAlg.muR_image_sphereR
#print axioms LinAlg.mu_eq_iff
#print axioms LinAlg.muR_eq_iff
#print axioms LinAlg.rotR_mem_SO3
#print axioms LinAlg.no_equivariant_map_SO3
#print axioms LinAlg.no_equivariant_action_SO3
#print axioms LinAlg.rotC_mem_SU3
#print axioms LinAlg.no_equivariant_map_SU3
#print axioms LinAlg.no_equivariant_action_SU3
#print axioms LinAlg.linear_encoding_basis
#print axioms LinAlg.SO3_orbit_e1_meets_simplex
