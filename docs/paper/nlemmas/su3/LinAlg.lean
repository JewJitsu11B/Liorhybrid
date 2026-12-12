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

/-! ### Prop 3.5, remaining sentences -/

/-- The face `{v ∈ [0,1]³ : v₁ + v₂ + v₃ = 2}` of the cube. -/
def face2 : Set (Fin 3 → ℝ) := {v | (∀ i, 0 ≤ v i ∧ v i ≤ 1) ∧ ∑ i, v i = 2}

/-- Prop 3.5: `v = 1 − μ` maps `Δ²` bijectively onto the face `Σv = 2` of `[0,1]³`. -/
theorem one_sub_bijOn_face : Set.BijOn (fun d : Fin 3 → ℝ => 1 - d) simplex face2 := by
  refine ⟨?_, ?_, ?_⟩
  · rintro d ⟨h0, h1⟩
    refine ⟨fun i => ⟨?_, ?_⟩, ?_⟩
    · have : d i ≤ ∑ j, d j :=
        Finset.single_le_sum (f := d) (fun j _ => h0 j) (Finset.mem_univ i)
      simp only [Pi.sub_apply, Pi.one_apply]; linarith
    · simp only [Pi.sub_apply, Pi.one_apply]; linarith [h0 i]
    · simp only [Pi.sub_apply, Pi.one_apply, Finset.sum_sub_distrib, h1]
      simp [Fin.sum_univ_three]; norm_num
  · intro d _ d' _ h
    simpa using h
  · rintro v ⟨hv, h2⟩
    refine ⟨1 - v, ⟨fun i => ?_, ?_⟩, by simp⟩
    · simp only [Pi.sub_apply, Pi.one_apply]; linarith [(hv i).2]
    · simp only [Pi.sub_apply, Pi.one_apply, Finset.sum_sub_distrib, h2]
      simp [Fin.sum_univ_three]; norm_num

/-- Corollary: `ψ ↦ 1 − μ(ψ)` maps `S⁵` onto that face. -/
theorem one_sub_mu_image : (fun ψ => 1 - mu ψ) '' sphereC = face2 := by
  rw [show (fun ψ => 1 - mu ψ) = (fun d : Fin 3 → ℝ => 1 - d) ∘ mu from rfl, Set.image_comp,
    mu_image_sphereC]
  exact one_sub_bijOn_face.image_eq

/-- The normalised moment map on nonzero vectors, `ψ ↦ (|ψᵢ|² / ‖ψ‖²)ᵢ`. -/
noncomputable def muN (ψ : Fin 3 → ℂ) : Fin 3 → ℝ := fun i => ‖ψ i‖ ^ 2 / ∑ j, ‖ψ j‖ ^ 2

lemma normsq_sum_pos {ψ : Fin 3 → ℂ} (hψ : ψ ≠ 0) : 0 < ∑ j, ‖ψ j‖ ^ 2 := by
  obtain ⟨k, hk⟩ : ∃ k, ψ k ≠ 0 := by
    by_contra h; push Not at h; exact hψ (funext h)
  calc 0 < ‖ψ k‖ ^ 2 := by positivity
    _ ≤ ∑ j, ‖ψ j‖ ^ 2 :=
      Finset.single_le_sum (f := fun j => ‖ψ j‖ ^ 2) (fun j _ => by positivity) (Finset.mem_univ k)

lemma muN_smul (t : ℂ) (ψ : Fin 3 → ℂ) (ht : t ≠ 0) : muN (t • ψ) = muN ψ := by
  funext i
  simp only [muN, Pi.smul_apply, smul_eq_mul, norm_mul, mul_pow]
  rw [← Finset.mul_sum, mul_div_mul_left _ _ (by positivity)]

/-- Prop 3.5, moment-map sentence (concrete form): `[ψ] ↦ (|ψᵢ|²/‖ψ‖²)` is well defined on
`ℂP² = ℙ ℂ ℂ³` (invariant under `ψ ↦ λψ`, `λ ≠ 0`). -/
noncomputable def muP : Projectivization ℂ (Fin 3 → ℂ) → (Fin 3 → ℝ) :=
  Projectivization.lift (fun v => muN v.1) (by
    rintro ⟨a, ha⟩ ⟨b, hb⟩ t (rfl : a = t • b)
    have ht : t ≠ 0 := by rintro rfl; exact ha (zero_smul _ _)
    exact muN_smul t b ht)

theorem muP_mk (ψ : Fin 3 → ℂ) (hψ : ψ ≠ 0) :
    muP (Projectivization.mk ℂ ψ hψ) = fun i => ‖ψ i‖ ^ 2 / ∑ j, ‖ψ j‖ ^ 2 := rfl

/-- Prop 3.5: the map on `ℂP²` is invariant under the diagonal torus `ψ ↦ tψ`, `|tᵢ| = 1`. -/
theorem muP_torus_invariant (t : Fin 3 → ℂ) (ht : ∀ i, ‖t i‖ = 1) (ψ : Fin 3 → ℂ) (hψ : ψ ≠ 0)
    (htψ : t * ψ ≠ 0) :
    muP (Projectivization.mk ℂ (t * ψ) htψ) = muP (Projectivization.mk ℂ ψ hψ) := by
  rw [muP_mk, muP_mk]
  funext i
  simp [norm_mul, ht]

/-- The torus action never sends a nonzero vector to zero. -/
lemma torus_mul_ne_zero (t : Fin 3 → ℂ) (ht : ∀ i, ‖t i‖ = 1) (ψ : Fin 3 → ℂ) (hψ : ψ ≠ 0) :
    t * ψ ≠ 0 := by
  intro h
  apply hψ
  funext i
  have := congrFun h i
  simp only [Pi.mul_apply, Pi.zero_apply, mul_eq_zero] at this
  rcases this with h1 | h1
  · have := ht i; rw [h1, norm_zero] at this; exact absurd this zero_ne_one
  · exact h1

/-- Prop 3.5: the image of `ℂP²` under this map is exactly `Δ²`. -/
theorem muP_range : Set.range muP = simplex := by
  ext d
  constructor
  · rintro ⟨x, rfl⟩
    induction x using Projectivization.ind with
    | h ψ hψ =>
      rw [muP_mk]
      have hp := normsq_sum_pos hψ
      refine ⟨fun i => div_nonneg (by positivity) hp.le, ?_⟩
      rw [← Finset.sum_div, div_self hp.ne']
  · rintro hd
    obtain ⟨ψ, hψ, rfl⟩ := (mu_image_sphereC ▸ hd : d ∈ mu '' sphereC)
    have hne : ψ ≠ 0 := by
      rintro rfl
      have : ∑ i, ‖(0 : Fin 3 → ℂ) i‖ ^ 2 = 1 := hψ
      simp at this
    refine ⟨Projectivization.mk ℂ ψ hne, ?_⟩
    rw [muP_mk]
    have : ∑ j, ‖ψ j‖ ^ 2 = 1 := hψ
    rw [this]
    funext i; simp [mu]

/-! ## Proposition 3.8 -/

section Prop38

variable {l : ℕ}

/-- Prop 3.8(a): `G = ΨΨ†` is positive semidefinite, `rank G = rank Ψ`, and `G` is unchanged by
`Ψ ↦ Ψ h'` for `h' ∈ U(ℓ)`. -/
theorem closure_props (Ψ : Matrix (Fin 3) (Fin l) ℂ) :
    (Ψ * Ψᴴ).PosSemidef ∧ (Ψ * Ψᴴ).rank = Ψ.rank ∧
      ∀ h' ∈ unitaryGroup (Fin l) ℂ, (Ψ * h') * (Ψ * h')ᴴ = Ψ * Ψᴴ := by
  refine ⟨posSemidef_self_mul_conjTranspose Ψ, rank_self_mul_conjTranspose Ψ, fun h' hh => ?_⟩
  rw [mem_unitaryGroup_iff] at hh
  rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc h', ← star_eq_conjTranspose h', hh,
    Matrix.one_mul]

/-- A unitary matrix as a unit of the matrix ring. -/
def unitOf {n : Type*} [Fintype n] [DecidableEq n] (h : Matrix n n ℂ) (hh : h ∈ unitaryGroup n ℂ) :
    (Matrix n n ℂ)ˣ :=
  ⟨h, hᴴ, by simpa [star_eq_conjTranspose] using (mem_unitaryGroup_iff.mp hh),
    by simpa [star_eq_conjTranspose] using (mem_unitaryGroup_iff'.mp hh)⟩

/-- Prop 3.8(c): the action `G ↦ hGh†` of `h ∈ U(3)` (in particular `h ∈ SU(3)`) preserves the
characteristic polynomial, i.e. the spectrum with multiplicities, and the trace. -/
theorem unitary_conj_charpoly (h : Matrix (Fin 3) (Fin 3) ℂ) (hh : h ∈ unitaryGroup (Fin 3) ℂ)
    (G : Matrix (Fin 3) (Fin 3) ℂ) :
    (h * G * hᴴ).charpoly = G.charpoly ∧ (h * G * hᴴ).trace = G.trace := by
  refine ⟨?_, ?_⟩
  · have h1 : ((unitOf h hh : (Matrix (Fin 3) (Fin 3) ℂ)ˣ) : Matrix (Fin 3) (Fin 3) ℂ) = h := rfl
    have hu : h * hᴴ = 1 := by simpa [star_eq_conjTranspose] using mem_unitaryGroup_iff.mp hh
    have := charpoly_units_conj (unitOf h hh) G
    rw [h1, Matrix.inv_eq_right_inv hu] at this
    exact this
  rw [trace_mul_cycle, ← star_eq_conjTranspose, mem_unitaryGroup_iff'.mp hh, Matrix.one_mul]

/-- Prop 3.8(c): the action of `SU(3)` does not preserve the Born weights: for the closure
`G = diag(1,0,0)` (of the carrier `e₁`, trace 1) and `h = rotC ∈ SU(3)`, `(hGh†)₁₁ = 1/2 ≠ 1 = G₁₁`. -/
theorem SU3_moves_born_weights :
    ∃ h ∈ specialUnitaryGroup (Fin 3) ℂ, ∃ G : Matrix (Fin 3) (Fin 3) ℂ,
      G.PosSemidef ∧ G.trace = 1 ∧ (h * G * hᴴ) 0 0 ≠ G 0 0 := by
  refine ⟨rotC, rotC_mem_SU3, (diagonal ![(1 : ℂ), 0, 0] : Matrix (Fin 3) (Fin 3) ℂ), ?_, ?_, ?_⟩
  · rw [posSemidef_diagonal_iff]; intro i; fin_cases i <;> simp
  · simp [trace, Fin.sum_univ_three]
  · have : (rotC * (diagonal ![(1 : ℂ), 0, 0] : Matrix (Fin 3) (Fin 3) ℂ) * rotCᴴ) 0 0
        = (s : ℂ) * s := by
      simp [rotC, rotR, Matrix.mul_apply, Fin.sum_univ_three, Complex.conj_ofReal]
    rw [this, s_sqC]
    norm_num

/-- Prop 3.8(c), Weyl group: for every permutation `σ`, the permutation matrix `P_σ` times the
phase `sign σ` lies in `SU(3)`, and conjugating by it permutes the Born weights (the diagonal). -/
theorem weyl_in_SU3 (σ : Equiv.Perm (Fin 3)) :
    ((Equiv.Perm.sign σ : ℤ) : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ).submatrix σ id
        ∈ specialUnitaryGroup (Fin 3) ℂ ∧
      ∀ G : Matrix (Fin 3) (Fin 3) ℂ, ∀ i,
        ((((Equiv.Perm.sign σ : ℤ) : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ).submatrix σ id) * G *
          (((Equiv.Perm.sign σ : ℤ) : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ).submatrix σ id)ᴴ) i i
          = G (σ i) (σ i) := by
  have hs : ((Equiv.Perm.sign σ : ℤ) : ℂ) * ((Equiv.Perm.sign σ : ℤ) : ℂ) = 1 := by
    rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h <;> simp [h]
  have hsc : star ((Equiv.Perm.sign σ : ℤ) : ℂ) = ((Equiv.Perm.sign σ : ℤ) : ℂ) := by
    rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h <;> simp [h]
  have key : ∀ G : Matrix (Fin 3) (Fin 3) ℂ,
      ((1 : Matrix (Fin 3) (Fin 3) ℂ).submatrix σ id) * G *
        ((1 : Matrix (Fin 3) (Fin 3) ℂ).submatrix σ id)ᴴ = G.submatrix σ σ := by
    intro G
    ext i j
    simp [Matrix.mul_apply, one_apply]
  refine ⟨⟨?_, ?_⟩, fun G i => ?_⟩
  · rw [SetLike.mem_coe, mem_unitaryGroup_iff, star_eq_conjTranspose]
    simp only [conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, hsc, hs, one_smul]
    simpa using key 1
  · show Matrix.det (_ : Matrix (Fin 3) (Fin 3) ℂ) = 1
    rw [det_smul, det_permute, det_one, Fintype.card_fin]
    rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h <;> simp [h] <;> norm_num
  · simp only [conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, hsc, hs, one_smul]
    rw [key]
    rfl

/-- Prop 3.8(c), Weyl group, in the paper's convention `(P_π)_{π(j), j} = 1`:
`sign(π)·P_π ∈ SU(3)` and `(P_π G P_π†)ᵢᵢ = G_{π⁻¹ i, π⁻¹ i}`. -/
theorem weyl_in_SU3_paper (π : Equiv.Perm (Fin 3)) :
    let Pπ : Matrix (Fin 3) (Fin 3) ℂ := Matrix.of fun i j => if i = π j then 1 else 0
    ((Equiv.Perm.sign π : ℤ) : ℂ) • Pπ ∈ specialUnitaryGroup (Fin 3) ℂ ∧
      ∀ G : Matrix (Fin 3) (Fin 3) ℂ, ∀ i,
        (Pπ * G * Pπᴴ) i i = G (π.symm i) (π.symm i) ∧
        ((((Equiv.Perm.sign π : ℤ) : ℂ) • Pπ) * G * (((Equiv.Perm.sign π : ℤ) : ℂ) • Pπ)ᴴ) i i
          = G (π.symm i) (π.symm i) := by
  intro Pπ
  have hP : Pπ = (1 : Matrix (Fin 3) (Fin 3) ℂ).submatrix π.symm id := by
    ext i j
    simp only [Pπ, of_apply, submatrix_apply, id, one_apply]
    congr 1
    exact propext ⟨fun h => by rw [h, Equiv.symm_apply_apply], fun h => by rw [← h,
      Equiv.apply_symm_apply]⟩
  have hsign : ((Equiv.Perm.sign π : ℤ) : ℂ) = ((Equiv.Perm.sign π.symm : ℤ) : ℂ) := by
    rw [Equiv.Perm.sign_symm]
  obtain ⟨hmem, hdiag⟩ := weyl_in_SU3 π.symm
  refine ⟨by rw [hP, hsign]; exact hmem, fun G i => ⟨?_, by rw [hP, hsign]; exact hdiag G i⟩⟩
  rw [hP]
  simp [Matrix.mul_apply, one_apply]

/-- The diagonal element `diag(1, i, −i) ∈ SU(3)`. -/
def dSU : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![1, Complex.I, -Complex.I]

/-- The cyclic permutation matrix, an element of `SU(3)`. -/
def pSU : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 1; 1, 0, 0; 0, 1, 0]

theorem dSU_mem : dSU ∈ specialUnitaryGroup (Fin 3) ℂ := by
  refine ⟨?_, ?_⟩
  · rw [SetLike.mem_coe, mem_unitaryGroup_iff]
    ext i j
    fin_cases i <;> fin_cases j <;> simp [dSU, star_eq_conjTranspose]
  · simp [dSU, det_diagonal, Fin.prod_univ_three]

theorem pSU_mem : pSU ∈ specialUnitaryGroup (Fin 3) ℂ := by
  refine ⟨?_, ?_⟩
  · rw [SetLike.mem_coe, mem_unitaryGroup_iff]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [pSU, star_eq_conjTranspose, Matrix.mul_apply, Fin.sum_univ_three]
  · simp [pSU, det_fin_three]

lemma eq_zero_of_mul_comm_ne {a b x : ℂ} (hab : a ≠ b) (h : a * x = x * b) : x = 0 := by
  have : (a - b) * x = 0 := by linear_combination h
  rcases mul_eq_zero.mp this with h1 | h1
  · exact absurd (sub_eq_zero.mp h1) hab
  · exact h1

/-- Prop 3.8(d), first step: a `3×3` complex matrix commuting with every element of `SU(3)` is
scalar. (Proof by commuting with `diag(1, i, −i)` and the cyclic permutation; no Schur's lemma.) -/
theorem commutes_SU3_scalar (X : Matrix (Fin 3) (Fin 3) ℂ)
    (hX : ∀ h ∈ specialUnitaryGroup (Fin 3) ℂ, h * X = X * h) : ∃ c : ℂ, X = c • 1 := by
  have e1 := hX dSU dSU_mem
  have e2 := hX pSU pSU_mem
  have hne : ∀ i j : Fin 3, i ≠ j →
      (![1, Complex.I, -Complex.I] : Fin 3 → ℂ) i ≠ (![1, Complex.I, -Complex.I] : Fin 3 → ℂ) j := by
    intro i j hij
    fin_cases i <;> fin_cases j <;> simp [Complex.ext_iff] at hij ⊢ <;> norm_num
  have hD : ∀ i j, (![1, Complex.I, -Complex.I] : Fin 3 → ℂ) i * X i j
      = X i j * (![1, Complex.I, -Complex.I] : Fin 3 → ℂ) j := by
    intro i j
    have := congrFun (congrFun e1 i) j
    simpa [dSU, diagonal_mul, mul_diagonal] using this
  have hoff : ∀ i j, i ≠ j → X i j = 0 := fun i j hij => eq_zero_of_mul_comm_ne (hne i j hij) (hD i j)
  have p10 := congrFun (congrFun e2 1) 0
  have p02 := congrFun (congrFun e2 0) 2
  simp [pSU, Matrix.mul_apply, Fin.sum_univ_three] at p10 p02
  refine ⟨X 0 0, ?_⟩
  ext i j
  by_cases hij : i = j
  · subst hij
    fin_cases i <;> simp_all
  · rw [hoff i j hij]
    simp [one_apply, hij]

/-- Prop 3.8(d): a state `ω` (positive semidefinite, `tr ω = 1`) is fixed by `SU(3)`
(`hωh† = ω` for all `h ∈ SU(3)`) iff `ω = I/3`. -/
theorem SU3_fixed_state_iff (ω : Matrix (Fin 3) (Fin 3) ℂ) (htr : ω.trace = 1) :
    (∀ h ∈ specialUnitaryGroup (Fin 3) ℂ, h * ω * hᴴ = ω) ↔ ω = (1 / 3 : ℂ) • 1 := by
  constructor
  · intro hfix
    obtain ⟨c, hc⟩ := commutes_SU3_scalar ω fun h hh => by
      have e := hfix h hh
      have hu : hᴴ * h = 1 := by
        simpa [star_eq_conjTranspose] using mem_unitaryGroup_iff'.mp hh.1
      calc h * ω = h * ω * (hᴴ * h) := by rw [hu, Matrix.mul_one]
        _ = (h * ω * hᴴ) * h := by simp only [Matrix.mul_assoc]
        _ = ω * h := by rw [e]
    have : c = 1 / 3 := by
      rw [hc] at htr
      simp [trace_smul] at htr
      linear_combination htr / 3
    rw [hc, this]
  · rintro rfl h hh
    have hu : h * hᴴ = 1 := by
      simpa [star_eq_conjTranspose] using mem_unitaryGroup_iff.mp hh.1
    rw [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hu]

/-- Prop 3.8(d): `I/3` is a state (PSD, trace 1) with Born weights `(1/3, 1/3, 1/3)`. -/
theorem third_identity_state :
    ((1 / 3 : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)).PosSemidef ∧
      ((1 / 3 : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)).trace = 1 ∧
      ∀ i, ((1 / 3 : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)) i i = 1 / 3 := by
  refine ⟨?_, ?_, fun i => by simp⟩
  · exact PosSemidef.one.smul (by rw [Complex.le_def]; norm_num)
  · simp [trace_smul]

/-- Prop 3.8(e): `tr(ΨΨ†) = Σ |Ψᵢⱼ|²` (squared Frobenius norm), and it vanishes iff `Ψ = 0`. -/
theorem closure_trace (Ψ : Matrix (Fin 3) (Fin l) ℂ) :
    (Ψ * Ψᴴ).trace = ((∑ i, ∑ j, ‖Ψ i j‖ ^ 2 : ℝ) : ℂ) ∧ ((Ψ * Ψᴴ).trace = 0 ↔ Ψ = 0) := by
  refine ⟨?_, trace_mul_conjTranspose_self_eq_zero_iff⟩
  simp only [trace, diag_apply, Matrix.mul_apply, conjTranspose_apply, RCLike.star_def,
    Complex.mul_conj']
  push_cast
  rfl

end Prop38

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
#print axioms LinAlg.one_sub_bijOn_face
#print axioms LinAlg.one_sub_mu_image
#print axioms LinAlg.muN_smul
#print axioms LinAlg.muP_mk
#print axioms LinAlg.muP_torus_invariant
#print axioms LinAlg.torus_mul_ne_zero
#print axioms LinAlg.muP_range
#print axioms LinAlg.weyl_in_SU3_paper
#print axioms LinAlg.closure_props
#print axioms LinAlg.unitary_conj_charpoly
#print axioms LinAlg.SU3_moves_born_weights
#print axioms LinAlg.weyl_in_SU3
#print axioms LinAlg.dSU_mem
#print axioms LinAlg.pSU_mem
#print axioms LinAlg.commutes_SU3_scalar
#print axioms LinAlg.SU3_fixed_state_iff
#print axioms LinAlg.third_identity_state
#print axioms LinAlg.closure_trace
