/-
Category edition, module M3: Galois — the dictionary has two choices.

The real algebra isomorphisms `Cl(3,0) ≅ M₂(ℂ)` come in two classes, `Ips ↦ i·1` and
`Ips ↦ -i·1`, exchanged by entrywise complex conjugation (the generator of `Gal(ℂ/ℝ)`).
Complex readouts (`det J`, the complex Killing form) are conjugated by the nontrivial choice;
real readouts are preserved.
-/
import Mathlib
import CalChecks.CliffordNative
import CalChecks.SchrodingerEdge
import CalChecks.Structure

open Matrix Complex
open scoped TensorProduct

namespace CalChecks.Category

open CalChecks CalChecks.Edge

attribute [local instance] LieRing.ofAssociativeRing LieAlgebra.ofAssociativeAlgebra

/-! ## C3.1 Every real isomorphism sends `Ips` to `±i·1` -/

/-- C3.1 helper: a matrix commuting with every matrix is a scalar matrix. -/
theorem M2_scalar_of_central (Z : M2) (hZ : ∀ M : M2, Z * M = M * Z) :
    ∃ c : ℂ, Z = c • (1 : M2) := by
  obtain ⟨c, hc⟩ := Matrix.mem_range_scalar_of_commute_single (M := Z)
    (fun i j _ => (hZ _).symm)
  exact ⟨c, by rw [← hc, Matrix.scalar_apply, Matrix.smul_one_eq_diagonal]⟩

/-- C3.1 helper: a scalar matrix squaring to `-1` is `±i·1`. -/
theorem smul_one_sq_neg_one (c : ℂ) (h : (c • (1 : M2)) * (c • (1 : M2)) = -1) :
    c = I ∨ c = -I := by
  have h00 := congrFun (congrFun h 0) 0
  simp at h00
  have : (c - I) * (c + I) = 0 := by
    linear_combination h00 - I_sq
  rcases mul_eq_zero.mp this with h1 | h1
  · left; linear_combination h1
  · right; linear_combination h1

/-- C3.1: every `ℝ`-algebra isomorphism `φ : Cl3 ≃ₐ[ℝ] M2` sends the pseudoscalar `Ips` to
`i•1` or to `-i•1`. -/
theorem cat_iso_Ips (φ : Cl3 ≃ₐ[ℝ] M2) :
    φ Ips = I • (1 : M2) ∨ φ Ips = (-I) • (1 : M2) := by
  have hc : ∀ M : M2, φ Ips * M = M * φ Ips := by
    intro M
    obtain ⟨q, rfl⟩ := φ.surjective M
    rw [← map_mul, ← map_mul, Ips_central]
  obtain ⟨c, hcZ⟩ := M2_scalar_of_central _ hc
  have hsq : φ Ips * φ Ips = -1 := by rw [← map_mul, Ips_sq, map_neg, map_one]
  rw [hcZ] at hsq
  rcases smul_one_sq_neg_one c hsq with rfl | rfl
  · exact Or.inl hcZ
  · exact Or.inr hcZ

/-! ## C3.2 Entrywise conjugation: the second choice -/

/-- Entrywise complex conjugation, an `ℝ`-algebra automorphism of `M₂(ℂ)`. -/
noncomputable def conjM2 : M2 ≃ₐ[ℝ] M2 := Complex.conjAe.mapMatrix

/-- C3.2 helper: entries of `conjM2`. -/
theorem conjM2_apply (M : M2) (i j : Fin 2) : conjM2 M i j = starRingEnd ℂ (M i j) := rfl

/-- C3.2 helper: `conjM2` is `Matrix.map conj`. -/
theorem conjM2_eq (M : M2) : conjM2 M = M.map (starRingEnd ℂ) := rfl

/-- C3.2 helper: `conjM2` is an involution. -/
theorem conjM2_conjM2 (M : M2) : conjM2 (conjM2 M) = M := by
  ext i j; simp [conjM2_apply]

/-- C3.2 helper: `conjM2` is not `ℂ`-linear: it sends `i·1` to `-i·1`. -/
theorem conjM2_I : conjM2 (I • (1 : M2)) = (-I) • (1 : M2) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [conjM2_apply]

/-- The second dictionary `Cl3 ≃ₐ[ℝ] M2`: `cliffordEquiv` followed by entrywise conjugation. -/
noncomputable def cliffordEquiv' : Cl3 ≃ₐ[ℝ] M2 := cliffordEquiv.trans conjM2

/-- C3.2: entrywise conjugation composed with `cliffordEquiv` is a second real-algebra
isomorphism `Cl3 ≃ M2`, sending `Ips` to `-i•1` (while `cliffordEquiv` sends it to `i•1`);
so the two classes of C3.1 are both inhabited and the two isomorphisms differ. -/
theorem cat_second_iso :
    cliffordEquiv Ips = I • (1 : M2) ∧ cliffordEquiv' Ips = (-I) • (1 : M2) ∧
      cliffordEquiv ≠ cliffordEquiv' := by
  have h2 : cliffordEquiv' Ips = (-I) • (1 : M2) := by
    simp only [cliffordEquiv', AlgEquiv.trans_apply, dict_Ips, conjM2_I]
  refine ⟨dict_Ips, h2, fun h => ?_⟩
  have h3 := congrArg (fun f : Cl3 ≃ₐ[ℝ] M2 => (f Ips) 0 0) h
  simp only [dict_Ips, h2] at h3
  simp at h3
  have := congrArg Complex.im h3
  simp at this
  norm_num at this

/-! ## C3.3 What conjugation does to the readouts -/

/-- C3.3: `det (conj J) = conj (det J)`. -/
theorem cat_conj_det (J : M2) : (conjM2 J).det = starRingEnd ℂ J.det := by
  simp [det_fin_two, conjM2_apply]

/-- C3.3 helper: `tr (conj J) = conj (tr J)`. -/
theorem conj_trace (J : M2) : (conjM2 J).trace = starRingEnd ℂ J.trace := by
  simp [trace_fin_two, conjM2_apply]

/-- C3.3: the complex Killing form `tr(ad_A ad_B)` of `gl(2,ℂ)` is conjugated. -/
theorem cat_conj_killingC (A B : M2) :
    killingForm ℂ M2 (conjM2 A) (conjM2 B) = starRingEnd ℂ (killingForm ℂ M2 A B) := by
  rw [killingForm_gl2, killingForm_gl2, ← map_mul, conj_trace, conj_trace, conj_trace]
  simp only [map_sub, map_mul, map_ofNat]

/-- C3.3: `Re tr` is preserved. -/
theorem cat_conj_retr (J : M2) : (conjM2 J).trace.re = J.trace.re := by
  rw [conj_trace, conj_re]

/-- C3.3: `|det J|` is preserved. -/
theorem cat_conj_normdet (J : M2) : ‖(conjM2 J).det‖ = ‖J.det‖ := by
  rw [cat_conj_det, RCLike.norm_conj]

/-- C3.3 helper: conjugation commutes with the dagger. -/
theorem conjM2_conjTranspose (J : M2) : conjM2 Jᴴ = (conjM2 J)ᴴ := by
  ext i j; simp [conjM2_apply]

/-- C3.3 helper: conjugation maps Hermitian matrices to Hermitian matrices. -/
theorem conjM2_isHermitian {X : M2} (hX : X.IsHermitian) : (conjM2 X).IsHermitian := by
  unfold IsHermitian; rw [← conjM2_conjTranspose, hX]

/-- C3.3: `det` on `Herm` is preserved. -/
theorem cat_conj_det_herm {X : M2} (hX : X.IsHermitian) : (conjM2 X).det = X.det := by
  rw [cat_conj_det, RCLike.star_def.symm, ← det_conjTranspose, hX]

/-- C3.3: the closure commutes with conjugation: `c (conj J) = conj (c J)`. -/
theorem conj_closure (J : M2) : conjM2 J * (conjM2 J)ᴴ = conjM2 (J * Jᴴ) := by
  rw [map_mul, conjM2_conjTranspose]

/-- C3.3: in Minkowski coordinates conjugation is the reflection `y ↦ -y`, so `t` and
`|x|² = x² + y² + z²` are preserved. -/
theorem conj_herm (t x y z : ℝ) : conjM2 (herm t x y z) = herm t x (-y) z := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [conjM2_apply, herm, σx, σy, σz]

/-- C3.3: the concurrence `C = 2|det J| / tr (J Jᴴ)` is preserved. -/
theorem cat_conj_conc (J : M2) : conc (conjM2 J) = conc J := by
  rw [conc, conc, cat_conj_normdet, conj_closure, cat_conj_retr]

/-- The velocity readout `v = |x|/t` of the closure `J Jᴴ = t·1 + x·σ`, written through
`t = ½ Re tr (J Jᴴ)` and `|x|² = t² - |det J|²`. -/
noncomputable def vel (J : M2) : ℝ :=
  Real.sqrt (((J * Jᴴ).trace.re / 2) ^ 2 - ‖J.det‖ ^ 2) / ((J * Jᴴ).trace.re / 2)

/-- C3.3 helper: `vel` is `|x|/t` in Minkowski coordinates of the closure. -/
theorem vel_eq (J : M2) (t x y z : ℝ) (hQ : J * Jᴴ = herm t x y z) :
    vel J = Real.sqrt (x ^ 2 + y ^ 2 + z ^ 2) / t := by
  obtain ⟨h1, h2⟩ := closure_data J t x y z hQ
  rw [vel, h1, h2]
  congr 1
  · congr 1; ring
  · ring

/-- C3.3: the velocity `v` is preserved. -/
theorem cat_conj_vel (J : M2) : vel (conjM2 J) = vel J := by
  rw [vel, vel, cat_conj_normdet, conj_closure, cat_conj_retr]

/-- C3.3: the real Killing form `Re tr(AB)` is preserved. -/
theorem cat_conj_retr_mul (A B : M2) :
    (conjM2 A * conjM2 B).trace.re = (A * B).trace.re := by
  rw [← map_mul, cat_conj_retr]

/-- C3.3: Mathlib's Killing form of `M₂(ℂ)` as a real Lie algebra (`= 2 Re κ_ℂ`) is
preserved. -/
theorem cat_conj_killingR (A B : M2) :
    killingForm ℝ M2 (conjM2 A) (conjM2 B) = killingForm ℝ M2 A B := by
  rw [killingForm_real, killingForm_real, cat_conj_killingC, conj_re]

/-! ## C3.4 Counterexample: the complex readouts are not invariant -/

/-- The witness `J = diag(i, 1)`. -/
def Jcex : M2 := !![I, 0; 0, 1]

/-- C3.4: the printed "invariance of the invariant" claim (every isomorphism in the groupoid
carries `det` to itself) is false for the complex readout `det J`: for `J = diag(i,1)`,
`conj (det J) ≠ det J`. -/
theorem cat_conj_det_ne : starRingEnd ℂ Jcex.det ≠ Jcex.det := by
  have : Jcex.det = I := by simp [Jcex, det_fin_two]
  rw [this, conj_I]
  intro h
  have := congrArg Complex.im h
  simp at this
  norm_num at this

/-- C3.4, in dictionary form: reading `det` through the two dictionaries `cliffordEquiv` and
`cliffordEquiv'` gives different values on the same Clifford element. -/
theorem cat_dict_det_ne :
    ∃ q : Cl3, (cliffordEquiv' q).det ≠ (cliffordEquiv q).det := by
  refine ⟨cliffordEquiv.symm Jcex, ?_⟩
  simp only [cliffordEquiv', AlgEquiv.trans_apply, AlgEquiv.apply_symm_apply]
  rw [cat_conj_det]
  exact cat_conj_det_ne

/-- C3.4: the complex Killing form is not invariant either: `κ_ℂ(E₀₀, i E₀₀) = 2i`. -/
theorem cat_conj_killingC_ne :
    killingForm ℂ M2 (conjM2 Jcex) (conjM2 Jcex) ≠ killingForm ℂ M2 Jcex Jcex := by
  rw [cat_conj_killingC, killingForm_gl2]
  have : 4 * (Jcex * Jcex).trace - 2 * Jcex.trace * Jcex.trace = -4 * I := by
    simp [Jcex, trace_fin_two]
    ring_nf; rw [I_sq]; ring
  rw [this]
  intro h
  have := congrArg Complex.im h
  simp at this
  norm_num at this

/-! ## C3.5 Automorphisms fixing `i` are `ℂ`-linear and inner -/

/-- C3.5: every `ℝ`-algebra automorphism of `M₂(ℂ)` that fixes `i•1` is `ℂ`-linear. -/
theorem cat_fix_I_clinear (ψ : M2 ≃ₐ[ℝ] M2) (h : ψ (I • (1 : M2)) = I • (1 : M2))
    (c : ℂ) (M : M2) : ψ (c • M) = c • ψ M := by
  have key : ∀ N : M2, c • N = c.re • N + c.im • ((I • (1 : M2)) * N) := by
    intro N
    rw [Matrix.smul_mul, Matrix.one_mul]
    ext a b
    simp only [Matrix.add_apply, Matrix.smul_apply, Complex.real_smul, smul_eq_mul]
    conv_lhs => rw [← Complex.re_add_im c]
    ring
  rw [key M, map_add, map_smul, map_smul, map_mul, h, key (ψ M)]

/-- The `ℂ`-algebra automorphism determined by an `ℝ`-automorphism fixing `i•1`. -/
noncomputable def toCAlgEquiv (ψ : M2 ≃ₐ[ℝ] M2) (h : ψ (I • (1 : M2)) = I • (1 : M2)) :
    M2 ≃ₐ[ℂ] M2 :=
  { ψ.toRingEquiv with
    commutes' := fun c => by
      change ψ (algebraMap ℂ M2 c) = algebraMap ℂ M2 c
      rw [Algebra.algebraMap_eq_smul_one, cat_fix_I_clinear ψ h, map_one] }

/-- `E i j`: the matrix units. -/
abbrev Eu (i j : Fin 2) : M2 := Matrix.single i j 1

/-- C3.5 helper: `M E_{j0} = M₀ⱼ E₀₀ + M₁ⱼ E₁₀`. -/
theorem mul_Eu_col (M : M2) (j : Fin 2) : M * Eu j 0 = M 0 j • Eu 0 0 + M 1 j • Eu 1 0 := by
  ext a b; fin_cases a <;> fin_cases b <;> fin_cases j <;> simp [Matrix.mul_apply]

/-- C3.5 helper: `E_{0k} E_{j0} = δ_{kj} E₀₀`. -/
theorem Eu_row_mul_col (k j : Fin 2) :
    Eu 0 k * Eu j 0 = if k = j then Eu 0 0 else 0 := by
  fin_cases k <;> fin_cases j <;> simp

/-- C3.5 (Skolem–Noether for `M₂(ℂ)`): every `ℂ`-algebra automorphism of `M₂(ℂ)` is inner:
there is an invertible `G` with `ψ M * G = G * M`, i.e. `ψ M = G M G⁻¹`. -/
theorem cat_skolem_noether (ψ : M2 ≃ₐ[ℂ] M2) :
    ∃ G : M2, IsUnit G ∧ ∀ M : M2, ψ M * G = G * M := by
  have hP : ψ (Eu 0 0) ≠ 0 := by
    intro h
    have := congrFun (congrFun (ψ.injective (h.trans (map_zero ψ).symm)) 0) 0
    simp at this
  obtain ⟨u, hu⟩ : ∃ u : Fin 2 → ℂ, ψ (Eu 0 0) *ᵥ u ≠ 0 := by
    by_contra hcon
    push Not at hcon
    apply hP
    ext i j
    have := congrFun (hcon (Pi.single j 1)) i
    simpa [mulVec_single] using this
  set w := ψ (Eu 0 0) *ᵥ u with hw
  have hPw : ψ (Eu 0 0) *ᵥ w = w := by
    rw [hw, mulVec_mulVec, ← map_mul]; simp
  let G : M2 := Matrix.of fun i j => (ψ (Eu j 0) *ᵥ w) i
  have hcol : ∀ (N : M2) (i j : Fin 2), (N * G) i j = ((N * ψ (Eu j 0)) *ᵥ w) i := by
    intro N i j
    rw [← mulVec_mulVec]
    simp [G, Matrix.mul_apply, mulVec, dotProduct]
  refine ⟨G, ?_, ?_⟩
  · rw [← mulVec_injective_iff_isUnit]
    intro c d hcd
    have hGc : ∀ c : Fin 2 → ℂ, G *ᵥ c = (ψ (c 0 • Eu 0 0 + c 1 • Eu 1 0)) *ᵥ w := by
      intro c; ext i
      rw [map_add, map_smul, map_smul, add_mulVec, smul_mulVec, smul_mulVec]
      simp only [G, mulVec, dotProduct, Fin.sum_univ_two, of_apply, Pi.add_apply,
        Pi.smul_apply, smul_eq_mul]
      ring
    have h0 : G *ᵥ (c - d) = 0 := by rw [mulVec_sub, hcd, sub_self]
    have hk : ∀ k : Fin 2, (c - d) k • w = 0 := by
      intro k
      have := congrArg (fun v => ψ (Eu 0 k) *ᵥ v) h0
      simp only [hGc, mulVec_mulVec, ← map_mul, mul_add, Matrix.mul_smul, Eu_row_mul_col,
        mulVec_zero] at this
      fin_cases k
      · simpa only [Fin.zero_eta, Fin.isValue, ite_true, show ¬ ((0 : Fin 2) = 1) by decide,
          ite_false, smul_zero, add_zero, map_smul, smul_mulVec, hPw] using this
      · simpa only [Fin.mk_one, Fin.isValue, ite_true, show ¬ ((1 : Fin 2) = 0) by decide,
          ite_false, smul_zero, zero_add, map_smul, smul_mulVec, hPw] using this
    have hw0 : w ≠ 0 := hu
    funext k
    have := hk k
    rw [smul_eq_zero] at this
    rcases this with h | h
    · simpa [sub_eq_zero] using h
    · exact absurd h hw0
  · intro M
    ext i j
    rw [hcol, ← map_mul, mul_Eu_col, map_add, map_smul, map_smul, add_mulVec, smul_mulVec,
      smul_mulVec]
    fin_cases i <;> simp [G, Matrix.mul_apply, Fin.sum_univ_two, mulVec, dotProduct] <;> ring

/-- C3.5: every `ℝ`-algebra automorphism of `M₂(ℂ)` fixing `i•1` is inner. -/
theorem cat_fix_I_inner (ψ : M2 ≃ₐ[ℝ] M2) (h : ψ (I • (1 : M2)) = I • (1 : M2)) :
    ∃ G : M2, IsUnit G ∧ ∀ M : M2, ψ M * G = G * M :=
  cat_skolem_noether (toCAlgEquiv ψ h)

/-- C3.1 + C3.5: the dictionary has exactly two choices up to inner automorphisms: every
`ℝ`-algebra isomorphism `φ : Cl3 ≃ₐ[ℝ] M2` is `G (cliffordEquiv q) G⁻¹` or
`G (cliffordEquiv' q) G⁻¹` for an invertible `G`. -/
theorem cat_two_choices (φ : Cl3 ≃ₐ[ℝ] M2) :
    ∃ G : M2, IsUnit G ∧ ((∀ q, φ q * G = G * cliffordEquiv q) ∨
      (∀ q, φ q * G = G * cliffordEquiv' q)) := by
  have hIps : cliffordEquiv.symm (I • (1 : M2)) = Ips := by
    rw [AlgEquiv.symm_apply_eq, dict_Ips]
  set ψ : M2 ≃ₐ[ℝ] M2 := cliffordEquiv.symm.trans φ with hψ
  have hψI : ψ (I • (1 : M2)) = φ Ips := by simp [ψ, hIps]
  have hψq : ∀ q, φ q = ψ (cliffordEquiv q) := by intro q; simp [ψ]
  rcases cat_iso_Ips φ with h | h
  · obtain ⟨G, hG, hGM⟩ := cat_fix_I_inner ψ (hψI.trans h)
    exact ⟨G, hG, Or.inl fun q => by rw [hψq, hGM]⟩
  · set χ : M2 ≃ₐ[ℝ] M2 := conjM2.trans ψ with hχ
    have hχI : χ (I • (1 : M2)) = I • (1 : M2) := by
      have : (-I) • (1 : M2) = -(I • (1 : M2)) := by rw [neg_smul]
      simp only [χ, AlgEquiv.trans_apply, conjM2_I, this, map_neg, hψI, h, neg_neg]
    obtain ⟨G, hG, hGM⟩ := cat_fix_I_inner χ hχI
    refine ⟨G, hG, Or.inr fun q => ?_⟩
    rw [hψq, ← hGM]
    simp [χ, cliffordEquiv', conjM2_conjM2]

/-! ## C3.6 Tensor products over `ℝ` versus over the centre `ℂ` -/

/-- C3.6 helper: `ℂ ⊗[ℝ] ℂ` has zero divisors: `(i⊗1 + 1⊗i)(i⊗1 - 1⊗i) = 0`. -/
theorem tensor_CC_mul_eq_zero :
    ((I ⊗ₜ[ℝ] (1 : ℂ)) + ((1 : ℂ) ⊗ₜ[ℝ] I)) * ((I ⊗ₜ[ℝ] (1 : ℂ)) - ((1 : ℂ) ⊗ₜ[ℝ] I)) = 0 := by
  simp only [add_mul, mul_sub, Algebra.TensorProduct.tmul_mul_tmul, I_mul_I, mul_one, one_mul]
  rw [TensorProduct.neg_tmul, TensorProduct.tmul_neg]
  abel

/-- C3.6 helper: `i⊗1 + 1⊗i ≠ 0` (its image under multiplication is `2i`). -/
theorem tensor_CC_add_ne_zero : ((I ⊗ₜ[ℝ] (1 : ℂ)) + ((1 : ℂ) ⊗ₜ[ℝ] I)) ≠ 0 := by
  intro h
  have := congrArg (Algebra.TensorProduct.lmul' (S := ℂ) ℝ) h
  simp only [map_add, Algebra.TensorProduct.lmul'_apply_tmul, map_zero] at this
  have := congrArg Complex.im this
  simp at this

/-- C3.6 helper: `i⊗1 - 1⊗i ≠ 0` (its image under `a⊗b ↦ a·conj b` is `2i`). -/
theorem tensor_CC_sub_ne_zero : ((I ⊗ₜ[ℝ] (1 : ℂ)) - ((1 : ℂ) ⊗ₜ[ℝ] I)) ≠ 0 := by
  intro h
  have := congrArg (Algebra.TensorProduct.productMap (AlgHom.id ℝ ℂ)
    (Complex.conjAe.toAlgHom)) h
  simp only [map_sub, Algebra.TensorProduct.productMap_apply_tmul, map_zero] at this
  have := congrArg Complex.im this
  simp at this

/-- C3.6: `ℂ ⊗[ℝ] ℂ` is not a field (indeed not a domain): it has zero divisors. -/
theorem cat_tensor_CC_not_field : ¬ IsField (ℂ ⊗[ℝ] ℂ) ∧ ¬ IsDomain (ℂ ⊗[ℝ] ℂ) := by
  have hnd : ¬ IsDomain (ℂ ⊗[ℝ] ℂ) := by
    intro hd
    rcases mul_eq_zero.mp tensor_CC_mul_eq_zero with h | h
    · exact tensor_CC_add_ne_zero h
    · exact tensor_CC_sub_ne_zero h
  refine ⟨fun hf => hnd ?_, hnd⟩
  let _ := hf.toField
  infer_instance

/-- C3.6 helper: `dim_ℝ (M₂ ⊗[ℝ] M₂) = 64`. -/
theorem finrank_M2_tensor_R : Module.finrank ℝ (M2 ⊗[ℝ] M2) = 64 := by
  rw [Module.finrank_tensorProduct, finrank_M2]

/-- C3.6 helper: `dim_ℝ M₄(ℂ) = 32`. -/
theorem finrank_M4 : Module.finrank ℝ (Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) = 32 := by
  rw [Module.finrank_matrix, Complex.finrank_real_complex]; rfl

/-- C3.6: `M₂ ⊗[ℂ] M₂ ≅ M₄(ℂ)` as `ℂ`-algebras (Mathlib's `kroneckerAlgEquiv`). -/
noncomputable def cat_tensor_C : M2 ⊗[ℂ] M2 ≃ₐ[ℂ] Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  Matrix.kroneckerAlgEquiv (Fin 2) (Fin 2) ℂ

/-- C3.6: `M₂ ⊗[ℝ] M₂` is not even `ℝ`-linearly isomorphic to `M₂ ⊗[ℂ] M₂ ≅ M₄(ℂ)`
(dimensions `64 ≠ 32`); in particular there is no `ℝ`-algebra isomorphism. So the Clifford
composition row needs the tensor product over the centre `Z = ℂ`. -/
theorem cat_tensor_R_ne_C :
    IsEmpty (M2 ⊗[ℝ] M2 ≃ₗ[ℝ] Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) ∧
      IsEmpty (M2 ⊗[ℝ] M2 ≃ₐ[ℝ] Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) := by
  have h : IsEmpty (M2 ⊗[ℝ] M2 ≃ₗ[ℝ] Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :=
    ⟨fun e => by have := e.finrank_eq; rw [finrank_M2_tensor_R, finrank_M4] at this; norm_num at this⟩
  exact ⟨h, ⟨fun e => h.false e.toLinearEquiv⟩⟩


/-! ## Whole groupoid: real readouts are preserved by every real automorphism -/

/-- C3.5 + C3.1 for automorphisms: every `ℝ`-algebra automorphism `ψ` of `M₂(ℂ)` is inner or
inner after entrywise conjugation. -/
theorem cat_aut_classify (ψ : M2 ≃ₐ[ℝ] M2) :
    ∃ G : M2, IsUnit G ∧ ((∀ M, ψ M * G = G * M) ∨ (∀ M, ψ M * G = G * conjM2 M)) := by
  obtain ⟨G, hG, h⟩ := cat_two_choices (cliffordEquiv.trans ψ)
  refine ⟨G, hG, h.imp (fun h M => ?_) (fun h M => ?_)⟩
  · have := h (cliffordEquiv.symm M); simpa using this
  · have := h (cliffordEquiv.symm M); simpa [cliffordEquiv'] using this

/-- C3.1 + C3.5: the two classes of `cat_two_choices` are exclusive: the class is read off
from `φ Ips`. -/
theorem cat_two_choices_exclusive (φ : Cl3 ≃ₐ[ℝ] M2) (G : M2) (hG : IsUnit G) :
    ((∀ q, φ q * G = G * cliffordEquiv q) → φ Ips = I • (1 : M2)) ∧
    ((∀ q, φ q * G = G * cliffordEquiv' q) → φ Ips = (-I) • (1 : M2)) := by
  have hd : IsUnit G.det := (Matrix.isUnit_iff_isUnit_det G).mp hG
  have key : ∀ c : ℂ, φ Ips * G = G * (c • (1 : M2)) → φ Ips = c • (1 : M2) := by
    intro c h
    have := congrArg (· * G⁻¹) h
    simp only [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul] at this
    rwa [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hd, Matrix.mul_one] at this
  exact ⟨fun h => key I (by rw [h, dict_Ips]),
    fun h => key (-I) (by rw [h, (cat_second_iso).2.1])⟩

/-- C3.3 helper: trace and determinant under `ψ M * G = G * N` with `G` invertible. -/
theorem trace_det_of_intertwine (G A N : M2) (hG : IsUnit G) (h : A * G = G * N) :
    A.trace = N.trace ∧ A.det = N.det := by
  have hd : IsUnit G.det := (Matrix.isUnit_iff_isUnit_det G).mp hG
  have hA : A = G * N * G⁻¹ := by
    rw [← h, Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hd, Matrix.mul_one]
  constructor
  · rw [hA, Matrix.trace_mul_cycle, Matrix.nonsing_inv_mul _ hd, Matrix.one_mul]
  · have := congrArg Matrix.det h
    rw [Matrix.det_mul, Matrix.det_mul, mul_comm] at this
    exact mul_left_cancel₀ hd.ne_zero this

/-- C3.3 (whole groupoid): every `ℝ`-algebra automorphism of `M₂(ℂ)` either preserves both `tr`
and `det`, or conjugates both. -/
theorem cat_aut_trace_det (ψ : M2 ≃ₐ[ℝ] M2) :
    (∀ M : M2, (ψ M).trace = M.trace ∧ (ψ M).det = M.det) ∨
    (∀ M : M2, (ψ M).trace = starRingEnd ℂ M.trace ∧ (ψ M).det = starRingEnd ℂ M.det) := by
  obtain ⟨G, hG, h | h⟩ := cat_aut_classify ψ
  · exact Or.inl fun M => trace_det_of_intertwine G _ _ hG (h M)
  · refine Or.inr fun M => ?_
    rw [← conj_trace, ← cat_conj_det]
    exact trace_det_of_intertwine G _ _ hG (h M)

/-- C3.3 (whole groupoid): the real readouts `Re tr`, `|det J|`, `tr` and `det` on `Herm`, and
the real Killing form are carried to themselves by EVERY `ℝ`-algebra automorphism of `M₂(ℂ)`
(hence by every isomorphism of the groupoid of real-algebra presentations). -/
theorem cat_aut_real_readouts (ψ : M2 ≃ₐ[ℝ] M2) :
    (∀ J : M2, (ψ J).trace.re = J.trace.re) ∧
    (∀ J : M2, ‖(ψ J).det‖ = ‖J.det‖) ∧
    (∀ X : M2, X.IsHermitian → (ψ X).det = X.det ∧ (ψ X).trace = X.trace) ∧
    (∀ A B : M2, killingForm ℝ M2 (ψ A) (ψ B) = killingForm ℝ M2 A B) := by
  have hdetH : ∀ X : M2, X.IsHermitian → starRingEnd ℂ X.det = X.det := by
    intro X hX; rw [← cat_conj_det, cat_conj_det_herm hX]
  have htrH : ∀ X : M2, X.IsHermitian → starRingEnd ℂ X.trace = X.trace := by
    intro X hX
    rw [← RCLike.star_def, ← Matrix.trace_conjTranspose, hX]
  have hK : ∀ A B : M2, killingForm ℂ M2 (ψ A) (ψ B) = killingForm ℂ M2 A B ∨
      killingForm ℂ M2 (ψ A) (ψ B) = starRingEnd ℂ (killingForm ℂ M2 A B) := by
    intro A B
    rcases cat_aut_trace_det ψ with h | h
    · left; rw [killingForm_gl2, killingForm_gl2, ← map_mul, (h _).1, (h A).1, (h B).1]
    · right
      rw [killingForm_gl2, killingForm_gl2, ← map_mul, (h _).1, (h A).1, (h B).1]
      simp only [map_sub, map_mul, map_ofNat]
  rcases cat_aut_trace_det ψ with h | h
  · refine ⟨fun J => by rw [(h J).1], fun J => by rw [(h J).2],
      fun X _ => ⟨(h X).2, (h X).1⟩, fun A B => ?_⟩
    rw [killingForm_real, killingForm_real]
    rcases hK A B with e | e <;> rw [e]; rw [conj_re]
  · refine ⟨fun J => by rw [(h J).1, conj_re], fun J => by rw [(h J).2, RCLike.norm_conj],
      fun X hX => ⟨by rw [(h X).2, hdetH X hX], by rw [(h X).1, htrH X hX]⟩, fun A B => ?_⟩
    rw [killingForm_real, killingForm_real]
    rcases hK A B with e | e <;> rw [e]; rw [conj_re]

/-! ### `v` and `C` need the dagger: they are not invariant under all real automorphisms -/

/-- The diagonal similarity `G = diag(2,1)`. -/
def Gd : M2 := !![2, 0; 0, 1]
/-- Its inverse. -/
noncomputable def Gdi : M2 := !![1/2, 0; 0, 1]

/-- C3.3 helper: `G G⁻¹ = 1`. -/
theorem Gd_Gdi : Gd * Gdi = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Gd, Gdi]
/-- C3.3 helper: `G⁻¹ G = 1`. -/
theorem Gdi_Gd : Gdi * Gd = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Gd, Gdi]

/-- The inner (non-unitary) `ℂ`-, hence `ℝ`-, algebra automorphism `M ↦ G M G⁻¹`. -/
noncomputable def innerGd : M2 ≃ₐ[ℝ] M2 where
  toFun M := Gd * M * Gdi
  invFun M := Gdi * M * Gd
  left_inv M := by
    simp only [← Matrix.mul_assoc, Gdi_Gd, Matrix.one_mul]
    rw [Matrix.mul_assoc, Gdi_Gd, Matrix.mul_one]
  right_inv M := by
    simp only [← Matrix.mul_assoc, Gd_Gdi, Matrix.one_mul]
    rw [Matrix.mul_assoc, Gd_Gdi, Matrix.mul_one]
  map_mul' A B := by
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Gdi Gd, Gdi_Gd, Matrix.one_mul]
  map_add' A B := by rw [Matrix.mul_add, Matrix.add_mul]
  commutes' r := by
    rw [Algebra.algebraMap_eq_smul_one, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      Gd_Gdi]

/-- C3.3 helper: `Re tr (J Jᴴ) = 6` for `J = [[1,2],[0,1]]`. -/
theorem tr12 : ((!![1, 2; 0, 1] : M2) * (!![1, 2; 0, 1] : M2)ᴴ).trace.re = 6 := by
  rw [trace_fin_two]
  simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]
  norm_num
/-- C3.3 helper: `Re tr (J Jᴴ) = 3` for `J = [[1,1],[0,1]]`. -/
theorem tr11 : ((!![1, 1; 0, 1] : M2) * (!![1, 1; 0, 1] : M2)ᴴ).trace.re = 3 := by
  rw [trace_fin_two]
  simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.conjTranspose_apply]
  norm_num
/-- C3.3 helper: `|det [[1,2],[0,1]]| = 1`. -/
theorem det12 : ‖(!![1, 2; 0, 1] : M2).det‖ = 1 := by simp [det_fin_two]
/-- C3.3 helper: `|det [[1,1],[0,1]]| = 1`. -/
theorem det11 : ‖(!![1, 1; 0, 1] : M2).det‖ = 1 := by simp [det_fin_two]

/-- C3.3 (correction of the paper's "hence `v` and `C` ... carried to themselves by every
isomorphism"): the concurrence `C` (and `v`) is built from the dagger, which is not part of
the real-algebra structure, so it is NOT invariant under every real-algebra automorphism:
for `J = [[1,1],[0,1]]` and the inner automorphism by `diag(2,1)`, `C` changes from `2/3` to
`1/3`. (It is invariant under conjugation, `cat_conj_conc`, and unitary inner maps.) -/
theorem cat_conc_not_aut_invariant :
    ∃ (ψ : M2 ≃ₐ[ℝ] M2) (J : M2), conc (ψ J) ≠ conc J := by
  refine ⟨innerGd, !![1, 1; 0, 1], ?_⟩
  have e : innerGd !![1, 1; 0, 1] = !![1, 2; 0, 1] := by
    show Gd * _ * Gdi = _
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [Gd, Gdi, Matrix.mul_apply, Fin.sum_univ_two]
  rw [e, conc, conc, tr12, tr11, det12, det11]
  norm_num

/-- C3.3 (same correction for `v`): the velocity readout is not invariant under every
real-algebra automorphism either. -/
theorem cat_vel_not_aut_invariant :
    ∃ (ψ : M2 ≃ₐ[ℝ] M2) (J : M2), vel (ψ J) ≠ vel J := by
  refine ⟨innerGd, !![1, 1; 0, 1], ?_⟩
  have e : innerGd !![1, 1; 0, 1] = !![1, 2; 0, 1] := by
    show Gd * _ * Gdi = _
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [Gd, Gdi, Matrix.mul_apply, Fin.sum_univ_two]
  rw [e, vel, vel, tr12, tr11, det12, det11]
  intro h
  have := congrArg (· ^ 2) h
  simp only [div_pow] at this
  rw [Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)] at this
  norm_num at this

end CalChecks.Category

#print axioms CalChecks.Category.M2_scalar_of_central
#print axioms CalChecks.Category.cat_iso_Ips
#print axioms CalChecks.Category.cat_second_iso
#print axioms CalChecks.Category.cat_conj_det
#print axioms CalChecks.Category.cat_conj_killingC
#print axioms CalChecks.Category.cat_conj_retr
#print axioms CalChecks.Category.cat_conj_normdet
#print axioms CalChecks.Category.cat_conj_det_herm
#print axioms CalChecks.Category.conj_herm
#print axioms CalChecks.Category.cat_conj_conc
#print axioms CalChecks.Category.vel_eq
#print axioms CalChecks.Category.cat_conj_vel
#print axioms CalChecks.Category.cat_conj_retr_mul
#print axioms CalChecks.Category.cat_conj_killingR
#print axioms CalChecks.Category.cat_conj_det_ne
#print axioms CalChecks.Category.cat_dict_det_ne
#print axioms CalChecks.Category.cat_conj_killingC_ne
#print axioms CalChecks.Category.cat_fix_I_clinear
#print axioms CalChecks.Category.cat_skolem_noether
#print axioms CalChecks.Category.cat_fix_I_inner
#print axioms CalChecks.Category.cat_two_choices
#print axioms CalChecks.Category.tensor_CC_mul_eq_zero
#print axioms CalChecks.Category.cat_tensor_CC_not_field
#print axioms CalChecks.Category.finrank_M2_tensor_R
#print axioms CalChecks.Category.finrank_M4
#print axioms CalChecks.Category.cat_tensor_R_ne_C

#print axioms CalChecks.Category.cat_aut_classify
#print axioms CalChecks.Category.cat_two_choices_exclusive
#print axioms CalChecks.Category.cat_aut_trace_det
#print axioms CalChecks.Category.cat_aut_real_readouts
#print axioms CalChecks.Category.cat_conc_not_aut_invariant
#print axioms CalChecks.Category.cat_vel_not_aut_invariant
