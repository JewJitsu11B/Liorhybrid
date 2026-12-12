import Physlib.Relativity.SL2C.Cover

/-! Prop 3.13(b), Lorentz part: congruence `G ↦ hGh†` by `h ∈ SL(2,ℂ)` on `Herm(2)` (Minkowski
space, coordinates in the Pauli basis) is the action of `SL(2,ℂ)` through its double cover of the
proper orthochronous (restricted) Lorentz group.

This file restates results of Physlib (`Physlib.Relativity.SL2C.Basic`, `.Cover`); it is kept
separate from `LinAlg.lean`/`LinAlg2.lean` so those depend on Mathlib only. -/

open Matrix MatrixGroups Lorentz

namespace LorentzCover

/-- The Lorentz matrix attached to `M ∈ SL(2,ℂ)` is the matrix, in the Pauli basis of `Herm(2)`,
of the congruence `A ↦ M A M†`; this congruence preserves `det` (the Minkowski form). -/
theorem congruence_is_lorentz (M : SL(2, ℂ)) :
    (SL2C.toLorentzGroup M : Matrix (Fin 1 ⊕ Fin 3) (Fin 1 ⊕ Fin 3) ℝ) =
        LinearMap.toMatrix PauliMatrix.pauliBasis' PauliMatrix.pauliBasis'
          (SL2C.toSelfAdjointMap M) ∧
      (∀ A : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ),
        ((SL2C.toSelfAdjointMap M A : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) :
            Matrix (Fin 2) (Fin 2) ℂ) = (M : Matrix (Fin 2) (Fin 2) ℂ) * A * (M : Matrix (Fin 2) (Fin 2) ℂ)ᴴ ∧
        det ((SL2C.toSelfAdjointMap M A : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) :
            Matrix (Fin 2) (Fin 2) ℂ) = det (A : Matrix (Fin 2) (Fin 2) ℂ)) :=
  ⟨SL2C.toLorentzGroup_eq_pauliBasis' M,
    fun A => ⟨rfl, SL2C.toSelfAdjointMap_apply_det M A⟩⟩

/-- The image of every `M ∈ SL(2,ℂ)` is proper (`det = 1`) and orthochronous. -/
theorem image_proper_orthochronous (M : SL(2, ℂ)) :
    LorentzGroup.IsProper (SL2C.toLorentzGroup M) ∧
      LorentzGroup.IsOrthochronous (SL2C.toLorentzGroup M) :=
  ⟨SL2C.toLorentzGroup_det_one M, SL2C.toLorentzGroup_isOrthochronous M⟩

/-- Prop 3.13(b): `SL(2,ℂ) → SO⁺(1,3)` (the restricted Lorentz group) is a surjective group
homomorphism with kernel `{1, −1}`, i.e. a double cover. -/
theorem SL2C_double_cover :
    Function.Surjective SL2C.toRestrictedLorentzGroup ∧
      ∀ M : SL(2, ℂ), SL2C.toRestrictedLorentzGroup M = 1 ↔
        (M : Matrix (Fin 2) (Fin 2) ℂ) = 1 ∨ (M : Matrix (Fin 2) (Fin 2) ℂ) = -1 := by
  refine ⟨SL2C.toRestrictedLorentzGroup_surjective, fun M => ?_⟩
  rw [← SL2C.toLorentzGroup_eq_one_iff]
  constructor
  · intro h
    have := congrArg Subtype.val h
    exact this
  · intro h
    exact Subtype.ext h

/-! ### The action on the paper's coordinates `ζ` -/

/-- The paper's coordinates on `Herm(2)` (same definition as `LinAlg2.herm2`):
`G(ζ) = [[ζ₀+ζ₃, ζ₁−iζ₂], [ζ₁+iζ₂, ζ₀−ζ₃]] = ζ₀σ₀ + ζ₁σ₁ + ζ₂σ₂ + ζ₃σ₃`. -/
noncomputable def herm2 (z0 z1 z2 z3 : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(z0 + z3 : ℂ), z1 - Complex.I * z2; z1 + Complex.I * z2, z0 - z3]

/-- `herm2` with `ζ` indexed by `Fin 1 ⊕ Fin 3` (time index `inl 0`, space indices `inr i`). -/
noncomputable def H (ζ : Fin 1 ⊕ Fin 3 → ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  herm2 (ζ (Sum.inl 0)) (ζ (Sum.inr 0)) (ζ (Sum.inr 1)) (ζ (Sum.inr 2))

/-- In Physlib's covariant Pauli basis `(σ₀, −σ₁, −σ₂, −σ₃)` the coordinates of `G(ζ)` are `ηζ`. -/
lemma H_eq_sum (ζ : Fin 1 ⊕ Fin 3 → ℝ) :
    H ζ = ∑ i, (minkowskiMatrix *ᵥ ζ) i • ((PauliMatrix.pauliBasis' i :
      selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) : Matrix (Fin 2) (Fin 2) ℂ) := by
  have pb : ∀ i, ((PauliMatrix.pauliBasis' i : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) :
      Matrix (Fin 2) (Fin 2) ℂ) = (PauliMatrix.pauliSelfAdjoint' i).1 := by
    intro i; rw [PauliMatrix.pauliBasis', Module.Basis.coe_mk]
  have p0 : (PauliMatrix.pauliSelfAdjoint' (Sum.inl 0)).1 = !![1, 0; 0, 1] := by
    show (1 : Matrix (Fin 2) (Fin 2) ℂ) = _
    ext a b; fin_cases a <;> fin_cases b <;> rfl
  have p1 : (PauliMatrix.pauliSelfAdjoint' (Sum.inr 0)).1 = -!![0, 1; 1, 0] := rfl
  have p2 : (PauliMatrix.pauliSelfAdjoint' (Sum.inr 1)).1 = -!![0, -Complex.I; Complex.I, 0] := rfl
  have p3 : (PauliMatrix.pauliSelfAdjoint' (Sum.inr 2)).1 = -!![1, 0; 0, -1] := rfl
  simp only [Fintype.sum_sum_type, Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton,
    Fin.sum_univ_three, minkowskiMatrix.mulVec_inl_0, minkowskiMatrix.mulVec_inr_i, pb]
  rw [p0, p1, p2, p3]
  ext a b
  fin_cases a <;> fin_cases b <;>
    simp [H, herm2, Complex.ext_iff]; ring_nf

/-- Linearity: congruence by `M` acts on Pauli-basis coordinates by `Λ = toLorentzGroup M`. -/
lemma congr_sum (M : SL(2, ℂ)) (x : Fin 1 ⊕ Fin 3 → ℝ) :
    (M : Matrix (Fin 2) (Fin 2) ℂ) * (∑ i, x i • ((PauliMatrix.pauliBasis' i :
        selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) : Matrix (Fin 2) (Fin 2) ℂ)) *
        (M : Matrix (Fin 2) (Fin 2) ℂ)ᴴ
      = ∑ j, ((SL2C.toLorentzGroup M).1 *ᵥ x) j • ((PauliMatrix.pauliBasis' j :
        selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) : Matrix (Fin 2) (Fin 2) ℂ) := by
  have key : SL2C.toSelfAdjointMap M (∑ i, x i • PauliMatrix.pauliBasis' i)
      = ∑ j, ((SL2C.toLorentzGroup M).1 *ᵥ x) j • PauliMatrix.pauliBasis' j := by
    rw [map_sum]
    simp only [map_smul, SL2C.toSelfAdjointMap_basis, Finset.smul_sum, smul_smul]
    rw [Finset.sum_comm]
    simp only [mulVec, dotProduct, Finset.sum_smul]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    rw [mul_comm]
  have := congrArg Subtype.val key
  simp only [SL2C.toSelfAdjointMap_apply_coe, AddSubgroup.val_finsetSum,
    selfAdjoint.val_smul] at this
  exact this

/-- `Λ' = η Λ η` as an element of the Lorentz group. -/
noncomputable def lam' (M : SL(2, ℂ)) : LorentzGroup 3 :=
  LorentzGroup.parity * SL2C.toLorentzGroup M * LorentzGroup.parity

lemma parity_mul_parity : (LorentzGroup.parity : LorentzGroup 3) * LorentzGroup.parity = 1 :=
  Subtype.ext minkowskiMatrix.sq

/-- Conjugation by parity preserves the restricted (proper orthochronous) Lorentz group. -/
lemma parity_conj_mem (Λ : LorentzGroup 3) (h : Λ ∈ LorentzGroup.restricted 3) :
    LorentzGroup.parity * Λ * LorentzGroup.parity ∈ LorentzGroup.restricted 3 := by
  obtain ⟨hp, ho⟩ := h
  refine ⟨?_, ?_⟩
  · show (LorentzGroup.parity * Λ * LorentzGroup.parity).1.det = 1
    rw [lorentzGroupIsGroup_mul_coe, lorentzGroupIsGroup_mul_coe,
      det_mul, det_mul]
    have : (LorentzGroup.parity : LorentzGroup 3).1.det = (-1) ^ 3 :=
      minkowskiMatrix.det_eq_neg_one_pow_d
    rw [this, hp]; norm_num
  · show 0 ≤ (LorentzGroup.parity * Λ * LorentzGroup.parity).1 (Sum.inl 0) (Sum.inl 0)
    rw [lorentzGroupIsGroup_mul_coe, lorentzGroupIsGroup_mul_coe]
    show 0 ≤ (minkowskiMatrix * Λ.1 * minkowskiMatrix : Matrix (Fin 1 ⊕ Fin 3) (Fin 1 ⊕ Fin 3) ℝ)
      (Sum.inl 0) (Sum.inl 0)
    rw [minkowskiMatrix.as_diagonal, mul_diagonal, diagonal_mul]
    have ho' : 0 ≤ Λ.1 (Sum.inl 0) (Sum.inl 0) := ho
    simpa using ho'

theorem lam'_mem (M : SL(2, ℂ)) : lam' M ∈ LorentzGroup.restricted 3 :=
  parity_conj_mem _ (SL2C.toRestrictedLorentzGroup M).2

/-- Prop 3.13(b), in the paper's coordinates: for `M ∈ SL(2,ℂ)`,
`M G(ζ) M† = G(Λ'ζ)` with `Λ' = ηΛη`, `Λ = toLorentzGroup M`, and `Λ'` proper orthochronous. -/
theorem congr_herm2 (M : SL(2, ℂ)) (ζ : Fin 1 ⊕ Fin 3 → ℝ) :
    (M : Matrix (Fin 2) (Fin 2) ℂ) * H ζ * (M : Matrix (Fin 2) (Fin 2) ℂ)ᴴ = H ((lam' M).1 *ᵥ ζ) ∧
      lam' M ∈ LorentzGroup.restricted 3 := by
  refine ⟨?_, lam'_mem M⟩
  have hl : (lam' M).1 = minkowskiMatrix * (SL2C.toLorentzGroup M).1 * minkowskiMatrix := by
    simp only [lam', lorentzGroupIsGroup_mul_coe]; rfl
  have hv : (SL2C.toLorentzGroup M).1 *ᵥ (minkowskiMatrix *ᵥ ζ)
      = minkowskiMatrix *ᵥ ((lam' M).1 *ᵥ ζ) := by
    rw [hl, mulVec_mulVec, mulVec_mulVec, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
      minkowskiMatrix.sq, Matrix.one_mul]
  rw [H_eq_sum, congr_sum, H_eq_sum, hv]

/-- The map `M ↦ Λ'` as a homomorphism `SL(2,ℂ) → SO⁺(1,3)`. -/
noncomputable def toRestrictedPaper : SL(2, ℂ) →* LorentzGroup.restricted 3 where
  toFun M := ⟨lam' M, lam'_mem M⟩
  map_one' := by
    apply Subtype.ext
    simp only [lam', map_one, mul_one, OneMemClass.coe_one]
    exact parity_mul_parity
  map_mul' A B := by
    apply Subtype.ext
    simp only [lam', map_mul, Subgroup.coe_mul]
    calc LorentzGroup.parity * (SL2C.toLorentzGroup A * SL2C.toLorentzGroup B) *
          LorentzGroup.parity
        = LorentzGroup.parity * SL2C.toLorentzGroup A * (LorentzGroup.parity *
          LorentzGroup.parity) * SL2C.toLorentzGroup B * LorentzGroup.parity := by
          rw [parity_mul_parity]; group
      _ = _ := by group

/-- Prop 3.13(b): congruence by `SL(2,ℂ)` acts on the paper's `ζ` through `toRestrictedPaper`,
which is surjective onto the proper orthochronous Lorentz group with kernel `{1, −1}`: a double
cover. -/
theorem paper_double_cover :
    (∀ M : SL(2, ℂ), ∀ ζ, (M : Matrix (Fin 2) (Fin 2) ℂ) * H ζ * (M : Matrix (Fin 2) (Fin 2) ℂ)ᴴ
        = H (((toRestrictedPaper M : LorentzGroup 3)).1 *ᵥ ζ)) ∧
      Function.Surjective toRestrictedPaper ∧
      ∀ M : SL(2, ℂ), toRestrictedPaper M = 1 ↔
        (M : Matrix (Fin 2) (Fin 2) ℂ) = 1 ∨ (M : Matrix (Fin 2) (Fin 2) ℂ) = -1 := by
  refine ⟨fun M ζ => (congr_herm2 M ζ).1, ?_, fun M => ?_⟩
  · intro Λ
    obtain ⟨M, hM⟩ := SL2C.toRestrictedLorentzGroup_surjective
      ⟨LorentzGroup.parity * Λ.1 * LorentzGroup.parity, parity_conj_mem _ Λ.2⟩
    refine ⟨M, Subtype.ext ?_⟩
    have := congrArg Subtype.val hM
    show lam' M = Λ.1
    simp only [lam']
    rw [show SL2C.toLorentzGroup M = (SL2C.toRestrictedLorentzGroup M).1 from rfl, this]
    calc LorentzGroup.parity * (LorentzGroup.parity * Λ.1 * LorentzGroup.parity) *
          LorentzGroup.parity
        = (LorentzGroup.parity * LorentzGroup.parity) * Λ.1 *
          (LorentzGroup.parity * LorentzGroup.parity) := by group
      _ = Λ.1 := by rw [parity_mul_parity]; group
  · rw [← SL2C.toLorentzGroup_eq_one_iff]
    constructor
    · intro h
      have h1 : lam' M = 1 := congrArg Subtype.val h
      calc SL2C.toLorentzGroup M
          = LorentzGroup.parity * lam' M * LorentzGroup.parity := by
            simp only [lam']
            calc SL2C.toLorentzGroup M
                = (LorentzGroup.parity * LorentzGroup.parity) * SL2C.toLorentzGroup M *
                  (LorentzGroup.parity * LorentzGroup.parity) := by rw [parity_mul_parity]; group
              _ = _ := by group
        _ = 1 := by rw [h1, mul_one, parity_mul_parity]
    · intro h
      apply Subtype.ext
      show lam' M = 1
      simp only [lam', h, mul_one, parity_mul_parity]

end LorentzCover

#print axioms LorentzCover.congruence_is_lorentz
#print axioms LorentzCover.image_proper_orthochronous
#print axioms LorentzCover.SL2C_double_cover
#print axioms LorentzCover.H_eq_sum
#print axioms LorentzCover.congr_sum
#print axioms LorentzCover.parity_conj_mem
#print axioms LorentzCover.lam'_mem
#print axioms LorentzCover.congr_herm2
#print axioms LorentzCover.paper_double_cover
