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

end LorentzCover

#print axioms LorentzCover.congruence_is_lorentz
#print axioms LorentzCover.image_proper_orthochronous
#print axioms LorentzCover.SL2C_double_cover
