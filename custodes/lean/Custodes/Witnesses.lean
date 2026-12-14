import Custodes.Algebra.GluingExamples
import Custodes.Matrix.Smith

/-! # Satisfiability witnesses for cited theorems

Gate G4 requires, for every theorem a paper cites, a theorem `<name>_sat` stating that its
hypotheses hold together (the conclusion dropped). Each witness here is realized by a certificate
the explainer itself uses, so it also shows the hypotheses are met by the paper's own examples. -/

open Matrix Custodes.Gluing Custodes.Gluing.Examples Custodes.Cert

/-- Realized by the octahedral sphere: any complex with `δ₁ δ₀ = 0`. -/
theorem Custodes.Gluing.glue_iff_H1_sat :
    ∃ (K : Type) (_ : Field K) (n0 n1 n2 : ℕ) (d0 : Matrix (Fin n1) (Fin n0) K)
      (d1 : Matrix (Fin n2) (Fin n1) K), d1 * d0 = 0 :=
  ⟨ℚ, inferInstance, 6, 12, 8, sphere_d0, sphere_d1, checkChain_sound sphere_chain⟩

/-- Realized by the torus certificate (`dim Ȟ¹ = 2`). -/
theorem Custodes.Gluing.finrank_H1_of_check_sat :
    ∃ (K : Type) (_ : Field K) (_ : DecidableEq K) (n0 n1 n2 k1 r1 k0 r0 : ℕ)
      (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
      (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
      (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
      (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
      (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K),
      checkH1 d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 = true :=
  ⟨ℚ, inferInstance, inferInstance, _, _, _, _, _, _, _, torus_d0, torus_d1, torus_N1, torus_P1,
    torus_Q1, torus_R1, torus_N0, torus_P0, torus_Q0, torus_R0, torus_H1_cert⟩

/-- Realized by the circle's obstruction certificate. -/
theorem Custodes.Gluing.obstructed_of_check_sat :
    ∃ (K : Type) (_ : Field K) (_ : DecidableEq K) (n0 n1 n2 : ℕ)
      (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K) (y c : Fin n1 → K),
      checkObstruction d0 d1 y c = true :=
  ⟨ℚ, inferInstance, inferInstance, _, _, _, circle_d0, circle_d1, circle_y, circle_c,
    circle_obstruction_cert⟩

/-- The zero cochain is a cocycle on the sphere. -/
theorem Custodes.Gluing.Examples.sphere_glues_sat : ∃ (c : Fin 12 → ℚ), sphere_d1 *ᵥ c = 0 :=
  ⟨0, mulVec_zero _⟩

/-- Realized by the ℝP² Smith certificate. -/
theorem Custodes.Cert.checkSmith_sound_sat :
    ∃ (m n : ℕ) (A : Matrix (Fin m) (Fin n) ℤ) (U Uinv : Matrix (Fin m) (Fin m) ℤ)
      (V Vinv : Matrix (Fin n) (Fin n) ℤ) (d : List ℤ), checkSmith A U Uinv V Vinv d = true :=
  ⟨2, 3, rp2δ1, rp2U, rp2Uinv, rp2V, rp2Vinv, rp2d, rp2_smith⟩
