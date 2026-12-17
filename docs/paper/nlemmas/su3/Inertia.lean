import Mathlib

/-! Inertia of deficit encodings and the Herm(2) light cone (Section 3.2). -/

open Matrix
open scoped ComplexOrder

namespace Inertia

/-- The diagonal deficit encoding of a cube vertex: entry `i` is `1` iff desideratum `i` is missing. -/
noncomputable def encode (v : Fin 3 → Bool) : Matrix (Fin 3) (Fin 3) ℂ :=
  diagonal fun i => if v i then 0 else 1

/-- The deficit number: how many coordinates are missing. -/
def N (v : Fin 3 → Bool) : ℕ := (Finset.univ.filter fun i => v i = false).card

/-- Prop 3.12(a): the encoding is positive semidefinite. -/
theorem encode_posSemidef (v : Fin 3 → Bool) : (encode v).PosSemidef := by
  unfold encode
  refine PosSemidef.diagonal ?_
  intro i
  show (0 : ℂ) ≤ if v i = true then 0 else 1
  split_ifs <;> norm_num

/-- Prop 3.12(a): its rank is the deficit number. -/
theorem encode_rank (v : Fin 3 → Bool) : (encode v).rank = N v := by
  unfold encode N
  rw [rank_diagonal, Fintype.card_subtype]
  congr 1
  ext i
  by_cases h : v i <;> simp [h]

/-- Prop 3.12(b): congruence by an invertible matrix preserves rank. -/
theorem congr_rank {n : Type*} [Fintype n] [DecidableEq n] (A G : Matrix n n ℂ)
    (hA : IsUnit A.det) : (A * G * Aᴴ).rank = G.rank := by
  have hA' : IsUnit Aᴴ.det := by
    rw [det_conjTranspose]; exact hA.star
  rw [rank_mul_eq_left_of_isUnit_det _ _ hA', rank_mul_eq_right_of_isUnit_det _ _ hA]

/-- Prop 3.12(b): congruence preserves positive semidefiniteness. -/
theorem congr_posSemidef {n : Type*} [Fintype n] [DecidableEq n] (A G : Matrix n n ℂ)
    (hG : G.PosSemidef) : (A * G * Aᴴ).PosSemidef :=
  hG.mul_mul_conjTranspose_same A

/-- Prop 3.12(b): hence the deficit number of a vertex is a congruence invariant. -/
theorem N_congr_invariant (v : Fin 3 → Bool) (A : Matrix (Fin 3) (Fin 3) ℂ)
    (hA : IsUnit A.det) : (A * encode v * Aᴴ).rank = N v := by
  rw [congr_rank _ _ hA, encode_rank]

/-- Prop 3.12(b): no invertible congruence sends an encoding with `N ≥ 1` to `0`. -/
theorem no_congr_to_zero (v : Fin 3 → Bool) (hv : 1 ≤ N v) (A : Matrix (Fin 3) (Fin 3) ℂ)
    (hA : IsUnit A.det) : A * encode v * Aᴴ ≠ 0 := by
  intro h
  have := N_congr_invariant v A hA
  rw [h, rank_zero] at this
  omega

/-- Prop 3.13(a): the determinant on Herm(2) is the Minkowski form. -/
theorem herm2_det (t x y z : ℝ) :
    (!![(t + z : ℂ), x - Complex.I * y; x + Complex.I * y, t - z]).det
      = ((t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 : ℝ) : ℂ) := by
  rw [det_fin_two_of]
  push_cast
  ring_nf
  rw [Complex.I_sq]
  ring

/-- Props 3.12(d), 3.13(c): congruence of a complex matrix by a real diagonal matrix rescales entry (i, j) by a i * a j. -/
theorem diag_congr_entry {n : Type*} [Fintype n] [DecidableEq n] (a : n → ℝ)
    (G : Matrix n n ℂ) (i j : n) :
    (diagonal (fun k => (a k : ℂ)) * G * (diagonal (fun k => (a k : ℂ)))ᴴ) i j
      = (a i : ℂ) * (a j : ℂ) * G i j := by
  rw [diagonal_conjTranspose, mul_diagonal, diagonal_mul]
  simp [Complex.conj_ofReal]
  ring

/-- On the diagonal (Born weights before normalisation): (hGh†)ᵢᵢ = aᵢ² Gᵢᵢ. -/
theorem diag_congr_apply {n : Type*} [Fintype n] [DecidableEq n] (a : n → ℝ)
    (G : Matrix n n ℂ) (i : n) :
    (diagonal (fun k => (a k : ℂ)) * G * (diagonal (fun k => (a k : ℂ)))ᴴ) i i
      = ((a i ^ 2 : ℝ) : ℂ) * G i i := by
  rw [diag_congr_entry]; push_cast; ring

end Inertia

#print axioms Inertia.encode_posSemidef
#print axioms Inertia.encode_rank
#print axioms Inertia.congr_rank
#print axioms Inertia.congr_posSemidef
#print axioms Inertia.N_congr_invariant
#print axioms Inertia.no_congr_to_zero
#print axioms Inertia.herm2_det
#print axioms Inertia.diag_congr_entry
#print axioms Inertia.diag_congr_apply
