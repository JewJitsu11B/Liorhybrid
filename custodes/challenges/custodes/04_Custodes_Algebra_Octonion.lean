import Mathlib.Algebra.Quaternion
-- Challenge definitions from Custodes.Algebra.Octonion (bootstrapped from the library by tools/challenge_bootstrap.py;
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt).
section
/-
Octonions by Cayley–Dickson over the quaternions, for any commutative ring R:
  (a, b)(c, d) = (a c − d̄ b, d a + b c̄).

Proven for all elements (not placeholders): left and right alternativity, flexibility, and
multiplicativity of the norm N(a, b) = N(a) + N(b). Over ℚ, decided by the kernel: the algebra is
not associative, and exactly 7 of the 35 triples of distinct imaginary units associate (the lines
of the Fano plane), which is the 7/35 = 1/5 of `ProofHierarchy.Octonions.deficiency_ratio`.
-/

namespace Custodes

open Quaternion

/-- An octonion: a pair of quaternions. -/
@[ext] structure Oct (R : Type*) [CommRing R] where
  a : ℍ[R]
  b : ℍ[R]

namespace Oct

variable {R : Type*} [CommRing R]

instance _root_.Custodes.Oct.instZero : Zero (Oct R) := ⟨⟨0, 0⟩⟩
instance _root_.Custodes.Oct.instOne : One (Oct R) := ⟨⟨1, 0⟩⟩
instance _root_.Custodes.Oct.instAdd : Add (Oct R) := ⟨fun x y => ⟨x.a + y.a, x.b + y.b⟩⟩
instance _root_.Custodes.Oct.instNeg : Neg (Oct R) := ⟨fun x => ⟨-x.a, -x.b⟩⟩
instance _root_.Custodes.Oct.instSub : Sub (Oct R) := ⟨fun x y => ⟨x.a - y.a, x.b - y.b⟩⟩
instance _root_.Custodes.Oct.instMul : Mul (Oct R) := ⟨fun x y => ⟨x.a * y.a - star y.b * x.b, y.b * x.a + x.b * star y.a⟩⟩
instance _root_.Custodes.Oct.instStar : Star (Oct R) := ⟨fun x => ⟨star x.a, -x.b⟩⟩

@[simp] lemma mul_a (x y : Oct R) : (x * y).a = x.a * y.a - star y.b * x.b := sorry
@[simp] lemma mul_b (x y : Oct R) : (x * y).b = y.b * x.a + x.b * star y.a := sorry
/-- Norm. -/
def N (x : Oct R) : R := normSq x.a + normSq x.b

/-- Componentwise equality is the equality of octonions. -/
lemma ext_iff' (x y : Oct R) : x = y ↔
    x.a.re = y.a.re ∧ x.a.imI = y.a.imI ∧ x.a.imJ = y.a.imJ ∧ x.a.imK = y.a.imK ∧
    x.b.re = y.b.re ∧ x.b.imI = y.b.imI ∧ x.b.imJ = y.b.imJ ∧ x.b.imK = y.b.imK := sorry
instance _root_.Custodes.Oct.instDecidableEq [DecidableEq R] : DecidableEq (Oct R) := fun x y => decidable_of_iff _ (ext_iff' x y).symm

/-- Prove an identity of octonions by expanding all 8 coordinates. -/
macro "oct_ring" : tactic => `(tactic| (
  rw [ext_iff']
  simp only [mul_a, mul_b, QuaternionAlgebra.re_mul, QuaternionAlgebra.imI_mul,
    QuaternionAlgebra.imJ_mul, QuaternionAlgebra.imK_mul, QuaternionAlgebra.re_sub,
    QuaternionAlgebra.imI_sub, QuaternionAlgebra.imJ_sub, QuaternionAlgebra.imK_sub,
    QuaternionAlgebra.re_add, QuaternionAlgebra.imI_add, QuaternionAlgebra.imJ_add,
    QuaternionAlgebra.imK_add, QuaternionAlgebra.re_star, QuaternionAlgebra.imI_star,
    QuaternionAlgebra.imJ_star, QuaternionAlgebra.imK_star]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> ring))

lemma alt_left_challenge_stmt (x y : Oct R) : (x * x) * y = x * (x * y) := sorry
lemma alt_right (x y : Oct R) : (y * x) * x = y * (x * x) := sorry
lemma flexible (x y : Oct R) : (x * y) * x = x * (y * x) := sorry
lemma N_mul_challenge_stmt (x y : Oct R) : N (x * y) = N x * N y := sorry
/-! ### Units over ℚ -/

/-- Basis unit `e k`, `k = 0..7`: 1, i, j, k of the first quaternion, then ℓ, iℓ, jℓ, kℓ. -/
def unit (k : Fin 8) : Oct ℚ :=
  match k with
  | 0 => ⟨⟨1, 0, 0, 0⟩, 0⟩ | 1 => ⟨⟨0, 1, 0, 0⟩, 0⟩ | 2 => ⟨⟨0, 0, 1, 0⟩, 0⟩
  | 3 => ⟨⟨0, 0, 0, 1⟩, 0⟩ | 4 => ⟨0, ⟨1, 0, 0, 0⟩⟩ | 5 => ⟨0, ⟨0, 1, 0, 0⟩⟩
  | 6 => ⟨0, ⟨0, 0, 1, 0⟩⟩ | 7 => ⟨0, ⟨0, 0, 0, 1⟩⟩

lemma not_associative_challenge_stmt : (unit 1 * unit 2) * unit 4 ≠ unit 1 * (unit 2 * unit 4) := sorry
lemma imaginary_units_sq : ∀ k : Fin 7, unit k.succ * unit k.succ = -1 := sorry
/-- Whether three imaginary units associate. -/
def assoc3 (i j k : Fin 7) : Bool :=
  decide ((unit i.succ * unit j.succ) * unit k.succ = unit i.succ * (unit j.succ * unit k.succ))

/-- Unordered triples of distinct imaginary units: 35 = C(7,3). -/
def triples : Finset (Fin 7 × Fin 7 × Fin 7) :=
  Finset.univ.filter fun t => t.1 < t.2.1 ∧ t.2.1 < t.2.2

lemma card_triples : triples.card = 35 := sorry
/-- Exactly 7 of them associate: the lines of the Fano plane. -/
lemma card_associative_triples : (triples.filter fun t => assoc3 t.1 t.2.1 t.2.2).card = 7 := sorry
/-- The other 28 anti-associate: (eᵢeⱼ)eₖ = −eᵢ(eⱼeₖ). -/
lemma antiassociative_rest : ∀ t ∈ triples, assoc3 t.1 t.2.1 t.2.2 = false →
    (unit t.1.succ * unit t.2.1.succ) * unit t.2.2.succ =
      -(unit t.1.succ * (unit t.2.1.succ * unit t.2.2.succ)) := sorry
end Oct
end Custodes
end
