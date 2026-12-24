import Custodes.Algebra.Gluing
import Custodes.Algebra.NonAbelian
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith

/-! # Registrations of images around a loop

Several images show parts of one object, and a registration says for a pair of them how the coordinates of one become the
coordinates of the other. When do pairwise registrations fit into one common frame, and by how much must they be off when they
do not? This is the gluing problem of `Gluing.lean` and `NonAbelian.lean`, with registrations as transition functions.

**Order convention.** `g i j` carries coordinates of section `j` into section `i`, so `p_i = g i j p_j`. The product along a path
is taken from left to right and carries what stands at the end of the path back to its start. The composed registration of the
sections 0 and 2 is therefore `g 0 1 * g 1 2`; `g 1 2 * g 0 1` is the common mistake of order.

* `closes_iff`: three pairwise registrations fit into one frame exactly when the direct one is the composed one, in this order.
* `closing_loop`, `open_loop`: a rotation and a shift in both orders. The second leaves the shift (-2/5, 4/5) around the loop, so
  no point has one position (`open_loop_moves_every_point`).
* `no_common_frame`: a loop that is not 1 rules out common frames, also in a larger group, for example with real entries.
* `misclosure_bound`: for shifts, how large the errors must be when the offsets do not add up around a loop.
* `serial_sections_best`, `routes_disagree`: three sections whose offsets miss by 3/2 pixels, and two routes of conversion that
  differ by one pixel.

What is not said: that the registrations of a loop that closes are right, since errors can cancel; which registration of an open
loop is wrong; anything about an image. All numbers are constructed. The open triangle is not declared as a triple overlap of the
cover: nobody has checked it, and a cocycle condition on it would be false here.

`python/check_imaging_loops.py` decides the same examples on points, without group laws. It multiplies matrices only to test that each
stated inverse is the inverse of its registration. -/

namespace Custodes.Imaging.Loop

open Matrix Custodes.NonAbelian

section General

variable {G H : Type*} [Group G] [Group H]

/-- A homomorphism carries the product along a path to the product of the images. -/
theorem hol_map {n : ℕ} (φ : G →* H) (g : Fin n → Fin n → G) :
    ∀ (a : Fin n) (p : List (Fin n × Bool)), hol (fun i j => φ (g i j)) a p = φ (hol g a p)
  | _, [] => by simp [hol]
  | a, (b, f) :: p => by
    have ih := hol_map φ g b p
    cases f <;> simp [hol, step, ih]

/-- A loop that is not 1 rules out common frames, also after the registrations are read in a larger group. How large the misfit
is it does not say. -/
theorem no_common_frame {n : ℕ} {N : Nerve n} {g : Fin n → Fin n → G} {a : Fin n} {p : List (Fin n × Bool)}
    (hp : onEdges N a p = true) (hc : endpt a p = a) (hne : hol g a p ≠ 1) (φ : G →* H)
    (hφ : Function.Injective φ) : ¬ IsTrivial N (fun i j => φ (g i j)) :=
  not_trivial_of_hol hp hc (by rw [hol_map]; intro h; exact hne (hφ (by rw [h, map_one])))

/-- Three sections, registered pair by pair. No triple overlap is declared: nobody has checked the triangle. -/
def sections : Nerve 3 := ⟨[(0, 1), (1, 2), (0, 2)], []⟩

/-- From 0 to 1, on to 2, and back to 0 against the direct registration. -/
def around : List (Fin 3 × Bool) := [(1, true), (2, true), (0, false)]

/-- The registrations `x` of 0 and 1, `y` of 1 and 2, `z` of 0 and 2. -/
def pairs (x y z : G) (i j : Fin 3) : G :=
  if i = 0 ∧ j = 1 then x else if i = 1 ∧ j = 2 then y else if i = 0 ∧ j = 2 then z else 1

theorem hol_pairs (x y z : G) : hol (pairs x y z) 0 around = x * y * z⁻¹ := by
  show x * (y * (z⁻¹ * 1)) = x * y * z⁻¹
  rw [mul_one, mul_assoc]

/-- Three pairwise registrations fit into one frame exactly when the direct one is the composed one. That they are right is not
said: three errors can cancel. -/
theorem closes_iff (x y z : G) : IsTrivial sections (pairs x y z) ↔ z = x * y := by
  constructor
  · intro h
    by_contra hne
    exact not_trivial_of_hol (a := 0) (p := around) (by decide) (by decide)
      (by rw [hol_pairs]; intro h'; exact hne (mul_inv_eq_one.1 h').symm) h
  · rintro rfl
    refine ⟨![1, x⁻¹, (x * y)⁻¹], ?_⟩
    intro e he
    simp only [sections, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl <;> simp [pairs]

end General

/-! ## A rotation and a shift -/

/-- A registration in homogeneous coordinates: an invertible 3 × 3 matrix together with its inverse. -/
abbrev Registration := (Matrix (Fin 3) (Fin 3) ℚ)ˣ

def shift (x y : ℚ) : Registration :=
  ⟨!![1, 0, x; 0, 1, y; 0, 0, 1], !![1, 0, -x; 0, 1, -y; 0, 0, 1],
    by ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_three],
    by ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_three]⟩

def rot : Registration :=
  ⟨!![3/5, -4/5, 0; 4/5, 3/5, 0; 0, 0, 1], !![3/5, 4/5, 0; -4/5, 3/5, 0; 0, 0, 1], by decide +kernel, by decide +kernel⟩

/-- The direct registration of 0 and 2 that agrees with the way through 1. -/
def direct : Registration :=
  ⟨!![3/5, -4/5, 3/5; 4/5, 3/5, 4/5; 0, 0, 1], !![3/5, 4/5, -1; -4/5, 3/5, 0; 0, 0, 1], by decide +kernel, by decide +kernel⟩

/-- The direct registration with the two steps in the wrong order. -/
def swapped : Registration :=
  ⟨!![3/5, -4/5, 1; 4/5, 3/5, 0; 0, 0, 1], !![3/5, 4/5, -3/5; -4/5, 3/5, 4/5; 0, 0, 1], by decide +kernel, by decide +kernel⟩

/-- In the composed order the loop closes. -/
theorem closing_loop : direct = rot * shift 1 0 ∧ hol (pairs rot (shift 1 0) direct) 0 around = 1 ∧
    IsTrivial sections (pairs rot (shift 1 0) direct) := by
  have h : direct = rot * shift 1 0 := Units.ext (by decide +kernel)
  exact ⟨h, by rw [hol_pairs, h, mul_inv_cancel], (closes_iff _ _ _).2 h⟩

/-- In the other order a shift is left over, and there is no common frame. -/
theorem open_loop : swapped = shift 1 0 * rot ∧
    hol (pairs rot (shift 1 0) swapped) 0 around = shift (-2/5) (4/5) ∧
      ¬ IsTrivial sections (pairs rot (shift 1 0) swapped) :=
  ⟨Units.ext (by decide +kernel), Units.ext (by decide +kernel), fun h =>
    absurd (congrArg Units.val ((closes_iff _ _ _).1 h)) (by decide +kernel)⟩

/-- Carried around the open loop, every point comes back 2/5 to the left and 4/5 up. -/
theorem open_loop_moves_every_point (x y : ℚ) :
    (hol (pairs rot (shift 1 0) swapped) 0 around).val *ᵥ ![x, y, 1] = ![x - 2/5, y + 4/5, 1] := by
  rw [open_loop.2.1]
  ext i
  fin_cases i
  · simp [shift, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring
  · simp [shift, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  · simp [shift, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

/-! ## Shifts only -/

/-- Shifts only. Rows: the pairs 01, 12, 02 of three sections; the value is `t j - t i`. -/
def d3 : Matrix (Fin 3) (Fin 3) ℚ := !![-1, 1, 0; 0, -1, 1; -1, 0, 1]

/-- Two routes from 0 to 3. Rows: 01, 12, 23 (three steps) and 03 (one step). -/
def d4 : Matrix (Fin 4) (Fin 4) ℚ := !![-1, 1, 0, 0; 0, -1, 1, 0; 0, 0, -1, 1; -1, 0, 0, 1]

/-- If some placement brings every pair to within `ε` of its offset, the weighted sum of the offsets around the loop is at most
`ε` times the size of the weights. A larger sum refutes `ε`; a small sum shows nothing about the errors. -/
theorem misclosure_bound {m n : ℕ} (d : Matrix (Fin m) (Fin n) ℚ) (y c : Fin m → ℚ) (hy : y ᵥ* d = 0)
    (t : Fin n → ℚ) (ε : ℚ) (h : ∀ e, |(d *ᵥ t) e - c e| ≤ ε) : |y ⬝ᵥ c| ≤ ε * ∑ e, |y e| := by
  have h0 : y ⬝ᵥ (d *ᵥ t) = 0 := by rw [dotProduct_mulVec, hy, zero_dotProduct]
  have e : y ⬝ᵥ c = - ∑ e, y e * ((d *ᵥ t) e - c e) := by
    have h1 : ∑ e, y e * (d *ᵥ t) e = 0 := h0
    simp only [mul_sub, Finset.sum_sub_distrib, h1, zero_sub, neg_neg]
    rfl
  rw [e, abs_neg, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun e _ => ?_)
  rw [abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_right (h e) (abs_nonneg _)

/-- The offsets 1, 1/2 and 0 of three sections miss by 3/2 around the loop, so no placement fits all three. Which pair is wrong is
not said. -/
theorem serial_sections_do_not_close : (![1, 1, -1] : Fin 3 → ℚ) ᵥ* d3 = 0 ∧
    (![1, 1, -1] : Fin 3 → ℚ) ⬝ᵥ ![1, 1/2, 0] = 3/2 ∧ ¬ ∃ t : Fin 3 → ℚ, d3 *ᵥ t = ![1, 1/2, 0] :=
  ⟨by decide +kernel, by decide +kernel, (Custodes.Gluing.obstructed_of_check
    (d1 := (0 : Matrix (Fin 0) (Fin 3) ℚ)) (y := ![1, 1, -1]) (by decide +kernel)).2⟩

/-- For these offsets some pair is off by at least 1/2 in every placement, and one placement reaches 1/2. -/
theorem serial_sections_best : (∀ t : Fin 3 → ℚ, ∃ e, 1/2 ≤ |(d3 *ᵥ t) e - (![1, 1/2, 0] : Fin 3 → ℚ) e|) ∧
    ∀ e, |(d3 *ᵥ ![0, 1/2, 1/2]) e - (![1, 1/2, 0] : Fin 3 → ℚ) e| ≤ 1/2 := by
  refine ⟨fun t => ?_, by decide +kernel⟩
  by_contra hh
  push Not at hh
  have a0 := abs_lt.1 (hh 0)
  have a1 := abs_lt.1 (hh 1)
  have a2 := abs_lt.1 (hh 2)
  simp [d3, Matrix.mulVec, dotProduct, Fin.sum_univ_three] at a0 a1 a2
  linarith [a0.1, a0.2, a1.1, a1.2, a2.1, a2.2]

/-- With 3/2 in place of 0 the three offsets fit. -/
theorem serial_sections_close : d3 *ᵥ ![0, 1, 3/2] = ![1, 1/2, 3/2] := by decide +kernel

/-- Three steps of one pixel against two pixels directly: no placement fits both routes, they differ by one pixel. Which route is
right is not said. -/
theorem routes_disagree : (![1, 1, 1, -1] : Fin 4 → ℚ) ᵥ* d4 = 0 ∧
    (![1, 1, 1, -1] : Fin 4 → ℚ) ⬝ᵥ ![1, 1, 1, 2] = 1 ∧ ¬ ∃ t : Fin 4 → ℚ, d4 *ᵥ t = ![1, 1, 1, 2] :=
  ⟨by decide +kernel, by decide +kernel, (Custodes.Gluing.obstructed_of_check
    (d1 := (0 : Matrix (Fin 0) (Fin 4) ℚ)) (y := ![1, 1, 1, -1]) (by decide +kernel)).2⟩

/-- Against three pixels directly the two routes agree. -/
theorem routes_agree : d4 *ᵥ ![0, 1, 2, 3] = ![1, 1, 1, 3] := by decide +kernel

end Custodes.Imaging.Loop
