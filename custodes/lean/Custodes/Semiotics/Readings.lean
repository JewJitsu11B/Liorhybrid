import Custodes.Algebra.NonAbelianExamples
import Mathlib.Algebra.Group.Action.Defs
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.LinearCombination

/-! # Readings of a sign: is there one common reading?

Several communities read the same sign. On every overlap of two communities a stated relabeling says how a reading of the one
is turned into a reading of the other. A global reading gives every community a reading so that all relabelings agree with it.

* In general (`hol_reads`, `no_global_of_loop`, `global_of_trivial`): a global reading is carried around a path by the product
  of the relabelings, so a loop that keeps no reading rules out every global reading. A loop that is not 1 does not:
  `perm_loop_with_reading` has one global reading and no common relabeling.
* One cyclic scale of length `p`, three communities (`scale_iff`): offsets on the three overlaps come from one scale exactly
  when they add up around the triangle.
* Three readings and their six relabelings (`act`), three communities: a table with a global reading (`perm_coherent`), one
  whose overlaps agree two at a time and not all three (`perm_slogan`, the shipped table `circle_g`), and one whose loop is not
  1 but keeps one reading (`perm_loop_with_reading`).

Order: `g i j` belongs to the edge `(i, j)` and carries what stands at `j` into the terms of `i`. A product along a path is
taken from left to right and carries what stands at its end back to its start (`hol` of `Custodes.NonAbelian`). For the scale
the same convention reads `t j - t i = c i j`, which is why `act (r k) x = x - k`.

The theorems are about the stated tables of relabelings only. They do not say what the sign means, that any community reads it
so, or why. The tables are constructed. `python/check_readings.py` decides them again without Lean. -/

namespace Custodes.Semiotics.Readings

open Custodes.NonAbelian

/-! ## Any group, any readings, any overlaps -/

section General

variable {G X : Type*} [Group G] [MulAction G X] {n : ℕ}

/-- A global reading: a reading for every community, and on every overlap the relabeling turns one into the other. -/
def IsGlobal (N : Nerve n) (g : Fin n → Fin n → G) (ρ : Fin n → X) : Prop :=
  ∀ e ∈ N.edges, ρ e.1 = g e.1 e.2 • ρ e.2

def checkGlobal [DecidableEq X] (N : Nerve n) (g : Fin n → Fin n → G) (ρ : Fin n → X) : Bool :=
  decide (∀ e ∈ N.edges, ρ e.1 = g e.1 e.2 • ρ e.2)

theorem global_of_check [DecidableEq X] {N : Nerve n} {g : Fin n → Fin n → G} {ρ : Fin n → X}
    (c : checkGlobal N g ρ = true) : IsGlobal N g ρ := by
  unfold IsGlobal; exact of_decide_eq_true c

/-- Along a path a global reading is carried exactly by the product of the relabelings. -/
theorem hol_reads {N : Nerve n} {g : Fin n → Fin n → G} {ρ : Fin n → X} (h : IsGlobal N g ρ) :
    ∀ (a : Fin n) (p : List (Fin n × Bool)), onEdges N a p = true → ρ a = hol g a p • ρ (endpt a p)
  | a, [], _ => by simp [hol, endpt]
  | a, (b, f) :: p, hp => by
    simp only [onEdges, Bool.and_eq_true] at hp
    have ih := hol_reads h b p hp.2
    simp only [hol, endpt, mul_smul, ← ih]
    cases f with
    | true => exact h (a, b) (by simpa using hp.1)
    | false =>
      show ρ a = (g b a)⁻¹ • ρ b
      rw [eq_inv_smul_iff]
      exact (h (b, a) (by simpa using hp.1)).symm

/-- The obstruction, about readings: a loop that keeps no reading rules out every global reading. -/
theorem no_global_of_loop {N : Nerve n} {g : Fin n → Fin n → G} {a : Fin n} {p : List (Fin n × Bool)}
    (hp : onEdges N a p = true) (hc : endpt a p = a) (hf : ∀ x : X, hol g a p • x ≠ x) :
    ¬ ∃ ρ : Fin n → X, IsGlobal N g ρ := by
  rintro ⟨ρ, h⟩
  have := hol_reads h a p hp
  rw [hc] at this
  exact hf (ρ a) this.symm

/-- If the communities differ only by a relabeling each, every reading extends to a global one. The converse is false:
`perm_loop_with_reading`. -/
theorem global_of_trivial {N : Nerve n} {g : Fin n → Fin n → G} (h : IsTrivial N g) (x : X) :
    ∃ ρ : Fin n → X, IsGlobal N g ρ := by
  obtain ⟨h, hh⟩ := h
  refine ⟨fun i => h i • x, fun e he => ?_⟩
  simp only [hh e he, mul_one, mul_smul, inv_smul_smul]

/-- A table of relabelings as a function; `covers` says that the table has every edge, in order, and no other. -/
def ofTable (t : List ((Fin n × Fin n) × G)) (i j : Fin n) : G := (t.lookup (i, j)).getD 1

def covers (N : Nerve n) (t : List ((Fin n × Fin n) × G)) : Bool := decide (t.map Prod.fst = N.edges)

end General

/-! ## One cyclic scale, three communities -/

section Scale

open Matrix

/-- Rows: overlaps 01, 02, 12. `scaleD0 p *ᵥ t` is the list of offsets `t 1 - t 0, t 2 - t 0, t 2 - t 1`. -/
def scaleD0 (p : ℕ) : Matrix (Fin 3) (Fin 3) (ZMod p) := !![-1, 1, 0; -1, 0, 1; 0, -1, 1]

/-- For any length `p`, prime or not. -/
theorem scale_iff (p : ℕ) (c : Fin 3 → ZMod p) :
    (∃ t : Fin 3 → ZMod p, scaleD0 p *ᵥ t = c) ↔ c 0 - c 1 + c 2 = 0 := by
  constructor
  · rintro ⟨t, rfl⟩
    simp only [scaleD0, Matrix.mulVec, dotProduct, Fin.sum_univ_three, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val, Matrix.cons_val', Fin.isValue]
    ring
  · intro h
    refine ⟨![0, c 0, c 1], ?_⟩
    funext i
    fin_cases i
    · simp [scaleD0, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    · simp [scaleD0, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    · simp [scaleD0, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
      linear_combination (-1 : ZMod p) * h

theorem scale_coherent : scaleD0 5 *ᵥ ![0, 1, 3] = ![1, 3, 2] := by decide +kernel

/-- Any two overlaps fit one scale, all three do not. For overlap 01, 02, 12 left out: `t` = 000, 011, 010. -/
theorem scale_slogan :
    (∀ k : Fin 3, ∃ t : Fin 3 → ZMod 5, ∀ e, e ≠ k → (scaleD0 5 *ᵥ t) e = (![1, 0, 0] : Fin 3 → ZMod 5) e) ∧
      ¬ ∃ t : Fin 3 → ZMod 5, scaleD0 5 *ᵥ t = ![1, 0, 0] := by decide +kernel

/-- The same three offsets fit a scale of length 3 and none of length 5. -/
theorem scale_length_matters :
    (∃ t : Fin 3 → ZMod 3, scaleD0 3 *ᵥ t = ![1, -1, 1]) ∧
      ¬ ∃ t : Fin 3 → ZMod 5, scaleD0 5 *ᵥ t = ![1, -1, 1] := by decide +kernel

end Scale

/-! ## Three readings, six relabelings, three communities -/

section Relabelings

open DihedralGroup Custodes.NonAbelian.Examples

/-- The six relabelings of three readings, written with Mathlib's S₃ = D₃. -/
def act : DihedralGroup 3 → ZMod 3 → ZMod 3
  | r k, x => x - k
  | sr k, x => k - x

theorem act_one : ∀ x, act 1 x = x := by decide +kernel

theorem act_mul : ∀ (a b : DihedralGroup 3) (x : ZMod 3), act (a * b) x = act a (act b x) := by decide +kernel

theorem act_faithful : ∀ a b : DihedralGroup 3, (∀ x, act a x = act b x) → a = b := by decide +kernel

/-- Only 1 and the three swaps keep a reading. -/
theorem act_keeps : ∀ a : DihedralGroup 3, (∃ x, act a x = x) ↔ a = 1 ∨ ∃ k, a = sr k := by decide +kernel

/-- The convention of the scale and that of the relabelings agree. -/
theorem rotation_is_offset : ∀ k x y : ZMod 3, x = act (r k) y ↔ y - x = k := by decide +kernel

@[reducible] def relabel : MulAction (DihedralGroup 3) (ZMod 3) where
  smul := act
  one_smul := act_one
  mul_smul := act_mul

attribute [local instance] relabel

def triangle : Nerve 3 := ⟨[(0, 1), (1, 2), (0, 2)], [(0, 1, 2)]⟩

def coherentTbl : List ((Fin 3 × Fin 3) × DihedralGroup 3) := [((0, 1), r 2), ((1, 2), sr 2), ((0, 2), sr 0)]

def keptTbl : List ((Fin 3 × Fin 3) × DihedralGroup 3) := [((0, 1), sr 0), ((1, 2), 1), ((0, 2), 1)]

/-- A table with a common relabeling and a global reading. -/
theorem perm_coherent : covers triangle coherentTbl = true ∧ triangle.WellFormed ∧
    IsCocycle triangle (ofTable coherentTbl) ∧ IsTrivial triangle (ofTable coherentTbl) ∧
      IsGlobal triangle (ofTable coherentTbl) (![1, 0, 2] : Fin 3 → ZMod 3) :=
  ⟨by decide +kernel, wf_of_check (by decide +kernel), cocycle_of_check (by decide +kernel),
    cohom_of_check (h := ![1, r 1, sr 0]) (by decide +kernel), global_of_check (by decide +kernel)⟩

/-- Any two overlaps have a common reading, all three have none. For overlap 01, 12, 02 left out: 010, 000, 210. -/
theorem perm_slogan :
    (∀ k ∈ circle.edges, ∃ ρ : Fin 3 → ZMod 3, ∀ e ∈ circle.edges, e ≠ k → ρ e.1 = circle_g e.1 e.2 • ρ e.2) ∧
      ¬ ∃ ρ : Fin 3 → ZMod 3, IsGlobal circle circle_g ρ :=
  ⟨by decide +kernel, no_global_of_loop (a := 0) (p := circle_loop) (by decide +kernel) (by decide +kernel)
    (by rw [circle_hol]; decide +kernel)⟩

/-- The relabelings do not cancel around the loop, and still exactly one global reading exists. -/
theorem perm_loop_with_reading : covers circle keptTbl = true ∧ ¬ IsTrivial circle (ofTable keptTbl) ∧
    ∀ ρ : Fin 3 → ZMod 3, IsGlobal circle (ofTable keptTbl) ρ ↔ ρ = ![0, 0, 0] :=
  ⟨by decide +kernel,
    not_trivial_of_hol (a := 0) (p := circle_loop) (by decide +kernel) (by decide +kernel) (by decide +kernel),
    by unfold IsGlobal; decide +kernel⟩

end Relabelings

end Custodes.Semiotics.Readings
