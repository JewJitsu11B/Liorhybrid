import Custodes.Semiotics.Readings

/-! # Two histories: do they carry a reading alike?

Two paths with the same start and the same end carry a reading at the end back to the start. They carry every reading alike
exactly when the loop, one path forward and the other backward, is 1 (`agree_iff_loop_one` with `act_faithful`). They carry one
reading alike exactly when the loop keeps it (`alike_iff`).

The three tables on the square 0, 1, 3 and 0, 2, 3: all three readings alike (`histories_agree`), none of them, with the same
two steps in the other order (`same_steps_other_order`), and exactly one (`histories_one_reading`).

Order: a product along a path is taken from left to right and carries what stands at its end back to its start, as in
`Custodes.Semiotics.Readings`; `order_convention` shows that the other order gives something else.

The theorems are about the stated tables of relabelings only. They do not say which history took place, nor that a difference
is an error. The tables are constructed. `python/check_histories.py` decides them again without Lean. -/

namespace Custodes.Semiotics.Histories

open Custodes.NonAbelian Custodes.Semiotics.Readings DihedralGroup

attribute [local instance] relabel

/-! ## Any group, any readings, any two paths with a common end -/

section General

variable {G X : Type*} [Group G] [MulAction G X] {n : ℕ}

/-- The path walked backward, from its end to `a`. -/
def rev : Fin n → List (Fin n × Bool) → List (Fin n × Bool)
  | _, [] => []
  | a, (b, f) :: p => rev b p ++ [(a, !f)]

theorem endpt_append (a : Fin n) (p q : List (Fin n × Bool)) : endpt a (p ++ q) = endpt (endpt a p) q := by
  induction p generalizing a with
  | nil => rfl
  | cons s p ih => obtain ⟨b, f⟩ := s; exact ih b

theorem hol_append (g : Fin n → Fin n → G) (a : Fin n) (p q : List (Fin n × Bool)) :
    hol g a (p ++ q) = hol g a p * hol g (endpt a p) q := by
  induction p generalizing a with
  | nil => simp [hol, endpt]
  | cons s p ih => obtain ⟨b, f⟩ := s; simp only [List.cons_append, hol, endpt, ih, mul_assoc]

theorem endpt_rev (a : Fin n) (p : List (Fin n × Bool)) : endpt (endpt a p) (rev a p) = a := by
  induction p generalizing a with
  | nil => rfl
  | cons s p ih => obtain ⟨b, f⟩ := s; simp only [endpt, rev, endpt_append]

theorem hol_rev (g : Fin n → Fin n → G) (a : Fin n) (p : List (Fin n × Bool)) :
    hol g (endpt a p) (rev a p) = (hol g a p)⁻¹ := by
  induction p generalizing a with
  | nil => simp [hol, rev, endpt]
  | cons s p ih =>
    obtain ⟨b, f⟩ := s
    simp only [endpt, rev, hol_append, ih, endpt_rev, hol, mul_one, mul_inv_rev]
    cases f <;> simp [step]

theorem onEdges_append (N : Nerve n) (a : Fin n) (p q : List (Fin n × Bool)) :
    onEdges N a (p ++ q) = (onEdges N a p && onEdges N (endpt a p) q) := by
  induction p generalizing a with
  | nil => simp [onEdges, endpt]
  | cons s p ih => obtain ⟨b, f⟩ := s; simp only [List.cons_append, onEdges, endpt, ih, Bool.and_assoc]

theorem onEdges_rev (N : Nerve n) (a : Fin n) (p : List (Fin n × Bool)) :
    onEdges N (endpt a p) (rev a p) = onEdges N a p := by
  induction p generalizing a with
  | nil => rfl
  | cons s p ih =>
    obtain ⟨b, f⟩ := s
    simp only [endpt, rev, onEdges_append, ih, endpt_rev, onEdges, Bool.and_true]
    cases f <;> simp [Bool.and_comm]

/-- The loop, `p` forward and `q` backward. Without the common end `h` the path is no loop and nothing is claimed. -/
theorem hol_loop (g : Fin n → Fin n → G) (a : Fin n) (p q : List (Fin n × Bool)) (h : endpt a p = endpt a q) :
    hol g a (p ++ rev a q) = hol g a p * (hol g a q)⁻¹ := by
  rw [hol_append, h, hol_rev]

/-- Two histories have the same product exactly when the loop is 1. -/
theorem agree_iff_loop_one (g : Fin n → Fin n → G) (a : Fin n) (p q : List (Fin n × Bool))
    (h : endpt a p = endpt a q) : hol g a p = hol g a q ↔ hol g a (p ++ rev a q) = 1 := by
  rw [hol_loop _ _ _ _ h, mul_inv_eq_one]

/-- One reading is carried alike exactly when the loop keeps it, as the second history delivers it. -/
theorem alike_iff (g : Fin n → Fin n → G) (a : Fin n) (p q : List (Fin n × Bool)) (h : endpt a p = endpt a q) (x : X) :
    hol g a p • x = hol g a q • x ↔ hol g a (p ++ rev a q) • (hol g a q • x) = hol g a q • x := by
  rw [hol_loop _ _ _ _ h, mul_smul, inv_smul_smul]

end General

/-! ## Three tables on a square -/

/-- Two histories from state 0 to state 3: through 1 and through 2. -/
def square : Nerve 4 := ⟨[(0, 1), (1, 3), (0, 2), (2, 3)], []⟩

def histA : List (Fin 4 × Bool) := [(1, true), (3, true)]

def histB : List (Fin 4 × Bool) := [(2, true), (3, true)]

theorem histories_form_a_loop : histA ++ rev 0 histB = [(1, true), (3, true), (2, false), (0, false)] ∧
    onEdges square 0 (histA ++ rev 0 histB) = true ∧ endpt 0 (histA ++ rev 0 histB) = 0 := by decide +kernel

def agreeTbl : List ((Fin 4 × Fin 4) × DihedralGroup 3) := [((0, 1), sr 0), ((1, 3), sr 1), ((0, 2), r 2), ((2, 3), r 2)]

def orderTbl : List ((Fin 4 × Fin 4) × DihedralGroup 3) := [((0, 1), sr 0), ((1, 3), sr 1), ((0, 2), sr 1), ((2, 3), sr 0)]

def oneTbl : List ((Fin 4 × Fin 4) × DihedralGroup 3) := [((0, 1), sr 0), ((1, 3), r 1), ((0, 2), 1), ((2, 3), 1)]

/-- Different steps, the same product: every reading is carried alike. -/
theorem histories_agree : covers square agreeTbl = true ∧ hol (ofTable agreeTbl) 0 histA = r 1 ∧
    hol (ofTable agreeTbl) 0 histB = r 1 ∧ hol (ofTable agreeTbl) 0 (histA ++ rev 0 histB) = 1 ∧
      IsTrivial square (ofTable agreeTbl) :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    cohom_of_check (h := ![1, sr 0, r 1, r 2]) (by decide +kernel)⟩

/-- The same two steps in the other order: no reading is carried alike, and there is no global reading. -/
theorem same_steps_other_order : covers square orderTbl = true ∧ hol (ofTable orderTbl) 0 histA = r 1 ∧
    hol (ofTable orderTbl) 0 histB = r 2 ∧ hol (ofTable orderTbl) 0 (histA ++ rev 0 histB) = r 2 ∧
      (∀ x : ZMod 3, hol (ofTable orderTbl) 0 histA • x ≠ hol (ofTable orderTbl) 0 histB • x) ∧
        ¬ ∃ ρ : Fin 4 → ZMod 3, IsGlobal square (ofTable orderTbl) ρ :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    no_global_of_loop (a := 0) (p := histA ++ rev 0 histB) (by decide +kernel) (by decide +kernel) (by decide +kernel)⟩

/-- The loop is not 1, and still one reading is carried alike and one global reading exists. -/
theorem histories_one_reading : covers square oneTbl = true ∧
    hol (ofTable oneTbl) 0 (histA ++ rev 0 histB) = sr 1 ∧
      (∀ x : ZMod 3, hol (ofTable oneTbl) 0 histA • x = hol (ofTable oneTbl) 0 histB • x ↔ x = 2) ∧
        ∀ ρ : Fin 4 → ZMod 3, IsGlobal square (ofTable oneTbl) ρ ↔ ρ = ![2, 1, 2, 2] :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by unfold IsGlobal; decide +kernel⟩

theorem order_convention : hol (ofTable oneTbl) 0 histA = sr 0 * r 1 ∧ (sr 0 * r 1 : DihedralGroup 3) ≠ r 1 * sr 0 := by
  decide +kernel

end Custodes.Semiotics.Histories
