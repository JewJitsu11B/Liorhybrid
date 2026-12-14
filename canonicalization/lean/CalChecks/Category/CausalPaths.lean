import Mathlib

/-!
# Causal paths have no loops

If every edge of a quiver goes strictly forward in a partial order (a causal order),
then the only closed path is the empty one. So on the causal path category the condition
"every loop has trivial holonomy" holds for every connection and carries no information:
flatness must be stated as "parallel paths agree" (`cat_factors_thin_iff` in HolonomyPaths).
-/

namespace CalChecks.Category.CausalPaths

open CategoryTheory

variable {V : Type*} [Quiver V] [PartialOrder V]

/-- A nonempty causal path moves strictly forward; any path moves weakly forward. -/
theorem path_forward (h : ∀ {a b : V}, (a ⟶ b) → a < b) {a b : V} (p : Quiver.Path a b) :
    a ≤ b ∧ (0 < p.length → a < b) := by
  induction p with
  | nil => exact ⟨le_rfl, fun h0 => absurd h0 (by simp)⟩
  | cons p e ih =>
    refine ⟨(ih.1.trans_lt (h e)).le, fun _ => ih.1.trans_lt (h e)⟩

/-- **No closed causal paths.** In a quiver whose edges go strictly forward in a
partial order, every closed path is empty. -/
theorem causal_loop_length_zero (h : ∀ {a b : V}, (a ⟶ b) → a < b) {a : V}
    (p : Quiver.Path a a) : p.length = 0 := by
  by_contra hne
  exact lt_irrefl a ((path_forward h p).2 (Nat.pos_of_ne_zero hne))

/-- Every closed causal path is the empty path. -/
theorem causal_loop_eq_nil (h : ∀ {a b : V}, (a ⟶ b) → a < b) {a : V}
    (p : Quiver.Path a a) : p = Quiver.Path.nil :=
  Quiver.Path.eq_nil_of_length_zero p (causal_loop_length_zero h p)

/-- Hence **every** functor out of the causal path category sends every loop to an identity:
"trivial holonomy on loops" holds for every connection and distinguishes none. -/
theorem causal_loops_trivial (h : ∀ {a b : V}, (a ⟶ b) → a < b)
    {C : Type*} [Category C] (F : Paths V ⥤ C) {a : V}
    (p : (Paths.of V).obj a ⟶ (Paths.of V).obj a) : F.map p = 𝟙 _ := by
  have : p = 𝟙 _ := causal_loop_eq_nil h p
  rw [this, F.map_id]

end CalChecks.Category.CausalPaths

#print axioms CalChecks.Category.CausalPaths.causal_loop_eq_nil
#print axioms CalChecks.Category.CausalPaths.causal_loops_trivial
