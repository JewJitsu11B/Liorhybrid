import Custodes.Games.Core

/-! # Coalition tables as written

`ofMasks` reads a missing worth as 0 and passes over an entry too many; `lamOfList` passes over a mask that names
no coalition and over a second entry for one mask. The definitions here take the written lists together with a
proof that a `Bool` test holds, so an emitted certificate with such a list has no game at all and Lean refuses it.

* `worthsOK`: at least one player and one worth per coalition. `worthsOf_entry`, `worthsOf_used`: the worth of a
  coalition is the written entry at its mask, and every written entry is the worth of exactly one coalition.
* `weightsOK`: every mask names a nonempty coalition, none twice. `weightsOf_used`: every written weight is the
  weight of the coalition with that mask.
-/

namespace Custodes.Games

open Finset

variable {n : ℕ}

/-! ### Masks -/

private lemma sum_two_pow_lt (S : Finset ℕ) : ∀ m, (∀ k ∈ S, k < m) → ∑ k ∈ S, 2 ^ k < 2 ^ m := by
  induction S using Finset.induction_on_max with
  | empty => intro m _; simp
  | insert a s ha ih =>
    intro m hm
    rw [Finset.sum_insert fun h => lt_irrefl _ (ha a h)]
    have h1 := ih a ha
    have h2 : 2 ^ (a + 1) ≤ 2 ^ m := Nat.pow_le_pow_right two_pos (hm a (Finset.mem_insert_self _ _))
    rw [pow_succ] at h2
    omega

private lemma testBit_sum_two_pow (S : Finset ℕ) (i : ℕ) : (∑ k ∈ S, 2 ^ k).testBit i = decide (i ∈ S) := by
  induction S using Finset.induction_on_max with
  | empty => simp
  | insert a s ha ih =>
    have hlt := sum_two_pow_lt s a ha
    have hall := sum_two_pow_lt (insert a s) (a + 1) fun k hk => by
      rcases Finset.mem_insert.mp hk with rfl | hk
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt (ha k hk)
    rcases lt_trichotomy i a with h | h | h
    · rw [Finset.sum_insert fun h => lt_irrefl _ (ha a h), Nat.testBit_two_pow_add_gt h, ih]
      simp [h.ne]
    · subst h
      rw [Finset.sum_insert fun h => lt_irrefl _ (ha _ h), Nat.testBit_two_pow_add_eq,
        Nat.testBit_lt_two_pow hlt]
      simp
    · rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le hall (Nat.pow_le_pow_right two_pos h))]
      have hi : i ∉ s := fun hi => absurd (ha i hi) (not_lt.mpr h.le)
      simp [h.ne', hi]

private lemma mask_eq (S : Finset (Fin n)) : mask S = ∑ k ∈ S.map Fin.valEmbedding, 2 ^ k := by
  simp [mask]

theorem mask_injective : Function.Injective (mask (n := n)) := fun S T h => by
  rw [mask_eq, mask_eq] at h
  refine Finset.map_injective Fin.valEmbedding (Finset.ext fun i => ?_)
  have := congrArg (Nat.testBit · i) h
  simpa only [testBit_sum_two_pow, decide_eq_decide] using this

theorem mask_lt (S : Finset (Fin n)) : mask S < 2 ^ n := by
  rw [mask_eq]
  refine sum_two_pow_lt _ _ fun k hk => ?_
  obtain ⟨i, _, rfl⟩ := Finset.mem_map.mp hk
  exact i.isLt

/-- Every number below `2 ^ n` is the mask of a coalition. -/
theorem mask_surj {m : ℕ} (hm : m < 2 ^ n) : ∃ S : Finset (Fin n), mask S = m := by
  have hb : Function.Bijective (fun S : Finset (Fin n) => (⟨mask S, mask_lt S⟩ : Fin (2 ^ n))) := by
    rw [Fintype.bijective_iff_injective_and_card]
    exact ⟨fun S T h => mask_injective (Fin.mk.inj h), by simp⟩
  obtain ⟨S, hS⟩ := hb.2 ⟨m, hm⟩
  exact ⟨S, congrArg Fin.val hS⟩

/-! ### Worths -/

/-- At least one player, and one worth per coalition. -/
def worthsOK (n : ℕ) (t : List ℚ) : Bool := decide (0 < n ∧ t.length = 2 ^ n)

/-- The characteristic function as written. -/
def worthsOf (n : ℕ) (t : List ℚ) (_h : worthsOK n t = true) : Finset (Fin n) → ℚ := ofMasks t

theorem worthsOf_entry (t : List ℚ) (h : worthsOK n t = true) (S : Finset (Fin n)) :
    ∃ hk : mask S < t.length, worthsOf n t h S = t[mask S] := by
  have hk : mask S < t.length := (of_decide_eq_true h).2 ▸ mask_lt S
  exact ⟨hk, by simp [worthsOf, ofMasks, List.getD, List.getElem?_eq_getElem hk]⟩

theorem worthsOf_used (t : List ℚ) (h : worthsOK n t = true) (k : ℕ) (hk : k < t.length) :
    ∃! S : Finset (Fin n), mask S = k ∧ worthsOf n t h S = t[k] := by
  obtain ⟨S, hS⟩ := mask_surj (n := n) ((of_decide_eq_true h).2 ▸ hk)
  subst hS
  obtain ⟨_, he⟩ := worthsOf_entry t h S
  exact ⟨S, ⟨rfl, he⟩, fun T hT => mask_injective hT.1⟩

/-! ### Balancing weights -/

/-- Every mask names a nonempty coalition, and no mask is written twice. -/
def weightsOK (n : ℕ) (L : List (ℕ × ℚ)) : Bool :=
  (L.all fun p => decide (0 < p.1 ∧ p.1 < 2 ^ n)) && decide (L.map Prod.fst).Nodup

/-- The weights as written. -/
def weightsOf (n : ℕ) (L : List (ℕ × ℚ)) (_h : weightsOK n L = true) : Finset (Fin n) → ℚ := lamOfList L

private lemma lookup_of_mem : ∀ {L : List (ℕ × ℚ)}, (L.map Prod.fst).Nodup → ∀ {m w}, (m, w) ∈ L →
    L.lookup m = some w
  | [], _, _, _, hm => by cases hm
  | (x, y) :: r, hd, m, w, hm => by
    simp only [List.map_cons, List.nodup_cons] at hd
    rcases List.mem_cons.mp hm with he | hr
    · cases he; simp [List.lookup]
    · have hne : (m == x) = false := by
        apply beq_eq_false_iff_ne.mpr
        intro he
        exact hd.1 (he ▸ List.mem_map.mpr ⟨(m, w), hr, rfl⟩)
      simp only [List.lookup, hne]
      exact lookup_of_mem hd.2 hr

theorem weightsOf_used (L : List (ℕ × ℚ)) (h : weightsOK n L = true) {m : ℕ} {w : ℚ} (hm : (m, w) ∈ L) :
    ∃ S : Finset (Fin n), S.Nonempty ∧ mask S = m ∧ weightsOf n L h S = w := by
  obtain ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp h
  have hr : 0 < m ∧ m < 2 ^ n := by
    have := List.all_eq_true.mp h1 (m, w) hm
    simpa using this
  obtain ⟨S, hS⟩ := mask_surj hr.2
  refine ⟨S, ?_, hS, ?_⟩
  · rw [Finset.nonempty_iff_ne_empty]
    rintro rfl
    simp [mask] at hS
    omega
  · simp [weightsOf, lamOfList, hS, lookup_of_mem (of_decide_eq_true h2) hm]

/-! ### Planted faults, each refused -/

section Examples

example : worthsOK 2 [0, 1, 1, 3] = true := by decide +kernel
example : worthsOK 2 [0, 1, 1] = false := by decide +kernel
example : worthsOK 2 [0, 1, 1, 3, 4] = false := by decide +kernel
example : weightsOK 3 [(3, 1/2), (5, 1/2), (6, 1/2)] = true := by decide +kernel
example : weightsOK 3 [(3, 1/2), (3, 1/2)] = false := by decide +kernel
example : weightsOK 3 [(8, 1/2)] = false := by decide +kernel
example : weightsOK 3 [(0, 1/2)] = false := by decide +kernel

end Examples

end Custodes.Games
