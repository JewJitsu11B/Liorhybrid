import Mathlib.Data.List.Basic
import Mathlib.Data.List.Induction
import Mathlib.Data.Nat.Find

/-! # Chain of custody and its counterpart: a hash chain gives back the records, or shows a collision or the start value (v0.1.9 step LG)

The legal idea. In a criminal case it is for the prosecution to establish the chain of custody of a piece of evidence. Not
everyone who laid hands on it must be called, and a gap does not as a rule keep the evidence out: gaps “normally go to the
weight of the evidence rather than its admissibility” (Melendez-Diaz v. Massachusetts, 557 U.S. 305, 311 n.1 (2009), quoting
United States v. Lott, 854 F.2d 244, 250 (7th Cir. 1988)).

The counterpart. Every record is hashed together with the value before it.

* `same_head`: two chains with one start and one last value hold the same records, or two different pairs that were hashed on
  the way have one hash, or one of the pairs hashes to the start value. The collision is one among the pairs that were hashed.
  That a hash with more inputs than values has some collision is always true and would say nothing.
* `first_loss`: a property that held at the start and not at the end was lost at a first link.
* `first_bad_link`: a stored log whose last value does not fit its records has a first bad link.

In Custodiet. Each line of the override log (`overrides.py`) and of the declaration ledger (`declledger.py`) carries the hash
of the line before it, and a signed receipt holds the last value of the override log.

Where the comparison ends. In court a gap is normally weighed; Custodiet refuses at any gap. A chain shows that an item was not
changed, not that it was right when it entered. It shows that only as far as the pairs that were hashed have no collision and
do not lead back to the start value, and the module does not state that such pairs are hard to find. And it shows that only
against a last value that is known from elsewhere: whoever can write the log and its last value can write a consistent false
one. The module states a counterpart, not the law, and gives no legal advice.
-/

namespace Custodes.Legal.Custody

variable {D R : Type*} (H : D → R → D)

/-- The value a list of records leads to: each step hashes the value before it together with the next record. -/
def head (d : D) (l : List R) : D := l.foldl H d

/-- The pairs that are hashed on the way. -/
def inputs : D → List R → List (D × R)
  | _, [] => []
  | d, r :: l => (d, r) :: inputs (H d r) l

theorem head_append (d : D) (l : List R) (a : R) : head H d (l ++ [a]) = H (head H d l) a := by simp [head]

theorem inputs_append (l : List R) (a : R) : ∀ d, inputs H d (l ++ [a]) = inputs H d l ++ [(head H d l, a)] := by
  induction l with
  | nil => intro d; simp [inputs, head]
  | cons r l ih => intro d; simp [inputs, ih, head]

/-- Two chains with one start and one last value hold the same records, or the pairs hashed on the way show two different
inputs with one hash, or one that hashes to the start value. (That a collision exists somewhere is true of every hash with
more inputs than values; the statement names one among the pairs that were hashed.) -/
theorem same_head (d : D) (l : List R) : ∀ l' : List R, head H d l = head H d l' →
    l = l' ∨ (∃ p ∈ inputs H d l, ∃ q ∈ inputs H d l', p ≠ q ∧ H p.1 p.2 = H q.1 q.2) ∨
      ∃ p ∈ inputs H d l ++ inputs H d l', H p.1 p.2 = d := by
  induction l using List.reverseRecOn with
  | nil =>
    intro l' h
    rcases List.eq_nil_or_concat' l' with rfl | ⟨L, b, rfl⟩
    · exact .inl rfl
    · refine .inr (.inr ⟨(head H d L, b), by simp [inputs_append], ?_⟩)
      rw [head_append] at h
      exact h.symm
  | append_singleton l a ih =>
    intro l' h
    rcases List.eq_nil_or_concat' l' with rfl | ⟨L, b, rfl⟩
    · refine .inr (.inr ⟨(head H d l, a), by simp [inputs_append], ?_⟩)
      rw [head_append] at h
      exact h
    · rw [head_append, head_append] at h
      by_cases hp : (head H d l, a) = (head H d L, b)
      · obtain ⟨h1, rfl⟩ := Prod.mk.inj hp
        rcases ih L h1 with rfl | ⟨p, hp, q, hq, hne, he⟩ | ⟨p, hp, he⟩
        · exact .inl rfl
        · exact .inr (.inl ⟨p, by simp [inputs_append, hp], q, by simp [inputs_append, hq], hne, he⟩)
        · refine .inr (.inr ⟨p, ?_, he⟩)
          rcases List.mem_append.1 hp with hp | hp <;> simp [inputs_append, hp]
      · exact .inr (.inl ⟨_, by simp [inputs_append], _, by simp [inputs_append], hp, h⟩)

/-- What held at the start and not at the end was lost at a first link: up to `i` it held, and after the next step not. -/
theorem first_loss {P : ℕ → Prop} {n : ℕ} (h0 : P 0) (hn : ¬P n) : ∃ i < n, (∀ j ≤ i, P j) ∧ ¬P (i + 1) := by
  classical
  have hex : ∃ k, ¬P k := ⟨n, hn⟩
  obtain ⟨i, hi⟩ : ∃ i, Nat.find hex = i + 1 :=
    Nat.exists_eq_succ_of_ne_zero fun h => Nat.find_spec hex (h ▸ h0)
  refine ⟨i, ?_, fun j hj => ?_, hi ▸ Nat.find_spec hex⟩
  · have := Nat.find_min' hex hn
    omega
  · by_contra hj'
    have := Nat.find_min' hex hj'
    omega

/-- A stored log whose last value does not fit its records has a first bad link: the values up to `i` fit, and the next one
is not the hash of the value before it and its record. -/
theorem first_bad_link (recs : ℕ → R) (vals : ℕ → D) (n : ℕ)
    (h : vals n ≠ head H (vals 0) ((List.range n).map recs)) :
    ∃ i < n, (∀ j ≤ i, vals j = head H (vals 0) ((List.range j).map recs)) ∧ vals (i + 1) ≠ H (vals i) (recs i) := by
  obtain ⟨i, hi, hj, hb⟩ :=
    first_loss (P := fun k => vals k = head H (vals 0) ((List.range k).map recs)) (by simp [head]) h
  refine ⟨i, hi, hj, fun he => hb ?_⟩
  simp only [List.range_succ, List.map_append, List.map_cons, List.map_nil, head_append]
  rw [← hj i le_rfl]
  exact he

end Custodes.Legal.Custody
