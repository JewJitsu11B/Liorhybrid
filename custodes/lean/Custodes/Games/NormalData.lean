import Custodes.Games.Normal

/-! # Game tables as written (family F2)

`ofTable`, `mixedOfLists` and `beliefOfList` read a missing entry as 0 and pass over an entry too many. The
definitions here take the written lists together with a proof that a `Bool` test on their lengths holds, so an
emitted certificate with a short or long table has no payoffs at all and Lean refuses it.

What each test guarantees:

* `payoffsOK`: at least one player, at least one strategy each, and one entry per profile for every player.
  `payoffsOf_entry`: the payoff at a profile is a written entry, at the place `index` gives.
  `payoffsOf_used`: every written entry is the payoff at exactly one profile.
* `cellsOK` (a belief, a distribution, a potential): `cellsOf_entry`, `cellsOf_used`, the same for one list.
* `mixedOK`, `vecOK`: `mixedOf_entry`, `vecOf_entry`, one written number per strategy.

The definitions unfold to those of `Normal.lean`, so every checker and soundness theorem applies unchanged.
-/

namespace Custodes.Games

open Finset

variable {N : ℕ} {s : Fin N → ℕ}

/-! ### The index of a profile -/

private lemma foldl_lt (p : Profile N s) : ∀ l : List (Fin N),
    l.foldl (fun acc i => acc * s i + (p i).val) 0 < (l.map s).prod := by
  intro l
  induction l using List.reverseRecOn with
  | nil => simp
  | append_singleton l i ih =>
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, List.map_append, List.map_cons,
      List.map_nil, List.prod_append, List.prod_cons, List.prod_nil, mul_one]
    calc _ < l.foldl (fun acc i => acc * s i + (p i).val) 0 * s i + s i := by
            have := (p i).isLt; omega
      _ = (l.foldl (fun acc i => acc * s i + (p i).val) 0 + 1) * s i := by ring
      _ ≤ _ := Nat.mul_le_mul_right _ ih

private lemma foldl_inj (p q : Profile N s) : ∀ l : List (Fin N),
    l.foldl (fun acc i => acc * s i + (p i).val) 0 = l.foldl (fun acc i => acc * s i + (q i).val) 0 →
      ∀ i ∈ l, p i = q i := by
  intro l
  induction l using List.reverseRecOn with
  | nil => simp
  | append_singleton l i ih =>
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
    intro h
    have hs : 0 < s i := lt_of_le_of_lt (Nat.zero_le _) (p i).isLt
    have hm : (p i).val = (q i).val := by
      have := congrArg (· % s i) h
      simpa [Nat.add_mod, Nat.mod_eq_of_lt (p i).isLt, Nat.mod_eq_of_lt (q i).isLt] using this
    have hd := Nat.eq_of_mul_eq_mul_right hs (Nat.add_right_cancel (hm ▸ h))
    intro j hj
    rcases List.mem_append.mp hj with hj | hj
    · exact ih hd j hj
    · rw [List.mem_singleton.mp hj]; exact Fin.ext hm

theorem index_lt (p : Profile N s) : index s p < ∏ i, s i := by
  have := foldl_lt p (List.finRange N)
  rwa [← List.ofFn_eq_map, List.prod_ofFn] at this

theorem index_injective : Function.Injective (index s) := fun p q h =>
  funext fun i => foldl_inj p q (List.finRange N) h i (List.mem_finRange i)

/-- Every number below the number of profiles is the index of a profile. -/
theorem index_surj {k : ℕ} (hk : k < ∏ i, s i) : ∃ p : Profile N s, index s p = k := by
  have hb : Function.Bijective (fun p : Profile N s => (⟨index s p, index_lt p⟩ : Fin (∏ i, s i))) := by
    rw [Fintype.bijective_iff_injective_and_card]
    refine ⟨fun p q h => index_injective (Fin.mk.inj h), ?_⟩
    simp [Fintype.card_pi]
  obtain ⟨p, hp⟩ := hb.2 ⟨k, hk⟩
  exact ⟨p, congrArg Fin.val hp⟩

/-! ### One list over the profiles -/

/-- Every player has a strategy, and the list has one entry per profile. -/
def cellsOK (s : Fin N → ℕ) (t : List ℚ) : Bool := decide ((∀ i, 0 < s i) ∧ t.length = ∏ i, s i)

/-- A function of the profile (belief, distribution, potential) as written. -/
def cellsOf (s : Fin N → ℕ) (t : List ℚ) (_h : cellsOK s t = true) : Profile N s → ℚ := beliefOfList s t

theorem cellsOf_entry (t : List ℚ) (h : cellsOK s t = true) (p : Profile N s) :
    ∃ hk : index s p < t.length, cellsOf s t h p = t[index s p] := by
  have hl := (of_decide_eq_true h).2
  refine ⟨hl ▸ index_lt p, ?_⟩
  simp [cellsOf, beliefOfList, List.getD, List.getElem?_eq_getElem (hl ▸ index_lt p : index s p < t.length)]

theorem cellsOf_used (t : List ℚ) (h : cellsOK s t = true) (k : ℕ) (hk : k < t.length) :
    ∃! p : Profile N s, index s p = k ∧ cellsOf s t h p = t[k] := by
  obtain ⟨p, hp⟩ := index_surj (s := s) ((of_decide_eq_true h).2 ▸ hk)
  subst hp
  obtain ⟨_, he⟩ := cellsOf_entry t h p
  exact ⟨p, ⟨rfl, he⟩, fun q hq => index_injective hq.1⟩

/-! ### One table per player -/

/-- At least one player, at least one strategy each, and every table has one entry per profile. -/
def payoffsOK (s : Fin N → ℕ) (t : Fin N → List ℚ) : Bool :=
  decide (0 < N ∧ (∀ i, 0 < s i) ∧ ∀ i, (t i).length = ∏ j, s j)

/-- The payoffs as written. -/
def payoffsOf (s : Fin N → ℕ) (t : Fin N → List ℚ) (_h : payoffsOK s t = true) :
    Fin N → Profile N s → ℚ := ofTable s t

theorem payoffsOf_entry (t : Fin N → List ℚ) (h : payoffsOK s t = true) (i : Fin N) (p : Profile N s) :
    ∃ hk : index s p < (t i).length, payoffsOf s t h i p = (t i)[index s p] := by
  have hd := of_decide_eq_true h
  exact cellsOf_entry (t i) (decide_eq_true ⟨hd.2.1, hd.2.2 i⟩) p

theorem payoffsOf_used (t : Fin N → List ℚ) (h : payoffsOK s t = true) (i : Fin N) (k : ℕ)
    (hk : k < (t i).length) : ∃! p : Profile N s, index s p = k ∧ payoffsOf s t h i p = (t i)[k] := by
  have hd := of_decide_eq_true h
  exact cellsOf_used (t i) (decide_eq_true ⟨hd.2.1, hd.2.2 i⟩) k hk

/-- A game that passes the test has a profile, so no claim about all profiles holds for want of one. -/
theorem payoffsOK_nonempty {t : Fin N → List ℚ} (h : payoffsOK s t = true) : Nonempty (Profile N s) :=
  ⟨fun i => ⟨0, (of_decide_eq_true h).2.1 i⟩⟩

/-! ### Mixtures -/

/-- One number per strategy of every player. -/
def mixedOK (s : Fin N → ℕ) (t : Fin N → List ℚ) : Bool := decide (∀ i, (t i).length = s i)

/-- The mixtures as written. -/
def mixedOf (s : Fin N → ℕ) (t : Fin N → List ℚ) (_h : mixedOK s t = true) :
    (i : Fin N) → Fin (s i) → ℚ := mixedOfLists s t

theorem mixedOf_entry (t : Fin N → List ℚ) (h : mixedOK s t = true) (i : Fin N) (a : Fin (s i)) :
    ∃ hk : a.val < (t i).length, mixedOf s t h i a = (t i)[a.val] := by
  have hk : a.val < (t i).length := (of_decide_eq_true h i).symm ▸ a.isLt
  exact ⟨hk, by simp [mixedOf, mixedOfLists, List.getD, List.getElem?_eq_getElem hk]⟩

/-- One number per strategy. -/
def vecOK (n : ℕ) (t : List ℚ) : Bool := decide (t.length = n)

/-- One mixture as written. -/
def vecOf (n : ℕ) (t : List ℚ) (_h : vecOK n t = true) : Fin n → ℚ := fun a => t.getD a.val 0

theorem vecOf_entry {n : ℕ} (t : List ℚ) (h : vecOK n t = true) (a : Fin n) :
    ∃ hk : a.val < t.length, vecOf n t h a = t[a.val] := by
  have hk : a.val < t.length := (of_decide_eq_true h : t.length = n).symm ▸ a.isLt
  exact ⟨hk, by simp [vecOf, List.getD, List.getElem?_eq_getElem hk]⟩

/-! ### Planted faults, each refused -/

section Examples

private def two : Fin 2 → ℕ := ![2, 2]

example : payoffsOK two ![[3, 0, 5, 1], [3, 5, 0, 1]] = true := by decide +kernel
-- the last payoff left out (read as 0), or one entry too many (never read)
example : payoffsOK two ![[3, 0, 5], [3, 5, 0, 1]] = false := by decide +kernel
example : payoffsOK two ![[3, 0, 5, 1, 9], [3, 5, 0, 1]] = false := by decide +kernel
-- a player without strategies: there is no profile, and `checkNoPureNash` alone accepts
example : payoffsOK (![2, 0] : Fin 2 → ℕ) ![[], []] = false := by decide +kernel
example : checkNoPureNash (ofTable (![2, 0] : Fin 2 → ℕ) ![[], []]) = true := by decide +kernel
example : cellsOK two [1, 0, 0] = false := by decide +kernel
example : mixedOK two ![[1], [1, 0]] = false := by decide +kernel
example : mixedOK two ![[1, 0, 7], [1, 0]] = false := by decide +kernel
example : vecOK 2 [1] = false := by decide +kernel

end Examples

end Custodes.Games
