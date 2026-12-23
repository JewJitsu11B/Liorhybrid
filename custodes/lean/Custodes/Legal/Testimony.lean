import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Fintype.Basic

/-! # Competing testimony and its counterpart: what can be true together (v0.1.9 step LG)

The legal idea. Witnesses contradict one another, and the jury decides whom to believe: judging credibility and weighing the
evidence are its task and not the judge's (Anderson v. Liberty Lobby, Inc., 477 U.S. 242, 255 (1986)).

The counterpart. The witnesses are finitely many. A testimony is the set of the worlds in which it is true. A conflict is a set
of testimonies that cannot all be true, while they can with any one of them set aside.

* `exists_conflict`, `consistent_iff`: testimonies can all be true exactly when they contain no conflict.
* `repair_iff`: setting witnesses aside leaves testimonies that can all be true exactly when one of every conflict is set aside.
* `nobody_singled_out`: a conflict does not say who is wrong.
* `smaller_groups_not_enough`: for every number of witnesses, agreement of all smaller groups is not enough.
  `intervals_iff_pairs`: for the stretches of time of at least one witness, agreement in pairs is enough.

In Custodiet. A Boolean certificate is a satisfying assignment, a world in which all the clauses are true, or a refutation. The
margins kinds decide whether stated margins fit one joint distribution. `dissonance_two_local` (Inference/KanBounds.lean) is
another case in which pairs are enough.

Where the comparison ends. A jury may believe a part of a testimony and weigh it; here a testimony is true or false as a whole.
Consistency shows what can be true together, not what is true. The module states a counterpart, not the law, and gives no legal
advice.
-/

namespace Custodes.Legal.Testimony

variable {ι W : Type*} {T : ι → Set W} {S D M : Finset ι}

/-- The testimonies of the witnesses in `S` can be true together: some world agrees with all of them. -/
def Consistent (T : ι → Set W) (S : Finset ι) : Prop := ∃ w, ∀ i ∈ S, w ∈ T i

/-- The witnesses in `M` are a conflict: they cannot all be right, and with any one of them set aside the others can. (If there
is no world at all, the empty set is the one conflict.) -/
def Conflict [DecidableEq ι] (T : ι → Set W) (M : Finset ι) : Prop :=
  ¬Consistent T M ∧ ∀ i ∈ M, Consistent T (M.erase i)

theorem Consistent.mono (h : Consistent T S) (hM : M ⊆ S) : Consistent T M :=
  let ⟨w, hw⟩ := h
  ⟨w, fun i hi => hw i (hM hi)⟩

/-- Testimonies of finitely many witnesses that cannot all be true contain a conflict. -/
theorem exists_conflict [DecidableEq ι] (h : ¬Consistent T S) : ∃ M ⊆ S, Conflict T M := by
  induction S using Finset.strongInduction with
  | H S ih =>
    by_cases hmin : ∀ i ∈ S, Consistent T (S.erase i)
    · exact ⟨S, Finset.Subset.rfl, h, hmin⟩
    · push Not at hmin
      obtain ⟨i, hi, hc⟩ := hmin
      obtain ⟨M, hM, hm⟩ := ih _ (Finset.erase_ssubset hi) hc
      exact ⟨M, hM.trans (Finset.erase_subset _ _), hm⟩

/-- Testimonies of finitely many witnesses can all be true exactly when they contain no conflict. -/
theorem consistent_iff [DecidableEq ι] : Consistent T S ↔ ∀ M ⊆ S, ¬Conflict T M := by
  constructor
  · intro h M hM hm
    exact hm.1 (h.mono hM)
  · intro h
    by_contra hc
    obtain ⟨M, hM, hm⟩ := exists_conflict hc
    exact h M hM hm

/-- Setting aside the witnesses in `D` leaves testimonies that can all be true exactly when `D` holds a witness of every
conflict. -/
theorem repair_iff [DecidableEq ι] : Consistent T (S \ D) ↔ ∀ M ⊆ S, Conflict T M → ∃ i ∈ M, i ∈ D := by
  rw [consistent_iff]
  constructor
  · intro h M hM hm
    by_contra hn
    push Not at hn
    exact h M (fun i hi => Finset.mem_sdiff.2 ⟨hM hi, hn i hi⟩) hm
  · intro h M hM hm
    obtain ⟨i, hi, hD⟩ := h M (hM.trans Finset.sdiff_subset) hm
    exact (Finset.mem_sdiff.1 (hM hi)).2 hD

/-- A conflict shows that some witness is wrong and does not say who: for each of them there is a world in which that one is
wrong and all the others are right. -/
theorem nobody_singled_out [DecidableEq ι] (h : Conflict T M) {i : ι} (hi : i ∈ M) :
    ∃ w, w ∉ T i ∧ ∀ j ∈ M, j ≠ i → w ∈ T j := by
  obtain ⟨w, hw⟩ := h.2 i hi
  refine ⟨w, fun hwi => h.1 ⟨w, fun j hj => ?_⟩, fun j hj hne => hw j (Finset.mem_erase.2 ⟨hne, hj⟩)⟩
  by_cases hji : j = i
  · exact hji ▸ hwi
  · exact hw j (Finset.mem_erase.2 ⟨hji, hj⟩)

/-- Agreement in every smaller group is not enough: for every `n` there are `n` testimonies that cannot all be true, while they
can with any one of them set aside. -/
theorem smaller_groups_not_enough (n : ℕ) : Conflict (fun i : Fin n => {w : Fin n | w ≠ i}) Finset.univ := by
  constructor
  · rintro ⟨w, hw⟩
    exact hw w (Finset.mem_univ w) rfl
  · intro i _
    exact ⟨i, fun j hj => (Finset.ne_of_mem_erase hj).symm⟩

/-- When there is at least one witness and each testimony is a stretch of time, with both ends in it, pairs are enough. -/
theorem intervals_iff_pairs [DecidableEq ι] {α : Type*} [LinearOrder α] (hS : S.Nonempty) (a b : ι → α) :
    Consistent (fun i => Set.Icc (a i) (b i)) S ↔
      ∀ i ∈ S, ∀ j ∈ S, Consistent (fun i => Set.Icc (a i) (b i)) {i, j} := by
  constructor
  · intro h i hi j hj
    exact h.mono (Finset.insert_subset hi (Finset.singleton_subset_iff.2 hj))
  · intro h
    have hab : ∀ i ∈ S, ∀ j ∈ S, a i ≤ b j := fun i hi j hj => by
      obtain ⟨w, hw⟩ := h i hi j hj
      exact (hw i (by simp)).1.trans (hw j (by simp)).2
    exact ⟨S.sup' hS a, fun i hi => ⟨Finset.le_sup' a hi, Finset.sup'_le hS a fun j hj => hab j hj i hi⟩⟩

end Custodes.Legal.Testimony
