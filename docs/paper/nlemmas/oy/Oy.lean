import Mathlib

/-!
# Appendix Oy: the Minyan Game

Formalisation of Definition Oy.1, Proposition Oy.2, Corollary Oy.3 and Proposition Oy.5
of the n-lemmas paper. A deliberation is a sequence of states: the objections on record,
the objections already considered, and whether the agents currently agree.
-/

namespace Oy

/-- A state of deliberation: objections on record `obj`, considered objections `res`,
and the consensus flag `con`. -/
structure State where
  obj : Finset ℕ
  res : Finset ℕ
  con : Bool

/-- Exhaustiveness: every objection on record has been considered. -/
def Exh (x : State) : Prop := x.obj ⊆ x.res

/-- Schelling's generation axiom: the record only grows, and every consensus produces,
at the next time, an objection that is new and not yet considered. -/
def Generates (s : ℕ → State) : Prop :=
  ∀ t, (s t).obj ⊆ (s (t + 1)).obj ∧
    ((s t).con = true → ∃ o ∈ (s (t + 1)).obj, o ∉ (s t).obj ∧ o ∉ (s (t + 1)).res)

/-- Number of times before `t` at which the agents agreed. -/
def consensusCount (s : ℕ → State) (t : ℕ) : ℕ :=
  ((Finset.range t).filter (fun u => (s u).con = true)).card

/-- Proposition Oy.2(a): consensus with exhaustiveness at `t` forces non-exhaustiveness at `t + 1`;
indeed consensus alone does. -/
theorem not_exh_succ {s : ℕ → State} (h : Generates s) {t : ℕ} (hc : (s t).con = true) :
    ¬ Exh (s (t + 1)) := by
  obtain ⟨o, ho, -, hr⟩ := (h t).2 hc
  exact fun hE => hr (hE ho)

/-- One step of Proposition Oy.2(b). -/
theorem card_step {s : ℕ → State} (h : Generates s) (t : ℕ) :
    (s t).obj.card + (if (s t).con = true then 1 else 0) ≤ (s (t + 1)).obj.card := by
  by_cases hc : (s t).con = true
  · obtain ⟨o, ho, hn, -⟩ := (h t).2 hc
    have hss : (s t).obj ⊂ (s (t + 1)).obj :=
      Finset.ssubset_iff_subset_ne.2 ⟨(h t).1, fun he => hn (he ▸ ho)⟩
    simpa [hc] using Finset.card_lt_card hss
  · simpa [hc] using Finset.card_le_card (h t).1

/-- Proposition Oy.2(b): every consensus adds at least one objection to the record. -/
theorem card_ge {s : ℕ → State} (h : Generates s) (t : ℕ) :
    (s 0).obj.card + consensusCount s t ≤ (s t).obj.card := by
  induction t with
  | zero => simp [consensusCount]
  | succ t ih =>
    have hstep := card_step h t
    have hcount : consensusCount s (t + 1) =
        consensusCount s t + (if (s t).con = true then 1 else 0) := by
      unfold consensusCount
      rw [Finset.range_add_one, Finset.filter_insert]
      split_ifs with hc
      · rw [Finset.card_insert_of_notMem (by simp)]
      · simp
    omega

/-- Proposition Oy.2(c): after more than `n - |obj 0|` consensus events the record holds more
than `n` objections (the text's `m`, the number of agents). -/
theorem card_gt {s : ℕ → State} (h : Generates s) {n t : ℕ}
    (hk : n < (s 0).obj.card + consensusCount s t) : n < (s t).obj.card :=
  lt_of_lt_of_le hk (card_ge h t)

/-- Corollary Oy.3 (the end of days is not a time): consensus and exhaustiveness never hold
together from some time on. -/
theorem no_eschaton {s : ℕ → State} (h : Generates s) :
    ¬ ∃ t₀, ∀ t ≥ t₀, (s t).con = true ∧ Exh (s t) := by
  rintro ⟨t₀, ht⟩
  exact not_exh_succ h (ht t₀ le_rfl).1 (ht (t₀ + 1) (Nat.le_succ t₀)).2

/-- Critical collective feasibility (Definition C.1) for a family given by a predicate. -/
def CritFeasible {K : Type*} [Fintype K] (R : Finset K → Prop) : Prop :=
  R Finset.univ ∧ ∀ J : Finset K, J.Nonempty → J ≠ Finset.univ → ¬ R J

/-- Proposition Oy.5 (the minyan): with realisable sets those of at least ten members,
`(K, ℛ)` is critically collectively feasible iff `|K| = 10`. -/
theorem minyan (K : Type*) [Fintype K] [DecidableEq K] :
    CritFeasible (fun J : Finset K => 10 ≤ J.card) ↔ Fintype.card K = 10 := by
  constructor
  · rintro ⟨hU, hP⟩
    rw [Finset.card_univ] at hU
    by_contra hne
    have h11 : 10 < (Finset.univ : Finset K).card := by
      rw [Finset.card_univ]; omega
    obtain ⟨J, -, hJ⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset K)) h11.le
    have hJne : J.Nonempty := Finset.card_pos.1 (by omega)
    have hJU : J ≠ Finset.univ := by
      intro he; rw [he] at hJ; omega
    exact hP J hJne hJU (le_of_eq hJ.symm)
  · intro hK
    refine ⟨show 10 ≤ (Finset.univ : Finset K).card by rw [Finset.card_univ, hK], fun J _ hJ h10 => ?_⟩
    have := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.2 ⟨Finset.subset_univ J, hJ⟩)
    rw [Finset.card_univ, hK] at this
    omega

end Oy

#print axioms Oy.not_exh_succ
#print axioms Oy.card_step
#print axioms Oy.card_ge
#print axioms Oy.card_gt
#print axioms Oy.no_eschaton
#print axioms Oy.minyan
