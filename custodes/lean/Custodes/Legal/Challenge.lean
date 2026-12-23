import Mathlib.Algebra.Order.Star.Rat
import Mathlib.Data.Fintype.BigOperators

/-! # Cross-examination and its counterpart: surviving questions is proof exactly when they are complete (v0.1.9 step LG)

The legal idea. In criminal cases the Confrontation Clause asks that testimony be tested by cross-examination. The guarantee
is one of procedure: reliability is to be “assessed in a particular manner” (Crawford v. Washington, 541 U.S. 36, 61 (2004)).

The counterpart. A claim is put to a set of questions and survives when it passes all of them.

* `survives_sound_iff`: every surviving claim is true exactly when the set is complete, which means that every false claim
  fails at least one of the questions.
* `complete_without_iff`: the set is complete without one question exactly when no false claim passes all the others.
  `all_needed` is a case in which no question can be left out.
* `sample_card`, `sample_bound`: of the samples of `n` out of finitely many questions, drawn with repetition, at most the share
  `(1 - δ) ^ n` misses a claim that fails at least the share `δ` of the questions.
* `sample_never_proof`: no length of sample is proof against a claim that passes at least one question.

In Custodiet. The planted faults of gate G0 are questions put to the gates. They are complete for the faults on their list and
for no others: a gate that catches all of them can still miss a fault of another kind. A sampled run of the self-test puts
a part of its questions. It takes them from a fixed order and without repetition, so `sample_bound` is about a simpler way
of drawing and does not state its error.

Where the comparison ends. The clause guarantees a procedure and not a true answer. The questions of counsel are never known
to be complete, and a jury also weighs how a witness behaves; here every question has one answer for every claim. The module
states a counterpart, not the law, and gives no legal advice.
-/

namespace Custodes.Legal.Challenge

variable {C Q : Type*} {pass : C → Q → Prop} {τ : Set C} {S S' : Set Q}

/-- The claim `c` survives the questions in `S`: it passes every one of them. -/
def Survives (pass : C → Q → Prop) (S : Set Q) (c : C) : Prop := ∀ q ∈ S, pass c q

/-- The questions in `S` are complete for the true claims `τ`: every false claim fails at least one of them. -/
def Complete (pass : C → Q → Prop) (S : Set Q) (τ : Set C) : Prop := ∀ c ∉ τ, ∃ q ∈ S, ¬pass c q

/-- Surviving the questions proves every surviving claim exactly when the questions are complete. -/
theorem survives_sound_iff : (∀ c, Survives pass S c → c ∈ τ) ↔ Complete pass S τ := by
  constructor
  · intro h c hc
    by_contra hn
    push Not at hn
    exact hc (h c hn)
  · intro h c hs
    by_contra hc
    obtain ⟨q, hq, hf⟩ := h c hc
    exact hf (hs q hq)

/-- Further questions keep completeness. -/
theorem Complete.mono (h : Complete pass S τ) (hS : S ⊆ S') : Complete pass S' τ := fun c hc =>
  let ⟨q, hq, hf⟩ := h c hc
  ⟨q, hS hq, hf⟩

/-- The questions are complete without `q₀` exactly when no false claim passes all the others. -/
theorem complete_without_iff (q₀ : Q) :
    Complete pass (S \ {q₀}) τ ↔ ¬∃ c ∉ τ, ∀ q ∈ S, q ≠ q₀ → pass c q := by
  constructor
  · rintro h' ⟨c, hc, hp⟩
    obtain ⟨q, ⟨hq, hne⟩, hf⟩ := h' c hc
    exact hf (hp q hq hne)
  · intro hn c hc
    by_contra h'
    push Not at h'
    exact hn ⟨c, hc, fun q hq hne => h' q ⟨hq, hne⟩⟩

/-- A case in which every question is needed: a claim is a list of `n` answers and is true when all of them are right. -/
theorem all_needed (n : ℕ) (S : Set (Fin n)) :
    Complete (fun (c : Fin n → Bool) q => c q = true) S {c | ∀ q, c q = true} ↔ S = Set.univ := by
  constructor
  · intro h
    refine Set.eq_univ_of_forall fun q₀ => ?_
    obtain ⟨q, hq, hf⟩ := h (fun q => decide (q ≠ q₀)) (by simp)
    have : q = q₀ := by simpa using hf
    exact this ▸ hq
  · rintro rfl c hc
    simpa using hc

/-- Of the samples of `n` questions, drawn with repetition, a claim that passes `k` questions survives `k ^ n`. -/
theorem sample_card [Fintype Q] (c : C) [DecidablePred (pass c)] (n : ℕ) :
    Fintype.card {s : Fin n → Q // ∀ i, pass c (s i)} = Fintype.card {q // pass c q} ^ n := by
  rw [Fintype.card_congr (Equiv.subtypePiEquivPi (p := fun _ q => pass c q)), Fintype.card_fun, Fintype.card_fin]

/-- If a claim fails at least the share `δ` of the questions, at most the share `(1 - δ) ^ n` of the samples misses it. -/
theorem sample_bound [Fintype Q] (c : C) [DecidablePred (pass c)] (n : ℕ) {δ : ℚ}
    (h : (Fintype.card {q // pass c q} : ℚ) ≤ (1 - δ) * Fintype.card Q) :
    (Fintype.card {s : Fin n → Q // ∀ i, pass c (s i)} : ℚ) ≤ (1 - δ) ^ n * Fintype.card (Fin n → Q) := by
  rw [sample_card, Fintype.card_fun, Fintype.card_fin]
  push_cast
  rw [← mul_pow]
  exact pow_le_pow_left₀ (Nat.cast_nonneg _) h n

/-- No number of sampled questions is proof against a claim that passes at least one question: it survives some sample of every
length. -/
theorem sample_never_proof {c : C} {q : Q} (h : pass c q) (n : ℕ) : ∃ s : Fin n → Q, ∀ i, pass c (s i) :=
  ⟨fun _ => q, fun _ => h⟩

end Custodes.Legal.Challenge
