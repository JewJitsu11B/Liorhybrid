import Mathlib

/-!
# n-agent n-lemmas: higher-order interactions and Helly's bound

Section 2.1 of the paper. The definitions `Achievable`, `IsNLemma`, `IsNLemmaOf` are copied
verbatim from `NLemma.lean` (docs/ is not a Lake library).

* `achievable_of_ne_univ`, `lower_order_blind`: an n-lemma agrees with a resolved system on every
  proper subset of `D`; no data of order `< n` can see it (Proposition 2.12).
* `ringσ`, `ring_achievable_univ_iff`, `ring_isNLemma_iff`, `ring_isNLemmaOf`: a ring of `n`
  agents, each constraining only its relation to the next one, is an n-lemma iff the twists sum
  to `1` in `ZMod 2` (Proposition 2.13).
* `achievable_iff_nerve`: `J` is achievable iff the acceptance sets of the members of `J` meet
  (Lemma 2.14).
* `helly_nlemma_bound`: with convex acceptance sets in a finite-dimensional real vector space `E`,
  an n-lemma has `n ≤ finrank E + 1` (Theorem 2.15(a)); `halfσ_isNLemmaOf`, `halfσ_convex`,
  `finrank_halfspace`: the bound is attained in `Fin d → ℝ` with `n = d + 1` (Theorem 2.15(b)).
-/

open Finset

namespace NLemma

variable {X D : Type} [Fintype X] [Fintype D] [DecidableEq D]

/-- A set of desiderata is achievable if one alternative satisfies all of it. -/
def Achievable (σ : X → Finset D) (A : Finset D) : Prop := ∃ x, A ⊆ σ x

/-- Critical infeasibility: `univ` is not achievable, every `univ.erase i` is. -/
def IsNLemma (σ : X → Finset D) : Prop :=
  ¬ Achievable σ Finset.univ ∧ ∀ i : D, Achievable σ (Finset.univ.erase i)

/-- Definition 2: an n-lemma, with `n` a genuine parameter. -/
def IsNLemmaOf (n : ℕ) (σ : X → Finset D) : Prop :=
  2 ≤ n ∧ Fintype.card D = n ∧ IsNLemma σ

/-! ## Higher-order: an n-lemma is invisible below order n -/

omit [Fintype X] in
/-- Every proper subset of the desiderata is achievable in an n-lemma. -/
theorem achievable_of_ne_univ {σ : X → Finset D} (h : IsNLemma σ) {J : Finset D}
    (hJ : J ≠ Finset.univ) : Achievable σ J := by
  obtain ⟨i, hi⟩ : ∃ i, i ∉ J := by
    by_contra hc; push Not at hc
    exact hJ (Finset.eq_univ_iff_forall.2 hc)
  obtain ⟨x, hx⟩ := h.2 i
  exact ⟨x, fun j hj => hx (Finset.mem_erase.2 ⟨fun e => hi (e ▸ hj), Finset.mem_univ _⟩)⟩

omit [Fintype X] in
/-- In particular every set of fewer than `|D|` desiderata is achievable. -/
theorem achievable_of_card_lt {σ : X → Finset D} (h : IsNLemma σ) {J : Finset D}
    (hJ : J.card < Fintype.card D) : Achievable σ J :=
  achievable_of_ne_univ h fun e => by rw [e, Finset.card_univ] at hJ; exact lt_irrefl _ hJ

omit [Fintype X] in
/-- Proposition 2.12: an n-lemma and any system that achieves all of `D` have the same
    achievable sets of every order below `n`. -/
theorem lower_order_blind {Y : Type} {σ : X → Finset D} {τ : Y → Finset D}
    (h : IsNLemma σ) (hτ : Achievable τ Finset.univ) {J : Finset D} (hJ : J ≠ Finset.univ) :
    Achievable σ J ↔ Achievable τ J := by
  refine ⟨fun _ => ?_, fun _ => achievable_of_ne_univ h hJ⟩
  obtain ⟨y, hy⟩ := hτ
  exact ⟨y, (Finset.subset_univ J).trans hy⟩

/-! ## A frustrated ring of pairwise interactions -/

section Ring

variable {n : ℕ} [NeZero n]

/-- Agents `Fin n` on a ring, each choosing a bit. Agent `i` is satisfied iff
    `x (i+1) = x i + υ i`: it wants to match (`υ i = 0`) or differ from (`υ i = 1`) its
    successor. -/
def ringσ (υ : Fin n → ZMod 2) (x : Fin n → ZMod 2) : Finset (Fin n) :=
  Finset.univ.filter fun i => x (i + 1) = x i + υ i

/-- Partial sums `x k = Σ_{i < k} υ i` (indices by value). -/
def ringSol (υ : Fin n → ZMod 2) (k : Fin n) : ZMod 2 :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin n => i.val < k.val), υ i

lemma fin_succ_val_of_lt {i : Fin n} (h : i.val + 1 < n) : (i + 1).val = i.val + 1 := by
  rw [Fin.val_add, Fin.val_one', Nat.add_mod_mod, Nat.mod_eq_of_lt h]

lemma fin_succ_eq_zero_of {i : Fin n} (h : i.val + 1 = n) : i + 1 = 0 := by
  ext; rw [Fin.val_add, Fin.val_one', Nat.add_mod_mod, h, Nat.mod_self]; rfl

/-- If the twists sum to `0`, the partial sums satisfy every agent. -/
theorem ringSol_spec (υ : Fin n → ZMod 2) (hυ : ∑ i, υ i = 0) (i : Fin n) :
    ringSol υ (i + 1) = ringSol υ i + υ i := by
  unfold ringSol
  rcases Nat.lt_or_ge (i.val + 1) n with h | h
  · rw [fin_succ_val_of_lt h]
    have : Finset.univ.filter (fun j : Fin n => j.val < i.val + 1) =
        insert i (Finset.univ.filter (fun j : Fin n => j.val < i.val)) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
      constructor
      · intro hj; rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | hj
        · exact Or.inr hj
        · exact Or.inl (Fin.ext hj)
      · rintro (rfl | hj) <;> omega
    rw [this, Finset.sum_insert (by simp), add_comm]
  · have hn : i.val + 1 = n := le_antisymm i.isLt h
    rw [fin_succ_eq_zero_of hn]
    have hempty : Finset.univ.filter (fun j : Fin n => j.val < (0 : Fin n).val) = ∅ := by
      ext j; simp
    have hsplit : Finset.univ.filter (fun j : Fin n => j.val < i.val) = Finset.univ.erase i := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase, and_true]
      constructor
      · intro hj e; rw [e] at hj; exact lt_irrefl _ hj
      · intro hj
        have hjlt : j.val < n := j.isLt
        have hne : j.val ≠ i.val := fun e => hj (Fin.ext e)
        omega
    rw [hempty, Finset.sum_empty, hsplit]
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)] at hυ
    have h2 : ∀ a b : ZMod 2, a + b = 0 → 0 = a + b := fun a b h => h.symm
    exact h2 _ _ hυ

theorem ring_achievable_univ_iff (υ : Fin n → ZMod 2) :
    Achievable (ringσ υ) Finset.univ ↔ ∑ i, υ i = 0 := by
  constructor
  · rintro ⟨x, hx⟩
    have hall : ∀ i, x (i + 1) = x i + υ i := fun i => by
      have := hx (Finset.mem_univ i); simpa [ringσ] using this
    have hshift : ∑ i, x (i + 1) = ∑ i, x i :=
      Fintype.sum_equiv (Equiv.addRight 1) _ _ (fun _ => rfl)
    have : ∑ i, x i = ∑ i, x i + ∑ i, υ i := by
      calc ∑ i, x i = ∑ i, x (i + 1) := hshift.symm
        _ = ∑ i, (x i + υ i) := Finset.sum_congr rfl fun i _ => hall i
        _ = _ := Finset.sum_add_distrib
    exact (add_eq_left.1 this.symm)
  · intro hυ
    refine ⟨ringSol υ, fun i _ => ?_⟩
    simp only [ringσ, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ringSol_spec υ hυ i

/-- Proposition 2.13: the ring is an n-lemma iff the twists sum to `1`. -/
theorem ring_isNLemma_iff (υ : Fin n → ZMod 2) :
    IsNLemma (ringσ υ) ↔ ∑ i, υ i = 1 := by
  have two : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
  constructor
  · rintro ⟨h1, -⟩
    rcases two (∑ i, υ i) with h | h
    · exact absurd ((ring_achievable_univ_iff υ).2 h) h1
    · exact h
  · intro hυ
    refine ⟨fun h => by rw [(ring_achievable_univ_iff υ).1 h] at hυ; exact absurd hυ (by decide), ?_⟩
    intro j
    -- flip the twist of agent `j`; the modified ring is resolvable
    let υ' : Fin n → ZMod 2 := fun i => if i = j then υ i + 1 else υ i
    have hsum : ∑ i, υ' i = 0 := by
      have : ∑ i, υ' i = ∑ i, υ i + 1 := by
        simp only [υ']
        rw [Finset.sum_ite, Finset.filter_eq', if_pos (Finset.mem_univ j), Finset.sum_singleton,
          ← Finset.sum_erase_add _ _ (Finset.mem_univ j)]
        have : Finset.univ.filter (fun i => ¬ i = j) = Finset.univ.erase j := by
          ext; simp [and_comm]
        rw [this]; ring
      rw [this, hυ]; decide
    obtain ⟨x, hx⟩ := (ring_achievable_univ_iff υ').2 hsum
    refine ⟨x, fun i hi => ?_⟩
    have hij : i ≠ j := (Finset.mem_erase.1 hi).1
    have := hx (Finset.mem_univ i)
    simp only [ringσ, Finset.mem_filter, Finset.mem_univ, true_and, υ', if_neg hij] at this ⊢
    exact this

theorem ring_isNLemmaOf (hn : 2 ≤ n) (υ : Fin n → ZMod 2) (hυ : ∑ i, υ i = 1) :
    IsNLemmaOf n (ringσ υ) :=
  ⟨hn, Fintype.card_fin n, (ring_isNLemma_iff υ).2 hυ⟩

end Ring

/-! ## The nerve and Helly's bound -/

omit [Fintype X] [Fintype D] [DecidableEq D] in
/-- Lemma 2.14: `J` is achievable iff the acceptance sets `{x | i ∈ σ x}`, `i ∈ J`, meet. -/
theorem achievable_iff_nerve (σ : X → Finset D) (J : Finset D) :
    Achievable σ J ↔ (⋂ i ∈ J, {x | i ∈ σ x}).Nonempty := by
  constructor
  · rintro ⟨x, hx⟩; exact ⟨x, Set.mem_iInter₂.2 fun i hi => hx hi⟩
  · rintro ⟨x, hx⟩; exact ⟨x, fun i hi => Set.mem_iInter₂.1 hx i hi⟩

/-- Theorem 2.15(a): with convex acceptance sets in a finite-dimensional real vector space,
    an n-lemma has at most `finrank E + 1` desiderata. -/
theorem helly_nlemma_bound {E : Type} [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
    (σ : E → Finset D) (hconv : ∀ i, Convex ℝ {x | i ∈ σ x}) (h : IsNLemma σ) :
    Fintype.card D ≤ Module.finrank ℝ E + 1 := by
  by_contra hc; push Not at hc
  apply h.1
  rw [achievable_iff_nerve]
  apply Convex.helly_theorem' (𝕜 := ℝ) (s := Finset.univ) (F := fun i => {x | i ∈ σ x})
  · exact fun i _ => hconv i
  · intro I _ hI
    exact (achievable_iff_nerve σ I).1 (achievable_of_card_lt h (by omega))

/-! ## Sharpness: `d + 1` half-spaces in `ℝ^d` -/

section Half

variable (d : ℕ)

/-- Desiderata `Option (Fin d)`: `some k` asks `1 ≤ x k`, `none` asks `Σ x ≤ d - 1`. -/
noncomputable def halfσ (x : Fin d → ℝ) : Finset (Option (Fin d)) := by
  classical
  exact Finset.univ.filter fun o => match o with
    | some k => 1 ≤ x k
    | none => ∑ k, x k ≤ (d : ℝ) - 1

lemma mem_halfσ_some (x : Fin d → ℝ) (k : Fin d) : some k ∈ halfσ d x ↔ 1 ≤ x k := by
  classical
  simp [halfσ]

lemma mem_halfσ_none (x : Fin d → ℝ) : none ∈ halfσ d x ↔ ∑ k, x k ≤ (d : ℝ) - 1 := by
  classical
  simp [halfσ]

theorem halfσ_convex : ∀ o, Convex ℝ {x | o ∈ halfσ d x} := by
  rintro (_ | k)
  · simp only [mem_halfσ_none]
    exact convex_halfSpace_le (f := fun x : Fin d → ℝ => ∑ k, x k)
      ⟨fun x y => Finset.sum_add_distrib, fun c x => by simp [Finset.mul_sum]⟩ _
  · simp only [mem_halfσ_some]
    exact convex_halfSpace_ge (f := fun x : Fin d → ℝ => x k)
      ⟨fun _ _ => rfl, fun _ _ => rfl⟩ _

theorem finrank_halfspace : Module.finrank ℝ (Fin d → ℝ) = d := by simp

theorem halfσ_isNLemmaOf (hd : 1 ≤ d) : IsNLemmaOf (d + 1) (halfσ d) := by
  refine ⟨by omega, by simp, ?_, ?_⟩
  · rintro ⟨x, hx⟩
    have h1 : ∀ k, 1 ≤ x k := fun k => (mem_halfσ_some d x k).1 (hx (Finset.mem_univ _))
    have h2 := (mem_halfσ_none d x).1 (hx (Finset.mem_univ _))
    have : (d : ℝ) ≤ ∑ k, x k := by
      calc (d : ℝ) = ∑ _k : Fin d, (1 : ℝ) := by simp
        _ ≤ ∑ k, x k := Finset.sum_le_sum fun k _ => h1 k
    linarith
  · rintro (_ | j)
    · refine ⟨fun _ => 1, fun o ho => ?_⟩
      rcases o with _ | k
      · simp at ho
      · exact (mem_halfσ_some d _ k).2 le_rfl
    · refine ⟨fun k => if k = j then 0 else 1, fun o ho => ?_⟩
      rcases o with _ | k
      · rw [mem_halfσ_none]
        rw [Finset.sum_ite, Finset.sum_const_zero, zero_add, Finset.sum_const, nsmul_eq_mul, mul_one,
          Finset.filter_ne', Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
          Fintype.card_fin, Nat.cast_sub hd, Nat.cast_one]
      · have hk : k ≠ j := fun e => by subst e; simp at ho
        rw [mem_halfσ_some, if_neg hk]

end Half

end NLemma

#print axioms NLemma.achievable_of_ne_univ
#print axioms NLemma.achievable_of_card_lt
#print axioms NLemma.lower_order_blind
#print axioms NLemma.ringSol_spec
#print axioms NLemma.ring_achievable_univ_iff
#print axioms NLemma.ring_isNLemma_iff
#print axioms NLemma.ring_isNLemmaOf
#print axioms NLemma.achievable_iff_nerve
#print axioms NLemma.helly_nlemma_bound
#print axioms NLemma.halfσ_convex
#print axioms NLemma.finrank_halfspace
#print axioms NLemma.halfσ_isNLemmaOf
