import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic

/-!
# Formal definition of an n-lemma

Given: a finite set `X` of alternatives, a finite set `D` of desiderata, and a
satisfaction map `σ : X → Finset D` (the desiderata each alternative satisfies).
Problem: decide whether some `x : X` has `σ x = univ`.
For `n ≥ 2`, `(X, D, σ)` is an *n-lemma* (`IsNLemmaOf n σ`) when `|D| = n`, no
alternative satisfies all of `D`, and every `(n-1)`-element subset `D \ {i}` is
satisfied by some alternative.
-/

namespace NLemma

variable {X D : Type} [Fintype X] [Fintype D] [DecidableEq D]

/-- A set of desiderata is achievable if one alternative satisfies all of it. -/
def Achievable (σ : X → Finset D) (A : Finset D) : Prop := ∃ x, A ⊆ σ x

instance (σ : X → Finset D) (A : Finset D) : Decidable (Achievable σ A) := by
  unfold Achievable; infer_instance

/-- Critical infeasibility: `univ` is not achievable, every `univ.erase i` is. -/
def IsNLemma (σ : X → Finset D) : Prop :=
  ¬ Achievable σ Finset.univ ∧ ∀ i : D, Achievable σ (Finset.univ.erase i)

instance (σ : X → Finset D) : Decidable (IsNLemma σ) := by
  unfold IsNLemma; infer_instance

/-- Definition 2: an n-lemma, with `n` a genuine parameter. -/
def IsNLemmaOf (n : ℕ) (σ : X → Finset D) : Prop :=
  2 ≤ n ∧ Fintype.card D = n ∧ IsNLemma σ

instance (n : ℕ) (σ : X → Finset D) : Decidable (IsNLemmaOf n σ) := by
  unfold IsNLemmaOf; infer_instance

omit [Fintype X] in
/-- Lemma 1 (a ⇔ b): critical infeasibility iff the achievable family is
    exactly the proper subsets of `D`. -/
theorem isNLemma_iff_family (σ : X → Finset D) :
    IsNLemma σ ↔ ∀ A : Finset D, (Achievable σ A ↔ A ≠ Finset.univ) := by
  constructor
  · rintro ⟨h1, h2⟩ A
    constructor
    · rintro hA rfl; exact h1 hA
    · intro hA
      obtain ⟨i, hi⟩ : ∃ i, i ∉ A := by
        by_contra hc
        exact hA (Finset.eq_univ_iff_forall.2 fun j => by_contra fun hj => hc ⟨j, hj⟩)
      obtain ⟨x, hx⟩ := h2 i
      exact ⟨x, fun j hj => hx (Finset.mem_erase.2 ⟨fun e => hi (e ▸ hj), Finset.mem_univ _⟩)⟩
  · intro h
    refine ⟨fun hu => (h _).1 hu rfl, fun i => (h _).2 ?_⟩
    intro e; have := Finset.mem_univ i; rw [← e] at this; simp at this

omit [Fintype X] in
/-- Lemma 1 (a ⇒ c), first half: every `σ x` lies under a coatom. -/
theorem under_coatom {σ : X → Finset D} (h : IsNLemma σ) (x : X) :
    ∃ i, σ x ⊆ Finset.univ.erase i := by
  have hne : σ x ≠ Finset.univ := fun e => h.1 ⟨x, e ▸ le_refl _⟩
  obtain ⟨i, hi⟩ : ∃ i, i ∉ σ x := by
    by_contra hc
    exact hne (Finset.eq_univ_iff_forall.2 fun j => by_contra fun hj => hc ⟨j, hj⟩)
  exact ⟨i, fun j hj => Finset.mem_erase.2 ⟨fun e => hi (e ▸ hj), Finset.mem_univ _⟩⟩

omit [Fintype X] in
/-- Lemma 1 (a ⇒ c), second half: every coatom is attained exactly. -/
theorem coatom_attained {σ : X → Finset D} (h : IsNLemma σ) (i : D) :
    ∃ x, σ x = Finset.univ.erase i := by
  obtain ⟨x, hx⟩ := h.2 i
  refine ⟨x, Finset.Subset.antisymm ?_ hx⟩
  intro j hj
  refine Finset.mem_erase.2 ⟨?_, Finset.mem_univ _⟩
  rintro rfl
  apply h.1 ⟨x, fun k _ => ?_⟩
  by_cases hk : k = j
  · exact hk ▸ hj
  · exact hx (Finset.mem_erase.2 ⟨hk, Finset.mem_univ _⟩)

omit [Fintype X] in
/-- Lemma 1 (a ⇔ c): critical infeasibility iff no `σ x` is everything and
    every coatom `univ.erase i` is some `σ x` exactly. -/
theorem isNLemma_iff_coatoms (σ : X → Finset D) :
    IsNLemma σ ↔ (∀ x, σ x ≠ Finset.univ) ∧ ∀ i, ∃ x, σ x = Finset.univ.erase i := by
  constructor
  · intro h
    exact ⟨fun x hx => h.1 ⟨x, hx ▸ le_refl _⟩, coatom_attained h⟩
  · rintro ⟨h1, h2⟩
    refine ⟨fun ⟨x, hx⟩ => h1 x (Finset.Subset.antisymm (Finset.subset_univ _) hx), fun i => ?_⟩
    obtain ⟨x, hx⟩ := h2 i
    exact ⟨x, hx ▸ le_refl _⟩

omit [Fintype X] in
/-- In an n-lemma every alternative has a nonempty deficit `D \ σ x`. -/
theorem deficit_nonempty {σ : X → Finset D} (h : IsNLemma σ) (x : X) :
    (Finset.univ \ σ x).Nonempty := by
  by_contra hne
  rw [Finset.not_nonempty_iff_eq_empty, Finset.sdiff_eq_empty_iff_subset] at hne
  exact h.1 ⟨x, hne⟩

omit [Fintype X] in
/-- For every desideratum `i` some alternative has deficit exactly `{i}`. -/
theorem deficit_eq_singleton {σ : X → Finset D} (h : IsNLemma σ) (i : D) :
    ∃ x, Finset.univ \ σ x = {i} := by
  obtain ⟨x, hx⟩ := h.2 i
  refine ⟨x, ?_⟩
  have hsub : Finset.univ \ σ x ⊆ {i} := by
    intro j hj
    rw [Finset.mem_sdiff] at hj
    by_contra hji
    exact hj.2 (hx (Finset.mem_erase.2 ⟨by simpa using hji, Finset.mem_univ j⟩))
  obtain ⟨j, hj⟩ := deficit_nonempty h x
  have := hsub hj
  rw [Finset.mem_singleton] at this
  subst this
  exact Finset.Subset.antisymm hsub (by simpa using hj)

omit [Fintype X] in
/-- Adding an alternative that satisfies everything destroys the n-lemma:
    resolution is a change of the alternative set, not a choice inside it. -/
theorem resolved_of_top {σ : X → Finset D} (x : X) (hx : σ x = Finset.univ) :
    ¬ IsNLemma σ := fun h => h.1 ⟨x, hx ▸ le_refl _⟩

/-! ## Instance 1: the one-state poster is a trilemma -/

/-- Desiderata: 0 = S (self-determination and security), 1 = Dem (democracy),
    2 = H (no crimes against humanity). -/
abbrev Des := Fin 3
/-- One-state alternatives: 0 = minority, 1 = non-democracy, 2 = expulsion. -/
abbrev OneState := Fin 3

def σPoster : OneState → Finset Des
  | 0 => {1, 2}
  | 1 => {0, 2}
  | 2 => {0, 1}

theorem poster_card : Fintype.card Des = 3 := rfl
theorem poster_trilemma : IsNLemmaOf 3 σPoster := by decide

/-- With a fourth alternative satisfying all three (the poster's two-state row), it is not. -/
def σWithTwoState : Option OneState → Finset Des
  | none => Finset.univ
  | some x => σPoster x

theorem two_state_resolves : ¬ IsNLemmaOf 3 σWithTwoState := fun h => resolved_of_top none rfl h.2.2

/-! ## Strategic dilemmas: symmetric 2-player games as 2-lemmas

Given: a finite nonempty strategy set `A` and `u : A → A → ℤ`; the row player
playing `x` against `y` receives `u x y`, the column player receives `u y x`.
Desiderata: `eff` (play your part of the payoff-best symmetric equilibrium) and
`safe` (maximise your worst-case payoff). -/

/-- 0 = eff, 1 = safe. -/
abbrev Goal := Fin 2

variable {A : Type} [Fintype A] [DecidableEq A]

def SymNE (u : A → A → ℤ) (x : A) : Prop := ∀ z, u z x ≤ u x x
def Efficient (u : A → A → ℤ) (x : A) : Prop :=
  SymNE u x ∧ ∀ y, SymNE u y → u y y ≤ u x x
/-- Maximin: every other strategy has some outcome no better than all of `x`'s. -/
def Safe (u : A → A → ℤ) (x : A) : Prop := ∀ z, ∃ y, ∀ w, u z y ≤ u x w

instance (u : A → A → ℤ) (x : A) : Decidable (SymNE u x) := by unfold SymNE; infer_instance
instance (u : A → A → ℤ) (x : A) : Decidable (Efficient u x) := by unfold Efficient; infer_instance
instance (u : A → A → ℤ) (x : A) : Decidable (Safe u x) := by unfold Safe; infer_instance

def σGame (u : A → A → ℤ) (x : A) : Finset Goal :=
  (if Efficient u x then {0} else ∅) ∪ (if Safe u x then {1} else ∅)

/-- Conformity dilemma: 0 = Dissent, 1 = Conform. -/
def uConf : Fin 2 → Fin 2 → ℤ
  | 0, 0 => 4 | 0, 1 => -3 | 1, 0 => 2 | 1, 1 => 1

theorem conformity_is_dilemma : IsNLemmaOf 2 (σGame uConf) := by decide
theorem conformity_roles : σGame uConf 0 = {0} ∧ σGame uConf 1 = {1} := by decide

/-- Weakest-link game: 0 = Hare, 1 = Boar, 2 = Stag; π = 3·min − 2·you + 1 with levels 1,2,3. -/
def uWL (x y : Fin 3) : ℤ := 3 * ((min x y : Fin 3).val + 1) - 2 * (x.val + 1) + 1

theorem weakest_link_is_dilemma : IsNLemmaOf 2 (σGame uWL) := by decide
/-- Three strategies, but still a 2-lemma: Boar satisfies neither desideratum. -/
theorem boar_satisfies_neither : σGame uWL 1 = ∅ := by decide

/-! ## The belief threshold of a 2×2 symmetric dilemma -/

/-- Playing `a` beats `b` against a partner playing `a` with probability `p`
    iff `p` exceeds `p* = (u_bb − u_ab) / ((u_aa − u_ba) + (u_bb − u_ab))`. -/
theorem threshold (uaa uab uba ubb p : ℚ) (hd : 0 < (uaa - uba) + (ubb - uab)) :
    p * uba + (1 - p) * ubb < p * uaa + (1 - p) * uab ↔
      (ubb - uab) / ((uaa - uba) + (ubb - uab)) < p := by
  rw [div_lt_iff₀ hd]; constructor <;> intro h <;> nlinarith

theorem conformity_threshold :
    ((1 : ℚ) - (-3)) / ((4 - 2) + (1 - (-3))) = 2 / 3 := by norm_num


/-! ## Tensor product of n-lemma data (Proposition 3.4) -/

section Tensor
variable {X' D' : Type} [DecidableEq D']

/-- `(X, D, σ) ⊗ (X', D', σ') = (X × X', D ⊕ D', σ × σ')`. -/
def tensor (σ : X → Finset D) (σ' : X' → Finset D') : X × X' → Finset (D ⊕ D') :=
  fun p => (σ p.1).disjSum (σ' p.2)

omit [Fintype X] [Fintype D] [DecidableEq D] [DecidableEq D'] in
/-- Achievable sets of the tensor are exactly disjoint sums of achievable sets
    (the achievable family is the join of the two simplicial complexes). -/
theorem tensor_achievable (σ : X → Finset D) (σ' : X' → Finset D')
    (J : Finset D) (J' : Finset D') :
    Achievable (tensor σ σ') (J.disjSum J') ↔ Achievable σ J ∧ Achievable σ' J' := by
  unfold Achievable tensor
  constructor
  · rintro ⟨⟨x, x'⟩, h⟩
    rw [Finset.disjSum_subset] at h
    exact ⟨⟨x, by simpa using h.1⟩, ⟨x', by simpa using h.2⟩⟩
  · rintro ⟨⟨x, hx⟩, ⟨x', hx'⟩⟩
    exact ⟨⟨x, x'⟩, Finset.disjSum_subset.2 ⟨by simpa using hx, by simpa using hx'⟩⟩

omit [Fintype X] in
/-- The tensor with an n′-lemma is never critically infeasible (only `D ≠ ∅` and
    `D'` unachievable are used), so `n-lemma ⊗ n′-lemma` is not an `(n+n′)`-lemma. -/
theorem tensor_not_nlemma [Fintype D'] {σ : X → Finset D} {σ' : X' → Finset D'}
    (h' : IsNLemma σ') [Nonempty D] : ¬ IsNLemma (tensor σ σ') := by
  rintro ⟨-, h2⟩
  obtain i := Classical.arbitrary D
  obtain ⟨⟨x, x'⟩, hx⟩ := h2 (Sum.inl i)
  apply h'.1 ⟨x', fun j _ => ?_⟩
  have : Sum.inr j ∈ (Finset.univ : Finset (D ⊕ D')).erase (Sum.inl i) :=
    Finset.mem_erase.2 ⟨by simp, Finset.mem_univ _⟩
  have := hx this
  simpa [tensor] using this

end Tensor

end NLemma

#print axioms NLemma.isNLemma_iff_family
#print axioms NLemma.under_coatom
#print axioms NLemma.coatom_attained
#print axioms NLemma.isNLemma_iff_coatoms
#print axioms NLemma.poster_card
#print axioms NLemma.deficit_nonempty
#print axioms NLemma.deficit_eq_singleton
#print axioms NLemma.resolved_of_top
#print axioms NLemma.poster_trilemma
#print axioms NLemma.two_state_resolves
#print axioms NLemma.conformity_is_dilemma
#print axioms NLemma.conformity_roles
#print axioms NLemma.weakest_link_is_dilemma
#print axioms NLemma.boar_satisfies_neither
#print axioms NLemma.threshold
#print axioms NLemma.conformity_threshold
#print axioms NLemma.tensor_achievable
#print axioms NLemma.tensor_not_nlemma
