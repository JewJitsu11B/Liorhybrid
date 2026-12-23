/-
Causal identification over finite sets: stochastic matrices, the ordered n-node model with
interventions, the adjustment formulas, and what an observed law can and cannot determine.

A kernel is a function `f : X → Y → ℝ` with nonnegative entries and unit row sums.  A quantity is
"written through the observed law" when it is a function whose only model argument is that law
(`bdAdjust`, `fdAdjust`).  Division by zero is zero, as in Mathlib.

Clause index:

* CI1  `comp_stoch`, `comp_assoc`, `idK_stoch`, `id_comp`, `comp_id`
                               finite kernels compose, associatively, with the identity as unit
* CI2  `det_iff`               copying after `f` = `f` on both copies iff `f` is a function
* CI3  `doAt_isModel`, `joint_nonneg`, `joint_sum_one`, `joint_doAt_sum_one`, `truncated`,
       `weighting`, `upstream_agree`, `upstream_invariant`
                               the ordered n-node model; an intervention does not change its past
       `joint_sum_one_empty`, `uniform_isModel`
                               why a value must exist; the hypotheses are satisfiable
       `sum_update`, `partial_step`, `partial_steps`, `partialJoint_last`
                               the summation of the nodes in decreasing order
* CI4  `bdDoEffect_truncated`, `backdoor`, `backdoor_identified`
                               adjustment for an observed common cause
* CI5  `fdDoEffect_truncated`, `frontdoor`, `frontdoor_identified`, `frontdoor_satisfiable`
                               adjustment through a mediator, with the common cause hidden
* CI6  `bowDoEffect_truncated`, `bow_not_identified`, `bow_no_functional`
                               one hidden common cause and no mediator: two models, one observed law
* CI7  `identified_iff`        identified iff constant on the fibers of observation
* CI8  `sharp_set`, `sharp_set_sound`, `coarser`
                               the sharp set of values; a coarser observation only enlarges it
* CI9  `frechet_iff`, `frechet_net`
                               the exact range of a joint cell given both marginals; the net effect
* CI10 `triangle_le_two`, `opp_isLaw`, `opp_marginals`, `triangle_no_global`,
       `triangle_no_global_pairs`
                               pairwise laws that agree on every overlap and have no joint law
-/
import Mathlib

open Finset

namespace CausalId

/-- A kernel between finite sets: nonnegative entries, unit row sums. -/
def IsStoch {X Y : Type*} [Fintype Y] (f : X → Y → ℝ) : Prop :=
  (∀ x y, 0 ≤ f x y) ∧ ∀ x, ∑ y, f x y = 1

/-- A probability law on a finite set. -/
def IsLaw {X : Type*} [Fintype X] (p : X → ℝ) : Prop :=
  (∀ x, 0 ≤ p x) ∧ ∑ x, p x = 1

/-- Composition of kernels: the matrix product. -/
def comp {X Y Z : Type*} [Fintype Y] (f : X → Y → ℝ) (g : Y → Z → ℝ) : X → Z → ℝ :=
  fun x z => ∑ y, f x y * g y z

/-- The identity kernel. -/
def idK (X : Type*) [DecidableEq X] : X → X → ℝ := fun x y => if x = y then 1 else 0

/-! ### CI1: kernels form a category -/

section Category

variable {W X Y Z : Type*}

/-- The composite of two stochastic kernels is stochastic. -/
theorem comp_stoch [Fintype Y] [Fintype Z] {f : X → Y → ℝ} {g : Y → Z → ℝ}
    (hf : IsStoch f) (hg : IsStoch g) : IsStoch (comp f g) := by
  refine ⟨fun x z => sum_nonneg fun y _ => mul_nonneg (hf.1 x y) (hg.1 y z), fun x => ?_⟩
  simp only [comp]
  rw [sum_comm]
  simp only [← mul_sum, hg.2, mul_one, hf.2]

/-- Composition of kernels is associative. -/
theorem comp_assoc [Fintype X] [Fintype Y] (f : W → X → ℝ) (g : X → Y → ℝ) (h : Y → Z → ℝ) :
    comp (comp f g) h = comp f (comp g h) := by
  funext w z
  simp only [comp, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => mul_assoc _ _ _

/-- The identity kernel is stochastic. -/
theorem idK_stoch [Fintype X] [DecidableEq X] : IsStoch (idK X) := by
  refine ⟨fun x y => ?_, fun x => by simp [idK]⟩
  unfold idK
  split_ifs <;> norm_num

/-- The identity kernel is a left unit. -/
theorem id_comp [Fintype X] [DecidableEq X] (f : X → Y → ℝ) : comp (idK X) f = f := by
  funext x y
  simp [comp, idK]

/-- The identity kernel is a right unit. -/
theorem comp_id [Fintype Y] [DecidableEq Y] (f : X → Y → ℝ) : comp f (idK Y) = f := by
  funext x y
  simp [comp, idK]

/-! ### CI2: copyable kernels are functions -/

/-- A stochastic kernel commutes with copying exactly when it is a point mass at a function. -/
theorem det_iff [Fintype Y] [DecidableEq Y] {f : X → Y → ℝ} (hf : IsStoch f) :
    (∀ x y y', (if y = y' then f x y else 0) = f x y * f x y') ↔
      ∃ h : X → Y, ∀ x y, f x y = if y = h x then 1 else 0 := by
  constructor
  · intro H
    have ex : ∀ x, ∃ y, f x y ≠ 0 := by
      intro x
      by_contra hne
      push Not at hne
      have := hf.2 x
      simp [hne] at this
    choose h hh using ex
    have h1 : ∀ x, f x (h x) = 1 := by
      intro x
      have := H x (h x) (h x)
      rw [ite_eq_left rfl] at this
      exact mul_left_cancel₀ (hh x) (by rw [← this, mul_one])
    refine ⟨h, fun x y => ?_⟩
    split_ifs with hy
    · rw [hy, h1]
    · have := H x y (h x)
      rw [ite_eq_right hy, h1, mul_one] at this
      exact this.symm
  · rintro ⟨h, hh⟩ x y y'
    rw [hh, hh]
    by_cases h1 : y = y'
    · subst h1; simp
    · by_cases h2 : y = h x
      · have : y' ≠ h x := fun h3 => h1 (h2.trans h3.symm)
        simp [h1, this]
      · simp [h2]

end Category

/-! ### CI3: the ordered n-node model -/

section Model

variable {n : ℕ} {V : Type*}

/-- A family of mechanisms: node `i` reads only earlier nodes and returns a law on `V`. -/
structure IsModel [Fintype V] (k : Fin n → (Fin n → V) → V → ℝ) : Prop where
  /-- Mechanism `i` depends only on the coordinates before `i`. -/
  local_past : ∀ i ω ω', (∀ j, j < i → ω j = ω' j) → k i ω = k i ω'
  /-- Entries are nonnegative. -/
  nonneg : ∀ i ω v, 0 ≤ k i ω v
  /-- Rows sum to one. -/
  sum_one : ∀ i ω, ∑ v, k i ω v = 1

/-- The joint law: the product of the mechanisms along a configuration. -/
def joint (k : Fin n → (Fin n → V) → V → ℝ) (ω : Fin n → V) : ℝ := ∏ i, k i ω (ω i)

/-- The intervention: mechanism `i` replaced by the point mass at `a`. -/
def doAt [DecidableEq V] (k : Fin n → (Fin n → V) → V → ℝ) (i : Fin n) (a : V) :
    Fin n → (Fin n → V) → V → ℝ :=
  Function.update k i fun _ v => if v = a then 1 else 0

/-- An intervention on a model is again a model. -/
theorem doAt_isModel [Fintype V] [DecidableEq V] {k : Fin n → (Fin n → V) → V → ℝ}
    (hk : IsModel k) (i : Fin n) (a : V) : IsModel (doAt k i a) := by
  refine ⟨fun j ω ω' h => ?_, fun j ω v => ?_, fun j ω => ?_⟩
  · by_cases hj : j = i
    · subst hj; simp [doAt]
    · simpa [doAt, hj] using hk.local_past j ω ω' h
  · by_cases hj : j = i
    · subst hj
      simp only [doAt, Function.update_self]
      split_ifs <;> norm_num
    · simpa [doAt, hj] using hk.nonneg j ω v
  · by_cases hj : j = i
    · subst hj; simp [doAt]
    · simpa [doAt, hj] using hk.sum_one j ω

/-- The joint law is nonnegative. -/
theorem joint_nonneg [Fintype V] {k : Fin n → (Fin n → V) → V → ℝ} (hk : IsModel k)
    (ω : Fin n → V) : 0 ≤ joint k ω :=
  prod_nonneg fun i _ => hk.nonneg i ω (ω i)

/-- The product of the mechanisms of the first `m` nodes. -/
def partialJoint (k : Fin n → (Fin n → V) → V → ℝ) (m : ℕ) (ω : Fin n → V) : ℝ :=
  ∏ i with i.val < m, k i ω (ω i)

/-- Resampling one coordinate over all values counts every configuration `|V|` times. -/
theorem sum_update [Fintype V] [DecidableEq V] (i : Fin n) (F : (Fin n → V) → ℝ) :
    ∑ ω : Fin n → V, ∑ v, F (Function.update ω i v) = Fintype.card V * ∑ ω, F ω := by
  classical
  have key : ∑ p : (Fin n → V) × V, F (Function.update p.1 i p.2)
      = ∑ p : (Fin n → V) × V, F p.1 := by
    refine sum_nbij' (fun p => (Function.update p.1 i p.2, p.1 i))
      (fun p => (Function.update p.1 i p.2, p.1 i)) ?_ ?_ ?_ ?_ ?_ <;> simp
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type] at key
  rw [key, mul_sum]
  simp

/-- Summing out node `m` from a function of the earlier nodes removes its mechanism. -/
theorem partial_step [Fintype V] {k : Fin n → (Fin n → V) → V → ℝ} (hk : IsModel k)
    (m : ℕ) (hm : m < n) (φ : (Fin n → V) → ℝ)
    (hφ : ∀ ω ω' : Fin n → V, (∀ j : Fin n, j.val < m → ω j = ω' j) → φ ω = φ ω') :
    Fintype.card V * ∑ ω, partialJoint k (m + 1) ω * φ ω = ∑ ω, partialJoint k m ω * φ ω := by
  classical
  set i : Fin n := ⟨m, hm⟩ with hi
  have split : ∀ ω, partialJoint k (m + 1) ω = k i ω (ω i) * partialJoint k m ω := by
    intro ω
    have hs : (univ.filter fun j : Fin n => j.val < m + 1)
        = insert i (univ.filter fun j : Fin n => j.val < m) := by
      ext j
      simp only [mem_filter, mem_univ, true_and, mem_insert, hi, Fin.ext_iff]
      omega
    unfold partialJoint
    rw [hs, prod_insert (by simp [hi])]
  have agree : ∀ (ω : Fin n → V) (v : V) (j : Fin n), j.val < m →
      Function.update ω i v j = ω j := by
    intro ω v j hj
    exact Function.update_of_ne (fun h => by simp [h, hi] at hj) _ _
  have hP : ∀ (ω : Fin n → V) (v : V),
      partialJoint k m (Function.update ω i v) = partialJoint k m ω := by
    intro ω v
    refine prod_congr rfl fun j hj => ?_
    have hj' : j.val < m := by simpa using hj
    rw [agree ω v j hj', hk.local_past j _ ω fun l hl => agree ω v l (lt_trans hl hj')]
  rw [← sum_update i]
  refine sum_congr rfl fun ω _ => ?_
  have : ∀ v, partialJoint k (m + 1) (Function.update ω i v) * φ (Function.update ω i v)
      = k i ω v * (partialJoint k m ω * φ ω) := by
    intro v
    rw [split, hP, hφ _ ω (agree ω v), Function.update_self,
      hk.local_past i _ ω fun l hl => agree ω v l hl, mul_assoc]
  simp only [this]
  rw [← sum_mul, hk.sum_one, one_mul]

/-- Summing out the nodes `m, …, m + d - 1` from a function of the nodes before `m`. -/
theorem partial_steps [Fintype V] {k : Fin n → (Fin n → V) → V → ℝ} (hk : IsModel k)
    (m d : ℕ) (hm : m + d ≤ n) (φ : (Fin n → V) → ℝ)
    (hφ : ∀ ω ω' : Fin n → V, (∀ j : Fin n, j.val < m → ω j = ω' j) → φ ω = φ ω') :
    (Fintype.card V : ℝ) ^ d * ∑ ω, partialJoint k (m + d) ω * φ ω
      = ∑ ω, partialJoint k m ω * φ ω := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [← ih (by omega), pow_succ, mul_assoc, ← add_assoc,
      partial_step hk (m + d) (by omega) φ fun ω ω' h => hφ ω ω' fun j hj => h j (by omega)]

/-- The full partial product is the joint law. -/
theorem partialJoint_last (k : Fin n → (Fin n → V) → V → ℝ) (ω : Fin n → V) :
    partialJoint k n ω = joint k ω := by
  simp [partialJoint, joint]

/-- The joint law of a model sums to one, as soon as there is at least one value. -/
theorem joint_sum_one [Fintype V] [Nonempty V] {k : Fin n → (Fin n → V) → V → ℝ}
    (hk : IsModel k) : ∑ ω, joint k ω = 1 := by
  classical
  have h := partial_steps hk 0 n (by omega) (fun _ => 1) fun _ _ _ => rfl
  have h0 : (Fintype.card V : ℝ) ^ n ≠ 0 := pow_ne_zero _ (by simp)
  simp only [zero_add, partialJoint_last, mul_one] at h
  refine mul_left_cancel₀ h0 ?_
  rw [h, mul_one]
  simp [partialJoint]

/-- With no values the row conditions hold vacuously and the joint law sums to zero. -/
theorem joint_sum_one_empty :
    ∃ k : Fin 1 → (Fin 1 → Empty) → Empty → ℝ, IsModel k ∧ ∑ ω, joint k ω = 0 :=
  ⟨fun _ _ _ => 0, ⟨fun _ _ _ _ => rfl, fun _ _ _ => le_rfl, fun _ ω => (ω 0).elim⟩, by simp⟩

/-- The uniform mechanisms form a model, so the hypotheses are satisfiable for every `n`. -/
theorem uniform_isModel [Fintype V] [Nonempty V] :
    IsModel (n := n) fun _ _ (_ : V) => (Fintype.card V : ℝ)⁻¹ :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ => by positivity, fun _ _ => by simp⟩

/-- The joint law after an intervention sums to one. -/
theorem joint_doAt_sum_one [Fintype V] [DecidableEq V] {k : Fin n → (Fin n → V) → V → ℝ}
    (hk : IsModel k) (i : Fin n) (a : V) : ∑ ω, joint (doAt k i a) ω = 1 :=
  haveI : Nonempty V := ⟨a⟩
  joint_sum_one (doAt_isModel hk i a)

/-- The truncated product: the intervention replaces one factor by an indicator. -/
theorem truncated [DecidableEq V] (k : Fin n → (Fin n → V) → V → ℝ) (i : Fin n) (a : V)
    (ω : Fin n → V) :
    joint (doAt k i a) ω = (if ω i = a then 1 else 0) * ∏ j ∈ univ.erase i, k j ω (ω j) := by
  unfold joint
  rw [← mul_prod_erase univ _ (mem_univ i)]
  congr 1
  · simp [doAt]
  · refine prod_congr rfl fun j hj => ?_
    simp [doAt, ne_of_mem_erase hj]

/-- Weighting: the interventional law times the removed factor is the observed law. -/
theorem weighting [DecidableEq V] (k : Fin n → (Fin n → V) → V → ℝ) (i : Fin n)
    (ω : Fin n → V) : k i ω (ω i) * joint (doAt k i (ω i)) ω = joint k ω := by
  rw [truncated, ite_eq_left rfl, one_mul]
  exact mul_prod_erase univ (fun j => k j ω (ω j)) (mem_univ i)

/-- Two models with the same mechanisms before `i` give the same mean to every function of the
coordinates before `i`. -/
theorem upstream_agree [Fintype V] [Nonempty V] {k k' : Fin n → (Fin n → V) → V → ℝ}
    (hk : IsModel k) (hk' : IsModel k') (i : Fin n) (hkk : ∀ j, j < i → k j = k' j)
    (φ : (Fin n → V) → ℝ)
    (hφ : ∀ ω ω' : Fin n → V, (∀ j, j < i → ω j = ω' j) → φ ω = φ ω') :
    ∑ ω, joint k ω * φ ω = ∑ ω, joint k' ω * φ ω := by
  have hn : i.val + (n - i.val) = n := by omega
  have h := partial_steps hk i.val (n - i.val) hn.le φ hφ
  have h' := partial_steps hk' i.val (n - i.val) hn.le φ hφ
  simp only [hn, partialJoint_last] at h h'
  have h0 : (Fintype.card V : ℝ) ^ (n - i.val) ≠ 0 := pow_ne_zero _ (by simp)
  refine mul_left_cancel₀ h0 ?_
  rw [h, h']
  refine sum_congr rfl fun ω _ => ?_
  congr 1
  refine prod_congr rfl fun j hj => ?_
  rw [hkk j (by simpa using hj)]

/-- An intervention at `i` does not change the law of the coordinates before `i`. -/
theorem upstream_invariant [Fintype V] [DecidableEq V] {k : Fin n → (Fin n → V) → V → ℝ}
    (hk : IsModel k) (i : Fin n) (a : V) (φ : (Fin n → V) → ℝ)
    (hφ : ∀ ω ω' : Fin n → V, (∀ j, j < i → ω j = ω' j) → φ ω = φ ω') :
    ∑ ω, joint (doAt k i a) ω * φ ω = ∑ ω, joint k ω * φ ω :=
  haveI : Nonempty V := ⟨a⟩
  upstream_agree (doAt_isModel hk i a) hk i
    (fun _ hj => Function.update_of_ne hj.ne _ _) φ hφ

end Model

/-! ### CI4: adjustment for an observed common cause -/

section Backdoor

variable {Z X Y : Type*} [Fintype Z] [Fintype X] [Fintype Y]

/-- The observed law of `Z → X`, `(Z, X) → Y`. -/
def bdJoint (pZ : Z → ℝ) (f : Z → X → ℝ) (g : Z → X → Y → ℝ) (z : Z) (x : X) (y : Y) : ℝ :=
  pZ z * f z x * g z x y

/-- The law of `Y` after setting `X` to `x`. -/
def bdDoEffect (pZ : Z → ℝ) (g : Z → X → Y → ℝ) (x : X) (y : Y) : ℝ := ∑ z, pZ z * g z x y

/-- The adjustment formula, a function of the observed law `p` alone:
`∑ z, p(z) * p(y | z, x)`. -/
noncomputable def bdAdjust (p : Z → X → Y → ℝ) (x : X) (y : Y) : ℝ :=
  ∑ z, (∑ x', ∑ y', p z x' y') * (p z x y / ∑ y', p z x y')

omit [Fintype Y] in
/-- The interventional law is the `Y`-marginal after replacing `f` by a point mass. -/
theorem bdDoEffect_truncated [DecidableEq X] (pZ : Z → ℝ) (g : Z → X → Y → ℝ) (a : X) (y : Y) :
    ∑ z, ∑ x, bdJoint pZ (fun _ x => if x = a then 1 else 0) g z x y = bdDoEffect pZ g a y := by
  simp [bdJoint, bdDoEffect]

/-- Adjustment for the common cause recovers the interventional law from the observed law; strata
of probability zero contribute zero on both sides. -/
theorem backdoor (pZ : Z → ℝ) (f : Z → X → ℝ) (g : Z → X → Y → ℝ)
    (hf : IsStoch f) (hg : ∀ z, IsStoch (g z)) (x : X) (hpos : ∀ z, 0 < f z x) (y : Y) :
    bdDoEffect pZ g x y = bdAdjust (bdJoint pZ f g) x y := by
  refine sum_congr rfl fun z _ => ?_
  have h1 : ∀ x', ∑ y', bdJoint pZ f g z x' y' = pZ z * f z x' := by
    intro x'
    simp only [bdJoint, ← mul_sum, (hg z).2, mul_one]
  have h2 : ∑ x', ∑ y', bdJoint pZ f g z x' y' = pZ z := by
    simp only [h1, ← mul_sum, hf.2, mul_one]
  rw [h1, h2]
  rcases eq_or_ne (pZ z) 0 with h0 | h0
  · simp [h0]
  · have := (hpos z).ne'
    unfold bdJoint
    field_simp

/-- Two models with one observed law, both positive at `x`, have the same interventional law. -/
theorem backdoor_identified (pZ pZ' : Z → ℝ) (f f' : Z → X → ℝ) (g g' : Z → X → Y → ℝ)
    (hf : IsStoch f) (hf' : IsStoch f') (hg : ∀ z, IsStoch (g z)) (hg' : ∀ z, IsStoch (g' z))
    (x : X) (hpos : ∀ z, 0 < f z x) (hpos' : ∀ z, 0 < f' z x)
    (hobs : bdJoint pZ f g = bdJoint pZ' f' g') (y : Y) :
    bdDoEffect pZ g x y = bdDoEffect pZ' g' x y := by
  rw [backdoor pZ f g hf hg x hpos, backdoor pZ' f' g' hf' hg' x hpos', hobs]

end Backdoor

/-! ### CI5: adjustment through a mediator -/

section Frontdoor

variable {U X M Y : Type*} [Fintype U] [Fintype X] [Fintype M] [Fintype Y]

/-- The full law of `U → X`, `X → M`, `(M, U) → Y`. -/
def fdJoint (pU : U → ℝ) (f : U → X → ℝ) (h : X → M → ℝ) (g : M → U → Y → ℝ)
    (u : U) (x : X) (m : M) (y : Y) : ℝ :=
  pU u * f u x * h x m * g m u y

/-- The observed law: `U` summed out. -/
def fdObs (pU : U → ℝ) (f : U → X → ℝ) (h : X → M → ℝ) (g : M → U → Y → ℝ)
    (x : X) (m : M) (y : Y) : ℝ :=
  ∑ u, fdJoint pU f h g u x m y

/-- The law of `Y` after setting `X` to `x`. -/
def fdDoEffect (pU : U → ℝ) (h : X → M → ℝ) (g : M → U → Y → ℝ) (x : X) (y : Y) : ℝ :=
  ∑ u, pU u * ∑ m, h x m * g m u y

/-- The mediator formula, a function of the observed law `p` alone:
`∑ m, p(m | x) * ∑ x', p(x') * p(y | x', m)`. -/
noncomputable def fdAdjust (p : X → M → Y → ℝ) (x : X) (y : Y) : ℝ :=
  ∑ m, ((∑ y', p x m y') / ∑ m', ∑ y', p x m' y') *
    ∑ x', (∑ m', ∑ y', p x' m' y') * (p x' m y / ∑ y', p x' m y')

omit [Fintype Y] in
/-- The interventional law is the `Y`-marginal after replacing `f` by a point mass. -/
theorem fdDoEffect_truncated [DecidableEq X] (pU : U → ℝ) (h : X → M → ℝ) (g : M → U → Y → ℝ)
    (a : X) (y : Y) :
    ∑ u, ∑ x, ∑ m, fdJoint pU (fun _ x => if x = a then 1 else 0) h g u x m y
      = fdDoEffect pU h g a y := by
  refine sum_congr rfl fun u _ => ?_
  rw [sum_eq_single a (fun x _ hx => by simp [fdJoint, hx]) (by simp), mul_sum]
  exact sum_congr rfl fun m _ => by simp [fdJoint, mul_assoc]

/-- The mediator formula recovers the interventional law from the observed law although the common
cause is hidden.  Positivity of `p(x)` is needed only at the intervened value. -/
theorem frontdoor (pU : U → ℝ) (f : U → X → ℝ) (h : X → M → ℝ) (g : M → U → Y → ℝ)
    (hU : IsLaw pU) (hf : IsStoch f) (hh : IsStoch h) (hg : ∀ m, IsStoch (g m))
    (x : X) (hx : 0 < ∑ m, ∑ y, fdObs pU f h g x m y) (hpos : ∀ x m, 0 < h x m) (y : Y) :
    fdDoEffect pU h g x y = fdAdjust (fdObs pU f h g) x y := by
  have obs : ∀ x m y, fdObs pU f h g x m y = h x m * ∑ u, pU u * f u x * g m u y := by
    intro x m y
    simp only [fdObs, fdJoint, mul_sum]
    exact sum_congr rfl fun u _ => by ring
  have hxm : ∀ x m, ∑ y', fdObs pU f h g x m y' = h x m * ∑ u, pU u * f u x := by
    intro x m
    simp only [obs, ← mul_sum]
    rw [sum_comm]
    simp only [← mul_sum, (hg m).2, mul_one]
  have hX : ∀ x, ∑ m, ∑ y', fdObs pU f h g x m y' = ∑ u, pU u * f u x := by
    intro x
    simp only [hxm, ← sum_mul, hh.2, one_mul]
  have inner : ∀ m, ∑ x', (∑ m', ∑ y', fdObs pU f h g x' m' y') *
      (fdObs pU f h g x' m y / ∑ y', fdObs pU f h g x' m y') = ∑ u, pU u * g m u y := by
    intro m
    have : ∀ x', (∑ m', ∑ y', fdObs pU f h g x' m' y') *
        (fdObs pU f h g x' m y / ∑ y', fdObs pU f h g x' m y')
        = ∑ u, pU u * f u x' * g m u y := by
      intro x'
      rw [hX, hxm, obs]
      have h1 := (hpos x' m).ne'
      rcases eq_or_ne (∑ u, pU u * f u x') 0 with h0 | h0
      · have hz := (sum_eq_zero_iff_of_nonneg
          fun u _ => mul_nonneg (hU.1 u) (hf.1 u x')).1 h0
        rw [h0, zero_mul]
        exact (sum_eq_zero fun u hu => by rw [hz u hu, zero_mul]).symm
      · field_simp
    simp only [this]
    rw [sum_comm]
    refine sum_congr rfl fun u _ => ?_
    rw [← sum_mul, ← mul_sum, hf.2, mul_one]
  have hx' : ∑ u, pU u * f u x ≠ 0 := by rw [← hX]; exact hx.ne'
  unfold fdDoEffect fdAdjust
  simp only [inner]
  simp only [hX]
  simp only [hxm, mul_div_assoc, div_self hx', mul_one]
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun m _ => sum_congr rfl fun u _ => by ring

/-- Two models with one observed law, both positive, have the same interventional law; the hidden
sets may differ. -/
theorem frontdoor_identified {U' : Type*} [Fintype U'] (pU : U → ℝ) (pU' : U' → ℝ)
    (f : U → X → ℝ) (f' : U' → X → ℝ) (h h' : X → M → ℝ) (g : M → U → Y → ℝ) (g' : M → U' → Y → ℝ)
    (hU : IsLaw pU) (hf : IsStoch f) (hh : IsStoch h) (hg : ∀ m, IsStoch (g m))
    (hU' : IsLaw pU') (hf' : IsStoch f') (hh' : IsStoch h') (hg' : ∀ m, IsStoch (g' m))
    (x : X) (hx : 0 < ∑ m, ∑ y, fdObs pU f h g x m y)
    (hpos : ∀ x m, 0 < h x m) (hpos' : ∀ x m, 0 < h' x m)
    (hobs : fdObs pU f h g = fdObs pU' f' h' g') (y : Y) :
    fdDoEffect pU h g x y = fdDoEffect pU' h' g' x y := by
  rw [frontdoor pU f h g hU hf hh hg x hx hpos,
    frontdoor pU' f' h' g' hU' hf' hh' hg' x (hobs ▸ hx) hpos', hobs]

/-- The hypotheses of the mediator formula hold for fair coins at every node. -/
theorem frontdoor_satisfiable :
    ∃ (pU : Bool → ℝ) (f h : Bool → Bool → ℝ) (g : Bool → Bool → Bool → ℝ),
      IsLaw pU ∧ IsStoch f ∧ IsStoch h ∧ (∀ m, IsStoch (g m)) ∧
      (∀ x, 0 < ∑ m, ∑ y, fdObs pU f h g x m y) ∧ ∀ x m, 0 < h x m := by
  refine ⟨fun _ => 1 / 2, fun _ _ => 1 / 2, fun _ _ => 1 / 2, fun _ _ _ => 1 / 2, ?_⟩
  simp only [IsLaw, IsStoch, fdObs, fdJoint, Fintype.sum_bool]
  norm_num

end Frontdoor

/-! ### CI6: a hidden common cause without a mediator -/

section Bow

variable {U X Y : Type*} [Fintype U]

/-- The observed law of `U → X`, `(X, U) → Y` with `U` hidden. -/
def bowObs (pU : U → ℝ) (f : U → X → ℝ) (g : X → U → Y → ℝ) (x : X) (y : Y) : ℝ :=
  ∑ u, pU u * f u x * g x u y

/-- The law of `Y` after setting `X` to `x`. -/
def bowDoEffect (pU : U → ℝ) (g : X → U → Y → ℝ) (x : X) (y : Y) : ℝ := ∑ u, pU u * g x u y

/-- The interventional law is the `Y`-marginal of the law with `f` replaced by a point mass. -/
theorem bowDoEffect_truncated [Fintype X] [DecidableEq X] (pU : U → ℝ) (g : X → U → Y → ℝ)
    (a : X) (y : Y) :
    ∑ x, bowObs pU (fun _ x => if x = a then 1 else 0) g x y = bowDoEffect pU g a y := by
  rw [sum_eq_single a (fun x _ hx => by simp [bowObs, hx]) (by simp)]
  simp [bowObs, bowDoEffect]

/-- The hidden fair coin. -/
noncomputable def bowU : Bool → ℝ := fun _ => 1 / 2

/-- `X` copies `U`. -/
def bowF : Bool → Bool → ℝ := fun u x => if x = u then 1 else 0

/-- First model: `Y` copies `X`. -/
def bowG₁ : Bool → Bool → Bool → ℝ := fun x _ y => if y = x then 1 else 0

/-- Second model: `Y` copies `U`. -/
def bowG₂ : Bool → Bool → Bool → ℝ := fun _ u y => if y = u then 1 else 0

/-- Two stochastic models with the same observed law of `(X, Y)`; setting `X = 1` gives `Y = 1` with
probability `1` in the first and `1/2` in the second. -/
theorem bow_not_identified :
    IsLaw bowU ∧ IsStoch bowF ∧ (∀ x, IsStoch (bowG₁ x)) ∧ (∀ x, IsStoch (bowG₂ x)) ∧
      (∀ x y, bowObs bowU bowF bowG₁ x y = bowObs bowU bowF bowG₂ x y) ∧
      bowDoEffect bowU bowG₁ true true = 1 ∧ bowDoEffect bowU bowG₂ true true = 1 / 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [IsLaw, IsStoch, bowU, bowF, bowG₁, bowG₂, bowObs, bowDoEffect]

/-- No function of the observed law returns the interventional probability for all models. -/
theorem bow_no_functional :
    ¬ ∃ Φ : (Bool → Bool → ℝ) → ℝ, ∀ (pU : Bool → ℝ) (f : Bool → Bool → ℝ)
      (g : Bool → Bool → Bool → ℝ), IsLaw pU → IsStoch f → (∀ x, IsStoch (g x)) →
        bowDoEffect pU g true true = Φ (bowObs pU f g) := by
  rintro ⟨Φ, hΦ⟩
  obtain ⟨hU, hF, h1, h2, hobs, e1, e2⟩ := bow_not_identified
  have hobs' : bowObs bowU bowF bowG₁ = bowObs bowU bowF bowG₂ := by
    funext x y; exact hobs x y
  have a1 := hΦ bowU bowF bowG₁ hU hF h1
  have a2 := hΦ bowU bowF bowG₂ hU hF h2
  rw [hobs', ← a2, e1, e2] at a1
  norm_num at a1

end Bow

/-! ### CI7, CI8: identification and sharp sets -/

section Identification

variable {M D D' T : Type*}

/-- A quantity factors through observation exactly when it is constant on observational fibers. -/
theorem identified_iff (O : M → D) (θ : M → T) :
    (∃ θbar : Set.range O → T, ∀ m, θ m = θbar ⟨O m, Set.mem_range_self m⟩) ↔
      ∀ m m', O m = O m' → θ m = θ m' := by
  constructor
  · rintro ⟨θbar, h⟩ m m' e
    rw [h m, h m']
    exact congrArg θbar (Subtype.ext e)
  · intro H
    exact ⟨fun d => θ d.2.choose, fun m =>
      H _ _ (Set.mem_range_self (f := O) m).choose_spec.symm⟩

/-- A set-valued answer is sound for every model exactly when it contains each fiber's image. -/
theorem sharp_set (O : M → D) (θ : M → T) (S : D → Set T) :
    (∀ m, θ m ∈ S (O m)) ↔ ∀ d, θ '' (O ⁻¹' {d}) ⊆ S d := by
  constructor
  · rintro H d _ ⟨m, rfl, rfl⟩
    exact H m
  · intro H m
    exact H (O m) ⟨m, rfl, rfl⟩

/-- The image of the fiber is itself a sound answer, hence the smallest one. -/
theorem sharp_set_sound (O : M → D) (θ : M → T) (m : M) : θ m ∈ θ '' (O ⁻¹' {O m}) :=
  ⟨m, rfl, rfl⟩

/-- A coarser observation can only enlarge the sharp set. -/
theorem coarser (O : M → D) (O' : M → D') (c : D → D') (hc : O' = c ∘ O) (θ : M → T) (m : M) :
    θ '' (O ⁻¹' {O m}) ⊆ θ '' (O' ⁻¹' {O' m}) := by
  subst hc
  rintro _ ⟨m', h, rfl⟩
  exact ⟨m', congrArg c h, rfl⟩

end Identification

/-! ### CI9: the Fréchet interval -/

/-- The laws on `Bool × Bool` with first marginal `p` and second marginal `q`. -/
def IsCoupling (p q : ℝ) (j : Bool → Bool → ℝ) : Prop :=
  (∀ a b, 0 ≤ j a b) ∧ ∑ a, ∑ b, j a b = 1 ∧ ∑ b, j true b = p ∧ ∑ a, j a true = q

/-- The joint cell of two events with probabilities `p` and `q` ranges over exactly the interval
`[max 0 (p + q - 1), min p q]`. -/
theorem frechet_iff (p q s : ℝ) :
    (∃ j, IsCoupling p q j ∧ j true true = s) ↔ max 0 (p + q - 1) ≤ s ∧ s ≤ min p q := by
  constructor
  · rintro ⟨j, ⟨h0, h1, hp, hq⟩, rfl⟩
    simp only [Fintype.sum_bool] at h1 hp hq
    have a := h0 true true
    have b := h0 true false
    have c := h0 false true
    have d := h0 false false
    exact ⟨max_le a (by linarith), le_min (by linarith) (by linarith)⟩
  · rintro ⟨h1, h2⟩
    obtain ⟨a, b⟩ := max_le_iff.1 h1
    obtain ⟨c, d⟩ := le_min_iff.1 h2
    refine ⟨fun x y => match x, y with
      | true, true => s
      | true, false => p - s
      | false, true => q - s
      | false, false => 1 - p - q + s, ⟨?_, ?_, ?_, ?_⟩, rfl⟩
    · rintro (_ | _) (_ | _) <;> dsimp only <;> linarith
    all_goals simp only [Fintype.sum_bool]; ring

/-- Every coupling has the same net effect: the difference of the off-diagonal cells is `p - q`. -/
theorem frechet_net {p q : ℝ} {j : Bool → Bool → ℝ} (hj : IsCoupling p q j) :
    j true false - j false true = p - q := by
  obtain ⟨-, -, hp, hq⟩ := hj
  simp only [Fintype.sum_bool] at hp hq
  linarith

/-! ### CI10: three pairwise laws without a joint law -/

/-- The probability of `a ≠ b` under a weight on `Bool × Bool × Bool`. -/
def neAB (w : Bool × Bool × Bool → ℝ) : ℝ := ∑ t, if t.1 ≠ t.2.1 then w t else 0

/-- The probability of `b ≠ c`. -/
def neBC (w : Bool × Bool × Bool → ℝ) : ℝ := ∑ t, if t.2.1 ≠ t.2.2 then w t else 0

/-- The probability of `a ≠ c`. -/
def neAC (w : Bool × Bool × Bool → ℝ) : ℝ := ∑ t, if t.1 ≠ t.2.2 then w t else 0

/-- The fair, perfectly opposed law on a pair. -/
noncomputable def opp : Bool × Bool → ℝ := fun t => if t.1 ≠ t.2 then 1 / 2 else 0

/-- Under every joint law the three disagreement probabilities add up to at most two. -/
theorem triangle_le_two {w : Bool × Bool × Bool → ℝ} (hw : IsLaw w) :
    neAB w + neBC w + neAC w ≤ 2 := by
  obtain ⟨h0, h1⟩ := hw
  have a := h0 (true, true, true)
  have b := h0 (false, false, false)
  simp only [Fintype.sum_prod_type, Fintype.sum_bool] at h1
  simp only [neAB, neBC, neAC, Fintype.sum_prod_type, Fintype.sum_bool]
  simp
  linarith

/-- No joint law makes all three pairs disagree with certainty. -/
theorem triangle_no_global :
    ¬ ∃ w : Bool × Bool × Bool → ℝ, IsLaw w ∧ neAB w = 1 ∧ neBC w = 1 ∧ neAC w = 1 := by
  rintro ⟨w, hw, h1, h2, h3⟩
  have := triangle_le_two hw
  linarith

/-- The opposed pair law is a probability law, and its two coordinates disagree with certainty. -/
theorem opp_isLaw : IsLaw opp ∧ (∑ t : Bool × Bool, if t.1 ≠ t.2 then opp t else 0) = 1 := by
  refine ⟨⟨fun t => ?_, ?_⟩, ?_⟩
  · unfold opp; split_ifs <;> norm_num
  · simp [opp, Fintype.sum_prod_type]; norm_num
  · simp [opp, Fintype.sum_prod_type]; norm_num

/-- Both marginals of the opposed pair law are fair, so three copies of it placed on the pairs
`ab`, `bc`, `ac` agree on every shared variable. -/
theorem opp_marginals : (∀ a, ∑ b, opp (a, b) = 1 / 2) ∧ ∀ b, ∑ a, opp (a, b) = 1 / 2 := by
  constructor <;> rintro (_ | _) <;> simp [opp]

/-- Although the three opposed pair laws agree on their overlaps, no joint law has them as its
pair marginals. -/
theorem triangle_no_global_pairs :
    ¬ ∃ w : Bool × Bool × Bool → ℝ, IsLaw w ∧ (∀ a b, ∑ c, w (a, b, c) = opp (a, b)) ∧
      (∀ b c, ∑ a, w (a, b, c) = opp (b, c)) ∧ ∀ a c, ∑ b, w (a, b, c) = opp (a, c) := by
  rintro ⟨w, hw, hab, hbc, hac⟩
  have e1 := hab true false
  have e2 := hab false true
  have e3 := hbc true false
  have e4 := hbc false true
  have e5 := hac true false
  have e6 := hac false true
  refine triangle_no_global ⟨w, hw, ?_, ?_, ?_⟩ <;>
    simp [neAB, neBC, neAC, opp, Fintype.sum_prod_type] at * <;> linarith

end CausalId

/-! ### Axiom audit -/

#print axioms CausalId.comp_stoch
#print axioms CausalId.comp_assoc
#print axioms CausalId.idK_stoch
#print axioms CausalId.id_comp
#print axioms CausalId.comp_id
#print axioms CausalId.det_iff
#print axioms CausalId.doAt_isModel
#print axioms CausalId.joint_nonneg
#print axioms CausalId.sum_update
#print axioms CausalId.partial_step
#print axioms CausalId.partial_steps
#print axioms CausalId.partialJoint_last
#print axioms CausalId.joint_sum_one
#print axioms CausalId.joint_sum_one_empty
#print axioms CausalId.uniform_isModel
#print axioms CausalId.joint_doAt_sum_one
#print axioms CausalId.truncated
#print axioms CausalId.weighting
#print axioms CausalId.upstream_agree
#print axioms CausalId.upstream_invariant
#print axioms CausalId.bdDoEffect_truncated
#print axioms CausalId.backdoor
#print axioms CausalId.backdoor_identified
#print axioms CausalId.fdDoEffect_truncated
#print axioms CausalId.frontdoor
#print axioms CausalId.frontdoor_identified
#print axioms CausalId.frontdoor_satisfiable
#print axioms CausalId.bowDoEffect_truncated
#print axioms CausalId.bow_not_identified
#print axioms CausalId.bow_no_functional
#print axioms CausalId.identified_iff
#print axioms CausalId.sharp_set
#print axioms CausalId.sharp_set_sound
#print axioms CausalId.coarser
#print axioms CausalId.frechet_iff
#print axioms CausalId.frechet_net
#print axioms CausalId.triangle_le_two
#print axioms CausalId.triangle_no_global
#print axioms CausalId.opp_isLaw
#print axioms CausalId.opp_marginals
#print axioms CausalId.triangle_no_global_pairs
