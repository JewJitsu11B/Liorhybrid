/-
Causal paths: matrix products as sums over directed paths, linear structural models, mediation,
the min-plus (tropical) reading, and amplitudes versus probabilities.
All index sets are finite.  `prodN A n = A 0 * A 1 * ... * A (n-1)`, where the step matrices may
depend on time.  In a linear model `A i j` is the coefficient of variable `j` in the equation for `i`.
Clause index.
  P1  entry of a product = sum over paths of the product of weights:   path_sum
      constant steps, `prodN = A ^ n`:                                 prodN_const, pow_path_sum
  P2  a semiring homomorphism commutes with the path sum:              path_sum_map
  P3  no cancellation: entry nonzero iff a nonzero path exists:        support_iff, support_iff_nnreal
      cancellation in every nontrivial commutative ring:               cancel_example, cancel_example_int
      `≠ 0` does not respect addition; no homomorphism from a ring
      to the truth values under or/and, while on nonnegative reals
      `≠ 0` is one:                                                    ne_zero_not_additive, no_hom_to_bool,
                                                                       no_hom_to_zero_sum_free,
                                                                       supportHom_apply, supportHom_prodN
  P4  strictly lower triangular linear model: nilpotent, two-sided
      inverse, unique solution, path tracing:                          pow_entry_support, pow_eq_zero_of_lower,
                                                                       one_sub_mul_total, total_mul_one_sub,
                                                                       linear_unique_solution, wright, wright_causal
  P5  intervention that cuts row i:                                    cut_lower, do_solution_value,
                                                                       do_solution_unique, do_solution_affine,
                                                                       do_solution_deriv, cut_total_eq,
                                                                       do_deriv_eq_paths
  P6  mediation: total = direct + indirect; the two indirect effects
      agree for every mediator law iff there is no interaction:        mediation_split, indirect_eq_of_const,
                                                                       indirect_eq_iff, indirect_differ
  P7  min-plus: infimum of sums = tropical matrix product; cheapest
      path:                                                            tropical_sum, tropical_matrix_mul,
                                                                       tropical_path
  P8  squared modulus: multiplicative, not additive:                   normSq_multiplicative, normSq_not_additive,
                                                                       normSq_additive_iff
-/
import Mathlib

set_option autoImplicit false

namespace CausalPaths

open Finset Matrix
open scoped NNReal ENNReal

/-! ### P1, P2: products are sums over paths -/

section Paths

variable {S : Type*} [Fintype S] [DecidableEq S]

/-- The ordered product `A 0 * A 1 * ... * A (n-1)`. -/
def prodN {R : Type*} [CommSemiring R] (A : ℕ → Matrix S S R) : ℕ → Matrix S S R
  | 0 => 1
  | n + 1 => prodN A n * A n

/-- The weight of a path: the product of the entries along its steps. -/
def weight {R : Type*} [CommSemiring R] (A : ℕ → Matrix S S R) (n : ℕ) (s : Fin (n + 1) → S) : R :=
  ∏ i : Fin n, A i (s i.castSucc) (s i.succ)

variable {R : Type*} [CommSemiring R]

/-- (P1) An entry of the product is the sum over all paths of the product of the weights. -/
theorem path_sum (A : ℕ → Matrix S S R) (n : ℕ) (x y : S) :
    prodN A n x y = ∑ s : Fin (n + 1) → S with s 0 = x ∧ s (Fin.last n) = y,
      ∏ i : Fin n, A i (s i.castSucc) (s i.succ) := by
  induction n generalizing y with
  | zero =>
    rw [Finset.sum_filter, ← (Equiv.funUnique (Fin 1) S).symm.sum_comp]
    by_cases h : x = y
    · subst h; simp [prodN]
    · have : ∀ z : S, ¬ (z = x ∧ z = y) := fun z hz => h (hz.1.symm.trans hz.2)
      simp [prodN, h, this]
  | succ n ih =>
    rw [Finset.sum_filter, ← (Fin.snocEquiv fun _ : Fin (n + 2) => S).sum_comp, Fintype.sum_prod_type,
      Finset.sum_comm]
    simp only [prodN, Matrix.mul_apply, ih, Finset.sum_filter, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    have h0 : ∀ z : S, (Fin.snoc (α := fun _ : Fin (n + 2) => S) s z) 0 = s 0 := fun z => by
      rw [← Fin.castSucc_zero, Fin.snoc_castSucc]
    simp only [Fin.snocEquiv, Equiv.coe_fn_mk, h0, Fin.snoc_last, Fin.prod_univ_castSucc,
      Fin.succ_last, Fin.snoc_castSucc, Fin.succ_castSucc, Fin.val_castSucc, Fin.val_last]
    by_cases hx : s 0 = x <;> simp [hx, ite_mul]

/-- With constant steps the product is a matrix power. -/
theorem prodN_const (A : Matrix S S R) (n : ℕ) : prodN (fun _ => A) n = A ^ n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [prodN, ih, pow_succ]

/-- An entry of a matrix power is a sum over paths. -/
theorem pow_path_sum (A : Matrix S S R) (n : ℕ) (x y : S) :
    (A ^ n) x y = ∑ s : Fin (n + 1) → S with s 0 = x ∧ s (Fin.last n) = y,
      ∏ i : Fin n, A (s i.castSucc) (s i.succ) := by
  rw [← prodN_const, path_sum]

/-- (P2) A semiring homomorphism commutes with the path sum. -/
theorem path_sum_map {R' : Type*} [CommSemiring R'] (φ : R →+* R') (A : ℕ → Matrix S S R) (n : ℕ)
    (x y : S) : φ (prodN A n x y) = prodN (fun i => (A i).map φ) n x y := by
  simp only [path_sum, map_sum, map_prod, Matrix.map_apply]

/-! ### P3: support and cancellation -/

/-- (P3) Without cancellation, an entry is nonzero exactly when some path has all weights nonzero. -/
theorem support_iff {R : Type*} [CommSemiring R] [PartialOrder R] [CanonicallyOrderedAdd R]
    [NoZeroDivisors R] [Nontrivial R] (A : ℕ → Matrix S S R) (n : ℕ) (x y : S) :
    prodN A n x y ≠ 0 ↔ ∃ s : Fin (n + 1) → S, s 0 = x ∧ s (Fin.last n) = y ∧
      ∀ i : Fin n, A i (s i.castSucc) (s i.succ) ≠ 0 := by
  rw [path_sum, Ne, Finset.sum_eq_zero_iff]
  simp [Finset.prod_eq_zero_iff]

/-- The support criterion for nonnegative real weights. -/
theorem support_iff_nnreal (A : ℕ → Matrix S S ℝ≥0) (n : ℕ) (x y : S) :
    prodN A n x y ≠ 0 ↔ ∃ s : Fin (n + 1) → S, s 0 = x ∧ s (Fin.last n) = y ∧
      ∀ i : Fin n, A i (s i.castSucc) (s i.succ) ≠ 0 :=
  support_iff A n x y

end Paths

/-- Two steps on two states: out of state 0 both ways, then back to 0 with weights `1` and `-1`. -/
def cancelStep (R : Type*) [CommRing R] : ℕ → Matrix (Fin 2) (Fin 2) R
  | 0 => !![1, 1; 0, 0]
  | _ => !![1, 0; -1, 0]

/-- (P3) With signs the entry can vanish although two distinct paths have nonzero weight. -/
theorem cancel_example (R : Type*) [CommRing R] [Nontrivial R] :
    prodN (cancelStep R) 2 0 0 = 0 ∧ ∃ s t : Fin 3 → Fin 2, s ≠ t ∧
      (s 0 = 0 ∧ s (Fin.last 2) = 0 ∧
        ∀ i : Fin 2, cancelStep R i (s i.castSucc) (s i.succ) ≠ 0) ∧
      (t 0 = 0 ∧ t (Fin.last 2) = 0 ∧
        ∀ i : Fin 2, cancelStep R i (t i.castSucc) (t i.succ) ≠ 0) ∧
      (∏ i : Fin 2, cancelStep R i (s i.castSucc) (s i.succ)) ≠ 0 ∧
      (∏ i : Fin 2, cancelStep R i (t i.castSucc) (t i.succ)) ≠ 0 := by
  refine ⟨by simp [prodN, cancelStep, Matrix.mul_apply, Fin.sum_univ_two],
    ![0, 0, 0], ![0, 1, 0], by decide, ⟨rfl, rfl, ?_⟩, ⟨rfl, rfl, ?_⟩, ?_, ?_⟩
  all_goals simp [Fin.forall_fin_two, Fin.prod_univ_two, cancelStep]

/-- The cancellation example over the integers, with the two path weights written out. -/
theorem cancel_example_int :
    prodN (cancelStep ℤ) 2 0 0 = 0 ∧ weight (cancelStep ℤ) 2 ![0, 0, 0] = 1 ∧
      weight (cancelStep ℤ) 2 ![0, 1, 0] = -1 := by
  decide

/-- (P3) In a nontrivial ring, being nonzero does not turn sums into disjunctions. -/
theorem ne_zero_not_additive (R : Type*) [Ring R] [Nontrivial R] :
    ¬ ∀ a b : R, a + b ≠ 0 ↔ a ≠ 0 ∨ b ≠ 0 := by
  intro h
  exact (h 1 (-1)).2 (Or.inl one_ne_zero) (add_neg_cancel 1)

/-- Truth values as a semiring of their own: addition is `or`, multiplication is `and`. -/
def Truth : Type := Bool

instance : DecidableEq Truth := inferInstanceAs (DecidableEq Bool)
instance : Fintype Truth := inferInstanceAs (Fintype Bool)

instance : Add Truth := ⟨or⟩
instance : Mul Truth := ⟨and⟩
instance : Zero Truth := ⟨false⟩
instance : One Truth := ⟨true⟩

instance : CommSemiring Truth where
  add_assoc := by decide
  zero_add := by decide
  add_zero := by decide
  add_comm := by decide
  mul_assoc := by decide
  one_mul := by decide
  mul_one := by decide
  zero_mul := by decide
  mul_zero := by decide
  left_distrib := by decide
  right_distrib := by decide
  mul_comm := by decide
  nsmul := nsmulRec

instance : Nontrivial Truth := ⟨0, 1, by decide⟩

/-- (P3) A ring has no homomorphism to a nontrivial semiring where only `0 + 0` is `0`. -/
theorem no_hom_to_zero_sum_free (R B : Type*) [Ring R] [Semiring B] [Nontrivial B]
    (hB : ∀ a b : B, a + b = 0 → a = 0) : IsEmpty (R →+* B) := by
  refine ⟨fun φ => one_ne_zero (α := B) (hB 1 (φ (-1)) ?_)⟩
  rw [← map_one φ, ← map_add, add_neg_cancel, map_zero]

/-- (P3) No ring (in particular neither ℝ nor ℤ) has a semiring homomorphism to truth values. -/
theorem no_hom_to_bool (R : Type*) [Ring R] : IsEmpty (R →+* Truth) :=
  no_hom_to_zero_sum_free R Truth (by decide)

/-- On nonnegative reals, being nonzero is a homomorphism to truth values. -/
noncomputable def supportHom : ℝ≥0 →+* Truth where
  toFun a := (decide (a ≠ 0) : Bool)
  map_one' := by simp; rfl
  map_zero' := by simp; rfl
  map_mul' a b := by
    change _ = (decide (a ≠ 0) && decide (b ≠ 0))
    by_cases ha : a = 0 <;> by_cases hb : b = 0 <;> simp [ha, hb]
  map_add' a b := by
    change _ = (decide (a ≠ 0) || decide (b ≠ 0))
    by_cases ha : a = 0 <;> by_cases hb : b = 0 <;> simp [ha, hb]

/-- (P3) The homomorphism returns true exactly on nonzero weights. -/
theorem supportHom_apply (a : ℝ≥0) : supportHom a = 1 ↔ a ≠ 0 := by
  change decide (a ≠ 0) = true ↔ _
  simp

/-- (P3) The support of a product of nonnegative matrices is the Boolean product of the supports. -/
theorem supportHom_prodN {S : Type*} [Fintype S] [DecidableEq S] (A : ℕ → Matrix S S ℝ≥0) (n : ℕ)
    (x y : S) : prodN A n x y ≠ 0 ↔ prodN (fun i => (A i).map supportHom) n x y = 1 := by
  rw [← path_sum_map, supportHom_apply]

/-! ### P4: linear structural model on an ordered set of variables -/

section Linear

variable {R : Type*} [CommRing R] {n : ℕ}

/-- Strictly lower triangular: variable `i` depends only on earlier variables. -/
def Lower (A : Matrix (Fin n) (Fin n) R) : Prop := ∀ i j, A i j ≠ 0 → j < i

/-- A nonzero entry of `A ^ k` descends by at least `k` positions. -/
theorem pow_entry_support {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) (k : ℕ) (i j : Fin n)
    (h : (A ^ k) i j ≠ 0) : (j : ℕ) + k ≤ i := by
  induction k generalizing j with
  | zero =>
    by_cases hij : i = j
    · simp [hij]
    · simp [hij] at h
  | succ k ih =>
    rw [pow_succ, Matrix.mul_apply] at h
    obtain ⟨m, -, hm⟩ := Finset.exists_ne_zero_of_sum_ne_zero h
    have h1 := ih m (left_ne_zero_of_mul hm)
    have h2 : (j : ℕ) < m := hA m j (right_ne_zero_of_mul hm)
    omega

/-- (P4) A strictly lower triangular matrix is nilpotent: `A ^ n = 0`. -/
theorem pow_eq_zero_of_lower {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) : A ^ n = 0 := by
  ext i j
  by_contra h
  have := pow_entry_support hA n i j h
  omega

/-- (P4) `(1 - A) * ∑ k<n, A^k = 1`. -/
theorem one_sub_mul_total {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) :
    (1 - A) * ∑ k ∈ range n, A ^ k = 1 := by
  rw [mul_neg_geom_sum, pow_eq_zero_of_lower hA, sub_zero]

/-- (P4) `(∑ k<n, A^k) * (1 - A) = 1`. -/
theorem total_mul_one_sub {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) :
    (∑ k ∈ range n, A ^ k) * (1 - A) = 1 := by
  rw [geom_sum_mul_neg, pow_eq_zero_of_lower hA, sub_zero]

/-- (P4) The structural equations `x = A x + u` hold exactly for `x = (∑ k<n, A^k) u`. -/
theorem linear_unique_solution {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) (u x : Fin n → R) :
    x = A *ᵥ x + u ↔ x = (∑ k ∈ range n, A ^ k) *ᵥ u := by
  have e : x = A *ᵥ x + u ↔ (1 - A) *ᵥ x = u := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_iff_eq_add']
  rw [e]
  constructor
  · intro h
    rw [← h, Matrix.mulVec_mulVec, total_mul_one_sub hA, Matrix.one_mulVec]
  · intro h
    rw [h, Matrix.mulVec_mulVec, one_sub_mul_total hA, Matrix.one_mulVec]

/-- (P4) The total effect is the sum over paths of the product of the coefficients (row to column). -/
theorem wright (A : Matrix (Fin n) (Fin n) R) (j i : Fin n) :
    (∑ k ∈ range n, A ^ k) j i =
      ∑ k ∈ range n, ∑ s : Fin (k + 1) → Fin n with s 0 = j ∧ s (Fin.last k) = i,
        ∏ l : Fin k, A (s l.castSucc) (s l.succ) := by
  simp only [Matrix.sum_apply, pow_path_sum]

/-- (P4) The same with paths in causal direction, from the cause `i` to the effect `j`. -/
theorem wright_causal (A : Matrix (Fin n) (Fin n) R) (j i : Fin n) :
    (∑ k ∈ range n, A ^ k) j i =
      ∑ k ∈ range n, ∑ s : Fin (k + 1) → Fin n with s 0 = i ∧ s (Fin.last k) = j,
        ∏ l : Fin k, A (s l.succ) (s l.castSucc) := by
  rw [Matrix.sum_apply]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← Matrix.transpose_apply (A ^ k), Matrix.transpose_pow, pow_path_sum]
  rfl

/-! ### P5: intervention in the linear model -/

/-- The matrix with row `i` cut: variable `i` no longer listens to its causes. -/
def cut (A : Matrix (Fin n) (Fin n) R) (i : Fin n) : Matrix (Fin n) (Fin n) R := A.updateRow i 0

/-- (P5) Cutting a row keeps the matrix strictly lower triangular. -/
theorem cut_lower {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) (i : Fin n) : Lower (cut A i) := by
  intro j k h
  by_cases hj : j = i
  · subst hj; simp [cut] at h
  · rw [cut, Matrix.updateRow_ne hj] at h
    exact hA j k h

/-- (P5) Every solution of the cut system with `u i = a` has `x i = a`. -/
theorem do_solution_value (A : Matrix (Fin n) (Fin n) R) (i : Fin n) (u' x : Fin n → R) (a : R)
    (hu : u' i = a) (hx : x = cut A i *ᵥ x + u') : x i = a := by
  have h := congrFun hx i
  simpa [cut, Matrix.mulVec, hu] using h

/-- (P5) The cut system has exactly one solution. -/
theorem do_solution_unique {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) (i : Fin n)
    (u x : Fin n → R) (a : R) :
    x = cut A i *ᵥ x + Function.update u i a ↔
      x = (∑ k ∈ range n, cut A i ^ k) *ᵥ Function.update u i a :=
  linear_unique_solution (cut_lower hA i) _ _

/-- (P5) `T u` is affine in the value `a` placed at `i`, with slope `T j i` (used with `T` the total effect). -/
theorem do_solution_affine (T : Matrix (Fin n) (Fin n) R) (i j : Fin n) (u : Fin n → R) (a : R) :
    (T *ᵥ Function.update u i a) j = (T *ᵥ Function.update u i 0) j + a * T j i := by
  have h : Function.update u i a = Function.update u i 0 + Pi.single i a := by
    ext k
    by_cases hk : k = i
    · subst hk; simp
    · simp [hk]
  rw [h, Matrix.mulVec_add, Pi.add_apply, Matrix.mulVec_single]
  simp [mul_comm]

/-- (P5) Cutting row `i` leaves column `i` of the total effect unchanged: no path returns to `i`. -/
theorem cut_total_eq {A : Matrix (Fin n) (Fin n) R} (hA : Lower A) (i j : Fin n) :
    (∑ k ∈ range n, cut A i ^ k) j i = (∑ k ∈ range n, A ^ k) j i := by
  set T := ∑ k ∈ range n, A ^ k with hT
  set T' := ∑ k ∈ range n, cut A i ^ k with hT'
  have key : T = T' + T' * ((A - cut A i) * T) := by
    have h1 : T' * (1 - cut A i) = 1 := total_mul_one_sub (cut_lower hA i)
    have h2 : (1 - A) * T = 1 := one_sub_mul_total hA
    calc T = T' * (1 - cut A i) * T := by rw [h1, one_mul]
      _ = T' * ((1 - A) * T) + T' * ((A - cut A i) * T) := by noncomm_ring
      _ = _ := by rw [h2, mul_one]
  have hz : ∀ l, ((A - cut A i) * T) l i = 0 := by
    intro l
    rw [Matrix.mul_apply]
    refine Finset.sum_eq_zero fun m _ => ?_
    by_cases hl : l = i
    · subst hl
      by_contra h
      have h1 : A l m ≠ 0 := by simpa [cut] using left_ne_zero_of_mul h
      have h2 : T m l ≠ 0 := right_ne_zero_of_mul h
      rw [hT, Matrix.sum_apply] at h2
      obtain ⟨k, -, hk⟩ := Finset.exists_ne_zero_of_sum_ne_zero h2
      have h3 := pow_entry_support hA k m l hk
      have h4 : (m : ℕ) < l := hA l m h1
      omega
    · simp [cut, Matrix.updateRow_ne hl]
  rw [key, Matrix.add_apply, Matrix.mul_apply (M := T')]
  simp [hz]

end Linear

/-- (P5) The derivative of `x j` in the set value `a` is the `(j,i)` entry of the cut total effect. -/
theorem do_solution_deriv {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ} (hA : Lower A) (i j : Fin n)
    (u : Fin n → ℝ) (x : ℝ → Fin n → ℝ)
    (hx : ∀ a, x a = cut A i *ᵥ x a + Function.update u i a) (a : ℝ) :
    HasDerivAt (fun a => x a j) ((∑ k ∈ range n, cut A i ^ k) j i) a := by
  have h : (fun a => x a j) = fun a =>
      ((∑ k ∈ range n, cut A i ^ k) *ᵥ Function.update u i 0) j +
        a * (∑ k ∈ range n, cut A i ^ k) j i := by
    funext b
    rw [(do_solution_unique hA i u (x b) b).1 (hx b)]
    exact do_solution_affine _ i j u b
  rw [h]
  simpa using ((hasDerivAt_id a).mul_const
    ((∑ k ∈ range n, cut A i ^ k) j i)).const_add
      (((∑ k ∈ range n, cut A i ^ k) *ᵥ Function.update u i 0) j)

/-- (P5) The effect of setting `i` on `j` is the sum over causal paths `i → j` of the uncut model. -/
theorem do_deriv_eq_paths {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ} (hA : Lower A) (i j : Fin n)
    (u : Fin n → ℝ) (x : ℝ → Fin n → ℝ)
    (hx : ∀ a, x a = cut A i *ᵥ x a + Function.update u i a) (a : ℝ) :
    HasDerivAt (fun a => x a j)
      (∑ k ∈ range n, ∑ s : Fin (k + 1) → Fin n with s 0 = i ∧ s (Fin.last k) = j,
        ∏ l : Fin k, A (s l.succ) (s l.castSucc)) a := by
  rw [← wright_causal, ← cut_total_eq hA]
  exact do_solution_deriv hA i j u x hx a

/-! ### P6: mediation -/

section Mediation

variable {M : Type*} [Fintype M]

/-- Mean outcome when the direct input is `x` and the mediator is drawn as if the input were `x'`. -/
def E (g f : Bool → M → ℝ) (x x' : Bool) : ℝ := ∑ m, g x m * f x' m

/-- (P6) Total effect = direct effect at 0 + indirect effect at 1. -/
theorem mediation_split (g f : Bool → M → ℝ) :
    E g f true true - E g f false false =
      (E g f true false - E g f false false) + (E g f true true - E g f true false) := by
  ring

/-- (P6) If the direct contrast does not depend on the mediator, the two indirect effects agree. -/
theorem indirect_eq_of_const (g f : Bool → M → ℝ) (c : ℝ) (hg : ∀ m, g true m - g false m = c)
    (hf : ∀ x, ∑ m, f x m = 1) :
    E g f true true - E g f true false = E g f false true - E g f false false := by
  have h : ∀ x, E g f true x - E g f false x = c := fun x => by
    simp only [E, ← Finset.sum_sub_distrib, ← sub_mul, hg, ← Finset.mul_sum, hf, mul_one]
  linarith [h true, h false]

/-- (P6) The indirect effects agree for every mediator law iff the direct contrast is constant. -/
theorem indirect_eq_iff (g : Bool → M → ℝ) :
    (∀ f : Bool → M → ℝ, (∀ x m, 0 ≤ f x m) → (∀ x, ∑ m, f x m = 1) →
      E g f true true - E g f true false = E g f false true - E g f false false) ↔
    ∀ m m', g true m - g false m = g true m' - g false m' := by
  classical
  constructor
  · intro h m m'
    have := h (fun x l => if l = (if x then m else m') then 1 else 0)
      (fun x l => by positivity) (fun x => by simp)
    simp [E] at this
    linarith
  · intro h f _ hf
    rcases isEmpty_or_nonempty M with hM | ⟨⟨m0⟩⟩
    · simp [E]
    · exact indirect_eq_of_const g f _ (fun m => h m m0) hf

end Mediation

/-- (P6) With interaction (outcome 1 only if both input and mediator are 1) they differ: 1 versus 0. -/
theorem indirect_differ : ∃ g f : Bool → Bool → ℝ, (∀ x m, 0 ≤ f x m) ∧ (∀ x, ∑ m, f x m = 1) ∧
    E g f true true - E g f true false = 1 ∧ E g f false true - E g f false false = 0 := by
  refine ⟨fun x m => if x && m then 1 else 0, fun x m => if m = x then 1 else 0,
    fun x m => by positivity, fun x => by simp, ?_, ?_⟩ <;> simp [E]

/-! ### P7: the min-plus semiring -/

section Tropical

open MinTropical

/-- (P7) An infimum of sums is a sum of products in the min-plus semiring. -/
theorem tropical_sum {A X : Type*} [Fintype A] (f : A → ℝ≥0∞) (d : A → X → ℝ≥0∞) (x : X) :
    ⨅ a, f a + d a x = untrop (∑ a, trop (f a) * trop (d a x)) := by
  rw [Finset.untrop_sum', Finset.inf_univ_eq_iInf]
  rfl

/-- (P7) Entry by entry, the infimum of sums is a matrix product over the min-plus semiring. -/
theorem tropical_matrix_mul {B A X : Type*} [Fintype A] (F : Matrix B A ℝ≥0∞)
    (D : Matrix A X ℝ≥0∞) (b : B) (x : X) :
    ⨅ a, F b a + D a x = untrop ((F.map trop * D.map trop) b x) :=
  tropical_sum (F b) D x

/-- (P7) An iterated min-plus product is the least total cost over paths. -/
theorem tropical_path {S : Type*} [Fintype S] [DecidableEq S] (D : ℕ → Matrix S S ℝ≥0∞) (n : ℕ)
    (x y : S) : untrop (prodN (fun i => (D i).map trop) n x y) =
      ⨅ s : {s : Fin (n + 1) → S // s 0 = x ∧ s (Fin.last n) = y},
        ∑ i : Fin n, D i (s.1 i.castSucc) (s.1 i.succ) := by
  rw [path_sum, Finset.untrop_sum', Finset.inf_eq_iInf, iInf_subtype]
  simp [untrop_prod]

end Tropical

/-! ### P8: amplitudes and probabilities -/

/-- (P8) The squared modulus is multiplicative along a path. -/
theorem normSq_multiplicative (z w : ℂ) : ‖z * w‖ ^ 2 = ‖z‖ ^ 2 * ‖w‖ ^ 2 := by
  rw [norm_mul, mul_pow]

/-- (P8) The squared modulus is not additive over paths: two nonzero amplitudes can cancel. -/
theorem normSq_not_additive : ∃ z w : ℂ, z + w = 0 ∧ z ≠ 0 ∧ w ≠ 0 ∧
    ‖z + w‖ ^ 2 ≠ ‖z‖ ^ 2 + ‖w‖ ^ 2 :=
  ⟨1, -1, by simp, by simp, by simp, by norm_num⟩

/-- (P8) It is additive exactly when the interference term vanishes. -/
theorem normSq_additive_iff (z w : ℂ) :
    ‖z + w‖ ^ 2 = ‖z‖ ^ 2 + ‖w‖ ^ 2 ↔ (z * (starRingEnd ℂ) w).re = 0 := by
  rw [Complex.sq_norm, Complex.sq_norm, Complex.sq_norm, Complex.normSq_add]
  constructor <;> intro h <;> linarith

end CausalPaths

#print axioms CausalPaths.path_sum
#print axioms CausalPaths.prodN_const
#print axioms CausalPaths.pow_path_sum
#print axioms CausalPaths.path_sum_map
#print axioms CausalPaths.support_iff
#print axioms CausalPaths.support_iff_nnreal
#print axioms CausalPaths.cancel_example
#print axioms CausalPaths.cancel_example_int
#print axioms CausalPaths.ne_zero_not_additive
#print axioms CausalPaths.no_hom_to_bool
#print axioms CausalPaths.no_hom_to_zero_sum_free
#print axioms CausalPaths.supportHom_apply
#print axioms CausalPaths.supportHom_prodN
#print axioms CausalPaths.pow_entry_support
#print axioms CausalPaths.pow_eq_zero_of_lower
#print axioms CausalPaths.one_sub_mul_total
#print axioms CausalPaths.total_mul_one_sub
#print axioms CausalPaths.linear_unique_solution
#print axioms CausalPaths.wright
#print axioms CausalPaths.wright_causal
#print axioms CausalPaths.cut_lower
#print axioms CausalPaths.do_solution_value
#print axioms CausalPaths.do_solution_unique
#print axioms CausalPaths.do_solution_affine
#print axioms CausalPaths.cut_total_eq
#print axioms CausalPaths.do_solution_deriv
#print axioms CausalPaths.do_deriv_eq_paths
#print axioms CausalPaths.mediation_split
#print axioms CausalPaths.indirect_eq_of_const
#print axioms CausalPaths.indirect_eq_iff
#print axioms CausalPaths.indirect_differ
#print axioms CausalPaths.tropical_sum
#print axioms CausalPaths.tropical_matrix_mul
#print axioms CausalPaths.tropical_path
#print axioms CausalPaths.normSq_multiplicative
#print axioms CausalPaths.normSq_not_additive
#print axioms CausalPaths.normSq_additive_iff
