import Mathlib

/-
Worked numbers for docs/papers/categorical_causal_inference, in exact rational arithmetic.

`fdAdjust` and `bdAdjust` are the front-door and back-door formulas of CausalIdentification.lean, written
again over ℚ so that this file stands alone.  Tables 1 to 3 are the observed laws published by Jacobs,
Kissinger and Zanasi (first index smoking, second tar, third cancer).

Clause index:
* CB1 `tables_are_laws`                 each table is a strictly positive law
* CB2 `table1`, `table2`, `table3`, `table2_effect_ne_zero`   observed conditionals and effects after cutting the wire
* CB3 `hidden1_reproduces`, `hidden1_effect`   a full model with a hidden cause: same table, same effect
* CB4 `frontdoor_is_backdoor_twice`     the front-door formula is a back-door formula composed with a kernel
* CB5 `source_first_entry`              the first entry of the law after the cut, against the printed 0.38
* CB6 `kidney`                          kidney stones: crude and adjusted success rates
* CB8 `zero_effect`                     a strongly associated table whose effect is exactly zero
* CB7 `null_treatment`                  a treatment with no effect: crude, stratified, and history formulas
* CB9 `bow_positive`                    a hidden common cause and no mediator: two models with no zero entries
-/

namespace CausalBenchmark

/-- Front-door adjustment, read from a law of (X, M, Y). -/
def fdAdjust (p : Bool → Bool → Bool → ℚ) (x y : Bool) : ℚ :=
  ∑ m, ((∑ y', p x m y') / ∑ m', ∑ y', p x m' y') *
    ∑ x', (∑ m', ∑ y', p x' m' y') * (p x' m y / ∑ y', p x' m y')

/-- Back-door adjustment, read from a law of (Z, X, Y). -/
def bdAdjust (p : Bool → Bool → Bool → ℚ) (x y : Bool) : ℚ :=
  ∑ z, (∑ x', ∑ y', p z x' y') * (p z x y / ∑ y', p z x y')

/-- The observed conditional probability of `Y = y` given `X = x`. -/
def crude (p : Bool → Bool → Bool → ℚ) (x y : Bool) : ℚ :=
  (∑ m, p x m y) / ∑ m, ∑ y', p x m y'

/-- A table of eight counts out of one hundred, in the order 000, 001, 010, 011, 100, 101, 110, 111. -/
def table (a b c d e f g h : ℚ) : Bool → Bool → Bool → ℚ
  | false, false, false => a / 100
  | false, false, true => b / 100
  | false, true, false => c / 100
  | false, true, true => d / 100
  | true, false, false => e / 100
  | true, false, true => f / 100
  | true, true, false => g / 100
  | true, true, true => h / 100

/-- Published table 1. -/
def w1 := table 50 10 1 2 10 5 2 20
/-- Published table 2. -/
def w2 := table 14 5 16 5 10 21 10 19
/-- Published table 3. -/
def w3 := table 30 5 20 5 5 5 25 5

/-- Each table is a strictly positive probability law. -/
theorem tables_are_laws : ∀ w ∈ [w1, w2, w3],
    (∀ x m y, 0 < w x m y) ∧ ∑ x, ∑ m, ∑ y, w x m y = 1 := by
  simp [w1, w2, w3, table]
  norm_num

/-- Table 1: observed 4/21 and 25/37; after cutting the wire 8783/34650 and 4013/7400. -/
theorem table1 : crude w1 false true = 4 / 21 ∧ crude w1 true true = 25 / 37 ∧
    fdAdjust w1 false true = 8783 / 34650 ∧ fdAdjust w1 true true = 4013 / 7400 := by
  simp [crude, fdAdjust, w1, table]
  norm_num

/-- Table 2: observed 1/4 and 2/3; after cutting the wire 449/899 and 599/1197. -/
theorem table2 : crude w2 false true = 1 / 4 ∧ crude w2 true true = 2 / 3 ∧
    fdAdjust w2 false true = 449 / 899 ∧ fdAdjust w2 true true = 599 / 1197 := by
  simp [crude, fdAdjust, w2, table]
  norm_num

/-- Table 3: observed 1/6 and 1/4; after cutting the wire 11/45 and 37/175, so the sign flips. -/
theorem table3 : crude w3 false true = 1 / 6 ∧ crude w3 true true = 1 / 4 ∧
    fdAdjust w3 false true = 11 / 45 ∧ fdAdjust w3 true true = 37 / 175 := by
  simp [crude, fdAdjust, w3, table]
  norm_num

/-- Table 2 has a small effect, not a zero one: the difference is 1048/1076103. -/
theorem table2_effect_ne_zero : fdAdjust w2 true true - fdAdjust w2 false true = 1048 / 1076103 := by
  simp [fdAdjust, w2, table]
  norm_num

/-- A table with observed probabilities 1/4 and 3/4 whose effect is exactly zero. -/
theorem zero_effect :
    crude (table (900 / 32) (300 / 32) (300 / 32) (100 / 32) (100 / 32) (300 / 32) (300 / 32) (900 / 32))
        false true = 1 / 4 ∧
      crude (table (900 / 32) (300 / 32) (300 / 32) (100 / 32) (100 / 32) (300 / 32) (300 / 32) (900 / 32))
        true true = 3 / 4 ∧
      ∀ x, fdAdjust (table (900 / 32) (300 / 32) (300 / 32) (100 / 32) (100 / 32) (300 / 32) (300 / 32)
        (900 / 32)) x true = 1 / 2 := by
  refine ⟨?_, ?_, fun x => ?_⟩
  · simp [crude, table]; norm_num
  · simp [crude, table]; norm_num
  · cases x <;> simp [fdAdjust, table] <;> norm_num

/-- Law of the hidden cause in a full model for table 1. -/
def hU (u : Bool) : ℚ := if u then 37 / 100 else 63 / 100
/-- Smoking copies the hidden cause. -/
def hS (u x : Bool) : ℚ := if x = u then 1 else 0
/-- Tar given smoking. -/
def hT (x m : Bool) : ℚ := if x then (if m then 22 / 37 else 15 / 37) else if m then 1 / 21 else 20 / 21
/-- Cancer given tar and the hidden cause. -/
def hC (m u y : Bool) : ℚ :=
  let q : ℚ := match u, m with
    | false, false => 1 / 6 | false, true => 2 / 3 | true, false => 1 / 3 | true, true => 10 / 11
  if y then q else 1 - q

/-- The full model with a hidden cause reproduces table 1 exactly. -/
theorem hidden1_reproduces : ∀ x m y, ∑ u, hU u * hS u x * hT x m * hC m u y = w1 x m y := by
  intro x m y
  cases x <;> cases m <;> cases y <;> simp [hU, hS, hT, hC, w1, table] <;> norm_num

/-- Cutting the wire into smoking in the full model gives the front-door values. -/
theorem hidden1_effect :
    (∑ u, hU u * ∑ m, hT false m * hC m u true) = 8783 / 34650 ∧
      (∑ u, hU u * ∑ m, hT true m * hC m u true) = 4013 / 7400 := by
  simp [hU, hT, hC]
  norm_num

/-- The front-door formula composes the kernel from `X` to `M` with a back-door adjustment for `X`. -/
theorem frontdoor_is_backdoor_twice (p : Bool → Bool → Bool → ℚ) (x y : Bool) :
    fdAdjust p x y = ∑ m, ((∑ y', p x m y') / ∑ m', ∑ y', p x m' y') * bdAdjust p m y := rfl

/-- The entry printed as 0.38 in the source is 463/1260, which lies strictly between 0.367 and 0.368. -/
theorem source_first_entry :
    (1 / 2 : ℚ) * ((∑ y', w1 false false y') / ∑ m', ∑ y', w1 false m' y') * bdAdjust w1 false false
      = 463 / 1260 ∧ (0.367 : ℚ) < 463 / 1260 ∧ (463 / 1260 : ℚ) < 0.368 := by
  simp [bdAdjust, w1, table]
  norm_num

/-- Kidney stones: treatment A 39/50 against B 289/350 crude; adjusted for stone size the order reverses. -/
theorem kidney :
    ((81 + 192 : ℚ) / (87 + 263) = 39 / 50 ∧ (234 + 55 : ℚ) / (270 + 80) = 289 / 350) ∧
    ((357 / 700 : ℚ) * (81 / 87) + 343 / 700 * (192 / 263) = 634983 / 762700 ∧
      (357 / 700 : ℚ) * (234 / 270) + 343 / 700 * (55 / 80) = 6231 / 8000) ∧
    ((39 / 50 : ℚ) < 289 / 350 ∧ (6231 / 8000 : ℚ) < 634983 / 762700) := by
  norm_num

/-- Joint law of (U, A0, L, A1, Y) in which no arrow leads from A0, L or A1 to Y. -/
def nullJoint (u a l b y : Bool) : ℚ :=
  let pick (q : ℚ) (v : Bool) : ℚ := if v then q else 1 - q
  1 / 2 * (1 / 2) * pick ((1 + (if a then 2 else 0) + (if u then 4 else 0)) / 8) l *
    pick (if l then 3 / 4 else 1 / 4) b * pick (if u then 3 / 4 else 1 / 4) y

/-- The observed law, with the hidden cause summed out. -/
def nullObs (a l b y : Bool) : ℚ := ∑ u, nullJoint u a l b y

/-- No effect at all, yet the crude and the stratified comparisons differ; the history formula returns 1/2. -/
theorem null_treatment :
    ((∑ l, nullObs false l true true) / (∑ l, ∑ y, nullObs false l true y) = 4 / 7 ∧
      (∑ l, nullObs true l true true) / (∑ l, ∑ y, nullObs true l true y) = 5 / 9) ∧
    (nullObs false false true true / (∑ y, nullObs false false true y) = 2 / 5 ∧
      nullObs true false true true / (∑ y, nullObs true false true y) = 1 / 3) ∧
    ∀ a b, ∑ l, ((∑ b', ∑ y, nullObs a l b' y) / ∑ l', ∑ b', ∑ y, nullObs a l' b' y) *
      (nullObs a l b true / ∑ y, nullObs a l b y) = 1 / 2 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [nullObs, nullJoint]; norm_num
  · simp [nullObs, nullJoint]; norm_num
  · intro a b
    cases a <;> cases b <;> simp [nullObs, nullJoint] <;> norm_num

/-- Two-valued kernel from its probability of `true`. -/
def coin (q : ℚ) (v : Bool) : ℚ := if v then q else 1 - q

/-- Treatment follows a fair hidden coin with probability 3/4.  In the first model the outcome listens to the
treatment, in the second to the hidden coin.  Every entry is positive, the observed laws are equal, and the
effects of setting the treatment to `true` are 5/8 and 1/2. -/
theorem bow_positive :
    let f : Bool → Bool → ℚ := fun u x => if x = u then 3 / 4 else 1 / 4
    let g₁ : Bool → Bool → Bool → ℚ := fun x _ y => coin (if x then 5 / 8 else 3 / 8) y
    let g₂ : Bool → Bool → Bool → ℚ := fun _ u y => coin (if u then 3 / 4 else 1 / 4) y
    (∀ u x, 0 < f u x) ∧ (∀ x u y, 0 < g₁ x u y ∧ 0 < g₂ x u y) ∧
      (∀ x y, ∑ u, 1 / 2 * f u x * g₁ x u y = ∑ u, 1 / 2 * f u x * g₂ x u y) ∧
      ∑ u : Bool, 1 / 2 * g₁ true u true = 5 / 8 ∧ ∑ u : Bool, 1 / 2 * g₂ true u true = 1 / 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro u x; cases u <;> cases x <;> norm_num
  · intro x u y; cases x <;> cases u <;> cases y <;> norm_num [coin]
  · intro x y; cases x <;> cases y <;> simp [coin] <;> norm_num
  · simp [coin]
  · simp [coin]; norm_num

end CausalBenchmark

#print axioms CausalBenchmark.tables_are_laws
#print axioms CausalBenchmark.table1
#print axioms CausalBenchmark.table2
#print axioms CausalBenchmark.table3
#print axioms CausalBenchmark.hidden1_reproduces
#print axioms CausalBenchmark.hidden1_effect
#print axioms CausalBenchmark.frontdoor_is_backdoor_twice
#print axioms CausalBenchmark.source_first_entry
#print axioms CausalBenchmark.kidney
#print axioms CausalBenchmark.null_treatment
#print axioms CausalBenchmark.table2_effect_ne_zero
#print axioms CausalBenchmark.zero_effect
#print axioms CausalBenchmark.bow_positive
