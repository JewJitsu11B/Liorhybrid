import Custodes.Optimization.IIS
import Mathlib.Data.Rat.BigOperators
import Mathlib.Order.Interval.Finset.Fin

/-! # The best split of an error budget over a chain of stages (on family F1)

A chain has `n` stages. Stage `i` may add an error of its own of at most `e i`, its allowance, and it enlarges every
error that reaches it by at most the factor `L i`. At the end of the chain an own error of stage `i` therefore counts
`L (i + 1) * ... * L (n - 1)` times (`Plan.weight`), and the plan is kept when every allowance lies between its floor
and its ceiling and the weighted sum is at most the budget `T` (`Plan.Keeps`).

* `best_split`: an optimality certificate of `LP.checkOptimal` for the program of the plan is a split that keeps the
  plan and is worth the most, among all real allowances.
* `price_bound`: for any other budget the best worth grows by at most `y 0` for each unit of budget.
* `stages_too_dear`, `no_split`: a certificate of `IIS.checkIIS` names stages whose floors do not fit into the budget
  together, although they fit once any one of them is left out.

The theorems say nothing about where the factors, floors, ceilings and worths come from: they are inputs. They do not
say that the best split is the only one, nor that a named set of stages is the only one or the one with the fewest
stages. The weights have the form of the bound for a chain of stages (`weight_nat`), which is a worst case.
-/

namespace Custodes.Imaging.Budget
open Finset Matrix

/-- A chain of `n` stages: `L i` is how strongly stage `i` enlarges an error that reaches it, `floor i` and `ceil i`
bound the error allowed to stage `i`, `gain i` is what one more unit of allowance is worth there. -/
structure Plan (n : ℕ) where
  L : Fin n → ℚ
  floor : Fin n → ℚ
  ceil : Fin n → ℚ
  gain : Fin n → ℚ

variable {n : ℕ} (P : Plan n)

/-- What one unit of error of stage `i` costs at the end: the product of the factors of the later stages. -/
def Plan.weight (i : Fin n) : ℚ := ∏ j ∈ Ioi i, P.L j

/-- The allowances `e` lie between floor and ceiling and cost at most `T` at the end of the chain. -/
def Plan.Keeps (T : ℚ) (e : Fin n → ℝ) : Prop :=
  (∀ i, (P.floor i : ℝ) ≤ e i ∧ e i ≤ (P.ceil i : ℝ)) ∧ ∑ i, (P.weight i : ℝ) * e i ≤ (T : ℝ)

/-- What the allowances `e` are worth. -/
def Plan.worth (e : Fin n → ℝ) : ℝ := ∑ i, (P.gain i : ℝ) * e i
/-- What the floors alone are worth. -/
def Plan.base : ℚ := ∑ i, P.gain i * P.floor i

/-- The program in `x = e - floor`: the budget row, then one row per ceiling. -/
def Plan.A : Matrix (Fin (n + 1)) (Fin n) ℚ := of (vecCons P.weight fun i => Pi.single i 1)
/-- Its right side: what the floors leave of the budget, then the room between floor and ceiling. -/
def Plan.b (T : ℚ) : Fin (n + 1) → ℚ :=
  vecCons (T - ∑ i, P.weight i * P.floor i) fun i => P.ceil i - P.floor i
/-- The program of the floors in `e`: the budget row, then `-e i ≤ -floor i`. -/
def Plan.Af : Matrix (Fin (n + 1)) (Fin n) ℚ := of (vecCons P.weight fun i => Pi.single i (-1))
/-- Its right side. -/
def Plan.bf (T : ℚ) : Fin (n + 1) → ℚ := vecCons T fun i => -P.floor i
/-- The stages named by a list of rows: row 0 is the budget, row `i + 1` the floor of stage `i`. -/
def stages (rows : List ℕ) : Finset (Fin n) := univ.filter fun i => (i : ℕ) + 1 ∈ rows

/-! ## The program is the plan -/

/-- For factors numbered by natural numbers the weight is the product over `i + 1, ..., n - 1`, the form in which the
error bound of a chain of stages has it. -/
theorem weight_nat (L : ℕ → ℚ) (hL : ∀ i : Fin n, P.L i = L i) (i : Fin n) :
    P.weight i = ∏ j ∈ Ico ((i : ℕ) + 1) n, L j := by
  unfold Plan.weight
  simp only [hL]
  refine Finset.prod_bij (fun j _ => (j : ℕ)) ?_ ?_ ?_ ?_
  · intro j hj
    rw [Finset.mem_Ioi] at hj
    rw [Finset.mem_Ico]
    exact ⟨hj, j.isLt⟩
  · intro j _ k _ h
    exact Fin.ext h
  · intro j hj
    rw [Finset.mem_Ico] at hj
    exact ⟨⟨j, hj.2⟩, Finset.mem_Ioi.2 (Fin.lt_def.2 (Nat.lt_of_succ_le hj.1)), rfl⟩
  · intro j _
    rfl

theorem A_budget_row (x : Fin n → ℝ) : (LP.rm P.A *ᵥ x) 0 = ∑ i, (P.weight i : ℝ) * x i := by
  simp [Plan.A, LP.rm, Matrix.mulVec, dotProduct]

theorem A_stage_row (x : Fin n → ℝ) (k : Fin n) : (LP.rm P.A *ᵥ x) k.succ = x k := by
  simp [Plan.A, LP.rm, Matrix.mulVec, dotProduct, Pi.single_apply, apply_ite (Rat.cast : ℚ → ℝ)]

theorem Af_budget_row (x : Fin n → ℝ) : (LP.rm P.Af *ᵥ x) 0 = ∑ i, (P.weight i : ℝ) * x i := by
  simp [Plan.Af, LP.rm, Matrix.mulVec, dotProduct]

theorem Af_stage_row (x : Fin n → ℝ) (k : Fin n) : (LP.rm P.Af *ᵥ x) k.succ = -x k := by
  simp [Plan.Af, LP.rm, Matrix.mulVec, dotProduct, Pi.single_apply, apply_ite (Rat.cast : ℚ → ℝ)]

/-- Allowances keep the plan exactly when their parts above the floors are feasible in the program. -/
theorem keeps_iff (T : ℚ) (e : Fin n → ℝ) :
    P.Keeps T e ↔ LP.Feasible (LP.rm P.A) (LP.rv (P.b T)) fun i => e i - (P.floor i : ℝ) := by
  unfold Plan.Keeps LP.Feasible
  rw [Fin.forall_fin_succ]
  simp only [A_budget_row, A_stage_row]
  have e1 : ∑ i, (P.weight i : ℝ) * (e i - (P.floor i : ℝ)) =
      ∑ i, (P.weight i : ℝ) * e i - ∑ i, (P.weight i : ℝ) * (P.floor i : ℝ) := by
    simp only [mul_sub, Finset.sum_sub_distrib]
  have e2 : LP.rv (P.b T) 0 = (T : ℝ) - ∑ i, (P.weight i : ℝ) * (P.floor i : ℝ) := by
    simp [LP.rv, Plan.b]
  have e3 : ∀ k : Fin n, LP.rv (P.b T) k.succ = (P.ceil k : ℝ) - P.floor k := by
    intro k; simp [LP.rv, Plan.b]
  rw [e1, e2]
  simp only [e3]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨⟨by linarith, fun k => by linarith [(h1 k).2]⟩, fun k => by linarith [(h1 k).1]⟩
  · rintro ⟨⟨h1, h2⟩, h3⟩
    exact ⟨fun k => ⟨by linarith [h3 k], by linarith [h2 k]⟩, by linarith⟩

theorem worth_above_floors (e : Fin n → ℝ) :
    LP.rv P.gain ⬝ᵥ (fun i => e i - (P.floor i : ℝ)) = P.worth e - (P.base : ℝ) := by
  simp [Plan.worth, Plan.base, dotProduct, LP.rv, mul_sub, Finset.sum_sub_distrib]

/-! ## The best split and its price -/

/-- **The best split.** The allowances `floor + x` of an accepted certificate keep the plan, they are worth
`v + base`, and no real allowances that keep the plan are worth more. -/
theorem best_split {T v : ℚ} {x : Fin n → ℚ} {y : Fin (n + 1) → ℚ}
    (h : LP.checkOptimal P.A (P.b T) P.gain x y v = true) :
    P.Keeps T (fun i => ((P.floor i + x i : ℚ) : ℝ)) ∧
      P.worth (fun i => ((P.floor i + x i : ℚ) : ℝ)) = ((v + P.base : ℚ) : ℝ) ∧
      ∀ e : Fin n → ℝ, P.Keeps T e → P.worth e ≤ ((v + P.base : ℚ) : ℝ) := by
  have hs := LP.optimal_sound h
  have h' := h
  simp only [LP.checkOptimal, Bool.and_eq_true] at h'
  have hx := LP.feasible_real h'.1.1
  have hv := (of_decide_eq_true h'.2).1
  have e0 : (fun i => (((P.floor i + x i : ℚ) : ℝ)) - (P.floor i : ℝ)) = LP.rv x := by
    funext i; push_cast; ring
  have k1 : P.Keeps T (fun i => ((P.floor i + x i : ℚ) : ℝ)) := by
    rw [keeps_iff, e0]; exact hx
  refine ⟨k1, ?_, fun e he => ?_⟩
  · have w := worth_above_floors P (fun i => ((P.floor i + x i : ℚ) : ℝ))
    rw [e0, LP.rv_dot, hv] at w
    push_cast at w ⊢
    linarith
  · have w := worth_above_floors P e
    have b := hs.2 _ ((keeps_iff P T e).1 he)
    rw [w] at b
    push_cast
    linarith

/-- **The price of the budget.** The certificate for the budget `T` bounds the worth for every other budget `T'`: it
grows by at most `y 0` for each unit. That it grows by exactly that much is not claimed; this holds only near `T`. -/
theorem price_bound {T v : ℚ} {x : Fin n → ℚ} {y : Fin (n + 1) → ℚ}
    (h : LP.checkOptimal P.A (P.b T) P.gain x y v = true) (T' : ℚ) {e : Fin n → ℝ} (he : P.Keeps T' e) :
    P.worth e ≤ ((v + P.base + y 0 * (T' - T) : ℚ) : ℝ) := by
  have h' := h
  simp only [LP.checkOptimal, Bool.and_eq_true] at h'
  have hd := LP.dual_real h'.1.2
  have hv := (of_decide_eq_true h'.2).2
  have hw := LP.weak_duality ((keeps_iff P T' e).1 he) hd
  rw [worth_above_floors, LP.rv_dot] at hw
  have e1 : P.b T' ⬝ᵥ y = v + y 0 * (T' - T) := by
    rw [← hv]
    simp only [Plan.b, dotProduct, Fin.sum_univ_succ, Matrix.cons_val_zero, Matrix.cons_val_succ]
    ring
  rw [e1] at hw
  push_cast at hw ⊢
  linarith

/-! ## Floors that do not fit into the budget -/

/-- Without the budget row every list of floors can be met, so an accepted certificate lists it. -/
theorem budget_row_listed {T : ℚ} {rows : List ℕ} {y : Fin (n + 1) → ℚ} {pts : List (Fin n → ℚ)}
    (h : IIS.checkIIS P.Af (P.bf T) rows y pts = true) : 0 ∈ rows := by
  by_contra h0
  have hs := IIS.iis_sound h
  refine hs.1 ⟨fun i => max (P.floor i : ℝ) 0, fun i hi => ?_, fun j => le_max_right _ _⟩
  simp only [IIS.rowSet, Finset.mem_filter, Finset.mem_univ, true_and] at hi
  refine Fin.cases ?_ (fun k => ?_) i hi
  · intro h1; exact absurd h1 h0
  · intro _
    rw [Af_stage_row]
    simp [LP.rv, Plan.bf]

theorem floors_met_iff (T : ℚ) (I : Finset (Fin (n + 1))) (h0 : 0 ∈ I) (e : Fin n → ℝ) :
    IIS.FeasibleOn (LP.rm P.Af) (LP.rv (P.bf T)) I e ↔
      (∀ i, 0 ≤ e i) ∧ (∀ i : Fin n, i.succ ∈ I → (P.floor i : ℝ) ≤ e i) ∧
        ∑ i, (P.weight i : ℝ) * e i ≤ (T : ℝ) := by
  unfold IIS.FeasibleOn
  have e2 : LP.rv (P.bf T) 0 = (T : ℝ) := by simp [LP.rv, Plan.bf]
  have e3 : ∀ k : Fin n, LP.rv (P.bf T) k.succ = -(P.floor k : ℝ) := by intro k; simp [LP.rv, Plan.bf]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨h2, fun i hi => ?_, ?_⟩
    · have := h1 _ hi; rw [Af_stage_row, e3] at this; linarith
    · have := h1 _ h0; rwa [Af_budget_row, e2] at this
  · rintro ⟨h2, h1, h3⟩
    refine ⟨fun i => ?_, h2⟩
    refine Fin.cases (fun _ => ?_) (fun k hk => ?_) i
    · rw [Af_budget_row, e2]; exact h3
    · rw [Af_stage_row, e3]; linarith [h1 k hk]

/-- **Stages that are too dear together.** No allowances of at least 0 give every named stage its floor within the
budget, and without any one of the named stages the others can have theirs. Other such sets may exist, also with
fewer stages. -/
theorem stages_too_dear {T : ℚ} {rows : List ℕ} {y : Fin (n + 1) → ℚ} {pts : List (Fin n → ℚ)}
    (h : IIS.checkIIS P.Af (P.bf T) rows y pts = true) :
    (¬ ∃ e : Fin n → ℝ, (∀ i, 0 ≤ e i) ∧ (∀ i ∈ stages rows, (P.floor i : ℝ) ≤ e i) ∧
        ∑ i, (P.weight i : ℝ) * e i ≤ (T : ℝ)) ∧
      ∀ k ∈ stages (n := n) rows, ∃ e : Fin n → ℝ, (∀ i, 0 ≤ e i) ∧
        (∀ i ∈ stages rows, i ≠ k → (P.floor i : ℝ) ≤ e i) ∧ ∑ i, (P.weight i : ℝ) * e i ≤ (T : ℝ) := by
  have h0 := budget_row_listed P h
  have hs := IIS.iis_sound h
  have m0 : (0 : Fin (n + 1)) ∈ IIS.rowSet (m := n + 1) rows := by simpa [IIS.rowSet] using h0
  have ms : ∀ i : Fin n, i.succ ∈ IIS.rowSet (m := n + 1) rows ↔ i ∈ stages (n := n) rows := by
    intro i; simp [IIS.rowSet, stages]
  constructor
  · rintro ⟨e, h1, h2, h3⟩
    exact hs.1 ⟨e, (floors_met_iff P T _ m0 e).2 ⟨h1, fun i hi => h2 i ((ms i).1 hi), h3⟩⟩
  · intro k hk
    obtain ⟨e, he⟩ := hs.2 k.succ ((ms k).2 hk)
    have m1 : (0 : Fin (n + 1)) ∈ (IIS.rowSet (m := n + 1) rows).erase k.succ :=
      Finset.mem_erase.2 ⟨(Fin.succ_ne_zero k).symm, m0⟩
    obtain ⟨h1, h2, h3⟩ := (floors_met_iff P T _ m1 e).1 he
    refine ⟨e, h1, fun i hi hik => h2 i (Finset.mem_erase.2 ⟨fun hc => hik (Fin.succ_injective _ hc), (ms i).2 hi⟩), h3⟩

/-- With floors of at least 0, no split at all keeps the plan. -/
theorem no_split {T : ℚ} {rows : List ℕ} {y : Fin (n + 1) → ℚ} {pts : List (Fin n → ℚ)}
    (h : IIS.checkIIS P.Af (P.bf T) rows y pts = true) (h0 : ∀ i, 0 ≤ P.floor i) :
    ¬ ∃ e : Fin n → ℝ, P.Keeps T e := by
  rintro ⟨e, he, hb⟩
  exact (stages_too_dear P h).1 ⟨e, fun i => le_trans (by exact_mod_cast h0 i) (he i).1, fun i _ => (he i).1, hb⟩

/-! ## One constructed chain, checked by the kernel

The numbers are those of the certificates in python/corpus/imaging_budget; its generator compares the two. -/

/-- Three stages; the middle one triples what reaches it. -/
def demo : Plan 3 := ⟨![1, 3, 1], ![1, 1/2, 1/2], ![3, 2, 2], ![6, 1, 3]⟩
theorem demo_program : demo.A = !![3, 1, 1; 1, 0, 0; 0, 1, 0; 0, 0, 1] ∧ demo.b 6 = ![2, 2, 3/2, 3/2] := by
  decide +kernel
theorem demo_floor_program : demo.Af = !![3, 1, 1; -1, 0, 0; 0, -1, 0; 0, 0, -1] ∧
    demo.bf 3 = ![3, -1, -1/2, -1/2] ∧ demo.bf (5/2) = ![5/2, -1, -1/2, -1/2] := by
  decide +kernel
/-- Budget 6: the certificate of the shifted program. Its value 11/2 is not the worth of the allowances. -/
theorem demo_split : LP.checkOptimal demo.A (demo.b 6) demo.gain ![1/6, 0, 3/2] ![2, 0, 0, 1] (11/2) = true := by
  decide +kernel
/-- The allowances themselves: worth 27/2, which is 11/2 and the 8 of the floors. -/
theorem demo_best : demo.Keeps 6 ![7/6, 1/2, 2] ∧ demo.worth ![7/6, 1/2, 2] = 27/2 ∧
    ∀ e, demo.Keeps 6 e → demo.worth e ≤ 27/2 := by
  obtain ⟨h1, h2, h3⟩ := best_split demo demo_split
  have e1 : (fun i => ((demo.floor i + (![1/6, 0, 3/2] : Fin 3 → ℚ) i : ℚ) : ℝ)) = ![7/6, 1/2, 2] := by
    funext i; fin_cases i <;> norm_num [demo]
  have e2 : ((11/2 + demo.base : ℚ) : ℝ) = 27/2 := by
    have : (11/2 + demo.base : ℚ) = 27/2 := by decide +kernel
    rw [this]; norm_num
  rw [e1] at h1 h2
  rw [e2] at h2
  refine ⟨h1, h2, fun e he => ?_⟩
  have := h3 e he
  rwa [e2] at this
/-- Budget 3: the floors of stages 0 and 1 do not fit together. -/
theorem demo_budget_3 : IIS.checkIIS demo.Af (demo.bf 3) [0, 1, 2] ![1/5, 3/5, 1/5, 0]
    [![1, 1/2, 0], ![0, 1/2, 0], ![1, 0, 0]] = true := by
  decide +kernel
/-- Budget 3: neither do those of stages 0 and 2. -/
theorem demo_budget_3_other : IIS.checkIIS demo.Af (demo.bf 3) [0, 1, 3] ![1/5, 3/5, 0, 1/5]
    [![1, 0, 1/2], ![0, 0, 1/2], ![1, 0, 0]] = true := by
  decide +kernel
/-- Budget 5/2: the floor of stage 0 alone costs 3. -/
theorem demo_budget_5_2 : IIS.checkIIS demo.Af (demo.bf (5/2)) [0, 1] ![1/4, 3/4, 0, 0]
    [![1, 0, 0], ![0, 0, 0]] = true := by
  decide +kernel
theorem demo_no_split : ¬ ∃ e : Fin 3 → ℝ, demo.Keeps 3 e :=
  no_split demo demo_budget_3 (by decide +kernel)
/-- The part 1/2 above the floor of stage 0 costs 3 where 2 are left. -/
theorem demo_over_budget_refused :
    LP.checkOptimal demo.A (demo.b 6) demo.gain ![1/2, 0, 3/2] ![2, 0, 0, 1] (11/2) = false := by
  decide +kernel
end Custodes.Imaging.Budget
