import Custodes.Imaging.Stack

/-! # The verdict on a chain of image stages (v0.1.9 step 8)

A certificate lists the stages of a chain, the bound `U` on its largest sample error, a measured error `M` of some run
and a budget `t`. The verdict is pass when `U < t`, fail when `t < M`, and abstain otherwise; equality abstains.

* `checkStack`, `checkStack_sound`: the check the kernel runs, and what an accepted certificate states (`StackClaim`).
* `checkStack_inhabited`: the hypotheses of that claim can be met for every accepted certificate.
* `bound_eq_terms`: the bound is the start error times all factors plus one term for each stage, so the stage named
  dominant is the largest summand.
* `demo` and the theorems after it: the certificate of the instance, and the certificates made wrong on purpose.

Not said here: that the record fits a program, that `M` was observed, or that a declared error is true. These are
assumptions of the claim. The bound is a worst case, so abstain does not say that the chain fails.
-/

namespace Custodes.Imaging
open Finset

/-! ## The certificate -/

inductive Kind | exactStage | roundStage | otherStage deriving DecidableEq
inductive Source | proved | declared | measured deriving DecidableEq
inductive Scope | allInputs | listedInputs deriving DecidableEq
inductive Verdict | pass | fail | abstain deriving DecidableEq

/-- An image of `m` samples, with the maximum distance. -/
abbrev Img (m : ℕ) := Fin m → ℝ

/-- One stage: what it is, where its own error `e` comes from, its factor `L`, its weights (empty: none listed). -/
structure Stage where
  kind : Kind
  src : Source
  e : ℚ
  L : ℚ
  kernel : List ℚ

structure StackCert where
  d₀ : ℚ
  stages : List Stage
  U : ℚ
  M : ℚ
  t : ℚ
  dominant : ℕ
  scope : Scope
  verdict : Verdict

/-! ## What the record says about the maps -/

/-- `h` is an ideal map as listed: the stencil with these weights, or, with none listed, any map with factor `L`. -/
def Stage.Ideal (s : Stage) {a b : ℕ} (h : Img a → Img b) : Prop :=
  (s.kernel = [] → ∀ u v, dist (h u) (h v) ≤ (s.L : ℝ) * dist u v) ∧
  (s.kernel ≠ [] → ∃ (σ : Fin b → Fin s.kernel.length → Fin a) (c : Img b),
    h = stencil (fun j => ((s.kernel.get j : ℚ) : ℝ)) σ c)

/-- The ideal stage `f` and the actual stage `g` are as the record says, `D` being the listed inputs. `φ` is a
clamp, or any map of sample values that enlarges no distance; `ρ` is any rounding to a nearest whole number. -/
def Stage.Obeys (s : Stage) {a b : ℕ} (f g : Img a → Img b) (D : Set (Img a)) : Prop :=
  ∃ (h : Img a → Img b) (φ : ℝ → ℝ), s.Ideal h ∧ (∀ r q, |φ r - φ q| ≤ |r - q|) ∧
    (f = fun v p => φ (h v p)) ∧
    (s.kind = .exactStage → g = f) ∧
    (s.kind = .roundStage →
      ∃ ρ : ℝ → ℤ, (∀ r, |((ρ r : ℤ) : ℝ) - r| ≤ 1 / 2) ∧ g = fun v p => φ ((ρ (h v p) : ℤ) : ℝ)) ∧
    (s.src = .declared → ∀ v, dist (g v) (f v) ≤ (s.e : ℝ)) ∧
    (s.src = .measured → ∀ v ∈ D, dist (g v) (f v) ≤ (s.e : ℝ))

/-- An ideal run `x` and an actual run `y` of the chain, starting at most `d₀` apart. -/
structure Run (n : ℕ) (m : ℕ → ℕ) (f g : ∀ i, Img (m i) → Img (m (i + 1))) (d₀ : ℝ)
    (x y : ∀ i, Img (m i)) : Prop where
  start : dist (y 0) (x 0) ≤ d₀
  ideal : ∀ i < n, x (i + 1) = f i (x i)
  actual : ∀ i < n, y (i + 1) = g i (y i)

/-! ## The terms of the bound -/

/-- What stage `i` adds to the bound: its own error times the factors of the later stages. -/
def termQ (s : List Stage) (i : ℕ) : ℚ := (s.map Stage.e).getD i 0 * ((s.drop (i + 1)).map Stage.L).prod

/-- The recurrence read from the first stage: that stage is taken into the start error. -/
theorem boundQ_cons (d : ℚ) (e L : ℕ → ℚ) (n : ℕ) :
    boundQ d e L (n + 1) = boundQ (L 0 * d + e 0) (fun i => e (i + 1)) (fun i => L (i + 1)) n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [boundQ, ih]; rfl

theorem bound_eq_terms (d₀ : ℚ) (s : List Stage) :
    boundQ d₀ (fun i => (s.map Stage.e).getD i 0) (fun i => (s.map Stage.L).getD i 0) s.length =
      d₀ * (s.map Stage.L).prod + ∑ i ∈ range s.length, termQ s i := by
  induction s generalizing d₀ with
  | nil => simp [boundQ]
  | cons a s ih =>
    rw [List.length_cons, boundQ_cons, sum_range_succ']
    simp only [List.map_cons, List.getD_cons_zero, List.getD_cons_succ]
    rw [ih]
    simp [termQ]
    ring

/-! ## The check -/

def verdictQ (U M t : ℚ) : Verdict := if U < t then .pass else if t < M then .fail else .abstain

/-- The label of the error has a reason: `proved` only where a theorem gives the error. -/
def Stage.ok (s : Stage) : Bool :=
  (s.kernel.isEmpty || checkFactor s.kernel s.L) &&
    (match s.kind, s.src with
      | .exactStage, .proved => true
      | .roundStage, .proved => decide (1 / 2 ≤ s.e)
      | .roundStage, .measured => true
      | .otherStage, .declared => true
      | .otherStage, .measured => true
      | _, _ => false)

/-- The last line is a limit of form: up to 400 weights in all stages together are read within Lean's default limit. -/
def checkStack (c : StackCert) : Bool :=
  checkBound c.d₀ (c.stages.map Stage.e) (c.stages.map Stage.L) c.U && c.stages.all Stage.ok &&
    decide (0 ≤ c.M) && decide (0 ≤ c.t) && decide (c.M ≤ c.U) &&
    (decide (c.scope = .listedInputs) || c.stages.all (fun s => decide (s.src ≠ .measured))) &&
    decide (c.dominant < c.stages.length) &&
    decide (∀ i < c.stages.length, termQ c.stages i ≤ termQ c.stages c.dominant) &&
    decide (∀ i < c.dominant, termQ c.stages i < termQ c.stages c.dominant) &&
    decide (verdictQ c.U c.M c.t = c.verdict) &&
    decide ((c.stages.map (fun s => s.kernel.length)).sum ≤ 400)

/-- What an accepted certificate states. -/
def StackClaim (c : StackCert) : Prop :=
  (∀ (m : ℕ → ℕ) (f g : ∀ i, Img (m i) → Img (m (i + 1))) (D : ∀ i, Set (Img (m i))) (x y : ∀ i, Img (m i)),
    (∀ i (hi : i < c.stages.length), (c.stages.get ⟨i, hi⟩).Obeys (f i) (g i) (D i)) →
    Run c.stages.length m f g (c.d₀ : ℝ) x y →
    (c.scope = .listedInputs → ∀ i < c.stages.length, y i ∈ D i) →
      dist (y c.stages.length) (x c.stages.length) ≤ (c.U : ℝ) ∧
      (c.verdict = .pass → dist (y c.stages.length) (x c.stages.length) < (c.t : ℝ)) ∧
      (c.verdict = .fail → (c.M : ℝ) ≤ dist (y c.stages.length) (x c.stages.length) →
        (c.t : ℝ) < dist (y c.stages.length) (x c.stages.length))) ∧
  c.M ≤ c.U ∧ (c.verdict = .abstain → c.M ≤ c.t ∧ c.t ≤ c.U) ∧
  c.dominant < c.stages.length ∧
  (∀ i < c.stages.length, termQ c.stages i ≤ termQ c.stages c.dominant) ∧
  (∀ i < c.dominant, termQ c.stages i < termQ c.stages c.dominant)

/-! ## Soundness -/

/-- One accepted stage: its ideal map has factor `L`, and its own error is at most `e` on the inputs that count. -/
theorem Stage.factor_and_error {s : Stage} (hs : s.ok = true) {a b : ℕ} {f g : Img a → Img b} {D : Set (Img a)}
    (ho : s.Obeys f g D) (he0 : 0 ≤ s.e) :
    (∀ u v, dist (f u) (f v) ≤ (s.L : ℝ) * dist u v) ∧
      ∀ v, (s.src = .measured → v ∈ D) → dist (g v) (f v) ≤ (s.e : ℝ) := by
  obtain ⟨h, φ, hi, hφ, hf, hex, hro, hde, hme⟩ := ho
  have hh : ∀ u v, dist (h u) (h v) ≤ (s.L : ℝ) * dist u v := by
    by_cases hk : s.kernel = []
    · exact hi.1 hk
    · obtain ⟨σ, c, rfl⟩ := hi.2 hk
      have hc : checkFactor s.kernel s.L = true := by
        have h1 := hs
        simp only [Stage.ok, Bool.and_eq_true, Bool.or_eq_true, List.isEmpty_iff] at h1
        exact h1.1.resolve_left hk
      exact fun u v => checkFactor_sound hc σ c u v
  refine ⟨fun u v => ?_, fun v hv => ?_⟩
  · rw [hf]; exact (postcomp_dist_le φ hφ (h u) (h v)).trans (hh u v)
  · have h2 := hs
    simp only [Stage.ok, Bool.and_eq_true] at h2
    have h3 := h2.2
    cases hk : s.kind <;> cases hsr : s.src <;>
    first
    | (exfalso; simp [hk, hsr] at h3; done)
    | exact hde hsr v
    | exact hme hsr v (hv hsr)
    | (rw [hex hk, dist_self]; exact_mod_cast he0)
    | (obtain ⟨ρ, hρ, hg⟩ := hro hk
       rw [hg, hf]
       refine (postcomp_dist_le φ hφ (fun p => ((ρ (h v p) : ℤ) : ℝ)) (h v)).trans ?_
       have h4 : (1 / 2 : ℚ) ≤ s.e := by simpa [hk, hsr] using h3
       have h5 : (1 / 2 : ℝ) ≤ (s.e : ℝ) := by
         have h6 : ((1 / 2 : ℚ) : ℝ) ≤ (s.e : ℝ) := Rat.cast_le.2 h4
         push_cast at h6; exact h6
       refine le_trans ((dist_pi_le_iff (by norm_num)).2 fun p => ?_) h5
       rw [Real.dist_eq]; exact hρ _)

theorem checkStack_sound {c : StackCert} (h : checkStack c = true) : StackClaim c := by
  have h' := h
  simp only [checkStack, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, List.all_eq_true] at h'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hb, hok⟩, hM0⟩, ht0⟩, hMU⟩, hsc⟩, hdl⟩, hd1⟩, hd2⟩, hv⟩, _⟩ := h'
  have hb' := hb
  simp only [checkBound, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hb'
  have he0 : ∀ i (hi : i < c.stages.length), 0 ≤ (c.stages.get ⟨i, hi⟩).e := fun i hi =>
    hb'.1.1.2 _ (List.mem_map.2 ⟨_, List.get_mem _ _, rfl⟩)
  have hv1 : c.verdict = .pass → c.U < c.t := by
    intro hp; rw [hp] at hv; unfold verdictQ at hv; split_ifs at hv; assumption
  have hv2 : c.verdict = .fail → c.t < c.M := by
    intro hp; rw [hp] at hv; unfold verdictQ at hv; split_ifs at hv; assumption
  have hv3 : c.verdict = .abstain → c.M ≤ c.t ∧ c.t ≤ c.U := by
    intro hp; rw [hp] at hv; unfold verdictQ at hv; split_ifs at hv with h1 h2
    exact ⟨not_lt.1 h2, not_lt.1 h1⟩
  refine ⟨fun m f g D x y hob hrun hin => ?_, hMU, hv3, hdl, hd1, hd2⟩
  have hl : (c.stages.map Stage.e).length = c.stages.length := List.length_map _
  have hst : ∀ i (hi : i < c.stages.length), _ := fun i hi =>
    Stage.factor_and_error (hok _ (List.get_mem c.stages ⟨i, hi⟩)) (hob i hi) (he0 i hi)
  have hU := checkBound_sound hb f g x y (fun i hi => hrun.ideal i (hl ▸ hi))
    (fun i hi => hrun.actual i (hl ▸ hi)) hrun.start
    (fun i hi => by
      have hi' : i < c.stages.length := hl ▸ hi
      have e1 : (c.stages.map Stage.L).getD i 0 = (c.stages.get ⟨i, hi'⟩).L := by simp [hi']
      rw [e1]; exact (hst i hi').1 _ _)
    (fun i hi => by
      have hi' : i < c.stages.length := hl ▸ hi
      have e1 : (c.stages.map Stage.e).getD i 0 = (c.stages.get ⟨i, hi'⟩).e := by simp [hi']
      rw [e1]
      refine (hst i hi').2 _ fun hm => ?_
      rcases hsc with hs | hs
      · exact hin hs i hi'
      · exact absurd hm (hs _ (List.get_mem c.stages ⟨i, hi'⟩)))
  rw [hl] at hU
  refine ⟨hU, fun hp => hU.trans_lt (by exact_mod_cast hv1 hp), fun hp hM => ?_⟩
  exact lt_of_lt_of_le (by exact_mod_cast hv2 hp) hM

/-! ## The claim is not about nothing -/

/-- An ideal map of one sample that fits the record: the listed stencil without offset, or zero. -/
noncomputable def idealWitness (s : Stage) : Img 1 → Img 1 :=
  if s.kernel = [] then fun _ => 0 else stencil (fun j => ((s.kernel.get j : ℚ) : ℝ)) (fun _ _ => 0) 0

/-- The actual map that goes with it: rounded for a rounding stage, the same map otherwise. -/
noncomputable def actualWitness (s : Stage) : Img 1 → Img 1 :=
  if s.kind = .roundStage then fun v p => ((round (idealWitness s v p) : ℤ) : ℝ) else idealWitness s

theorem idealWitness_zero (s : Stage) : idealWitness s 0 = 0 := by
  unfold idealWitness; split_ifs
  · rfl
  · funext p; simp [stencil]

theorem actualWitness_zero (s : Stage) : actualWitness s 0 = 0 := by
  unfold actualWitness; split_ifs
  · funext p; simp [idealWitness_zero]
  · exact idealWitness_zero s

theorem witness_obeys (s : Stage) (hs : s.ok = true) (he : 0 ≤ s.e) (hL : 0 ≤ s.L) :
    s.Obeys (idealWitness s) (actualWitness s) {0} := by
  have he' : (0 : ℝ) ≤ s.e := by exact_mod_cast he
  have hL' : (0 : ℝ) ≤ s.L := by exact_mod_cast hL
  refine ⟨idealWitness s, id, ⟨fun hk u v => ?_, fun hk => ⟨fun _ _ => 0, 0, ?_⟩⟩, fun r q => le_rfl, rfl,
    fun hk => ?_, fun hk => ?_, fun hd v => ?_, fun hm v hv => ?_⟩
  · simp only [idealWitness, hk, ite_true, dist_self]; positivity
  · simp only [idealWitness, hk, ite_false]
  · simp [actualWitness, hk]
  · exact ⟨round, fun r => by rw [abs_sub_comm]; exact abs_sub_round r, by simp [actualWitness, hk]⟩
  · have : s.kind ≠ .roundStage := by
      intro hk; simp [Stage.ok, hk, hd] at hs
    simp only [actualWitness, this, ite_false, dist_self]; exact he'
  · rw [Set.mem_singleton_iff.1 hv, idealWitness_zero, actualWitness_zero, dist_self]; exact he'

/-- The hypotheses of the claim can be met for every accepted certificate, so it is not a claim about nothing. -/
theorem checkStack_inhabited {c : StackCert} (h : checkStack c = true) :
    ∃ (m : ℕ → ℕ) (f g : ∀ i, Img (m i) → Img (m (i + 1))) (D : ∀ i, Set (Img (m i))) (x y : ∀ i, Img (m i)),
      (∀ i, 0 < m i) ∧ (∀ i (hi : i < c.stages.length), (c.stages.get ⟨i, hi⟩).Obeys (f i) (g i) (D i)) ∧
      Run c.stages.length m f g (c.d₀ : ℝ) x y ∧ ∀ i < c.stages.length, y i ∈ D i := by
  have h' := h
  simp only [checkStack, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h'
  have hb := h'.1.1.1.1.1.1.1.1.1.1
  have hok := h'.1.1.1.1.1.1.1.1.1.2
  simp only [checkBound, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hb
  have he0 : ∀ s ∈ c.stages, 0 ≤ s.e := fun s hs => hb.1.1.2 _ (List.mem_map.2 ⟨s, hs, rfl⟩)
  have hL0 : ∀ s ∈ c.stages, 0 ≤ s.L := fun s hs => hb.1.2 _ (List.mem_map.2 ⟨s, hs, rfl⟩)
  refine ⟨fun _ => 1, fun i => if hi : i < c.stages.length then idealWitness (c.stages.get ⟨i, hi⟩) else 0,
    fun i => if hi : i < c.stages.length then actualWitness (c.stages.get ⟨i, hi⟩) else 0,
    fun _ => {0}, fun _ => 0, fun _ => 0, fun _ => one_pos, fun i hi => ?_,
    ⟨?_, fun i hi => ?_, fun i hi => ?_⟩, fun i _ => rfl⟩
  · simp only [hi, dite_eq_left]
    have hm := List.get_mem c.stages ⟨i, hi⟩
    exact witness_obeys _ (hok _ hm) (he0 _ hm) (hL0 _ hm)
  · rw [dist_self]; exact_mod_cast hb.1.1.1.2
  · simp only [hi, dite_eq_left]; exact (idealWitness_zero _).symm
  · simp only [hi, dite_eq_left]; exact (actualWitness_zero _).symm

/-! ## The instance -/

/-- Three stages with bound 4: any map with own error 1, then sharpening and blurring, each rounded afterwards. -/
def demo : StackCert := ⟨0, [⟨.otherStage, .declared, 1, 1, [1]⟩,
  ⟨.roundStage, .proved, 1/2, 3, [-1/2, 2, -1/2]⟩, ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩],
  4, 2, 5, 0, .allInputs, .pass⟩
theorem demo_accepted : checkStack demo = true := by decide +kernel
/-- A budget equal to the bound is no pass (the fault stack_tie_claimed_pass). -/
theorem demo_tie_refused : checkStack { demo with t := 4 } = false := by decide +kernel
theorem demo_tie_abstains : checkStack { demo with t := 4, verdict := .abstain } = true := by decide +kernel

/-! ## Certificates made wrong on purpose, each in one place -/

/-- Blurring before sharpening makes the bound 5, not 4. -/
theorem stack_swapped_order_refused : checkStack { demo with stages := [⟨.otherStage, .declared, 1, 1, [1]⟩,
    ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩, ⟨.roundStage, .proved, 1/2, 3, [-1/2, 2, -1/2]⟩] } = false := by
  decide +kernel
/-- Without the last stage the bound is 7/2, not 4. -/
theorem stack_last_stage_dropped_refused : checkStack { demo with stages := [⟨.otherStage, .declared, 1, 1, [1]⟩,
    ⟨.roundStage, .proved, 1/2, 3, [-1/2, 2, -1/2]⟩] } = false := by decide +kernel
/-- The absolute weights of the sharpening stage add up to 3, more than the factor 1. -/
theorem stack_factor_understated_refused : checkStack { demo with U := 2, stages := [⟨.otherStage, .declared, 1, 1, [1]⟩,
    ⟨.roundStage, .proved, 1/2, 1, [-1/2, 2, -1/2]⟩, ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩] } = false := by decide +kernel
/-- 400 weights are accepted. One more, here in two stages, is refused, although each factor covers its weights. -/
theorem stack_most_weights_accepted : checkStack { demo with stages := [⟨.otherStage, .declared, 4, 1, List.replicate 400 (1/400)⟩] } = true := by
  decide +kernel
theorem stack_too_many_weights_refused : checkStack { demo with stages := [⟨.otherStage, .declared, 4, 1, List.replicate 200 (1/200)⟩,
    ⟨.exactStage, .proved, 0, 1, List.replicate 201 (1/201)⟩] } = false := by decide +kernel
/-- Rounding costs up to 1/2, so an own error of 0 is not proved. -/
theorem stack_round_without_error_refused : checkStack { demo with U := 7/2, stages := [⟨.otherStage, .declared, 1, 1, [1]⟩,
    ⟨.roundStage, .proved, 0, 3, [-1/2, 2, -1/2]⟩, ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩] } = false := by decide +kernel
/-- A measured error speaks for the listed inputs only. -/
theorem stack_scope_exceeds_evidence_refused : checkStack { demo with stages := [⟨.otherStage, .measured, 1, 1, [1]⟩,
    ⟨.roundStage, .proved, 1/2, 3, [-1/2, 2, -1/2]⟩, ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩] } = false := by
  decide +kernel
/-- No theorem gives the error of a stage of any other kind. -/
theorem stack_proved_without_theorem_refused : checkStack { demo with stages := [⟨.otherStage, .proved, 1, 1, [1]⟩,
    ⟨.roundStage, .proved, 1/2, 3, [-1/2, 2, -1/2]⟩, ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩] } = false := by
  decide +kernel
/-- An error above the bound cannot have been measured on a chain that fits the record. -/
theorem stack_measured_exceeds_bound_refused : checkStack { demo with M := 5, t := 6 } = false := by decide +kernel
/-- The first stage adds 3 to the bound, the second one 1/2. -/
theorem stack_dominant_wrong_refused : checkStack { demo with dominant := 1 } = false := by decide +kernel
/-- Of equal summands the first one is named. -/
theorem stack_dominant_not_first_refused : checkStack { demo with U := 3/2, M := 1, dominant := 1, stages := [⟨.otherStage, .declared, 1/6, 1, [1]⟩,
    ⟨.roundStage, .proved, 1/2, 3, [-1/2, 2, -1/2]⟩, ⟨.roundStage, .proved, 1/2, 1, [1/4, 1/2, 1/4]⟩] } = false := by decide +kernel
/-- A budget equal to the measured error is no fail. -/
theorem stack_tie_claimed_fail_refused : checkStack { demo with t := 2, verdict := .fail } = false := by decide +kernel

end Custodes.Imaging
