import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.CategoryTheory.CopyDiscardCategory.Deterministic
import Mathlib.CategoryTheory.MarkovCategory.Basic
import Mathlib.Probability.Kernel.Category.Stoch
import Mathlib.Tactic
import Mathlib.Topology.Algebra.Order.Field
import Mathlib.Topology.Instances.Real.Lemmas

/-!
# Gates on claims: soundness, screening and replay

A gate reads a claim and returns a verdict. The first four sections are finite: claims `C`, archives
`A` and verdicts `V` are finite types, laws and kernels are real-valued functions. The last section
is stated in an arbitrary Markov category and then instantiated in Mathlib's `Stoch`, the category of
measurable spaces and Markov kernels.

## Clause index

* 1 (soundness needs no prior): `sound_iff_no_prior`;
  one full-support law is enough: `sound_iff_of_pos`;
  a law that misses a claim is not enough: `one_prior_insufficient`
* 2 (noisy gate): `noisy_bound`; the share formula: `falseShare_eq_of_rates`;
  strict decrease: `falseShare_strictAntiOn`; limit at `0+`: `falseShare_tendsto_one`
* 3 (screening): `screened`; conditional form: `verdict_given_claim`
* 4 (replay): `replay`; meaning of the sum of squares: `agreement_eq_sum_sq`
* 5 (Markov category): `downstream_ignored`, `replay_abstract`, `deterministic_comp`,
  `gate_marginal_claim`, `gate_marginal_verdict`, `gate_screen`, `mediator_split`;
  in `Stoch`: `downstream_ignored_stoch`, `gate_screen_stoch`; for Markov kernels between
  measurable spaces: `downstream_ignored_kernel`
-/

namespace CausalGate

open Finset

section Soundness

variable {C : Type*} [Fintype C]

/-- A gate passes only true claims iff the passed false mass is zero under every probability law. -/
theorem sound_iff_no_prior (τ : Set C) [DecidablePred (· ∈ τ)] (pass : C → Prop)
    [DecidablePred pass] :
    (∀ c, pass c → c ∈ τ) ↔
      ∀ π : C → ℝ, (∀ c, 0 ≤ π c) → ∑ c, π c = 1 →
        ∑ c, (if pass c ∧ c ∉ τ then π c else 0) = 0 := by
  classical
  constructor
  · intro h π _ _
    exact Finset.sum_eq_zero fun c _ => ite_eq_right fun hc => hc.2 (h c hc.1)
  · intro h c hc
    by_contra hτ
    have h1 := h (fun d => if d = c then 1 else 0) (fun d => by positivity) (by simp)
    rw [Finset.sum_eq_single c (fun d _ hd => by simp [hd]) (by simp)] at h1
    simp [hc, hτ] at h1

/-- Zero passed false mass under one law that charges every claim already gives soundness. -/
theorem sound_iff_of_pos (τ : Set C) [DecidablePred (· ∈ τ)] (pass : C → Prop)
    [DecidablePred pass] (π : C → ℝ) (hπ : ∀ c, 0 < π c) :
    (∀ c, pass c → c ∈ τ) ↔ ∑ c, (if pass c ∧ c ∉ τ then π c else 0) = 0 := by
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun c _ => by split_ifs <;> first | exact (hπ c).le | exact le_rfl)]
  refine forall_congr' fun c => ?_
  by_cases h1 : pass c <;> by_cases h2 : c ∈ τ <;> simp [h1, h2, (hπ c).ne']

/-- An unsound gate can have zero passed false mass under a law that misses the false claim. -/
theorem one_prior_insufficient :
    ∃ (τ : Set Bool) (_ : DecidablePred (· ∈ τ)) (pass : Bool → Prop) (_ : DecidablePred pass)
      (π : Bool → ℝ), (∀ c, 0 ≤ π c) ∧ ∑ c, π c = 1 ∧
        ∑ c, (if pass c ∧ c ∉ τ then π c else 0) = 0 ∧ ¬ ∀ c, pass c → c ∈ τ := by
  refine ⟨{true}, fun c => inferInstanceAs (Decidable (c = true)), fun _ => True,
    fun _ => inferInstanceAs (Decidable True),
    fun c => if c = true then 1 else 0, fun c => by positivity, by simp, by simp, ?_⟩
  intro h
  simpa using h false trivial

end Soundness

section Noisy

variable {C : Type*} [Fintype C]

/-- If false claims pass at rate at most `α`, the passed false mass is at most `α` times theirs. -/
theorem noisy_bound (τ : Set C) [DecidablePred (· ∈ τ)] (π r : C → ℝ) (α : ℝ)
    (hπ : ∀ c, 0 ≤ π c) (hr : ∀ c, c ∉ τ → r c ≤ α) :
    ∑ c with c ∉ τ, π c * r c ≤ α * ∑ c with c ∉ τ, π c := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun c hc => ?_
  rw [mul_comm α]
  exact mul_le_mul_of_nonneg_left (hr c (Finset.mem_filter.mp hc).2) (hπ c)

/-- False share of the passed claims: true share `ρ`, true pass rate `β`, false pass rate `α`. -/
noncomputable def falseShare (α β ρ : ℝ) : ℝ := α * (1 - ρ) / (α * (1 - ρ) + β * ρ)

/-- With constant pass rates `β` on true and `α` on false claims, passed false mass over all passed
mass is `falseShare α β ρ`, where `ρ` is the mass of the true claims. -/
theorem falseShare_eq_of_rates (τ : Set C) [DecidablePred (· ∈ τ)] (π r : C → ℝ) (α β : ℝ)
    (h1 : ∑ c, π c = 1) (hα : ∀ c, c ∉ τ → r c = α) (hβ : ∀ c, c ∈ τ → r c = β) :
    (∑ c with c ∉ τ, π c * r c) / ∑ c, π c * r c =
      falseShare α β (∑ c with c ∈ τ, π c) := by
  have hs := Finset.sum_filter_add_sum_filter_not univ (· ∈ τ) π
  have ht := Finset.sum_filter_add_sum_filter_not univ (· ∈ τ) (fun c => π c * r c)
  have hF : ∑ c with c ∉ τ, π c * r c = α * ∑ c with c ∉ τ, π c := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [hα c (Finset.mem_filter.mp hc).2, mul_comm]
  have hT : ∑ c with c ∈ τ, π c * r c = β * ∑ c with c ∈ τ, π c := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [hβ c (Finset.mem_filter.mp hc).2, mul_comm]
  have hN : ∑ c with c ∉ τ, π c = 1 - ∑ c with c ∈ τ, π c := by linarith
  rw [← ht, hF, hT, hN, falseShare, add_comm (β * _)]

/-- The false share is strictly decreasing in the share of true claims on `(0, 1]`. -/
theorem falseShare_strictAntiOn {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) :
    StrictAntiOn (falseShare α β) (Set.Ioc 0 1) := by
  intro x hx y hy hxy
  have pos : ∀ z ∈ Set.Ioc (0 : ℝ) 1, 0 < α * (1 - z) + β * z := fun z hz =>
    add_pos_of_nonneg_of_pos (mul_nonneg hα.le (sub_nonneg.mpr hz.2)) (mul_pos hβ hz.1)
  unfold falseShare
  rw [div_lt_div_iff₀ (pos y hy) (pos x hx)]
  nlinarith [mul_pos (mul_pos hα hβ) (sub_pos.mpr hxy)]

/-- However strict the gate, the false share tends to one as the share of true claims falls to
zero. -/
theorem falseShare_tendsto_one {α : ℝ} (hα : 0 < α) (β : ℝ) :
    Filter.Tendsto (falseShare α β) (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := by
  have hc : ContinuousAt (falseShare α β) 0 := by
    unfold falseShare
    refine ContinuousAt.div (by fun_prop) (by fun_prop) ?_
    simpa using hα.ne'
  have h0 : falseShare α β 0 = 1 := by simp [falseShare, hα.ne']
  have h := hc.tendsto
  rw [h0] at h
  exact h.mono_left nhdsWithin_le_nhds

end Noisy

section Screening

variable {A C V : Type*}

/-- Joint law of archive, claim and verdict when the gate reads only the claim. -/
def joint (pa : A → ℝ) (π : A → C → ℝ) (g : C → V → ℝ) (a : A) (c : C) (v : V) : ℝ :=
  pa a * π a c * g c v

variable [Fintype A] [Fintype V]

/-- The verdict is independent of the archive given the claim: `p(a,c,v) p(c) = p(a,c) p(c,v)`. -/
theorem screened (pa : A → ℝ) (π : A → C → ℝ) (g : C → V → ℝ) (a : A) (c : C) (v : V) :
    joint pa π g a c v * ∑ a', ∑ v', joint pa π g a' c v' =
      (∑ v', joint pa π g a c v') * ∑ a', joint pa π g a' c v := by
  simp only [joint, ← Finset.mul_sum, ← Finset.sum_mul]
  ring

omit [Fintype A] in
/-- Where `p(a,c)` is nonzero, the verdict's law given archive and claim is the gate's own row. -/
theorem verdict_given_claim (pa : A → ℝ) (π : A → C → ℝ) (g : C → V → ℝ)
    (hg : ∀ c, ∑ v, g c v = 1) (a : A) (c : C) (v : V)
    (h : ∑ v', joint pa π g a c v' ≠ 0) :
    joint pa π g a c v / ∑ v', joint pa π g a c v' = g c v := by
  simp only [joint, ← Finset.mul_sum, hg, mul_one] at h ⊢
  exact mul_div_cancel_left₀ _ h

end Screening

section Replay

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- The probability that two independent runs of a row agree is the sum of its squares. -/
theorem agreement_eq_sum_sq (g : V → ℝ) :
    ∑ v, ∑ v', (if v = v' then g v * g v' else 0) = ∑ v, g v ^ 2 := by
  simp [sq]

/-- Two independent runs of a probability row always agree iff the row is a point mass. -/
theorem replay (g : V → ℝ) (h0 : ∀ v, 0 ≤ g v) (h1 : ∑ v, g v = 1) :
    ∑ v, g v ^ 2 = 1 ↔ ∃ v₀, ∀ v, g v = if v = v₀ then 1 else 0 := by
  constructor
  · intro h
    have hle : ∀ v, g v ≤ 1 := fun v =>
      h1 ▸ Finset.single_le_sum (fun w _ => h0 w) (Finset.mem_univ v)
    have hz : ∑ v, g v * (1 - g v) = 0 := by
      have : ∑ v, g v * (1 - g v) = ∑ v, g v - ∑ v, g v ^ 2 := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun v _ => by ring
      rw [this, h, h1, sub_self]
    rw [Finset.sum_eq_zero_iff_of_nonneg
      (fun v _ => mul_nonneg (h0 v) (sub_nonneg.mpr (hle v)))] at hz
    obtain ⟨v₀, hv₀⟩ : ∃ v₀, g v₀ ≠ 0 := by
      by_contra hn
      push Not at hn
      simp [hn] at h1
    have hone : g v₀ = 1 := by
      rcases mul_eq_zero.mp (hz v₀ (Finset.mem_univ _)) with h' | h'
      · exact absurd h' hv₀
      · linarith
    refine ⟨v₀, fun v => ?_⟩
    split_ifs with hv
    · rw [hv, hone]
    · have hs := Finset.add_sum_erase univ g (Finset.mem_univ v₀)
      have hb := Finset.single_le_sum (f := g) (s := univ.erase v₀) (fun w _ => h0 w)
        (Finset.mem_erase.mpr ⟨hv, Finset.mem_univ v⟩)
      linarith [h0 v]
  · rintro ⟨v₀, hv⟩
    simp [hv]

end Replay

section Markov

open CategoryTheory MonoidalCategory ComonObj

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory.{v} C]

/-- Computing `f` from a copy of `X` and then discarding the result leaves `X` as it was. -/
theorem downstream_ignored [MarkovCategory C] {X Y : C} (f : X ⟶ Y) :
    Δ[X] ≫ (𝟙 X ⊗ₘ f) ≫ (𝟙 X ⊗ₘ ε[Y]) ≫ (ρ_ X).hom = 𝟙 X := by
  rw [tensorHom_comp_tensorHom_assoc, MarkovCategory.discard_natural, Category.comp_id,
    id_tensorHom, comul_counit_assoc, Iso.inv_hom_id]

/-- For a deterministic map, copying the output equals running it on two copies of the input. -/
theorem replay_abstract [CopyDiscardCategory C] {X Y : C} (f : X ⟶ Y) [Deterministic f] :
    f ≫ Δ[Y] = Δ[X] ≫ (f ⊗ₘ f) :=
  Deterministic.copy_natural f

/-- A composite of deterministic morphisms is deterministic. -/
theorem deterministic_comp [CopyDiscardCategory C] {X Y Z : C} (f : X ⟶ Y) (g : Y ⟶ Z)
    [Deterministic f] [Deterministic g] : Deterministic (f ≫ g) :=
  inferInstance

/-- Discarding the verdict from the claim-verdict joint returns the law of the claim. -/
theorem gate_marginal_claim [MarkovCategory C] {A K V : C} (π : A ⟶ K) (g : K ⟶ V) :
    (π ≫ Δ[K] ≫ (𝟙 K ⊗ₘ g)) ≫ (𝟙 K ⊗ₘ ε[V]) ≫ (ρ_ K).hom = π := by
  simp only [Category.assoc]
  rw [downstream_ignored, Category.comp_id]

/-- Discarding the claim from the claim-verdict joint returns the claim law followed by the gate. -/
theorem gate_marginal_verdict [CopyDiscardCategory C] {A K V : C} (π : A ⟶ K) (g : K ⟶ V) :
    (π ≫ Δ[K] ≫ (𝟙 K ⊗ₘ g)) ≫ (ε[K] ⊗ₘ 𝟙 V) ≫ (λ_ V).hom = π ≫ g := by
  simp only [Category.assoc]
  rw [tensorHom_comp_tensorHom_assoc, Category.id_comp, Category.comp_id, tensorHom_def,
    Category.assoc, leftUnitor_naturality, counit_comul_assoc, Iso.inv_hom_id_assoc]

/-- The claim-verdict joint has claim marginal `π` and verdict marginal `π ≫ g`. -/
theorem gate_screen [MarkovCategory C] {A K V : C} (π : A ⟶ K) (g : K ⟶ V) :
    (π ≫ Δ[K] ≫ (𝟙 K ⊗ₘ g)) ≫ (𝟙 K ⊗ₘ ε[V]) ≫ (ρ_ K).hom = π ∧
      (π ≫ Δ[K] ≫ (𝟙 K ⊗ₘ g)) ≫ (ε[K] ⊗ₘ 𝟙 V) ≫ (λ_ V).hom = π ≫ g :=
  ⟨gate_marginal_claim π g, gate_marginal_verdict π g⟩

/-- A deterministic mediator can be computed once and copied, or computed once per branch. -/
theorem mediator_split [CopyDiscardCategory C] {X M Y Z : C} (f : X ⟶ M) [Deterministic f]
    (g : M ⟶ Y) (h : M ⟶ Z) :
    f ≫ Δ[M] ≫ (g ⊗ₘ h) = Δ[X] ≫ (f ≫ g ⊗ₘ f ≫ h) := by
  rw [← Category.assoc, Deterministic.copy_natural f, Category.assoc, tensorHom_comp_tensorHom]

/-- `downstream_ignored` for all measurable spaces and Markov kernels, inside `Stoch`. -/
theorem downstream_ignored_stoch {X Y : Stoch.{u}} (κ : X ⟶ Y) :
    Δ[X] ≫ (𝟙 X ⊗ₘ κ) ≫ (𝟙 X ⊗ₘ ε[Y]) ≫ (ρ_ X).hom = 𝟙 X :=
  downstream_ignored κ

/-- `gate_screen` for all measurable spaces and Markov kernels, inside `Stoch`. -/
theorem gate_screen_stoch {A K V : Stoch.{u}} (π : A ⟶ K) (g : K ⟶ V) :
    (π ≫ Δ[K] ≫ (𝟙 K ⊗ₘ g)) ≫ (𝟙 K ⊗ₘ ε[V]) ≫ (ρ_ K).hom = π ∧
      (π ≫ Δ[K] ≫ (𝟙 K ⊗ₘ g)) ≫ (ε[K] ⊗ₘ 𝟙 V) ≫ (λ_ V).hom = π ≫ g :=
  gate_screen π g

open ProbabilityTheory in
/-- Kernel counterpart, proved directly: for a Markov kernel, the pair (input, output) has the input
as its first marginal. -/
theorem downstream_ignored_kernel {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    (κ : Kernel X Y) [IsMarkovKernel κ] :
    ((Kernel.id : Kernel X X) ×ₖ κ).fst = Kernel.id :=
  Kernel.fst_prod _ _

end Markov

end CausalGate

#print axioms CausalGate.sound_iff_no_prior
#print axioms CausalGate.sound_iff_of_pos
#print axioms CausalGate.one_prior_insufficient
#print axioms CausalGate.noisy_bound
#print axioms CausalGate.falseShare_eq_of_rates
#print axioms CausalGate.falseShare_strictAntiOn
#print axioms CausalGate.falseShare_tendsto_one
#print axioms CausalGate.screened
#print axioms CausalGate.verdict_given_claim
#print axioms CausalGate.agreement_eq_sum_sq
#print axioms CausalGate.replay
#print axioms CausalGate.downstream_ignored
#print axioms CausalGate.replay_abstract
#print axioms CausalGate.deterministic_comp
#print axioms CausalGate.gate_marginal_claim
#print axioms CausalGate.gate_marginal_verdict
#print axioms CausalGate.gate_screen
#print axioms CausalGate.mediator_split
#print axioms CausalGate.downstream_ignored_stoch
#print axioms CausalGate.gate_screen_stoch
#print axioms CausalGate.downstream_ignored_kernel
