import Mathlib

/-
The front-door model when the mediator kernel may have zeros: the exact set of effects compatible with an
observed law of three two-valued variables (X, M, Y).

Clause index:
* NP1 `effects_of_treated`     if P(X = 1) > 0 the set is the closed interval [L, L + W]
* NP2 `effects_of_untreated`   if P(X = 1) = 0 and both mediator values occur, it is the interval between q(0,0), q(0,1)
* NP3 `effects_unconstrained`  if P(X = 1) = 0 and one mediator value never occurs, it is [0, 1]
* NP4 `width_zero_iff`         W = 0 iff X = 1 always, or every mediator value that occurs with X = 1 occurs with X = 0
Division by zero is zero, as in the text.
-/

namespace CausalNoPositivity

open Finset

/-- A law of three two-valued variables. -/
structure IsLaw (P : Bool → Bool → Bool → ℝ) : Prop where
  nonneg : ∀ x m y, 0 ≤ P x m y
  total : ∑ x, ∑ m, ∑ y, P x m y = 1

/-- The mechanisms of a front-door model with finite hidden set `U`. -/
structure IsModel {U : Type} [Fintype U] (p : U → ℝ) (f : U → Bool → ℝ) (h : Bool → Bool → ℝ)
    (g : Bool → U → Bool → ℝ) : Prop where
  p0 : ∀ u, 0 ≤ p u
  p1 : ∑ u, p u = 1
  f0 : ∀ u x, 0 ≤ f u x
  f1 : ∀ u, f u false + f u true = 1
  h0 : ∀ x m, 0 ≤ h x m
  h1 : ∀ x, h x false + h x true = 1
  g0 : ∀ m u y, 0 ≤ g m u y
  g1 : ∀ m u, g m u false + g m u true = 1

/-- The observed law of the model. -/
def obs {U : Type} [Fintype U] (p : U → ℝ) (f : U → Bool → ℝ) (h : Bool → Bool → ℝ)
    (g : Bool → U → Bool → ℝ) (x m y : Bool) : ℝ := ∑ u, p u * f u x * h x m * g m u y

/-- The probability of `Y = 1` after `X` is set to `1`. -/
def effect {U : Type} [Fintype U] (p : U → ℝ) (h : Bool → Bool → ℝ) (g : Bool → U → Bool → ℝ) : ℝ :=
  ∑ u, p u * (h true false * g false u true + h true true * g true u true)

/-- All effects of models with observed law `P`. -/
def effects (P : Bool → Bool → Bool → ℝ) : Set ℝ :=
  {v | ∃ (U : Type) (_ : Fintype U) (p : U → ℝ) (f : U → Bool → ℝ) (h : Bool → Bool → ℝ)
    (g : Bool → U → Bool → ℝ), IsModel p f h g ∧ (∀ x m y, obs p f h g x m y = P x m y) ∧ effect p h g = v}

/-- `P(x, m)`. -/
def pXM (P : Bool → Bool → Bool → ℝ) (x m : Bool) : ℝ := P x m false + P x m true

/-- `P(x)`. -/
def pX (P : Bool → Bool → Bool → ℝ) (x : Bool) : ℝ := pXM P x false + pXM P x true

/-- `P(Y = 1 | x, m)`. -/
noncomputable def q (P : Bool → Bool → Bool → ℝ) (x m : Bool) : ℝ := P x m true / pXM P x m

/-- `P(m | X = 1)`. -/
noncomputable def r (P : Bool → Bool → Bool → ℝ) (m : Bool) : ℝ := pXM P true m / pX P true

/-- One mediator value's share of the front-door formula. -/
noncomputable def lowPart (P : Bool → Bool → Bool → ℝ) (m : Bool) : ℝ :=
  r P m * (pX P false * q P false m + pX P true * q P true m)

/-- One mediator value's share of the width. -/
noncomputable def widthPart (P : Bool → Bool → Bool → ℝ) (m : Bool) : ℝ :=
  if pXM P false m = 0 then pX P false * r P m else 0

/-- The front-door formula. -/
noncomputable def low (P : Bool → Bool → Bool → ℝ) : ℝ := lowPart P false + lowPart P true

/-- The width of the interval. -/
noncomputable def width (P : Bool → Bool → Bool → ℝ) : ℝ := widthPart P false + widthPart P true

theorem pXM_nonneg {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (x m : Bool) : 0 ≤ pXM P x m :=
  add_nonneg (hP.nonneg _ _ _) (hP.nonneg _ _ _)

theorem pX_nonneg {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (x : Bool) : 0 ≤ pX P x :=
  add_nonneg (pXM_nonneg hP _ _) (pXM_nonneg hP _ _)

theorem pX_sum {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) : pX P false + pX P true = 1 := by
  have := hP.total
  simp only [Fintype.sum_bool] at this
  unfold pX pXM
  linarith

theorem q_mem {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (x m : Bool) : 0 ≤ q P x m ∧ q P x m ≤ 1 := by
  refine ⟨div_nonneg (hP.nonneg _ _ _) (pXM_nonneg hP _ _), div_le_one_of_le₀ ?_ (pXM_nonneg hP _ _)⟩
  have := hP.nonneg x m false
  unfold pXM
  linarith

/-- What a model fixes: with `Q x m = ∑ p f g(1)`, the observed law and the effect are products of `h` and `Q`. -/
theorem model_facts {U : Type} [Fintype U] {p : U → ℝ} {f : U → Bool → ℝ} {h : Bool → Bool → ℝ}
    {g : Bool → U → Bool → ℝ} (M : IsModel p f h g) {P : Bool → Bool → Bool → ℝ}
    (hO : ∀ x m y, obs p f h g x m y = P x m y) :
    ∃ Q : Bool → Bool → ℝ, (∀ x m, 0 ≤ Q x m ∧ Q x m ≤ pX P x) ∧ (∀ x m, P x m true = h x m * Q x m) ∧
      (∀ x m, pXM P x m = h x m * pX P x) ∧
      effect p h g = h true false * (Q false false + Q true false) + h true true * (Q false true + Q true true) := by
  have mass : ∀ x m, pXM P x m = h x m * ∑ u, p u * f u x := by
    intro x m
    unfold pXM
    rw [← hO, ← hO, obs, obs, ← sum_add_distrib, mul_sum]
    refine sum_congr rfl fun u _ => ?_
    linear_combination (p u * f u x * h x m) * M.g1 m u
  have hx : ∀ x, pX P x = ∑ u, p u * f u x := by
    intro x
    unfold pX
    rw [mass, mass, ← add_mul, M.h1, one_mul]
  refine ⟨fun x m => ∑ u, p u * f u x * g m u true, fun x m => ⟨?_, ?_⟩, fun x m => ?_, fun x m => ?_, ?_⟩
  · exact sum_nonneg fun u _ => mul_nonneg (mul_nonneg (M.p0 u) (M.f0 u x)) (M.g0 m u true)
  · rw [hx]
    refine sum_le_sum fun u _ => mul_le_of_le_one_right (mul_nonneg (M.p0 u) (M.f0 u x)) ?_
    linarith [M.g1 m u, M.g0 m u false]
  · rw [← hO, obs, mul_sum]
    exact sum_congr rfl fun u _ => by ring
  · rw [mass, hx]
  · unfold effect
    rw [← sum_add_distrib, ← sum_add_distrib, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun u _ => ?_
    linear_combination (-(p u * (h true false * g false u true + h true true * g true u true))) * M.f1 u

/-- The model in which the hidden cause equals `X`. The rows of `h` and `g` that the data leave open are free. -/
theorem copy_model {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (h : Bool → Bool → ℝ) (c : Bool → Bool → ℝ)
    (h0 : ∀ x m, 0 ≤ h x m) (h1 : ∀ x, h x false + h x true = 1) (hh : ∀ x m, pXM P x m = h x m * pX P x)
    (c0 : ∀ x m, 0 ≤ c x m ∧ c x m ≤ 1) (hc : ∀ x m, P x m true = pXM P x m * c x m) :
    h true false * (pX P false * c false false + pX P true * c true false) +
      h true true * (pX P false * c false true + pX P true * c true true) ∈ effects P := by
  refine ⟨Bool, inferInstance, pX P, fun u x => if x = u then 1 else 0, h,
    fun m u y => if y then c u m else 1 - c u m, ⟨pX_nonneg hP, ?_, ?_, ?_, h0, h1, ?_, ?_⟩, ?_, ?_⟩
  · rw [Fintype.sum_bool]
    linarith [pX_sum hP]
  · intro u x
    split_ifs <;> norm_num
  · intro u
    cases u <;> simp
  · intro m u y
    cases y
    · simpa using (c0 u m).2
    · simpa using (c0 u m).1
  · intro m u
    simp
  · intro x m y
    have a := hc x m
    have b := hh x m
    have e : pXM P x m = P x m false + P x m true := rfl
    unfold obs
    rw [Fintype.sum_bool]
    have t : P x m true = pX P x * h x m * c x m := by rw [a, b]; ring
    have s : P x m false = pX P x * h x m * (1 - c x m) := by linear_combination b - e - t
    cases x <;> cases y <;> simp [t, s]
  · unfold effect
    rw [Fintype.sum_bool]
    simp
    ring

/-- With treated units in the data the compatible effects fill exactly `[L, L + W]`. -/
theorem effects_of_treated {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (ht : 0 < pX P true) :
    effects P = Set.Icc (low P) (low P + width P) := by
  have r_nonneg : ∀ m, 0 ≤ r P m := fun m => div_nonneg (pXM_nonneg hP _ _) ht.le
  ext v
  constructor
  · rintro ⟨U, _, p, f, h, g, M, hO, rfl⟩
    obtain ⟨Q, hQ, hT, hM, hE⟩ := model_facts M hO
    have hr : ∀ m, r P m = h true m := fun m => by
      unfold r
      rw [hM, mul_div_cancel_right₀ _ ht.ne']
    have fixed : ∀ x m, pXM P x m ≠ 0 → pX P x * q P x m = Q x m := by
      intro x m hne
      have h2 : h x m * pX P x ≠ 0 := hM x m ▸ hne
      unfold q
      rw [hT, hM]
      have := left_ne_zero_of_mul h2
      have := right_ne_zero_of_mul h2
      field_simp
    have part : ∀ m, lowPart P m ≤ h true m * (Q false m + Q true m) ∧
        h true m * (Q false m + Q true m) ≤ lowPart P m + widthPart P m := by
      intro m
      unfold lowPart widthPart
      rw [hr]
      by_cases z : h true m = 0
      · simp [z]
      have ft := fixed true m (by rw [hM]; exact mul_ne_zero z ht.ne')
      rw [ft]
      by_cases w : pXM P false m = 0
      · have : q P false m = 0 := by simp [q, w]
        rw [this, ite_eq_left w]
        have a := mul_nonneg (M.h0 true m) (hQ false m).1
        have b := mul_le_mul_of_nonneg_left (hQ false m).2 (M.h0 true m)
        constructor <;> nlinarith
      · rw [fixed false m w, ite_eq_right w]
        constructor <;> linarith
    rw [hE]
    unfold low width
    have a := part false
    have b := part true
    constructor <;> linarith [a.1, a.2, b.1, b.2]
  · rintro ⟨h1, h2⟩
    obtain ⟨s, s0, s1, hs⟩ : ∃ s : ℝ, 0 ≤ s ∧ s ≤ 1 ∧ v = low P + s * width P := by
      by_cases w : width P = 0
      · exact ⟨0, le_rfl, zero_le_one, by rw [w] at h2; linarith⟩
      · have wp : 0 < width P := lt_of_le_of_ne (by linarith) (Ne.symm w)
        refine ⟨(v - low P) / width P, div_nonneg (by linarith) wp.le, (div_le_one wp).2 (by linarith), ?_⟩
        rw [div_mul_cancel₀ _ w]
        ring
    let h : Bool → Bool → ℝ := fun x m => if pX P x = 0 then 1 / 2 else pXM P x m / pX P x
    let c : Bool → Bool → ℝ := fun x m => if pXM P x m = 0 then s else q P x m
    have key := copy_model hP h c ?_ ?_ ?_ ?_ ?_
    · convert key using 1
      have hr : ∀ m, h true m = r P m := fun m => by simp only [h, r, ite_eq_right ht.ne']
      have part : ∀ m, r P m * (pX P false * c false m + pX P true * c true m) =
          lowPart P m + s * widthPart P m := by
        intro m
        unfold lowPart widthPart
        by_cases z : pXM P true m = 0
        · have : r P m = 0 := by simp [r, z]
          simp [this]
        have : c true m = q P true m := by simp only [c, ite_eq_right z]
        rw [this]
        by_cases w : pXM P false m = 0
        · have e : q P false m = 0 := by simp [q, w]
          simp only [c, ite_eq_left w, e]
          ring
        · simp only [c, ite_eq_right w]
          ring
      rw [hr, hr, part, part, hs]
      unfold low width
      ring
    · intro x m
      simp only [h]
      split_ifs
      · norm_num
      · exact div_nonneg (pXM_nonneg hP _ _) (pX_nonneg hP _)
    · intro x
      simp only [h]
      split_ifs with z
      · norm_num
      · rw [← add_div]
        exact div_self z
    · intro x m
      simp only [h]
      split_ifs with z
      · have a := pXM_nonneg hP x false
        have b := pXM_nonneg hP x true
        have e : pXM P x false + pXM P x true = 0 := z
        rw [z, mul_zero]
        cases m <;> linarith
      · rw [div_mul_cancel₀ _ z]
    · intro x m
      simp only [c]
      split_ifs
      · exact ⟨s0, s1⟩
      · exact q_mem hP x m
    · intro x m
      simp only [c]
      split_ifs with z
      · have a := hP.nonneg x m false
        have b := hP.nonneg x m true
        have e : P x m false + P x m true = 0 := z
        rw [z, zero_mul]
        linarith
      · unfold q
        rw [mul_div_cancel₀ _ z]

/-- Models for a law without treated units: the treated row of `h` is free, and so is the outcome where no unit is
observed. -/
theorem untreated_mem {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (ht : pX P true = 0) (s : ℝ) (s0 : 0 ≤ s)
    (s1 : s ≤ 1) (e : Bool → ℝ) (e0 : ∀ m, 0 ≤ e m ∧ e m ≤ 1) (he : ∀ m, pXM P false m ≠ 0 → e m = q P false m) :
    (1 - s) * e false + s * e true ∈ effects P := by
  have hf : pX P false = 1 := by linarith [pX_sum hP]
  have t0 : ∀ m, pXM P true m = 0 := by
    have a := pXM_nonneg hP true false
    have b := pXM_nonneg hP true true
    have c : pXM P true false + pXM P true true = 0 := ht
    intro m
    cases m <;> linarith
  have key := copy_model hP (fun x m => if x then (if m then s else 1 - s) else pXM P false m)
    (fun _ m => e m) ?_ ?_ ?_ (fun _ m => e0 m) ?_
  · convert key using 1
    simp [ht, hf]
  · intro x m
    cases x
    · simpa using pXM_nonneg hP false m
    · cases m <;> simp [s0, s1]
  · intro x
    cases x
    · simpa [pX] using hf
    · simp
  · intro x m
    cases x
    · simp [hf]
    · simp [ht, t0]
  · intro x m
    have a := hP.nonneg x m false
    have b := hP.nonneg x m true
    have d : pXM P x m = P x m false + P x m true := rfl
    by_cases z : pXM P x m = 0
    · rw [z, zero_mul]
      linarith
    · cases x
      · rw [he m z, q, mul_div_cancel₀ _ z]
      · exact absurd (t0 m) z

/-- What a model without treated units can give. -/
theorem untreated_form {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (ht : pX P true = 0) {v : ℝ} (hv : v ∈ effects P) :
    ∃ s, 0 ≤ s ∧ s ≤ 1 ∧ ∃ e : Bool → ℝ, (∀ m, 0 ≤ e m ∧ e m ≤ 1) ∧ (∀ m, pXM P false m ≠ 0 → e m = q P false m) ∧
      v = (1 - s) * e false + s * e true := by
  obtain ⟨U, _, p, f, h, g, M, hO, rfl⟩ := hv
  have hf : pX P false = 1 := by linarith [pX_sum hP]
  obtain ⟨Q, hQ, hT, hM, hE⟩ := model_facts M hO
  have z : ∀ m, Q true m = 0 := fun m => le_antisymm (ht ▸ (hQ true m).2) (hQ true m).1
  refine ⟨h true true, M.h0 _ _, by linarith [M.h1 true, M.h0 true false], Q false, fun m => ?_, fun m w => ?_, ?_⟩
  · exact ⟨(hQ false m).1, hf ▸ (hQ false m).2⟩
  · have a := hM false m
    rw [hf, mul_one] at a
    rw [q, hT, a, mul_div_cancel_left₀ _ (a ▸ w)]
  · rw [hE, z, z]
    linear_combination (Q false false) * M.h1 true

/-- No treated units, both mediator values observed: the interval between the two observed rates. -/
theorem effects_of_untreated {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (ht : pX P true = 0)
    (h0 : pXM P false false ≠ 0) (h1 : pXM P false true ≠ 0) :
    effects P = Set.Icc (min (q P false false) (q P false true)) (max (q P false false) (q P false true)) := by
  rw [← Set.uIcc, ← segment_eq_uIcc]
  ext v
  constructor
  · intro hv
    obtain ⟨s, s0, s1, e, -, he, rfl⟩ := untreated_form hP ht hv
    refine ⟨1 - s, s, by linarith, s0, by ring, ?_⟩
    rw [he false h0, he true h1, smul_eq_mul, smul_eq_mul]
  · rintro ⟨a, b, a0, b0, ab, rfl⟩
    have := untreated_mem hP ht b b0 (by linarith) (q P false) (q_mem hP false) fun _ _ => rfl
    rwa [show 1 - b = a by linarith] at this

/-- No treated units and a mediator value that never occurs: the data exclude nothing. -/
theorem effects_unconstrained {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (ht : pX P true = 0) {m : Bool}
    (hm : pXM P false m = 0) : effects P = Set.Icc 0 1 := by
  ext v
  constructor
  · intro hv
    obtain ⟨s, s0, s1, e, e0, -, rfl⟩ := untreated_form hP ht hv
    have a := e0 false
    have b := e0 true
    constructor
    · exact add_nonneg (mul_nonneg (by linarith) a.1) (mul_nonneg s0 b.1)
    · nlinarith [mul_le_mul_of_nonneg_left a.2 (by linarith : (0 : ℝ) ≤ 1 - s), mul_le_mul_of_nonneg_left b.2 s0]
  · rintro ⟨v0, v1⟩
    have := untreated_mem hP ht (if m then 1 else 0) (by split_ifs <;> norm_num) (by split_ifs <;> norm_num)
      (fun k => if k = m then v else q P false k) (fun k => by split_ifs; exacts [⟨v0, v1⟩, q_mem hP _ _])
      (fun k hk => by split_ifs with e; exacts [absurd (e ▸ hm) hk, rfl])
    cases m <;> simpa using this

/-- The interval is a point iff every unit is treated or no mediator value is seen with the treated only. -/
theorem width_zero_iff {P : Bool → Bool → Bool → ℝ} (hP : IsLaw P) (ht : 0 < pX P true) :
    width P = 0 ↔ pX P false = 0 ∨ ∀ m, pXM P false m = 0 → pXM P true m = 0 := by
  have nn : ∀ m, 0 ≤ widthPart P m := fun m => by
    unfold widthPart r
    split_ifs
    · exact mul_nonneg (pX_nonneg hP _) (div_nonneg (pXM_nonneg hP _ _) ht.le)
    · exact le_rfl
  have each : ∀ m, widthPart P m = 0 ↔ pX P false = 0 ∨ (pXM P false m = 0 → pXM P true m = 0) := by
    intro m
    unfold widthPart r
    split_ifs with z
    · simp [z, ht.ne']
    · simp [z]
  unfold width
  rw [add_eq_zero_iff_of_nonneg (nn _) (nn _), each, each, Bool.forall_bool]
  tauto

end CausalNoPositivity

#print axioms CausalNoPositivity.pXM_nonneg
#print axioms CausalNoPositivity.pX_nonneg
#print axioms CausalNoPositivity.pX_sum
#print axioms CausalNoPositivity.q_mem
#print axioms CausalNoPositivity.model_facts
#print axioms CausalNoPositivity.copy_model
#print axioms CausalNoPositivity.effects_of_treated
#print axioms CausalNoPositivity.untreated_mem
#print axioms CausalNoPositivity.untreated_form
#print axioms CausalNoPositivity.effects_of_untreated
#print axioms CausalNoPositivity.effects_unconstrained
#print axioms CausalNoPositivity.width_zero_iff
