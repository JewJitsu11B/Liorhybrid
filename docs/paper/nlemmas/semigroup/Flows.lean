import Mathlib

/-!
# Continuous models: Propositions 5.8 and 5.9

State `(θ, z)`, deficits `y = 1 − z`, rates `κ, β > 0`.
* precondition field `ξ_P`: `θ' = −βθ`, `z' = 0`;
* resolution field `ξ_R` (two-state): `z_i' = κΓ y_i`, `θ' = 0`, with `Γ = 1 − θ` (guard enforced).

"Solution on `[0,∞)`" means: continuous on `[0,∞)` and with the prescribed right derivative at every
`t ≥ 0` (`HasDerivWithinAt … (Ici t) t`); the closed forms below have two-sided derivatives
everywhere, which is stronger.
-/

namespace Flows

open Real Set Filter Topology

/-! ## Generic uniqueness for scalar linear ODEs on `[0,∞)` -/

lemma eq_of_rightDeriv_zero {g : ℝ → ℝ} (hc : ContinuousOn g (Ici 0))
    (hd : ∀ t, 0 ≤ t → HasDerivWithinAt g 0 (Ici t) t) : ∀ t, 0 ≤ t → g t = g 0 := by
  intro t ht
  exact constant_of_has_deriv_right_zero (hc.mono Icc_subset_Ici_self)
    (fun x hx => hd x hx.1) t ⟨ht, le_rfl⟩

/-- `u' = a(t) u` on `[0,∞)` with `A' = a` forces `u t = u 0 · exp (A t − A 0)`. -/
lemma linODE_unique {A a u : ℝ → ℝ} (hA : ∀ t, HasDerivAt A (a t) t)
    (hc : ContinuousOn u (Ici 0)) (hu : ∀ t, 0 ≤ t → HasDerivWithinAt u (a t * u t) (Ici t) t) :
    ∀ t, 0 ≤ t → u t = u 0 * exp (A t - A 0) := by
  have hAc : Continuous A := continuous_iff_continuousAt.2 fun t => (hA t).continuousAt
  set g : ℝ → ℝ := fun t => u t * exp (-A t) with hg
  have hgc : ContinuousOn g (Ici 0) :=
    hc.mul ((continuous_exp.comp hAc.neg).continuousOn)
  have hgd : ∀ t, 0 ≤ t → HasDerivWithinAt g 0 (Ici t) t := by
    intro t ht
    have h := (hu t ht).mul ((hA t).neg.exp.hasDerivWithinAt (s := Ici t))
    refine h.congr_deriv ?_
    ring
  intro t ht
  have h := eq_of_rightDeriv_zero hgc hgd t ht
  simp only [hg] at h
  have e1 : u t = u t * exp (-A t) * exp (A t) := by
    rw [mul_assoc, ← exp_add]; simp
  rw [e1, h, mul_assoc, ← exp_add]
  ring_nf

/-- constant-coefficient case: `u' = a u` forces `u t = u 0 · exp (a t)`. -/
lemma linODE_unique_const {a : ℝ} {u : ℝ → ℝ} (hc : ContinuousOn u (Ici 0))
    (hu : ∀ t, 0 ≤ t → HasDerivWithinAt u (a * u t) (Ici t) t) :
    ∀ t, 0 ≤ t → u t = u 0 * exp (a * t) := by
  intro t ht
  have h := linODE_unique (A := fun t => a * t) (a := fun _ => a)
    (fun t => by simpa using (hasDerivAt_id t).const_mul a) hc hu t ht
  simpa using h

/-! ## Proposition 5.9: closed-form flows (two-state, guard enforced) -/

/-- `ξ_P` flow of the guard level: `θ(t) = θ₀ e^{−βt}`. -/
noncomputable def thetaP (β θ₀ t : ℝ) : ℝ := θ₀ * exp (-β * t)

/-- `ξ_R` flow of a deficit at frozen guard level `θ`: `y(t) = y₀ exp(−κ(1−θ)t)`. -/
noncomputable def yR (κ θ y₀ t : ℝ) : ℝ := y₀ * exp (-(κ * (1 - θ)) * t)

theorem thetaP_zero (β θ₀ : ℝ) : thetaP β θ₀ 0 = θ₀ := by simp [thetaP]
theorem yR_zero (κ θ y₀ : ℝ) : yR κ θ y₀ 0 = y₀ := by simp [yR]

/-- `θ' = −βθ`. -/
theorem thetaP_hasDerivAt (β θ₀ t : ℝ) :
    HasDerivAt (thetaP β θ₀) (-β * thetaP β θ₀ t) t := by
  have h := (((hasDerivAt_id t).const_mul (-β)).exp).const_mul θ₀
  unfold thetaP
  convert h using 1
  · simp
  · simp; ring

/-- `y' = −κ(1−θ) y`. -/
theorem yR_hasDerivAt (κ θ y₀ t : ℝ) :
    HasDerivAt (yR κ θ y₀) (-(κ * (1 - θ)) * yR κ θ y₀ t) t := by
  have h := (((hasDerivAt_id t).const_mul (-(κ * (1 - θ)))).exp).const_mul y₀
  unfold yR
  convert h using 1
  · simp
  · simp; ring

/-- In `z = 1 − y` coordinates: `z' = κ(1−θ) y = κ(1−θ)(1 − z)`. -/
theorem zR_hasDerivAt (κ θ y₀ t : ℝ) :
    HasDerivAt (fun t => 1 - yR κ θ y₀ t) (κ * (1 - θ) * (1 - (1 - yR κ θ y₀ t))) t := by
  have h := (yR_hasDerivAt κ θ y₀ t).const_sub 1
  convert h using 1; ring

/-- **Uniqueness for `ξ_P`**: any solution of `θ' = −βθ`, `y' = 0` on `[0,∞)` is the closed form. -/
theorem P_unique (β : ℝ) {θ y : ℝ → ℝ} (hθc : ContinuousOn θ (Ici 0)) (hyc : ContinuousOn y (Ici 0))
    (hθ : ∀ t, 0 ≤ t → HasDerivWithinAt θ (-β * θ t) (Ici t) t)
    (hy : ∀ t, 0 ≤ t → HasDerivWithinAt y 0 (Ici t) t) :
    ∀ t, 0 ≤ t → θ t = thetaP β (θ 0) t ∧ y t = y 0 := by
  intro t ht
  refine ⟨?_, eq_of_rightDeriv_zero hyc hy t ht⟩
  rw [linODE_unique_const hθc hθ t ht, thetaP]

/-- **Uniqueness for `ξ_R`** (guard enforced): any solution of `θ' = 0`, `y' = −κ(1−θ)y` on
`[0,∞)` is the closed form. -/
theorem R_unique (κ : ℝ) {θ y : ℝ → ℝ} (hθc : ContinuousOn θ (Ici 0)) (hyc : ContinuousOn y (Ici 0))
    (hθ : ∀ t, 0 ≤ t → HasDerivWithinAt θ 0 (Ici t) t)
    (hy : ∀ t, 0 ≤ t → HasDerivWithinAt y (-(κ * (1 - θ t)) * y t) (Ici t) t) :
    ∀ t, 0 ≤ t → θ t = θ 0 ∧ y t = yR κ (θ 0) (y 0) t := by
  have hθ' := eq_of_rightDeriv_zero hθc hθ
  have hy' : ∀ t, 0 ≤ t → HasDerivWithinAt y (-(κ * (1 - θ 0)) * y t) (Ici t) t := by
    intro t ht; rw [← hθ' t ht]; exact hy t ht
  intro t ht
  exact ⟨hθ' t ht, by rw [linODE_unique_const hyc hy' t ht, yR]⟩

/-- `z_i` after `ξ_P` for `t_P` then `ξ_R` for `t_R`. -/
noncomputable def zPR (κ β θ₀ y₀ tP tR : ℝ) : ℝ := 1 - yR κ (thetaP β θ₀ tP) y₀ tR
/-- `z_i` after `ξ_R` for `t_R` then `ξ_P` for `t_P` (`ξ_P` does not move `z`). -/
noncomputable def zRP (κ θ₀ y₀ tR : ℝ) : ℝ := 1 - yR κ θ₀ y₀ tR

/-- The compositions of *arbitrary* solutions are given by `zPR`, `zRP`. -/
theorem PR_of_solutions (κ β tP tR : ℝ) (htP : 0 ≤ tP) (htR : 0 ≤ tR)
    {θ₁ y₁ θ₂ y₂ : ℝ → ℝ}
    (h1θc : ContinuousOn θ₁ (Ici 0)) (h1yc : ContinuousOn y₁ (Ici 0))
    (h1θ : ∀ t, 0 ≤ t → HasDerivWithinAt θ₁ (-β * θ₁ t) (Ici t) t)
    (h1y : ∀ t, 0 ≤ t → HasDerivWithinAt y₁ 0 (Ici t) t)
    (h2θc : ContinuousOn θ₂ (Ici 0)) (h2yc : ContinuousOn y₂ (Ici 0))
    (h2θ : ∀ t, 0 ≤ t → HasDerivWithinAt θ₂ 0 (Ici t) t)
    (h2y : ∀ t, 0 ≤ t → HasDerivWithinAt y₂ (-(κ * (1 - θ₂ t)) * y₂ t) (Ici t) t)
    (hθ₂0 : θ₂ 0 = θ₁ tP) (hy₂0 : y₂ 0 = y₁ tP) :
    1 - y₂ tR = zPR κ β (θ₁ 0) (y₁ 0) tP tR := by
  obtain ⟨hθ1, hy1⟩ := P_unique β h1θc h1yc h1θ h1y tP htP
  obtain ⟨-, hy2⟩ := R_unique κ h2θc h2yc h2θ h2y tR htR
  rw [hy2, hθ₂0, hy₂0, hθ1, hy1, zPR]

theorem RP_of_solutions (κ β tP tR : ℝ) (htP : 0 ≤ tP) (htR : 0 ≤ tR)
    {θ₁ y₁ θ₂ y₂ : ℝ → ℝ}
    (h1θc : ContinuousOn θ₁ (Ici 0)) (h1yc : ContinuousOn y₁ (Ici 0))
    (h1θ : ∀ t, 0 ≤ t → HasDerivWithinAt θ₁ 0 (Ici t) t)
    (h1y : ∀ t, 0 ≤ t → HasDerivWithinAt y₁ (-(κ * (1 - θ₁ t)) * y₁ t) (Ici t) t)
    (h2θc : ContinuousOn θ₂ (Ici 0)) (h2yc : ContinuousOn y₂ (Ici 0))
    (h2θ : ∀ t, 0 ≤ t → HasDerivWithinAt θ₂ (-β * θ₂ t) (Ici t) t)
    (h2y : ∀ t, 0 ≤ t → HasDerivWithinAt y₂ 0 (Ici t) t)
    (hy₂0 : y₂ 0 = y₁ tR) :
    1 - y₂ tP = zRP κ (θ₁ 0) (y₁ 0) tR := by
  obtain ⟨-, hy1⟩ := R_unique κ h1θc h1yc h1θ h1y tR htR
  obtain ⟨-, hy2⟩ := P_unique β h2θc h2yc h2θ h2y tP htP
  rw [hy2, hy₂0, hy1, zRP]

/-- **Prop 5.9, formula.** `z_i^{PR} − z_i^{RP} = y_i [exp(−κ(1−θ₀)t_R) − exp(−κ(1−θ₀e^{−βt_P})t_R)]`. -/
theorem delta_formula (κ β θ₀ y₀ tP tR : ℝ) :
    zPR κ β θ₀ y₀ tP tR - zRP κ θ₀ y₀ tR =
      y₀ * (exp (-κ * (1 - θ₀) * tR) - exp (-κ * (1 - θ₀ * exp (-β * tP)) * tR)) := by
  simp only [zPR, zRP, yR, thetaP]
  ring_nf

/-- **Prop 5.9, sign.** For `κ, β > 0`, `t_P, t_R ≥ 0`, `θ₀ ≥ 0`, `y_i ≥ 0` the difference is `≥ 0`. -/
theorem delta_nonneg (κ β θ₀ y₀ tP tR : ℝ) (hκ : 0 < κ) (hβ : 0 < β) (hθ : 0 ≤ θ₀)
    (hy : 0 ≤ y₀) (htP : 0 ≤ tP) (htR : 0 ≤ tR) :
    0 ≤ zPR κ β θ₀ y₀ tP tR - zRP κ θ₀ y₀ tR := by
  rw [delta_formula]
  apply mul_nonneg hy
  rw [sub_nonneg, exp_le_exp]
  have he : exp (-β * tP) ≤ 1 := exp_le_one_iff.2 (by nlinarith)
  have : 0 ≤ κ * θ₀ * tR * (1 - exp (-β * tP)) :=
    mul_nonneg (mul_nonneg (mul_nonneg hκ.le hθ) htR) (by linarith)
  nlinarith

/-- **Prop 5.9, equality case.** Under the same hypotheses, the difference vanishes iff
`θ₀ y_i t_P t_R = 0`. (`θ₀ ≤ 1` is not needed.) -/
theorem delta_eq_zero_iff (κ β θ₀ y₀ tP tR : ℝ) (hκ : 0 < κ) (hβ : 0 < β) :
    zPR κ β θ₀ y₀ tP tR - zRP κ θ₀ y₀ tR = 0 ↔ θ₀ * y₀ * tP * tR = 0 := by
  rw [delta_formula, mul_eq_zero, sub_eq_zero, exp_eq_exp]
  have key : -κ * (1 - θ₀) * tR = -κ * (1 - θ₀ * exp (-β * tP)) * tR ↔
      κ * (θ₀ * tR * (1 - exp (-β * tP))) = 0 := by
    constructor <;> intro h <;> linarith
  rw [key]
  have hexp : (1 = exp (-β * tP)) ↔ tP = 0 := by
    rw [eq_comm, exp_eq_one_iff]; simp [hβ.ne']
  simp only [mul_eq_zero, sub_eq_zero, hκ.ne', false_or, hexp]
  tauto

/-! ## Proposition 5.9: the Lie bracket

Coordinates `p : Fin 4 → ℝ`, `p 0 = θ`, `p j = z_j` (`j = 1,2,3`), so `y_j = 1 − p j`.
`VectorField.lieBracket ℝ V W x = DW(x)(V x) − DV(x)(W x)`, i.e. componentwise
`V·∇W − W·∇V`. -/

abbrev E := Fin 4 → ℝ

/-- components of `ξ_P = −βθ ∂_θ`. -/
def compP (β : ℝ) : Fin 4 → E → ℝ := ![fun q => -β * q 0, fun _ => 0, fun _ => 0, fun _ => 0]
def xiP (β : ℝ) (p : E) : E := fun i => compP β i p

/-- components of `ξ_R = κ(1−θ) Σ y_i ∂_{z_i}` (guard enforced). -/
def compR (κ : ℝ) : Fin 4 → E → ℝ :=
  ![fun _ => 0, fun q => κ * (1 - q 0) * (1 - q 1), fun q => κ * (1 - q 0) * (1 - q 2),
    fun q => κ * (1 - q 0) * (1 - q 3)]
def xiR (κ : ℝ) (p : E) : E := fun i => compR κ i p

/-- components of `ξ_R` with the guard ignored: `κ Σ y_i ∂_{z_i}`. -/
def compRfree (κ : ℝ) : Fin 4 → E → ℝ :=
  ![fun _ => 0, fun q => κ * (1 - q 1), fun q => κ * (1 - q 2), fun q => κ * (1 - q 3)]
def xiRfree (κ : ℝ) (p : E) : E := fun i => compRfree κ i p

open ContinuousLinearMap in
noncomputable def dP (β : ℝ) : Fin 4 → (E →L[ℝ] ℝ) := ![(-β) • proj 0, 0, 0, 0]

open ContinuousLinearMap in
noncomputable def DRc (κ : ℝ) (p : E) (j : Fin 4) : E →L[ℝ] ℝ :=
  κ • ((-(1 - p j)) • proj 0 + (-(1 - p 0)) • proj j)

noncomputable def dR (κ : ℝ) (p : E) : Fin 4 → (E →L[ℝ] ℝ) := ![0, DRc κ p 1, DRc κ p 2, DRc κ p 3]

open ContinuousLinearMap in
noncomputable def dRfree (κ : ℝ) : Fin 4 → (E →L[ℝ] ℝ) :=
  ![0, κ • -(proj 1), κ • -(proj 2), κ • -(proj 3)]

lemma hasFDerivAt_comp (κ : ℝ) (p : E) (j : Fin 4) :
    HasFDerivAt (fun q : E => κ * (1 - q 0) * (1 - q j)) (DRc κ p j) p := by
  have h := (((hasFDerivAt_apply (𝕜 := ℝ) 0 p).const_sub 1).const_mul κ).mul
    ((hasFDerivAt_apply (𝕜 := ℝ) j p).const_sub 1)
  refine h.congr_fderiv ?_
  ext v
  simp [DRc]
  ring

lemma hasFDerivAt_xiP (β : ℝ) (p : E) :
    HasFDerivAt (xiP β) (ContinuousLinearMap.pi (dP β)) p := by
  refine hasFDerivAt_pi.2 fun i => ?_
  fin_cases i
  · exact (hasFDerivAt_apply (𝕜 := ℝ) (0 : Fin 4) p).const_mul (-β)
  all_goals exact hasFDerivAt_const (0 : ℝ) p

lemma hasFDerivAt_xiR (κ : ℝ) (p : E) :
    HasFDerivAt (xiR κ) (ContinuousLinearMap.pi (dR κ p)) p := by
  refine hasFDerivAt_pi.2 fun i => ?_
  fin_cases i
  · exact hasFDerivAt_const (0 : ℝ) p
  · exact hasFDerivAt_comp κ p 1
  · exact hasFDerivAt_comp κ p 2
  · exact hasFDerivAt_comp κ p 3

lemma hasFDerivAt_xiRfree (κ : ℝ) (p : E) :
    HasFDerivAt (xiRfree κ) (ContinuousLinearMap.pi (dRfree κ)) p := by
  refine hasFDerivAt_pi.2 fun i => ?_
  fin_cases i
  · exact hasFDerivAt_const (0 : ℝ) p
  · exact ((hasFDerivAt_apply (𝕜 := ℝ) (1 : Fin 4) p).const_sub 1).const_mul κ
  · exact ((hasFDerivAt_apply (𝕜 := ℝ) (2 : Fin 4) p).const_sub 1).const_mul κ
  · exact ((hasFDerivAt_apply (𝕜 := ℝ) (3 : Fin 4) p).const_sub 1).const_mul κ

/-- **Prop 5.9, Lie bracket.** `[ξ_pre, ξ_res] = βκθ(0, y₁, y₂, y₃)` in coordinates `(θ, z₁, z₂, z₃)` (guard enforced). -/
theorem lieBracket_P_R (κ β : ℝ) (p : E) :
    VectorField.lieBracket ℝ (xiP β) (xiR κ) p =
      ![0, β * κ * p 0 * (1 - p 1), β * κ * p 0 * (1 - p 2), β * κ * p 0 * (1 - p 3)] := by
  rw [VectorField.lieBracket, (hasFDerivAt_xiR κ p).fderiv, (hasFDerivAt_xiP β p).fderiv]
  funext i
  fin_cases i <;> simp [dR, dP, DRc, xiP, xiR, compP, compR] <;> ring

/-- ... and it vanishes when the guard is ignored. -/
theorem lieBracket_P_Rfree (κ β : ℝ) (p : E) :
    VectorField.lieBracket ℝ (xiP β) (xiRfree κ) p = 0 := by
  rw [VectorField.lieBracket, (hasFDerivAt_xiRfree κ p).fderiv, (hasFDerivAt_xiP β p).fderiv]
  funext i
  fin_cases i <;> simp [dRfree, dP, xiP, xiRfree, compP, compRfree]

/-! ## Proposition 5.8 -/

/-- If `u' = −c u` and `v' = −c v` on `[0,∞)` and `v ≠ 0` there, then `u/v` is constant. -/
lemma ratio_const {c u v : ℝ → ℝ} (huc : ContinuousOn u (Ici 0)) (hvc : ContinuousOn v (Ici 0))
    (hu : ∀ t, 0 ≤ t → HasDerivWithinAt u (-c t * u t) (Ici t) t)
    (hv : ∀ t, 0 ≤ t → HasDerivWithinAt v (-c t * v t) (Ici t) t)
    (hv0 : ∀ t, 0 ≤ t → v t ≠ 0) : ∀ t, 0 ≤ t → u t / v t = u 0 / v 0 := by
  apply eq_of_rightDeriv_zero (g := fun t => u t / v t)
  · exact huc.div hvc hv0
  · intro t ht
    refine ((hu t ht).div (hv t ht) (hv0 t ht)).congr_deriv ?_
    field_simp
    ring

/-- `y_i = 1 − z_i`. -/
def yOf (z : Fin 3 → ℝ → ℝ) (i : Fin 3) (t : ℝ) : ℝ := 1 - z i t
/-- `Σ y`. -/
def ySum (z : Fin 3 → ℝ → ℝ) (t : ℝ) : ℝ := yOf z 0 t + yOf z 1 t + yOf z 2 t

/-- Model I: `z_i' = κ Γ(t) y_i (2 − Σ z)` on `[0,∞)` (any time-dependent `Γ`, so both guard
settings and concurrent `ξ_P` are covered). -/
def ModelI (κ : ℝ) (Γ : ℝ → ℝ) (z : Fin 3 → ℝ → ℝ) : Prop :=
  (∀ i, ContinuousOn (z i) (Ici 0)) ∧
  ∀ i t, 0 ≤ t → HasDerivWithinAt (z i)
    (κ * Γ t * (1 - z i t) * (2 - (z 0 t + z 1 t + z 2 t))) (Ici t) t

lemma ModelI.y_deriv {κ : ℝ} {Γ : ℝ → ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ Γ z) (i : Fin 3)
    (t : ℝ) (ht : 0 ≤ t) :
    HasDerivWithinAt (yOf z i)
      (-(κ * Γ t * (2 - (z 0 t + z 1 t + z 2 t))) * yOf z i t) (Ici t) t := by
  exact ((h.2 i t ht).const_sub 1).congr_deriv (by simp only [yOf]; ring)

/-- **Prop 5.8, Model I.** The ratios `y_i / y_j` are first integrals (where `y_j ≠ 0`). -/
theorem modelI_ratio_const {κ : ℝ} {Γ : ℝ → ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ Γ z)
    (i j : Fin 3) (hj : ∀ t, 0 ≤ t → yOf z j t ≠ 0) :
    ∀ t, 0 ≤ t → yOf z i t / yOf z j t = yOf z i 0 / yOf z j 0 :=
  ratio_const ((continuousOn_const).sub (h.1 i)) ((continuousOn_const).sub (h.1 j))
    (h.y_deriv i) (h.y_deriv j) hj

/-- **Prop 5.8, Model I.** The shares `η_i = y_i / Σ y` are constant (where `Σ y ≠ 0`). -/
theorem modelI_share_const {κ : ℝ} {Γ : ℝ → ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ Γ z)
    (i : Fin 3) (hS : ∀ t, 0 ≤ t → ySum z t ≠ 0) :
    ∀ t, 0 ≤ t → yOf z i t / ySum z t = yOf z i 0 / ySum z 0 := by
  have hc : ∀ k, ContinuousOn (yOf z k) (Ici 0) := fun k => (continuousOn_const).sub (h.1 k)
  apply ratio_const (hc i) (((hc 0).add (hc 1)).add (hc 2)) (h.y_deriv i) _ hS
  intro t ht
  have := ((h.y_deriv 0 t ht).add (h.y_deriv 1 t ht)).add (h.y_deriv 2 t ht)
  exact this.congr_deriv (by simp only [Pi.add_apply]; ring)

/-- **Prop 5.8, last clause (Model I and two-state field).** With `Γ ≡ 0` (guard enforced,
`θ ≡ 1`, `ξ_P` not run) every state is fixed. -/
theorem modelI_fixed {κ : ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ (fun _ => 0) z) (i : Fin 3) :
    ∀ t, 0 ≤ t → z i t = z i 0 :=
  eq_of_rightDeriv_zero (h.1 i) (fun t ht => by simpa using h.2 i t ht)

theorem twoState_fixed {κ : ℝ} {z : ℝ → ℝ} (hc : ContinuousOn z (Ici 0))
    (h : ∀ t, 0 ≤ t → HasDerivWithinAt z (κ * 0 * (1 - z t)) (Ici t) t) :
    ∀ t, 0 ≤ t → z t = z 0 :=
  eq_of_rightDeriv_zero hc (fun t ht => by simpa using h t ht)

/-- Model II on the face `Σ z = 2`: the tangent projection of `κΓy` is
`z_i' = κ Γ(t) (y_i − (Σ y)/3)`. -/
def ModelIIFace (κ : ℝ) (Γ : ℝ → ℝ) (z : Fin 3 → ℝ → ℝ) : Prop :=
  (∀ i, ContinuousOn (z i) (Ici 0)) ∧
  ∀ i t, 0 ≤ t → HasDerivWithinAt (z i) (κ * Γ t * (yOf z i t - ySum z t / 3)) (Ici t) t

/-- **Prop 5.8, Model II on the face.** Starting on the face (`Σ y = 1`, i.e. `Σ z = 2`), with
`Γ` continuous: `Σ y ≡ 1` and `y_i − 1/3 = (y_i(0) − 1/3) exp(−κ ∫₀ᵗ Γ)`. -/
theorem modelII_face_solution {κ : ℝ} {Γ : ℝ → ℝ} (hΓ : Continuous Γ) {z : Fin 3 → ℝ → ℝ}
    (h : ModelIIFace κ Γ z) (h0 : ySum z 0 = 1) :
    (∀ t, 0 ≤ t → ySum z t = 1) ∧
    ∀ i t, 0 ≤ t → yOf z i t - 1 / 3 = (yOf z i 0 - 1 / 3) * exp (-κ * ∫ s in (0)..t, Γ s) := by
  have hc : ∀ k, ContinuousOn (yOf z k) (Ici 0) := fun k => (continuousOn_const).sub (h.1 k)
  have hyd : ∀ k t, 0 ≤ t → HasDerivWithinAt (yOf z k)
      (-(κ * Γ t * (yOf z k t - ySum z t / 3))) (Ici t) t := fun k t ht => by
    exact (h.2 k t ht).const_sub 1
  have hS : ∀ t, 0 ≤ t → ySum z t = 1 := by
    intro t ht
    rw [← h0]
    apply eq_of_rightDeriv_zero (((hc 0).add (hc 1)).add (hc 2)) _ t ht
    intro s hs
    have := ((hyd 0 s hs).add (hyd 1 s hs)).add (hyd 2 s hs)
    refine this.congr_deriv ?_
    simp only [ySum]; ring
  refine ⟨hS, ?_⟩
  intro i t ht
  have hA : ∀ t, HasDerivAt (fun t => -κ * ∫ s in (0)..t, Γ s) (-κ * Γ t) t :=
    fun t => (hΓ.integral_hasStrictDerivAt 0 t).hasDerivAt.const_mul (-κ)
  have hu : ∀ t, 0 ≤ t → HasDerivWithinAt (fun t => yOf z i t - 1 / 3)
      (-κ * Γ t * (yOf z i t - 1 / 3)) (Ici t) t := by
    intro t ht
    have := (hyd i t ht).sub_const (1 / 3)
    refine this.congr_deriv ?_
    rw [hS t ht]; ring
  have := linODE_unique hA ((hc i).sub continuousOn_const) hu t ht
  simpa using this

/-- **Prop 5.8, Model II on the face, convergence.** If moreover `κ > 0` and `∫₀ᵗ Γ → ∞`, then
`η(t) → (1/3, 1/3, 1/3)`. -/
theorem modelII_face_tendsto {κ : ℝ} (hκ : 0 < κ) {Γ : ℝ → ℝ} (hΓ : Continuous Γ)
    {z : Fin 3 → ℝ → ℝ} (h : ModelIIFace κ Γ z) (h0 : ySum z 0 = 1)
    (hint : Tendsto (fun t => ∫ s in (0)..t, Γ s) atTop atTop) (i : Fin 3) :
    Tendsto (fun t => yOf z i t / ySum z t) atTop (𝓝 (1 / 3)) := by
  obtain ⟨hS, hy⟩ := modelII_face_solution hΓ h h0
  have hexp : Tendsto (fun t => exp (-κ * ∫ s in (0)..t, Γ s)) atTop (𝓝 0) := by
    apply tendsto_exp_atBot.comp
    exact (tendsto_const_mul_atBot_of_neg (by linarith)).2 hint
  have hlim : Tendsto (fun t => 1 / 3 + (yOf z i 0 - 1 / 3) * exp (-κ * ∫ s in (0)..t, Γ s))
      atTop (𝓝 (1 / 3)) := by
    have := (hexp.const_mul (yOf z i 0 - 1 / 3)).const_add (1 / 3)
    simp only [mul_zero, add_zero] at this
    exact this
  apply hlim.congr'
  filter_upwards [eventually_ge_atTop 0] with t ht
  rw [hS t ht, div_one, ← hy i t ht]; ring


/-! ## Proposition 5.9: second-order expansion `Δ = κβθ₀ y t_P t_R + O(3)` -/

/-- `Δ = y e^{−a}(1 − e^{−b})` with `a = κ(1−θ₀)t_R`, `b = κθ₀ t_R (1 − e^{−βt_P})`. -/
lemma delta_eq_exp (κ β θ y u v : ℝ) :
    zPR κ β θ y u v - zRP κ θ y v =
      y * (exp (-(κ * (1 - θ) * v)) * (1 - exp (-(κ * θ * v * (1 - exp (-β * u)))))) := by
  rw [delta_formula]
  have e1 : -κ * (1 - θ * exp (-β * u)) * v =
      -(κ * (1 - θ) * v) + -(κ * θ * v * (1 - exp (-β * u))) := by ring
  have e2 : -κ * (1 - θ) * v = -(κ * (1 - θ) * v) := by ring
  rw [e1, e2, exp_add]; ring

/-- **Explicit local remainder bound.** If `|t_P|, |t_R| ≤ r` with `r ≤ 1`, `βr ≤ 1`,
`|κ(1−θ₀)| r ≤ 1` and `2|κθ₀|βr ≤ 1`, then
`|Δ − κβθ₀ y t_P t_R| ≤ |y| (8|κ(1−θ₀)||κθ₀|β + 4(|κθ₀|β)² + |κθ₀|β²) r³`. -/
theorem delta_second_order_local (κ β θ y u v r : ℝ) (hβ : 0 ≤ β) (hu : |u| ≤ r) (hv : |v| ≤ r)
    (hr : r ≤ 1) (h1 : β * r ≤ 1) (h2 : |κ * (1 - θ)| * r ≤ 1) (h3 : 2 * |κ * θ| * β * r ≤ 1) :
    |zPR κ β θ y u v - zRP κ θ y v - κ * β * θ * y * u * v| ≤
      |y| * (8 * |κ * (1 - θ)| * |κ * θ| * β + 4 * (|κ * θ| * β) ^ 2 + |κ * θ| * β ^ 2) * r ^ 3 := by
  have hr0 : 0 ≤ r := (abs_nonneg u).trans hu
  set A := |κ * (1 - θ)| with hA
  set B := |κ * θ| with hB
  have hA0 : 0 ≤ A := abs_nonneg _
  have hB0 : 0 ≤ B := abs_nonneg _
  -- the inner exponential
  have hβu : |-β * u| ≤ 1 := by
    rw [abs_mul, abs_neg, abs_of_nonneg hβ]
    calc β * |u| ≤ β * r := mul_le_mul_of_nonneg_left hu hβ
      _ ≤ 1 := h1
  have hβu' : |-β * u| ≤ β * r := by
    rw [abs_mul, abs_neg, abs_of_nonneg hβ]; exact mul_le_mul_of_nonneg_left hu hβ
  have hW : |(1 - exp (-β * u)) - β * u| ≤ (β * r) ^ 2 := by
    have h := Real.abs_exp_sub_one_sub_id_le hβu
    have e : (1 - exp (-β * u)) - β * u = -(exp (-β * u) - 1 - (-β * u)) := by ring
    rw [e, abs_neg]
    refine h.trans ?_
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) hβu' 2
  have hp : |1 - exp (-β * u)| ≤ 2 * (β * r) := by
    rw [abs_sub_comm]
    exact (Real.abs_exp_sub_one_le hβu).trans (by linarith)
  -- a and b
  have ha : |κ * (1 - θ) * v| ≤ A * r := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hv hA0
  have hb : |κ * θ * v * (1 - exp (-β * u))| ≤ 2 * B * β * r ^ 2 := by
    rw [abs_mul, abs_mul]
    calc B * |v| * |1 - exp (-β * u)| ≤ B * r * (2 * (β * r)) := by
          apply mul_le_mul (mul_le_mul_of_nonneg_left hv hB0) hp (abs_nonneg _) (by positivity)
      _ = 2 * B * β * r ^ 2 := by ring
  have hb1 : 2 * B * β * r ^ 2 ≤ 1 := by
    have : 2 * B * β * r ^ 2 = (2 * B * β * r) * r := by ring
    rw [this]; nlinarith
  have ha1 : |-(κ * (1 - θ) * v)| ≤ 1 := by rw [abs_neg]; linarith
  have hb1' : |-(κ * θ * v * (1 - exp (-β * u)))| ≤ 1 := by rw [abs_neg]; linarith
  set b := κ * θ * v * (1 - exp (-β * u)) with hbdef
  have hX : |exp (-(κ * (1 - θ) * v)) - 1| ≤ 2 * (A * r) :=
    (Real.abs_exp_sub_one_le ha1).trans (by rw [abs_neg]; linarith)
  have hY : |1 - exp (-b)| ≤ 2 * (2 * B * β * r ^ 2) := by
    rw [abs_sub_comm]; exact (Real.abs_exp_sub_one_le hb1').trans (by rw [abs_neg]; linarith)
  have hZ : |(1 - exp (-b)) - b| ≤ (2 * B * β * r ^ 2) ^ 2 := by
    have h := Real.abs_exp_sub_one_sub_id_le hb1'
    have e : (1 - exp (-b)) - b = -(exp (-b) - 1 - (-b)) := by ring
    rw [e, abs_neg]
    refine h.trans ?_
    rw [← sq_abs, abs_neg]
    exact pow_le_pow_left₀ (abs_nonneg _) hb 2
  -- decomposition
  have key : zPR κ β θ y u v - zRP κ θ y v - κ * β * θ * y * u * v =
      y * ((exp (-(κ * (1 - θ) * v)) - 1) * (1 - exp (-b)) + ((1 - exp (-b)) - b) +
        κ * θ * v * ((1 - exp (-β * u)) - β * u)) := by
    rw [delta_eq_exp, hbdef]; ring
  rw [key, abs_mul, show |y| * (8 * A * B * β + 4 * (B * β) ^ 2 + B * β ^ 2) * r ^ 3 =
    |y| * ((8 * A * B * β + 4 * (B * β) ^ 2 + B * β ^ 2) * r ^ 3) by ring]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg y)
  have hT1 : |(exp (-(κ * (1 - θ) * v)) - 1) * (1 - exp (-b))| ≤
      2 * (A * r) * (2 * (2 * B * β * r ^ 2)) := by
    rw [abs_mul]; exact mul_le_mul hX hY (abs_nonneg _) (by positivity)
  have hT3 : |κ * θ * v * ((1 - exp (-β * u)) - β * u)| ≤ B * r * (β * r) ^ 2 := by
    rw [abs_mul, abs_mul]
    exact mul_le_mul (mul_le_mul_of_nonneg_left hv hB0) hW (abs_nonneg _) (by positivity)
  have hr4 : r ^ 4 ≤ r ^ 3 := pow_le_pow_of_le_one hr0 hr (by norm_num)
  calc _ ≤ |(exp (-(κ * (1 - θ) * v)) - 1) * (1 - exp (-b))| + |(1 - exp (-b)) - b| +
        |κ * θ * v * ((1 - exp (-β * u)) - β * u)| := abs_add_three _ _ _
    _ ≤ 2 * (A * r) * (2 * (2 * B * β * r ^ 2)) + (2 * B * β * r ^ 2) ^ 2 + B * r * (β * r) ^ 2 := by
        linarith
    _ = 8 * A * B * β * r ^ 3 + 4 * (B * β) ^ 2 * r ^ 4 + B * β ^ 2 * r ^ 3 := by ring
    _ ≤ 8 * A * B * β * r ^ 3 + 4 * (B * β) ^ 2 * r ^ 3 + B * β ^ 2 * r ^ 3 := by
        have : 0 ≤ 4 * (B * β) ^ 2 := by positivity
        nlinarith
    _ = (8 * A * B * β + 4 * (B * β) ^ 2 + B * β ^ 2) * r ^ 3 := by ring

lemma mul_le_one_of_le_inv' {c r : ℝ} (hc : 0 ≤ c) (hr0 : 0 ≤ r) (h : r ≤ 1 / (c + 1)) :
    c * r ≤ 1 := by
  rw [le_div_iff₀ (by linarith)] at h; nlinarith

/-- the radius of validity used below. -/
noncomputable def δ₀ (κ β θ : ℝ) : ℝ :=
  min 1 (min (1 / (β + 1)) (min (1 / (|κ * (1 - θ)| + 1)) (1 / (2 * |κ * θ| * β + 1))))

/-- the constant used below. -/
noncomputable def C₀ (κ β θ y : ℝ) : ℝ :=
  |y| * (8 * |κ * (1 - θ)| * |κ * θ| * β + 4 * (|κ * θ| * β) ^ 2 + |κ * θ| * β ^ 2)

lemma δ₀_pos (κ β θ : ℝ) (hβ : 0 ≤ β) : 0 < δ₀ κ β θ := by
  unfold δ₀
  have : 0 ≤ 2 * |κ * θ| * β := by positivity
  refine lt_min one_pos (lt_min ?_ (lt_min ?_ ?_)) <;> apply div_pos one_pos <;> positivity

lemma conds_of_le_δ₀ {κ β θ r : ℝ} (hβ : 0 ≤ β) (hr0 : 0 ≤ r) (hr : r ≤ δ₀ κ β θ) :
    r ≤ 1 ∧ β * r ≤ 1 ∧ |κ * (1 - θ)| * r ≤ 1 ∧ 2 * |κ * θ| * β * r ≤ 1 := by
  unfold δ₀ at hr
  simp only [le_min_iff] at hr
  obtain ⟨h1, h2, h3, h4⟩ := hr
  exact ⟨h1, mul_le_one_of_le_inv' hβ hr0 h2, mul_le_one_of_le_inv' (abs_nonneg _) hr0 h3,
    mul_le_one_of_le_inv' (by positivity) hr0 h4⟩

/-- **Prop 5.9, `O(3)` (explicit form).** For `|t_P|, |t_R| ≤ δ₀` (an explicit radius depending
only on `κ, β, θ₀`), `|Δ − κβθ₀ y t_P t_R| ≤ C₀ (|t_P| + |t_R|)³`. -/
theorem delta_second_order_bound (κ β θ y : ℝ) (hβ : 0 ≤ β) (u v : ℝ)
    (hu : |u| ≤ δ₀ κ β θ) (hv : |v| ≤ δ₀ κ β θ) :
    |zPR κ β θ y u v - zRP κ θ y v - κ * β * θ * y * u * v| ≤ C₀ κ β θ y * (|u| + |v|) ^ 3 := by
  set r := max |u| |v|
  have hr0 : 0 ≤ r := (abs_nonneg u).trans (le_max_left _ _)
  obtain ⟨c1, c2, c3, c4⟩ := conds_of_le_δ₀ hβ hr0 (max_le hu hv)
  have h := delta_second_order_local κ β θ y u v r hβ (le_max_left _ _) (le_max_right _ _)
    c1 c2 c3 c4
  refine h.trans ?_
  unfold C₀
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  exact pow_le_pow_left₀ hr0 (max_le (by linarith [abs_nonneg v]) (by linarith [abs_nonneg u])) 3

/-- **Prop 5.9, `O(3)` (asymptotic form).** `Δ − κβθ₀ y t_P t_R = O(‖(t_P, t_R)‖³)` as
`(t_P, t_R) → (0, 0)` (sup norm on `ℝ × ℝ`). -/
theorem delta_isBigO (κ β θ y : ℝ) (hβ : 0 ≤ β) :
    (fun p : ℝ × ℝ => zPR κ β θ y p.1 p.2 - zRP κ θ y p.2 - κ * β * θ * y * p.1 * p.2)
      =O[𝓝 0] (fun p : ℝ × ℝ => ‖p‖ ^ 3) := by
  refine Asymptotics.IsBigO.of_bound (C₀ κ β θ y) ?_
  filter_upwards [Metric.closedBall_mem_nhds (0 : ℝ × ℝ) (δ₀_pos κ β θ hβ)] with p hp
  rw [Metric.mem_closedBall, dist_zero_right] at hp
  have hr0 : 0 ≤ ‖p‖ := norm_nonneg _
  obtain ⟨c1, c2, c3, c4⟩ := conds_of_le_δ₀ hβ hr0 hp
  have hu : |p.1| ≤ ‖p‖ := by rw [← Real.norm_eq_abs]; exact norm_fst_le p
  have hv : |p.2| ≤ ‖p‖ := by rw [← Real.norm_eq_abs]; exact norm_snd_le p
  have h := delta_second_order_local κ β θ y p.1 p.2 ‖p‖ hβ hu hv c1 c2 c3 c4
  have hn : ‖‖p‖ ^ 3‖ = ‖p‖ ^ 3 := by rw [norm_pow, norm_norm]
  rw [hn, Real.norm_eq_abs]
  exact h


/-! ## Prop 5.8: audit additions -/

/-- **Prop 5.8, last clause (face-only Model II).** With `Γ ≡ 0` every state is fixed. -/
theorem modelIIFace_fixed {κ : ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelIIFace κ (fun _ => 0) z)
    (i : Fin 3) : ∀ t, 0 ≤ t → z i t = z i 0 :=
  eq_of_rightDeriv_zero (h.1 i) (fun t ht => by simpa using h.2 i t ht)

/-- Exponential form of Model I: all deficits are multiplied by the same factor
`exp (A t − A 0)` (requires `Γ` continuous on `[0,∞)`). -/
theorem ModelI.exp_form {κ : ℝ} {Γ : ℝ → ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ Γ z)
    (hΓ : ContinuousOn Γ (Ici 0)) :
    ∃ A : ℝ → ℝ, ∀ i t, 0 ≤ t → yOf z i t = yOf z i 0 * exp (A t - A 0) := by
  have hc : ContinuousOn (fun t => κ * Γ t * (2 - (z 0 t + z 1 t + z 2 t))) (Ici 0) :=
    (continuousOn_const.mul hΓ).mul (continuousOn_const.sub (((h.1 0).add (h.1 1)).add (h.1 2)))
  set c' : ℝ → ℝ := fun t =>
    κ * Γ (max t 0) * (2 - (z 0 (max t 0) + z 1 (max t 0) + z 2 (max t 0))) with hc'
  have hc'c : Continuous c' :=
    hc.comp_continuous (continuous_id.max continuous_const) (fun t => le_max_right t 0)
  refine ⟨fun t => -∫ s in (0)..t, c' s, fun i t ht => ?_⟩
  refine linODE_unique (a := fun t => -c' t) (u := yOf z i)
    (fun t => (hc'c.integral_hasStrictDerivAt 0 t).hasDerivAt.neg)
    ((continuousOn_const).sub (h.1 i)) (fun t ht => ?_) t ht
  refine (h.y_deriv i t ht).congr_deriv ?_
  simp only [hc', max_eq_left ht]

/-- **Prop 5.8, Model I, ratios** assuming only `y_j(0) ≠ 0` (and `Γ` continuous on `[0,∞)`):
`y_j` never vanishes and `y_i / y_j` is constant. -/
theorem modelI_ratio_const' {κ : ℝ} {Γ : ℝ → ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ Γ z)
    (hΓ : ContinuousOn Γ (Ici 0)) (i j : Fin 3) (hj : yOf z j 0 ≠ 0) :
    ∀ t, 0 ≤ t → yOf z j t ≠ 0 ∧ yOf z i t / yOf z j t = yOf z i 0 / yOf z j 0 := by
  obtain ⟨A, hA⟩ := h.exp_form hΓ
  intro t ht
  rw [hA i t ht, hA j t ht]
  exact ⟨mul_ne_zero hj (exp_pos _).ne', mul_div_mul_right _ _ (exp_pos _).ne'⟩

/-- **Prop 5.8, Model I, shares** assuming only `Σy(0) ≠ 0` (and `Γ` continuous on `[0,∞)`). -/
theorem modelI_share_const' {κ : ℝ} {Γ : ℝ → ℝ} {z : Fin 3 → ℝ → ℝ} (h : ModelI κ Γ z)
    (hΓ : ContinuousOn Γ (Ici 0)) (i : Fin 3) (hS : ySum z 0 ≠ 0) :
    ∀ t, 0 ≤ t → ySum z t ≠ 0 ∧ yOf z i t / ySum z t = yOf z i 0 / ySum z 0 := by
  obtain ⟨A, hA⟩ := h.exp_form hΓ
  intro t ht
  have e : ySum z t = ySum z 0 * exp (A t - A 0) := by
    simp only [ySum]; rw [hA 0 t ht, hA 1 t ht, hA 2 t ht]; ring
  rw [e, hA i t ht]
  exact ⟨mul_ne_zero hS (exp_pos _).ne', mul_div_mul_right _ _ (exp_pos _).ne'⟩

end Flows

#print axioms Flows.linODE_unique
#print axioms Flows.thetaP_hasDerivAt
#print axioms Flows.yR_hasDerivAt
#print axioms Flows.zR_hasDerivAt
#print axioms Flows.P_unique
#print axioms Flows.R_unique
#print axioms Flows.PR_of_solutions
#print axioms Flows.RP_of_solutions
#print axioms Flows.delta_formula
#print axioms Flows.delta_nonneg
#print axioms Flows.delta_eq_zero_iff
#print axioms Flows.lieBracket_P_R
#print axioms Flows.lieBracket_P_Rfree
#print axioms Flows.modelI_ratio_const
#print axioms Flows.modelI_share_const
#print axioms Flows.modelI_fixed
#print axioms Flows.twoState_fixed
#print axioms Flows.modelII_face_solution
#print axioms Flows.modelII_face_tendsto
#print axioms Flows.delta_eq_exp
#print axioms Flows.delta_second_order_local
#print axioms Flows.delta_second_order_bound
#print axioms Flows.delta_isBigO
#print axioms Flows.modelIIFace_fixed
#print axioms Flows.ModelI.exp_form
#print axioms Flows.modelI_ratio_const'
#print axioms Flows.modelI_share_const'
