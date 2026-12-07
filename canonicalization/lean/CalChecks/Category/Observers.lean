/-
Category edition, gap set G1: general observers, stabilizers, strata, Möbius action,
concurrence extremes, the polar trivialisation, and the scope paragraph.

* G1.1 `cat_obs_frame_exists`, `cat_obs_purity`, `cat_obs_vel_indep`
* G1.2 `cat_born_stab_iff`, `cat_concU_stab`, `cat_born_stab_one_iff`
* G1.3 `cat_SL2_transitive_C2`, `cat_null_ray_transitive`, `cat_cone_congr_iff`,
       `cat_boundary_congr`, `cat_observers_disagree`, `cat_observers_agree_stratum`
* G1.4 `cat_mobius_finite`, `cat_mobius_infinity` (algebraic proof; no citation needed)
* G1.5 `cat_conc_one_iff`, `cat_conc_zero_iff_det`, `cat_det_zero_iff_vecMulVec`,
       `cat_det_zero_iff_rank`, `cat_conc_zero_iff_product`, `cat_rank_one_left_ideal`,
       `cat_rank_one_left_ideal_unique`
* G1.6 `cat_closure_posDef`, `cat_closure_onto_posDef`, `cat_closure_fiber`, `polarHomeomorph`,
       `cat_polar_fst`, `cat_polar_decomp`, `cat_polar_equivariant`, `psqrt_posDef`,
       `psqrt_eq_cfc_sqrt`, `pisqrt_eq_inv_cfc_sqrt`
* G1.7 `cat_vsq_scale`, `cat_vsq_single_channel_bound`, `cat_vsq_single_channel_tendsto`,
       `cat_vsq_not_monotone`, `cat_vsq_real_branch_tendsto`
-/
import Mathlib
import CalChecks.Category.Hyperbolic

open Matrix Complex
open scoped ComplexOrder

namespace CalChecks.Category

open CalChecks

/-! ## Helpers on `SL(2,ℂ)` congruence -/

/-- G1.1 helper: `G⁻¹ G = 1` in `SL(2,ℂ)`, as matrices. -/
theorem sl_inv_mul (G : SL2) : ((G⁻¹ : SL2) : M2) * (G : M2) = 1 := by
  exact congrArg Subtype.val (inv_mul_cancel G)

/-- G1.1 helper: `G G⁻¹ = 1` in `SL(2,ℂ)`, as matrices. -/
theorem sl_mul_inv (G : SL2) : (G : M2) * ((G⁻¹ : SL2) : M2) = 1 := by
  exact congrArg Subtype.val (mul_inv_cancel G)

/-- G1.1 helper: Undo a congruence by the inverse. -/
theorem congr_inv_congr (G : SL2) (X : M2) :
    ((G⁻¹ : SL2) : M2) * ((G : M2) * X * (G : M2)ᴴ) * ((G⁻¹ : SL2) : M2)ᴴ = X := by
  calc _ = (((G⁻¹ : SL2) : M2) * (G : M2)) * X * (((G⁻¹ : SL2) : M2) * (G : M2))ᴴ := by
        simp only [conjTranspose_mul, Matrix.mul_assoc]
    _ = X := by rw [sl_inv_mul]; simp

/-- G1.1 helper: Redo a congruence after the inverse. -/
theorem congr_congr_inv (G : SL2) (X : M2) :
    (G : M2) * (((G⁻¹ : SL2) : M2) * X * ((G⁻¹ : SL2) : M2)ᴴ) * (G : M2)ᴴ = X := by
  calc _ = ((G : M2) * ((G⁻¹ : SL2) : M2)) * X * ((G : M2) * ((G⁻¹ : SL2) : M2))ᴴ := by
        simp only [conjTranspose_mul, Matrix.mul_assoc]
    _ = X := by rw [sl_mul_inv]; simp

/-- G1.1 helper: The Klein normalisation commutes with `SL(2,ℂ)` congruence. -/
theorem klein_congr (G : SL2) (X : M2) :
    klein ((G : M2) * X * (G : M2)ᴴ) = (G : M2) * klein X * (G : M2)ᴴ := by
  rw [klein, klein, det_congruence_SL _ _ G.det_coe, Matrix.mul_smul, Matrix.smul_mul]

/-- G1.1 helper: A cone point is `√det X` times its Klein point. -/
theorem cone_eq_smul_klein {X : M2} (hX : X ∈ Cone) :
    X = ((Real.sqrt X.det.re : ℝ) : ℂ) • klein X := by
  have hs : (Real.sqrt X.det.re : ℂ) ≠ 0 := by
    exact_mod_cast (Real.sqrt_pos.mpr hX.2.1).ne'
  rw [klein, smul_smul]
  push_cast
  rw [mul_inv_cancel₀ hs, one_smul]

/-- G1.3 helper: The open cone is preserved by `SL(2,ℂ)` congruence. -/
theorem cone_congr (G : SL2) {X : M2} (hX : X ∈ Cone) : (G : M2) * X * (G : M2)ᴴ ∈ Cone := by
  refine ⟨congruence_herm _ _ hX.1, ?_, ?_⟩
  · rw [det_congruence_SL _ _ G.det_coe]; exact hX.2.1
  · have hk := congr_mem_H3 G (cat_klein_mem X hX)
    have hs : 0 < Real.sqrt X.det.re := Real.sqrt_pos.mpr hX.2.1
    rw [cone_eq_smul_klein hX, Matrix.mul_smul, Matrix.smul_mul, trace_smul, smul_eq_mul,
      Complex.re_ofReal_mul]
    exact mul_pos hs hk.2.2

/-! ## G1.1 Purity relative to a general observer -/

/-- G1.1 Every observer `u ∈ H³` is `G G†` for some `G ∈ SL(2,ℂ)` (transitivity), and for every
Hermitian state `X` the pulled-back state `G⁻¹ X G⁻†` has Minkowski coordinates. -/
theorem cat_obs_frame_exists {u : M2} (hu : u ∈ H3) (X : M2) (hX : Xᴴ = X) :
    ∃ G : SL2, (G : M2) * (G : M2)ᴴ = u ∧ ∃ t x y z : ℝ,
      herm t x y z = ((G⁻¹ : SL2) : M2) * X * ((G⁻¹ : SL2) : M2)ᴴ := by
  obtain ⟨G, hG⟩ := H3_eq_mul_conjTranspose hu
  exact ⟨G, hG.symm, exists_herm _ (congruence_herm _ _ hX)⟩

/-- G1.1 Purity relative to an arbitrary observer `u ∈ H³`. Write `u = G G†` (`G ∈ SL(2,ℂ)`) and
let `Y = G⁻¹ X G⁻† = t + x·σ` be the state in `u`'s rest frame, with velocity `v = |x|/t` and
normalised state `ϱ̂ = Y / tr Y`. Then for the state's point `[X]` (`X` in the open cone):
`cosh d([X],u) = ⟨X̂,u⟩ = γ = 1/√(1-v²)`, `v = tanh d([X],u)`, `1 - tr ϱ̂² = ½ sech² d([X],u)`. -/
theorem cat_obs_purity {u X : M2} (hu : u ∈ H3) (hX : X ∈ Cone) (G : SL2)
    (hG : (G : M2) * (G : M2)ᴴ = u) (t x y z : ℝ)
    (hY : herm t x y z = ((G⁻¹ : SL2) : M2) * X * ((G⁻¹ : SL2) : M2)ᴴ) :
    Real.cosh (dH (klein X) u) = mink (klein X) u ∧
      mink (klein X) u = 1 / Real.sqrt (1 - velCoord t x y z ^ 2) ∧
      velCoord t x y z = Real.tanh (dH (klein X) u) ∧
      1 - (rhohat (herm t x y z) * rhohat (herm t x y z)).trace
        = ((1 / 2 * (1 / Real.cosh (dH (klein X) u)) ^ 2 : ℝ) : ℂ) := by
  have hXY : X = (G : M2) * herm t x y z * (G : M2)ᴴ := by rw [hY, congr_congr_inv]
  have hu1 : u = (G : M2) * 1 * (G : M2)ᴴ := by rw [Matrix.mul_one, hG]
  have hYc : herm t x y z ∈ Cone := by rw [hY]; exact cone_congr _ hX
  have hD : 0 < t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 := by
    have := hYc.2.1; rwa [det_herm, Complex.ofReal_re] at this
  have ht : 0 < t := by
    have := hYc.2.2; rw [trace_herm, Complex.ofReal_re] at this; linarith
  have hd : dH (klein X) u = dH (klein (herm t x y z)) 1 := by
    rw [hXY, klein_congr, hu1, cat_dH_invariant]
  have hm : mink (klein X) u = mink (klein (herm t x y z)) 1 := by
    rw [hXY, klein_congr, hu1, cat_mink_invariant]
  refine ⟨cat_cosh_dH (cat_klein_mem X hX) hu, ?_, ?_, ?_⟩
  · rw [hm]; exact cat_purity_gamma t x y z ht hD
  · rw [hd]; exact cat_purity_tanh t x y z ht hD
  · rw [hd]; exact cat_purity_sech t x y z ht hD

/-- G1.1 The relative velocity does not depend on the choice of frame `G` with `G G† = u`
(two frames differ by `SU(2)`): it is `tanh d([X],u)`. -/
theorem cat_obs_vel_indep {u X : M2} (hu : u ∈ H3) (hX : X ∈ Cone) (G G' : SL2)
    (hG : (G : M2) * (G : M2)ᴴ = u) (hG' : (G' : M2) * (G' : M2)ᴴ = u) (t x y z t' x' y' z' : ℝ)
    (hY : herm t x y z = ((G⁻¹ : SL2) : M2) * X * ((G⁻¹ : SL2) : M2)ᴴ)
    (hY' : herm t' x' y' z' = ((G'⁻¹ : SL2) : M2) * X * ((G'⁻¹ : SL2) : M2)ᴴ) :
    velCoord t x y z = velCoord t' x' y' z' := by
  rw [(cat_obs_purity hu hX G hG t x y z hY).2.2.1,
    (cat_obs_purity hu hX G' hG' t' x' y' z' hY').2.2.1]

/-! ## G1.2 Stabilizers -/

/-- G1.2 helper: the Minkowski form is additive (subtractive) in the second slot. -/
theorem mink_sub_right (X A B : M2) : mink X (A - B) = mink X A - mink X B := by
  have := mink_add_right X B (A - B)
  rw [add_sub_cancel] at this
  linarith

/-- G1.2 For `G ∈ SL(2,ℂ)` and an observer `u ∈ H³`: the Born readout `⟨-,u⟩` is invariant under
`X ↦ G X G†` on all Hermitian states iff `G` fixes `u` (`G ∈ Stab(u)`). -/
theorem cat_born_stab_iff (G : SL2) {u : M2} (hu : u ∈ H3) :
    (∀ X : M2, Xᴴ = X → born u ((G : M2) * X * (G : M2)ᴴ) = born u X) ↔
      (G : M2) * u * (G : M2)ᴴ = u := by
  constructor
  · intro h
    set w := ((G⁻¹ : SL2) : M2) * u * ((G⁻¹ : SL2) : M2)ᴴ with hw
    have hGw : (G : M2) * w * (G : M2)ᴴ = u := congr_congr_inv G u
    have h' : ∀ X : M2, Xᴴ = X → mink X w = mink X u := by
      intro X hX
      have := h X hX
      rw [born, born, ← hGw, cat_mink_invariant, hGw] at this
      exact this
    have hwH : wᴴ = w := congruence_herm _ _ hu.1
    have hD : (w - u)ᴴ = w - u := by rw [conjTranspose_sub, hwH, hu.1]
    have hwu : w - u = 0 := cat_mink_nondegenerate (w - u) hD (fun Y hY => by
      rw [cat_mink_symm, mink_sub_right, h' Y hY, sub_self])
    have : w = u := sub_eq_zero.mp hwu
    rw [this] at hGw
    exact hGw
  · intro h X _
    rw [born, born, ← cat_mink_invariant G X u, h]

/-- G1.2 Stabilizer elements preserve the concurrence relative to `u`:
`G u G† = u ⇒ C_u(G X G†) = C_u(X)`. -/
theorem cat_concU_stab (G : SL2) (u X : M2) (h : (G : M2) * u * (G : M2)ᴴ = u) :
    concU u ((G : M2) * X * (G : M2)ᴴ) = concU u X := by
  conv_lhs => rw [← h]
  exact cat_concU_natural G u X

/-- G1.2 At `u = 1`: Born is invariant under `G` iff `G ∈ SU(2)` (re-uses `cat_H3_stabilizer`). -/
theorem cat_born_stab_one_iff (G : SL2) :
    (∀ X : M2, Xᴴ = X → born 1 ((G : M2) * X * (G : M2)ᴴ) = born 1 X) ↔
      (G : M2) ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ := by
  rw [cat_born_stab_iff G one_mem_H3, ← cat_H3_stabilizer, MulAction.mem_stabilizer_iff,
    Subtype.ext_iff, smul_H3_val]
  rfl

/-! ## G1.3 Strata and transitivity on the boundary -/

/-- G1.3 helper: Every nonzero `v ∈ ℂ²` is `K e₀` for some `K ∈ SL(2,ℂ)`. -/
theorem exists_SL2_mulVec_e0 (v : Fin 2 → ℂ) (hv : v ≠ 0) :
    ∃ K : SL2, (K : M2) *ᵥ ![1, 0] = v := by
  by_cases h0 : v 0 = 0
  · have h1 : v 1 ≠ 0 := by
      intro h1; apply hv; funext i; fin_cases i <;> simp [h0, h1]
    refine ⟨⟨!![0, -(v 1)⁻¹; v 1, 0], by simp [det_fin_two_of, h1]⟩, ?_⟩
    funext i; fin_cases i <;> simp [h0]
  · refine ⟨⟨!![v 0, 0; v 1, (v 0)⁻¹], by simp [det_fin_two_of, h0]⟩, ?_⟩
    funext i; fin_cases i <;> simp

/-- G1.3 `SL(2,ℂ)` acts transitively on `ℂ² ∖ 0`: for nonzero `v, w` some `G` has `G v = w`
(in particular `G v ∝ w`, so `S` is transitive on `CP¹`). -/
theorem cat_SL2_transitive_C2 (v w : Fin 2 → ℂ) (hv : v ≠ 0) (hw : w ≠ 0) :
    ∃ G : SL2, (G : M2) *ᵥ v = w := by
  obtain ⟨K, hK⟩ := exists_SL2_mulVec_e0 v hv
  obtain ⟨L, hL⟩ := exists_SL2_mulVec_e0 w hw
  refine ⟨L * K⁻¹, ?_⟩
  have h1 : ((K⁻¹ : SL2) : M2) *ᵥ v = ![1, 0] := by
    rw [← hK, mulVec_mulVec, sl_inv_mul, one_mulVec]
  change ((L : M2) * ((K⁻¹ : SL2) : M2)) *ᵥ v = w
  rw [← mulVec_mulVec, h1, hL]

/-- G1.3/G1.4 helper: The congruence of a null ray is the null ray of the transformed vector. -/
theorem congr_vecMulVec (G : M2) (v : Fin 2 → ℂ) :
    G * vecMulVec v (star v) * Gᴴ = vecMulVec (G *ᵥ v) (star (G *ᵥ v)) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [vecMulVec_apply, Fin.sum_univ_two, mul_apply, conjTranspose_apply] <;>
    ring

/-- G1.3 `S` is transitive on the boundary: any two null rays (nonzero positive semidefinite
`X, Y` with `det = 0`) are related by an `SL(2,ℂ)` congruence, `G X G† = Y`. -/
theorem cat_null_ray_transitive (X Y : M2) (hX : X.PosSemidef ∧ X ≠ 0 ∧ X.det = 0)
    (hY : Y.PosSemidef ∧ Y ≠ 0 ∧ Y.det = 0) :
    ∃ G : SL2, (G : M2) * X * (G : M2)ᴴ = Y := by
  obtain ⟨v, hv, rfl⟩ := (cat_null_ray X).mp hX
  obtain ⟨w, hw, rfl⟩ := (cat_null_ray Y).mp hY
  obtain ⟨G, hG⟩ := cat_SL2_transitive_C2 v w hv hw
  exact ⟨G, by rw [congr_vecMulVec, hG]⟩

/-- G1.3 The interior stratum (open future cone) is `S`-invariant: `X ∈ Cone ↔ G X G† ∈ Cone`. -/
theorem cat_cone_congr_iff (G : SL2) (X : M2) : (G : M2) * X * (G : M2)ᴴ ∈ Cone ↔ X ∈ Cone := by
  refine ⟨fun h => ?_, cone_congr G⟩
  have := cone_congr G⁻¹ h
  rwa [congr_inv_congr] at this

/-- G1.3 The boundary stratum (nonzero PSD with `det = 0`, the null rays) is `S`-invariant. -/
theorem cat_boundary_congr (G : SL2) (X : M2) :
    ((G : M2) * X * (G : M2)ᴴ).PosSemidef ∧ (G : M2) * X * (G : M2)ᴴ ≠ 0 ∧
        ((G : M2) * X * (G : M2)ᴴ).det = 0 ↔
      X.PosSemidef ∧ X ≠ 0 ∧ X.det = 0 := by
  have fwd : ∀ (H : SL2) (Y : M2), Y.PosSemidef ∧ Y ≠ 0 ∧ Y.det = 0 →
      ((H : M2) * Y * (H : M2)ᴴ).PosSemidef ∧ (H : M2) * Y * (H : M2)ᴴ ≠ 0 ∧
        ((H : M2) * Y * (H : M2)ᴴ).det = 0 := by
    intro H Y ⟨hP, hne, hd⟩
    refine ⟨hP.mul_mul_conjTranspose_same _, fun h0 => hne ?_, by
      rw [det_congruence_SL _ _ H.det_coe, hd]⟩
    have := congr_inv_congr H Y
    rw [h0] at this
    simpa using this.symm
  refine ⟨fun h => ?_, fwd G X⟩
  have := fwd G⁻¹ _ h
  rwa [congr_inv_congr] at this

/-- G1.3 Two observers can disagree on `d` for the same state: for `X = 1`, the observers
`u = 1` and `u' = B₁ B₁†` (a boost of rapidity `1`) read `d([X],u) = 0` and `d([X],u') = 1`. -/
theorem cat_observers_disagree :
    (1 : M2) ∈ Cone ∧ boost 1 * (boost 1)ᴴ ∈ H3 ∧ boost 1 * (boost 1)ᴴ ≠ 1 ∧
      dH (klein 1) 1 = 0 ∧ dH (klein 1) (boost 1 * (boost 1)ᴴ) = 1 := by
  have hk : klein (1 : M2) = 1 := (cat_klein_H3 1 one_mem_H3).2
  have h0 : dH (klein 1) 1 = 0 := by
    rw [hk]; exact (cat_dH_eq_zero_iff one_mem_H3 one_mem_H3).mpr rfl
  have h1 : dH (klein 1) (boost 1 * (boost 1)ᴴ) = 1 := by
    rw [hk, cat_boost_distance]; simp
  refine ⟨(cat_klein_H3 1 one_mem_H3).1,
    mul_conjTranspose_mem_H3 _ (cat_boost_adds_rapidity 0 0 1).1, fun h => ?_, h0, h1⟩
  rw [h, h0] at h1
  exact zero_ne_one h1

/-- G1.3 …while every observer agrees on the stratum: for every `u ∈ H³`, `C_u X > 0` on the
interior (open cone) and `C_u X = 0` on the boundary (`det X = 0`). -/
theorem cat_observers_agree_stratum {u : M2} (hu : u ∈ H3) (X : M2) :
    (X ∈ Cone → 0 < concU u X) ∧ (X.det = 0 → concU u X = 0) := by
  refine ⟨fun hX => ?_, fun hd => ?_⟩
  · rw [cat_concU_sech hu hX]
    exact one_div_pos.mpr (Real.cosh_pos _)
  · simp [concU, hd]

/-! ## G1.4 The Möbius action on the celestial sphere -/

/-- G1.4 (finite points) For `G = [[a,b],[c,d]] ∈ SL(2,ℂ)` and `v = (z,1)` with `cz+d ≠ 0`:
`G [v v†] G† = |cz+d|² [w w†]` with `w = ((az+b)/(cz+d), 1)`, `|cz+d|² > 0`: the null ray of `z`
goes to the null ray of the Möbius image `(az+b)/(cz+d)`. (The identity holds for every
matrix `[[a,b],[c,d]]`; `det = 1` is only needed at the point at infinity.) -/
theorem cat_mobius_finite (a b c d z : ℂ) (hz : c * z + d ≠ 0) :
    0 < normSq (c * z + d) ∧
    !![a, b; c, d] * vecMulVec ![z, 1] (star ![z, 1]) * (!![a, b; c, d])ᴴ
      = ((normSq (c * z + d) : ℝ) : ℂ) •
          vecMulVec ![(a * z + b) / (c * z + d), 1] (star ![(a * z + b) / (c * z + d), 1]) := by
  refine ⟨normSq_pos.mpr hz, ?_⟩
  rw [congr_vecMulVec]
  have hv : !![a, b; c, d] *ᵥ ![z, 1] = (c * z + d) • ![(a * z + b) / (c * z + d), 1] := by
    have hz' : z * c + d ≠ 0 := by rwa [mul_comm]
    funext i; fin_cases i
    · simp [mulVec, dotProduct, Fin.sum_univ_two]; field_simp
    · simp [mulVec, dotProduct, Fin.sum_univ_two]
  rw [hv]
  ext i j
  simp only [vecMulVec_apply, Pi.star_apply, Pi.smul_apply, smul_eq_mul, star_mul',
    Matrix.smul_apply]
  rw [Complex.normSq_eq_conj_mul_self]
  simp only [RCLike.star_def]
  ring

/-- G1.4 (the point at infinity) If `cz + d = 0` the image ray is that of `e₀ = (1,0)`
(`z ↦ ∞`): `G [v v†] G† = |az+b|² [e₀ e₀†]` with `az+b ≠ 0`. -/
theorem cat_mobius_infinity (a b c d z : ℂ) (hdet : a * d - b * c = 1) (hz : c * z + d = 0) :
    a * z + b ≠ 0 ∧
    !![a, b; c, d] * vecMulVec ![z, 1] (star ![z, 1]) * (!![a, b; c, d])ᴴ
      = ((normSq (a * z + b) : ℝ) : ℂ) • vecMulVec ![1, 0] (star ![1, 0]) := by
  have hne : a * z + b ≠ 0 := by
    intro h
    have : a * (c * z + d) - c * (a * z + b) = 1 := by rw [← hdet]; ring
    rw [hz, h] at this; simp at this
  refine ⟨hne, ?_⟩
  rw [congr_vecMulVec]
  have hv : !![a, b; c, d] *ᵥ ![z, 1] = (a * z + b) • ![1, 0] := by
    funext i; fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two, hz]
  rw [hv]
  ext i j
  simp only [vecMulVec_apply, Pi.star_apply, Pi.smul_apply, smul_eq_mul, star_mul',
    Matrix.smul_apply]
  rw [Complex.normSq_eq_conj_mul_self]
  simp only [RCLike.star_def]
  ring

/-! ## G1.5 Concurrence extremes -/

/-- G1.5 helper: `Re tr(J J†) = 0` forces `J = 0`. -/
theorem eq_zero_of_trace_re (J : M2) (h : (J * Jᴴ).trace.re = 0) : J = 0 := by
  rw [trace_mul_conjTranspose_re] at h
  have h0 := normSq_nonneg (J 0 0)
  have h1 := normSq_nonneg (J 0 1)
  have h2 := normSq_nonneg (J 1 0)
  have h3 := normSq_nonneg (J 1 1)
  have e0 : J 0 0 = 0 := normSq_eq_zero.mp (by linarith)
  have e1 : J 0 1 = 0 := normSq_eq_zero.mp (by linarith)
  have e2 : J 1 0 = 0 := normSq_eq_zero.mp (by linarith)
  have e3 : J 1 1 = 0 := normSq_eq_zero.mp (by linarith)
  ext i j; fin_cases i <;> fin_cases j <;> simp [e0, e1, e2, e3]

/-- G1.5 helper: `Re tr(J J†) > 0` for `J ≠ 0`. -/
theorem trace_re_pos (J : M2) (hJ : J ≠ 0) : 0 < (J * Jᴴ).trace.re := by
  have : 0 ≤ (J * Jᴴ).trace.re := by
    rw [trace_mul_conjTranspose_re]
    have := normSq_nonneg (J 0 0); have := normSq_nonneg (J 0 1)
    have := normSq_nonneg (J 1 0); have := normSq_nonneg (J 1 1)
    linarith
  rcases this.lt_or_eq with h | h
  · exact h
  · exact absurd (eq_zero_of_trace_re J h.symm) hJ

/-- G1.5 `C(J) = 1 ↔ J ∈ ℂ^× · U(2)` (for `J ≠ 0`): maximal concurrence exactly for nonzero
multiples of unitaries. -/
theorem cat_conc_one_iff (J : M2) (hJ : J ≠ 0) :
    Edge.conc J = 1 ↔
      ∃ c : ℂ, c ≠ 0 ∧ ∃ U ∈ Matrix.unitaryGroup (Fin 2) ℂ, J = c • U := by
  have hHerm : (J * Jᴴ)ᴴ = J * Jᴴ := by simp [conjTranspose_mul]
  obtain ⟨t, x, y, z, hQ⟩ := exists_herm _ hHerm
  obtain ⟨-, htr⟩ := Edge.closure_data J t x y z hQ.symm
  have ht : 0 < t := by have := trace_re_pos J hJ; linarith
  constructor
  · intro h1
    have hsq := Edge.conc_sq J t x y z ht.ne' hQ.symm
    rw [h1] at hsq
    have h0 : (x ^ 2 + y ^ 2 + z ^ 2) / t ^ 2 = 0 := by linarith
    rw [div_eq_zero_iff] at h0
    have hxyz : x ^ 2 + y ^ 2 + z ^ 2 = 0 := h0.resolve_right (pow_pos ht 2).ne'
    have hx : x = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hy : y = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hz : z = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    subst hx hy hz
    have hJJ : J * Jᴴ = (t : ℂ) • 1 := by rw [← hQ]; simp [herm]
    set s := Real.sqrt t
    have hs : 0 < s := Real.sqrt_pos.mpr ht
    have hsC : (s : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
    have hss : (s : ℂ) * s = t := by rw [← Complex.ofReal_mul, Real.mul_self_sqrt ht.le]
    refine ⟨s, hsC, ((s : ℂ)⁻¹) • J, ?_, ?_⟩
    · rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose, conjTranspose_smul,
        Matrix.smul_mul, Matrix.mul_smul, hJJ, smul_smul, smul_smul]
      have : star (s : ℂ)⁻¹ = (s : ℂ)⁻¹ := by simp
      rw [this, ← hss]
      field_simp
      simp
    · rw [smul_smul, mul_inv_cancel₀ hsC, one_smul]
  · rintro ⟨c, hc, U, hU, rfl⟩
    rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose] at hU
    have hJJ : (c • U) * (c • U)ᴴ = ((normSq c : ℝ) : ℂ) • 1 := by
      rw [conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, hU, smul_smul,
        Complex.normSq_eq_conj_mul_self]
      simp [mul_comm]
    have hn : 0 < normSq c := normSq_pos.mpr hc
    have hdet := Edge.det_closure (c • U)
    rw [hJJ] at hdet
    rw [det_smul, det_one, mul_one, Fintype.card_fin] at hdet
    have hdet' : ‖(c • U).det‖ ^ 2 = normSq c ^ 2 := by exact_mod_cast hdet.symm
    have hnorm : ‖(c • U).det‖ = normSq c := by
      have := (pow_left_inj₀ (norm_nonneg _) hn.le (by norm_num : (2 : ℕ) ≠ 0)).mp hdet'
      exact this
    have htr' : ((c • U) * (c • U)ᴴ).trace.re = 2 * normSq c := by
      rw [hJJ]; simp; ring
    unfold Edge.conc
    rw [hnorm, htr']
    field_simp

/-- G1.5 `C(J) = 0 ↔ det J = 0` (for every `J`; at `J = 0` both sides hold). -/
theorem cat_conc_zero_iff_det (J : M2) : Edge.conc J = 0 ↔ J.det = 0 := by
  unfold Edge.conc
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · have : ‖J.det‖ = 0 := by linarith
      exact norm_eq_zero.mp this
    · rw [eq_zero_of_trace_re J h]; simp
  · intro h; left; simp [h]

/-- G1.5 `det J = 0 ↔ J = a bᵀ` (rank one or zero). -/
theorem cat_det_zero_iff_vecMulVec (J : M2) :
    J.det = 0 ↔ ∃ a b : Fin 2 → ℂ, J = vecMulVec a b := by
  constructor
  · intro h
    rw [det_fin_two] at h
    by_cases h00 : J 0 0 = 0
    · by_cases h01 : J 0 1 = 0
      · refine ⟨![0, 1], ![J 1 0, J 1 1], ?_⟩
        ext i j; fin_cases i <;> fin_cases j <;> simp [vecMulVec_apply, h00, h01]
      · have h10 : J 1 0 = 0 := by
          rw [h00, zero_mul, zero_sub, neg_eq_zero] at h
          exact (mul_eq_zero.mp h).resolve_left h01
        refine ⟨![J 0 1, J 1 1], ![0, 1], ?_⟩
        ext i j; fin_cases i <;> fin_cases j <;> simp [vecMulVec_apply, h00, h10]
    · refine ⟨![1, J 1 0 / J 0 0], ![J 0 0, J 0 1], ?_⟩
      ext i j; fin_cases i <;> fin_cases j <;> simp [vecMulVec_apply] <;> field_simp
      linear_combination h
  · rintro ⟨a, b, rfl⟩
    simp [det_fin_two, vecMulVec_apply]; ring

/-- G1.5 `det J = 0 ↔ rank J ≤ 1`. -/
theorem cat_det_zero_iff_rank (J : M2) : J.det = 0 ↔ J.rank ≤ 1 := by
  constructor
  · intro h
    obtain ⟨a, b, rfl⟩ := (cat_det_zero_iff_vecMulVec J).mp h
    exact rank_vecMulVec_le a b
  · intro h
    by_contra hd
    have hU : IsUnit J := (isUnit_iff_isUnit_det J).mpr (isUnit_iff_ne_zero.mpr hd)
    have := rank_of_isUnit J hU
    simp at this
    omega

/-- G1.5 helper: The vectorisation `|J⟩⟩ = Σ J_ij |i⟩|j⟩ ∈ ℂ² ⊗ ℂ²`, as a function on `Fin 2 × Fin 2`. -/
def vecz (J : M2) : Fin 2 × Fin 2 → ℂ := fun p => J p.1 p.2

/-- G1.5 helper: A two-qubit vector is a product state if it is `a ⊗ b`. -/
def IsProductState (ψ : Fin 2 × Fin 2 → ℂ) : Prop :=
  ∃ a b : Fin 2 → ℂ, ∀ i j, ψ (i, j) = a i * b j

/-- G1.5 `C(J) = 0 ↔ rank J ≤ 1 ↔ |J⟩⟩` is a product state. -/
theorem cat_conc_zero_iff_product (J : M2) :
    (Edge.conc J = 0 ↔ J.rank ≤ 1) ∧ (Edge.conc J = 0 ↔ IsProductState (vecz J)) := by
  refine ⟨by rw [cat_conc_zero_iff_det, cat_det_zero_iff_rank], ?_⟩
  rw [cat_conc_zero_iff_det, cat_det_zero_iff_vecMulVec]
  constructor
  · rintro ⟨a, b, rfl⟩; exact ⟨a, b, fun i j => by simp [vecz, vecMulVec_apply]⟩
  · rintro ⟨a, b, h⟩
    exact ⟨a, b, by ext i j; simpa [vecz, vecMulVec_apply] using h i j⟩

/-- G1.5 A nonzero singular `J` lies in a single minimal left ideal `M₂·P`: there is a rank-one
orthogonal projector `P` (`P = P† = P²`, `tr P = 1`, `det P = 0`) with `J = J P`. -/
theorem cat_rank_one_left_ideal (J : M2) (hJ : J ≠ 0) (hd : J.det = 0) :
    ∃ P : M2, Pᴴ = P ∧ P * P = P ∧ P.trace = 1 ∧ P.det = 0 ∧ J = J * P := by
  obtain ⟨a, b, rfl⟩ := (cat_det_zero_iff_vecMulVec J).mp hd
  have hb : b ≠ 0 := by rintro rfl; apply hJ; ext i j; simp [vecMulVec_apply]
  set n : ℂ := b ⬝ᵥ star b with hn
  have hn0 : n ≠ 0 := fun h => hb (dotProduct_self_star_eq_zero.mp h)
  have hstar : star n⁻¹ = n⁻¹ := by
    rw [star_inv₀, hn]; congr 1
    simp [dotProduct, Fin.sum_univ_two, mul_comm]
  have hVV : vecMulVec (star b) b * vecMulVec (star b) b = n • vecMulVec (star b) b := by
    rw [vecMulVec_mul_vecMulVec, vecMulVec_smul]
  refine ⟨n⁻¹ • vecMulVec (star b) b, ?_, ?_, ?_, ?_, ?_⟩
  · rw [conjTranspose_smul, conjTranspose_vecMulVec, star_star, hstar]
  · rw [Matrix.smul_mul, Matrix.mul_smul, hVV, smul_smul, smul_smul]
    congr 1; field_simp
  · rw [trace_smul, trace_vecMulVec, smul_eq_mul]
    have : b ⬝ᵥ star b = star b ⬝ᵥ b := dotProduct_comm _ _
    rw [← this, ← hn, inv_mul_cancel₀ hn0]
  · rw [det_smul, det_fin_two]; simp only [vecMulVec_apply]; ring
  · rw [Matrix.mul_smul, vecMulVec_mul_vecMulVec, vecMulVec_smul, ← hn, smul_smul,
      inv_mul_cancel₀ hn0, one_smul]

/-- G1.5 helper: A traceless Hermitian `2×2` matrix with `det = 0` vanishes. -/
theorem traceless_herm_det_zero (D : M2) (hD : Dᴴ = D) (htr : D.trace = 0) (hd : D.det = 0) :
    D = 0 := by
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm D hD
  rw [trace_herm] at htr
  rw [det_herm] at hd
  have ht : t = 0 := by have := congrArg Complex.re htr; simp at this; linarith
  have hd' : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 0 := by exact_mod_cast hd
  subst ht
  have hx : x = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
  have hy : y = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
  have hz : z = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
  subst hx hy hz
  simp [herm]

/-- G1.5 The minimal left ideal containing a nonzero `J` is unique: two Hermitian trace-one
matrices `P, Q` (in particular two rank-one projectors) with `J = J P` and `J = J Q` coincide. -/
theorem cat_rank_one_left_ideal_unique (J P Q : M2) (hJ : J ≠ 0) (hP : Pᴴ = P) (hQ : Qᴴ = Q)
    (hPt : P.trace = 1) (hQt : Q.trace = 1) (hJP : J = J * P) (hJQ : J = J * Q) : P = Q := by
  obtain ⟨i, hi⟩ : ∃ i, J i ≠ 0 := by
    by_contra h; push Not at h; exact hJ (by ext i j; simp [h i])
  set D := P - Q
  have hJD : J * D = 0 := by
    simp only [D, Matrix.mul_sub, ← hJP, ← hJQ, sub_self]
  have hrow : J i ᵥ* D = 0 := by
    funext j
    have := congrFun (congrFun hJD i) j
    simpa [vecMul, dotProduct, mul_apply] using this
  have hDH : Dᴴ = D := by simp only [D, conjTranspose_sub, hP, hQ]
  have hker : D *ᵥ star (J i) = 0 := by
    have := congrArg star hrow
    rwa [star_vecMul, hDH, star_zero] at this
  have hdet : D.det = 0 :=
    exists_mulVec_eq_zero_iff.mp ⟨star (J i), by simpa using hi, hker⟩
  have htr : D.trace = 0 := by simp only [D, trace_sub, hPt, hQt, sub_self]
  exact sub_eq_zero.mp (traceless_herm_det_zero D hDH htr hdet)

/-! ## G1.7 The scope paragraph -/

/-- G1.7 Scaling every channel by one nonzero complex factor leaves `v²` unchanged. -/
theorem cat_vsq_scale (c : ℂ) (hc : c ≠ 0) (Z : Fin 4 → ℂ) :
    vsq (fun a => c * Z a) = vsq Z := by
  unfold vsq
  have hsum : (c * Z 0) ^ 2 + (c * Z 1) ^ 2 + (c * Z 2) ^ 2 + (c * Z 3) ^ 2
      = c ^ 2 * (Z 0 ^ 2 + Z 1 ^ 2 + Z 2 ^ 2 + Z 3 ^ 2) := by ring
  have hk : normSq c ≠ 0 := (normSq_pos.mpr hc).ne'
  simp only [hsum, normSq_mul, map_pow]
  congr 1
  rw [show (normSq c * normSq (Z 0) + normSq c * normSq (Z 1) + normSq c * normSq (Z 2)
      + normSq c * normSq (Z 3)) ^ 2 = normSq c ^ 2 * (normSq (Z 0) + normSq (Z 1)
      + normSq (Z 2) + normSq (Z 3)) ^ 2 by ring]
  exact mul_div_mul_left _ _ (pow_ne_zero 2 hk)

/-- G1.7 helper: `Im(z w̄)² ≤ |z|²|w|²`. -/
theorem im_mul_conj_sq_le (z w : ℂ) :
    (z * (starRingEnd ℂ) w).im ^ 2 ≤ normSq z * normSq w := by
  have h := normSq_apply (z * (starRingEnd ℂ) w)
  rw [normSq_mul, normSq_conj] at h
  nlinarith [mul_self_nonneg (z * (starRingEnd ℂ) w).re]

/-- G1.7 helper: The single-channel family `Z_ε = (1, εW₁, εW₂, εW₃)`. -/
noncomputable def singleZ (W : Fin 4 → ℂ) (ε : ℝ) : Fin 4 → ℂ :=
  ![1, (ε : ℂ) * W 1, (ε : ℂ) * W 2, (ε : ℂ) * W 3]

/-- G1.7 A single dominant channel: for `Z_ε = (1, εW₁, εW₂, εW₃)` and `|ε| ≤ 1`,
`0 ≤ v² ≤ K ε²` with `K = 4(Σ|W_b|² + Σ_{b<c}|W_b|²|W_c|²)`. -/
theorem cat_vsq_single_channel_bound (W : Fin 4 → ℂ) (ε : ℝ) (hε : |ε| ≤ 1) :
    0 ≤ vsq (singleZ W ε) ∧
    vsq (singleZ W ε) ≤ 4 * (normSq (W 1) + normSq (W 2) + normSq (W 3)
        + normSq (W 1) * normSq (W 2) + normSq (W 1) * normSq (W 3)
        + normSq (W 2) * normSq (W 3)) * ε ^ 2 := by
  set Z := singleZ W ε
  have z0 : Z 0 = 1 := rfl
  have z1 : Z 1 = (ε : ℂ) * W 1 := rfl
  have z2 : Z 2 = (ε : ℂ) * W 2 := rfl
  have z3 : Z 3 = (ε : ℂ) * W 3 := rfl
  have n0 : normSq (Z 0) = 1 := by rw [z0, normSq_one]
  have nε : normSq (ε : ℂ) = ε ^ 2 := by rw [normSq_ofReal]; ring
  have n1 : normSq (Z 1) = ε ^ 2 * normSq (W 1) := by rw [z1, normSq_mul, nε]
  have n2 : normSq (Z 2) = ε ^ 2 * normSq (W 2) := by rw [z2, normSq_mul, nε]
  have n3 : normSq (Z 3) = ε ^ 2 * normSq (W 3) := by rw [z3, normSq_mul, nε]
  have w1 := normSq_nonneg (W 1)
  have w2 := normSq_nonneg (W 2)
  have w3 := normSq_nonneg (W 3)
  have hε2 : ε ^ 2 ≤ 1 := by
    have := abs_le.mp hε; nlinarith
  have hε0 : 0 ≤ ε ^ 2 := sq_nonneg ε
  set N := normSq (Z 0) + normSq (Z 1) + normSq (Z 2) + normSq (Z 3) with hN
  have hN1 : 1 ≤ N := by
    rw [hN, n0, n1, n2, n3]; nlinarith [mul_nonneg hε0 w1, mul_nonneg hε0 w2, mul_nonneg hε0 w3]
  have hNne : N ≠ 0 := by linarith
  refine ⟨(vsq_bounds Z hNne).1, ?_⟩
  rw [vsq_lagrange Z hNne, ← hN]
  have i01 := im_mul_conj_sq_le (Z 0) (Z 1)
  have i02 := im_mul_conj_sq_le (Z 0) (Z 2)
  have i03 := im_mul_conj_sq_le (Z 0) (Z 3)
  have i12 := im_mul_conj_sq_le (Z 1) (Z 2)
  have i13 := im_mul_conj_sq_le (Z 1) (Z 3)
  have i23 := im_mul_conj_sq_le (Z 2) (Z 3)
  simp only [n0, n1, n2, n3] at i01 i02 i03 i12 i13 i23
  set S := (Z 0 * (starRingEnd ℂ) (Z 1)).im ^ 2 + (Z 0 * (starRingEnd ℂ) (Z 2)).im ^ 2
      + (Z 0 * (starRingEnd ℂ) (Z 3)).im ^ 2 + (Z 1 * (starRingEnd ℂ) (Z 2)).im ^ 2
      + (Z 1 * (starRingEnd ℂ) (Z 3)).im ^ 2 + (Z 2 * (starRingEnd ℂ) (Z 3)).im ^ 2 with hS
  have hS0 : 0 ≤ S := by positivity
  have hSle : S ≤ ε ^ 2 * (normSq (W 1) + normSq (W 2) + normSq (W 3)
      + normSq (W 1) * normSq (W 2) + normSq (W 1) * normSq (W 3)
      + normSq (W 2) * normSq (W 3)) := by
    have e4 : ε ^ 2 * ε ^ 2 ≤ ε ^ 2 := by nlinarith
    have p12 := mul_nonneg w1 w2
    have p13 := mul_nonneg w1 w3
    have p23 := mul_nonneg w2 w3
    nlinarith [mul_le_mul_of_nonneg_right e4 p12, mul_le_mul_of_nonneg_right e4 p13,
      mul_le_mul_of_nonneg_right e4 p23]
  have hN2 : 1 ≤ N ^ 2 := by nlinarith
  rw [div_le_iff₀ (by positivity)]
  nlinarith

/-- G1.7 `v → 0` when a single channel dominates: `v²(Z_ε) → 0` as `ε → 0`. -/
theorem cat_vsq_single_channel_tendsto (W : Fin 4 → ℂ) :
    Filter.Tendsto (fun ε : ℝ => vsq (singleZ W ε)) (nhds 0) (nhds 0) := by
  set K := 4 * (normSq (W 1) + normSq (W 2) + normSq (W 3)
        + normSq (W 1) * normSq (W 2) + normSq (W 1) * normSq (W 3)
        + normSq (W 2) * normSq (W 3))
  have hK : Filter.Tendsto (fun ε : ℝ => K * ε ^ 2) (nhds 0) (nhds 0) := by
    have : Continuous (fun ε : ℝ => K * ε ^ 2) := by fun_prop
    simpa using this.tendsto 0
  have hev : ∀ᶠ ε : ℝ in nhds 0, |ε| ≤ 1 := by
    have : Set.Icc (-1 : ℝ) 1 ∈ nhds (0 : ℝ) := Icc_mem_nhds (by norm_num) (by norm_num)
    filter_upwards [this] with ε hε
    exact abs_le.mpr hε
  refine squeeze_zero' ?_ ?_ hK
  · filter_upwards [hev] with ε hε using (cat_vsq_single_channel_bound W ε hε).1
  · filter_upwards [hev] with ε hε using (cat_vsq_single_channel_bound W ε hε).2

/-- G1.7 Adding the real branch does not lower `v` monotonically: for `Z = (0, i, 0, 0)` and the
real offset `r = ½`, `v²(Z) = 0 < 3/4 = v²(Z + r(1,1,1,1))`. -/
theorem cat_vsq_not_monotone :
    vsq ![0, I, 0, 0] = 0 ∧
      vsq (fun a => ![0, I, 0, 0] a + ((1 / 2 : ℝ) : ℂ)) = 3 / 4 ∧
      vsq ![0, I, 0, 0] < vsq (fun a => ![0, I, 0, 0] a + ((1 / 2 : ℝ) : ℂ)) := by
  have h1 : vsq ![0, I, 0, 0] = 0 := by
    simp [vsq, normSq_apply]
  have h2 : vsq (fun a => ![0, I, 0, 0] a + ((1 / 2 : ℝ) : ℂ)) = 3 / 4 := by
    simp [vsq, normSq_apply]
    ring_nf
    simp [Complex.I_sq]
    norm_num
  refine ⟨h1, h2, by rw [h1, h2]; norm_num⟩

/-- G1.7 helper: shifting both entries by a real `r` shifts `Im(z w̄)` linearly in `r`. -/
theorem im_shift_real (z w : ℂ) (r : ℝ) :
    ((z + r) * (starRingEnd ℂ) (w + r)).im = (z * (starRingEnd ℂ) w).im + r * (z.im - w.im) := by
  simp [Complex.mul_im]; ring

/-- G1.7 helper: `Im((z+r)(w̄+r))² ≤ 2 Im(z w̄)² + 2 r² (Im z - Im w)²`. -/
theorem im_shift_real_sq_le (z w : ℂ) (r : ℝ) :
    ((z + r) * (starRingEnd ℂ) (w + r)).im ^ 2
      ≤ 2 * (z * (starRingEnd ℂ) w).im ^ 2 + 2 * r ^ 2 * (z.im - w.im) ^ 2 := by
  rw [im_shift_real]
  nlinarith [sq_nonneg ((z * (starRingEnd ℂ) w).im - r * (z.im - w.im))]

/-- G1.7 helper: `|z + r|² ≥ r²/2 - |z|²` for real `r`. -/
theorem normSq_add_real_ge (z : ℂ) (r : ℝ) : r ^ 2 / 2 - normSq z ≤ normSq (z + r) := by
  simp only [normSq_apply, add_re, ofReal_re, add_im, ofReal_im, add_zero]
  nlinarith [sq_nonneg (2 * z.re + r), sq_nonneg z.im]

/-- G1.7 `v → 0` when the real branch dominates every channel: for every `Z`,
`v²(Z + r(1,1,1,1)) → 0` as the real offset `r → +∞` (in fact `v² = O(1/r²)`). -/
theorem cat_vsq_real_branch_tendsto (Z : Fin 4 → ℂ) :
    Filter.Tendsto (fun r : ℝ => vsq (fun a => Z a + r)) Filter.atTop (nhds 0) := by
  set S := normSq (Z 0) + normSq (Z 1) + normSq (Z 2) + normSq (Z 3) with hS
  set A := 8 * ((Z 0 * (starRingEnd ℂ) (Z 1)).im ^ 2 + (Z 0 * (starRingEnd ℂ) (Z 2)).im ^ 2
      + (Z 0 * (starRingEnd ℂ) (Z 3)).im ^ 2 + (Z 1 * (starRingEnd ℂ) (Z 2)).im ^ 2
      + (Z 1 * (starRingEnd ℂ) (Z 3)).im ^ 2 + (Z 2 * (starRingEnd ℂ) (Z 3)).im ^ 2) with hA
  set B := 8 * (((Z 0).im - (Z 1).im) ^ 2 + ((Z 0).im - (Z 2).im) ^ 2
      + ((Z 0).im - (Z 3).im) ^ 2 + ((Z 1).im - (Z 2).im) ^ 2
      + ((Z 1).im - (Z 3).im) ^ 2 + ((Z 2).im - (Z 3).im) ^ 2) with hB
  have hbound : ∀ r : ℝ, 1 ≤ r → S ≤ r ^ 2 →
      0 ≤ vsq (fun a => Z a + r) ∧ vsq (fun a => Z a + r) ≤ A / r ^ 4 + B / r ^ 2 := by
    intro r hr1 hrS
    set W : Fin 4 → ℂ := fun a => Z a + r
    have g0 := normSq_add_real_ge (Z 0) r
    have g1 := normSq_add_real_ge (Z 1) r
    have g2 := normSq_add_real_ge (Z 2) r
    have g3 := normSq_add_real_ge (Z 3) r
    set N := normSq (W 0) + normSq (W 1) + normSq (W 2) + normSq (W 3) with hN
    have hNr : r ^ 2 ≤ N := by
      simp only [hN, W]; linarith
    have hr2 : 1 ≤ r ^ 2 := by nlinarith
    have hNne : N ≠ 0 := by linarith
    refine ⟨(vsq_bounds W hNne).1, ?_⟩
    rw [vsq_lagrange W hNne, ← hN]
    have i01 := im_shift_real_sq_le (Z 0) (Z 1) r
    have i02 := im_shift_real_sq_le (Z 0) (Z 2) r
    have i03 := im_shift_real_sq_le (Z 0) (Z 3) r
    have i12 := im_shift_real_sq_le (Z 1) (Z 2) r
    have i13 := im_shift_real_sq_le (Z 1) (Z 3) r
    have i23 := im_shift_real_sq_le (Z 2) (Z 3) r
    set T := (W 0 * (starRingEnd ℂ) (W 1)).im ^ 2 + (W 0 * (starRingEnd ℂ) (W 2)).im ^ 2
      + (W 0 * (starRingEnd ℂ) (W 3)).im ^ 2 + (W 1 * (starRingEnd ℂ) (W 2)).im ^ 2
      + (W 1 * (starRingEnd ℂ) (W 3)).im ^ 2 + (W 2 * (starRingEnd ℂ) (W 3)).im ^ 2 with hT
    have hT0 : 0 ≤ T := by positivity
    have hTle : 4 * T ≤ A + B * r ^ 2 := by
      simp only [hT, W, hA, hB]; linarith
    have hN4 : r ^ 4 ≤ N ^ 2 := by nlinarith
    have hr4 : 0 < r ^ 4 := by positivity
    have hA0 : 0 ≤ A := by rw [hA]; positivity
    have hB0 : 0 ≤ B := by rw [hB]; positivity
    calc 4 * T / N ^ 2 ≤ 4 * T / r ^ 4 :=
          div_le_div_of_nonneg_left (by positivity) hr4 hN4
      _ ≤ (A + B * r ^ 2) / r ^ 4 := by gcongr
      _ = A / r ^ 4 + B / r ^ 2 := by field_simp
  have hlim : Filter.Tendsto (fun r : ℝ => A / r ^ 4 + B / r ^ 2) Filter.atTop (nhds 0) := by
    have h4 : Filter.Tendsto (fun r : ℝ => A / r ^ 4) Filter.atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop (Filter.tendsto_pow_atTop (by norm_num))
    have h2 : Filter.Tendsto (fun r : ℝ => B / r ^ 2) Filter.atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop (Filter.tendsto_pow_atTop (by norm_num))
    simpa using h4.add h2
  have hev : ∀ᶠ r : ℝ in Filter.atTop, 1 ≤ r ∧ S ≤ r ^ 2 := by
    filter_upwards [Filter.eventually_ge_atTop (max 1 S)] with r hr
    have h1 : 1 ≤ r := le_trans (le_max_left _ _) hr
    have h2 : S ≤ r := le_trans (le_max_right _ _) hr
    exact ⟨h1, by nlinarith⟩
  refine squeeze_zero' ?_ ?_ hlim
  · filter_upwards [hev] with r hr using (hbound r hr.1 hr.2).1
  · filter_upwards [hev] with r hr using (hbound r hr.1 hr.2).2

/-! ## G1.6 The closure as a principal `U(2)`-bundle over the interior (polar decomposition) -/

/-- G1.6 helper: `√det P`. -/
noncomputable def sdet (P : M2) : ℝ := Real.sqrt P.det.re

/-- G1.6 helper: `√(tr P + 2√det P)`. -/
noncomputable def rtr (P : M2) : ℝ := Real.sqrt (P.trace.re + 2 * sdet P)

/-- G1.6 helper: The positive square root of a `2×2` positive definite matrix, in closed form
(Cayley–Hamilton): `√P = (P + √det P) / √(tr P + 2√det P)`. -/
noncomputable def psqrt (P : M2) : M2 := (((rtr P)⁻¹ : ℝ) : ℂ) • (P + ((sdet P : ℝ) : ℂ) • 1)

/-- G1.6 helper: Its inverse `P^{-1/2} = adj(√P) / √det P`. -/
noncomputable def pisqrt (P : M2) : M2 := (((sdet P)⁻¹ : ℝ) : ℂ) • adjugate (psqrt P)

/-- G1.6 helper: Ring identity: `(P + c)² = (tr P + 2c) P + (c² - det P)`. -/
theorem sq_add_scalar (P : M2) (c : ℂ) :
    (P + c • 1) * (P + c • 1) = (P.trace + 2 * c) • P + (c ^ 2 - P.det) • (1 : M2) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, trace_fin_two, det_fin_two, one_apply] <;> ring

/-- G1.6 helper: Ring identity: `det(P + c) = det P + c tr P + c²`. -/
theorem det_add_scalar (P : M2) (c : ℂ) :
    (P + c • 1).det = P.det + c * P.trace + c ^ 2 := by
  simp [det_fin_two, trace_fin_two, one_apply]; ring

/-- G1.6 helper: Real-valuedness and positivity of `det`, `tr` on positive definite matrices. -/
theorem posDef_det_tr {P : M2} (hP : P.PosDef) :
    0 < P.det.re ∧ P.det = (P.det.re : ℂ) ∧ 0 < P.trace.re ∧ P.trace = (P.trace.re : ℂ) := by
  have hd := hP.det_pos
  have ht := hP.trace_pos
  rw [Complex.lt_def] at hd ht
  refine ⟨hd.1, Complex.ext rfl (by simpa using hd.2.symm), ht.1,
    Complex.ext rfl (by simpa using ht.2.symm)⟩

/-- G1.6 helper: `√det P > 0`, `(√det P)² = det P`, `√(tr P + 2√det P) > 0` and its square. -/
theorem sdet_facts {P : M2} (hP : P.PosDef) :
    0 < sdet P ∧ sdet P ^ 2 = P.det.re ∧ 0 < rtr P ∧ rtr P ^ 2 = P.trace.re + 2 * sdet P := by
  obtain ⟨hd, -, ht, -⟩ := posDef_det_tr hP
  have hs : 0 < sdet P := Real.sqrt_pos.mpr hd
  have hr : 0 < P.trace.re + 2 * sdet P := by linarith
  exact ⟨hs, Real.sq_sqrt hd.le, Real.sqrt_pos.mpr hr, Real.sq_sqrt hr.le⟩

/-- G1.6 helper: `√P · √P = P`. -/
theorem psqrt_mul_self {P : M2} (hP : P.PosDef) : psqrt P * psqrt P = P := by
  obtain ⟨-, hdC, -, htC⟩ := posDef_det_tr hP
  obtain ⟨hs, hs2, hr, hr2⟩ := sdet_facts hP
  have hrC : (rtr P : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
  rw [psqrt, Matrix.smul_mul, Matrix.mul_smul, sq_add_scalar, smul_smul]
  have h1 : P.trace + 2 * ((sdet P : ℝ) : ℂ) = ((rtr P ^ 2 : ℝ) : ℂ) := by
    rw [htC, hr2]; push_cast; ring
  have h2 : ((sdet P : ℝ) : ℂ) ^ 2 - P.det = 0 := by
    rw [hdC, ← hs2]; push_cast; ring
  rw [h1, h2, zero_smul, add_zero, smul_smul]
  push_cast
  rw [show (rtr P : ℂ)⁻¹ * (rtr P : ℂ)⁻¹ * (rtr P : ℂ) ^ 2 = 1 by field_simp, one_smul]

/-- G1.6 helper: `det √P = √det P`. -/
theorem det_psqrt {P : M2} (hP : P.PosDef) : (psqrt P).det = ((sdet P : ℝ) : ℂ) := by
  obtain ⟨-, hdC, -, htC⟩ := posDef_det_tr hP
  obtain ⟨hs, hs2, hr, hr2⟩ := sdet_facts hP
  have hrC : (rtr P : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
  rw [psqrt, det_smul, det_add_scalar, Fintype.card_fin, hdC, htC, ← hs2]
  have hr2C : ((rtr P : ℝ) : ℂ) ^ 2 = ((P.trace.re : ℝ) : ℂ) + 2 * ((sdet P : ℝ) : ℂ) := by
    rw [← Complex.ofReal_pow, hr2]; push_cast; ring
  push_cast
  field_simp
  rw [hr2C]; ring

/-- G1.6 helper: `√P · P^{-1/2} = 1`. -/
theorem psqrt_mul_pisqrt {P : M2} (hP : P.PosDef) : psqrt P * pisqrt P = 1 := by
  obtain ⟨hs, -, -, -⟩ := sdet_facts hP
  have hsC : ((sdet P : ℝ) : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
  rw [pisqrt, Matrix.mul_smul, mul_adjugate, det_psqrt hP, smul_smul]
  push_cast
  rw [inv_mul_cancel₀ hsC, one_smul]

/-- G1.6 helper: `P^{-1/2} · √P = 1`. -/
theorem pisqrt_mul_psqrt {P : M2} (hP : P.PosDef) : pisqrt P * psqrt P = 1 := by
  obtain ⟨hs, -, -, -⟩ := sdet_facts hP
  have hsC : ((sdet P : ℝ) : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
  rw [pisqrt, Matrix.smul_mul, adjugate_mul, det_psqrt hP, smul_smul]
  push_cast
  rw [inv_mul_cancel₀ hsC, one_smul]

/-- G1.6 helper: `√P` is Hermitian. -/
theorem psqrt_herm {P : M2} (hP : P.PosDef) : (psqrt P)ᴴ = psqrt P := by
  have hH : Pᴴ = P := hP.1
  simp [psqrt, conjTranspose_smul, conjTranspose_add, hH]

/-- G1.6 helper: `P^{-1/2}` is Hermitian. -/
theorem pisqrt_herm {P : M2} (hP : P.PosDef) : (pisqrt P)ᴴ = pisqrt P := by
  rw [pisqrt, conjTranspose_smul, adjugate_conjTranspose, psqrt_herm hP]
  simp

/-- G1.6 helper: `√P` is positive definite (it is the positive square root). -/
theorem psqrt_posDef {P : M2} (hP : P.PosDef) : (psqrt P).PosDef := by
  obtain ⟨hs, -, hr, -⟩ := sdet_facts hP
  have h1 : (((sdet P : ℝ) : ℂ) • (1 : M2)).PosDef :=
    Matrix.PosDef.one.smul (by exact_mod_cast hs)
  have h2 := hP.add h1
  exact h2.smul (by exact_mod_cast (inv_pos.mpr hr) : (0 : ℂ) < (((rtr P)⁻¹ : ℝ) : ℂ))

/-- G1.6 The closure `c(J) = J J†` maps `GL(2,ℂ)` into the positive definite matrices. -/
theorem cat_closure_posDef (J : GL2) : ((J : M2) * (J : M2)ᴴ).PosDef :=
  Matrix.PosDef.mul_conjTranspose_self _ (vecMul_injective_iff_isUnit.mpr J.isUnit)

/-- G1.6 …and onto them: every positive definite `P` is `J J†` with `J = √P ∈ GL(2,ℂ)`. -/
theorem cat_closure_onto_posDef (P : M2) (hP : P.PosDef) :
    ∃ J : GL2, (J : M2) * (J : M2)ᴴ = P :=
  ⟨⟨psqrt P, pisqrt P, psqrt_mul_pisqrt hP, pisqrt_mul_psqrt hP⟩, by
    change psqrt P * (psqrt P)ᴴ = P
    rw [psqrt_herm hP, psqrt_mul_self hP]⟩

/-- G1.6 The fibres of `c` over the interior are the right `U(2)`-orbits:
`K K† = J J† ↔ K = J V` with `V ∈ U(2)`. -/
theorem cat_closure_fiber (J K : GL2) :
    (K : M2) * (K : M2)ᴴ = (J : M2) * (J : M2)ᴴ ↔
      ∃ V ∈ Matrix.unitaryGroup (Fin 2) ℂ, (K : M2) = (J : M2) * V := by
  constructor
  · intro h
    refine ⟨((J⁻¹ : GL2) : M2) * K, ?_, ?_⟩
    · rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose, conjTranspose_mul,
        show ((J⁻¹ : GL2) : M2) * (K : M2) * ((K : M2)ᴴ * ((J⁻¹ : GL2) : M2)ᴴ)
          = ((J⁻¹ : GL2) : M2) * ((K : M2) * (K : M2)ᴴ) * ((J⁻¹ : GL2) : M2)ᴴ by
            simp only [Matrix.mul_assoc], h]
      calc ((J⁻¹ : GL2) : M2) * ((J : M2) * (J : M2)ᴴ) * ((J⁻¹ : GL2) : M2)ᴴ
          = (((J⁻¹ : GL2) : M2) * (J : M2)) * (((J⁻¹ : GL2) : M2) * (J : M2))ᴴ := by
            simp only [conjTranspose_mul, Matrix.mul_assoc]
        _ = 1 := by rw [Units.inv_mul]; simp
    · rw [← Matrix.mul_assoc, Units.mul_inv, Matrix.one_mul]
  · rintro ⟨V, hV, hK⟩
    rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose] at hV
    rw [hK, conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc V, hV, Matrix.one_mul]

/-- G1.6 helper: The positive definite matrices (the interior of the cone). -/
abbrev PD2 := {P : M2 // P.PosDef}

/-- G1.6 helper: `U(2)`. -/
abbrev U2 := Matrix.unitaryGroup (Fin 2) ℂ

/-- G1.6 helper: The polar part `(J J†)^{-1/2} J` is unitary. -/
theorem polar_unitary (J : GL2) :
    pisqrt ((J : M2) * (J : M2)ᴴ) * (J : M2) ∈ Matrix.unitaryGroup (Fin 2) ℂ := by
  set P := (J : M2) * (J : M2)ᴴ
  have hP := cat_closure_posDef J
  rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose, conjTranspose_mul, pisqrt_herm hP]
  calc pisqrt P * (J : M2) * ((J : M2)ᴴ * pisqrt P) = pisqrt P * P * pisqrt P := by
        simp only [P, Matrix.mul_assoc]
    _ = pisqrt P * (psqrt P * psqrt P) * pisqrt P := by rw [psqrt_mul_self hP]
    _ = (pisqrt P * psqrt P) * (psqrt P * pisqrt P) := by simp only [Matrix.mul_assoc]
    _ = 1 := by rw [pisqrt_mul_psqrt hP, psqrt_mul_pisqrt hP, Matrix.one_mul]

/-- G1.6 helper: Continuity of `√·` and `(·)^{-1/2}` along a continuous family of positive definite matrices. -/
theorem continuous_psqrt_comp {X : Type*} [TopologicalSpace X] {g : X → M2} (hg : Continuous g)
    (hpd : ∀ x, (g x).PosDef) :
    Continuous (fun x => psqrt (g x)) ∧ Continuous (fun x => pisqrt (g x)) := by
  have hs : Continuous (fun x => sdet (g x)) :=
    Real.continuous_sqrt.comp (Complex.continuous_re.comp hg.matrix_det)
  have hr : Continuous (fun x => rtr (g x)) :=
    Real.continuous_sqrt.comp ((Complex.continuous_re.comp hg.matrix_trace).add
      (continuous_const.mul hs))
  have hrinv : Continuous (fun x => (rtr (g x))⁻¹) :=
    hr.inv₀ (fun x => (sdet_facts (hpd x)).2.2.1.ne')
  have hsinv : Continuous (fun x => (sdet (g x))⁻¹) :=
    hs.inv₀ (fun x => (sdet_facts (hpd x)).1.ne')
  have h1 : Continuous (fun x => psqrt (g x)) :=
    (Complex.continuous_ofReal.comp hrinv).smul
      (hg.add ((Complex.continuous_ofReal.comp hs).smul continuous_const))
  exact ⟨h1, (Complex.continuous_ofReal.comp hsinv).smul h1.matrix_adjugate⟩

/-- G1.6 The global trivialisation of the closure over the interior, by polar decomposition:
`GL(2,ℂ) ≃ₜ PD × U(2)`, `J ↦ (J J†, (J J†)^{-1/2} J)`, inverse `(P, U) ↦ √P U`. -/
noncomputable def polarHomeomorph : GL2 ≃ₜ PD2 × U2 where
  toFun J := (⟨(J : M2) * (J : M2)ᴴ, cat_closure_posDef J⟩,
    ⟨pisqrt ((J : M2) * (J : M2)ᴴ) * (J : M2), polar_unitary J⟩)
  invFun p := ⟨psqrt p.1.1 * p.2.1, star p.2.1 * pisqrt p.1.1,
    by rw [Matrix.mul_assoc, ← Matrix.mul_assoc p.2.1, Unitary.mul_star_self_of_mem p.2.2,
      Matrix.one_mul, psqrt_mul_pisqrt p.1.2],
    by rw [Matrix.mul_assoc, ← Matrix.mul_assoc (pisqrt _), pisqrt_mul_psqrt p.1.2,
      Matrix.one_mul, Unitary.star_mul_self_of_mem p.2.2]⟩
  left_inv J := by
    apply Units.ext
    change psqrt ((J : M2) * (J : M2)ᴴ) * (pisqrt ((J : M2) * (J : M2)ᴴ) * (J : M2)) = J
    rw [← Matrix.mul_assoc, psqrt_mul_pisqrt (cat_closure_posDef J), Matrix.one_mul]
  right_inv p := by
    obtain ⟨⟨P, hP⟩, ⟨U, hU⟩⟩ := p
    have hU' : U * Uᴴ = 1 := by
      rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose] at hU; exact hU
    have hPP : psqrt P * U * (psqrt P * U)ᴴ = P := by
      rw [conjTranspose_mul, psqrt_herm hP, Matrix.mul_assoc, ← Matrix.mul_assoc U, hU',
        Matrix.one_mul, psqrt_mul_self hP]
    refine Prod.ext (Subtype.ext ?_) (Subtype.ext ?_)
    · exact hPP
    · change pisqrt (psqrt P * U * (psqrt P * U)ᴴ) * (psqrt P * U) = U
      rw [hPP, ← Matrix.mul_assoc, pisqrt_mul_psqrt hP, Matrix.one_mul]
  continuous_toFun := by
    have hJ : Continuous (fun J : GL2 => (J : M2)) := Units.continuous_val
    have hP : Continuous (fun J : GL2 => (J : M2) * (J : M2)ᴴ) := hJ.mul hJ.matrix_conjTranspose
    refine (hP.subtype_mk _).prodMk (Continuous.subtype_mk ?_ _)
    exact (continuous_psqrt_comp hP cat_closure_posDef).2.mul hJ
  continuous_invFun := by
    have h1 : Continuous (fun p : PD2 × U2 => p.1.1) := continuous_subtype_val.comp continuous_fst
    have h2 : Continuous (fun p : PD2 × U2 => (p.2 : M2)) :=
      continuous_subtype_val.comp continuous_snd
    have hs := continuous_psqrt_comp h1 (fun p => p.1.2)
    refine Units.continuous_iff.mpr ⟨hs.1.mul h2, ?_⟩
    exact (continuous_star.comp h2).mul hs.2

/-- G1.6 The trivialisation lifts the closure: its first component is `c(J) = J J†`. -/
theorem cat_polar_fst (J : GL2) : ((polarHomeomorph J).1 : M2) = (J : M2) * (J : M2)ᴴ := rfl

/-- G1.6 `J = √(J J†) · U` (polar decomposition). -/
theorem cat_polar_decomp (J : GL2) :
    (J : M2) = psqrt ((J : M2) * (J : M2)ᴴ) * ((polarHomeomorph J).2 : M2) := by
  change (J : M2) = psqrt ((J : M2) * (J : M2)ᴴ) * (pisqrt ((J : M2) * (J : M2)ᴴ) * (J : M2))
  rw [← Matrix.mul_assoc, psqrt_mul_pisqrt (cat_closure_posDef J), Matrix.one_mul]

/-- G1.6 Equivariance for the right `U(2)` action: `Φ(J V) = (P, U V)`. -/
theorem cat_polar_equivariant (J : GL2) (V : U2) :
    polarHomeomorph (J * Unitary.toUnits V)
      = ((polarHomeomorph J).1, (polarHomeomorph J).2 * V) := by
  have hV : (V : M2) * (V : M2)ᴴ = 1 := by
    have := V.2; rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose] at this; exact this
  have hc : ((J : M2) * (V : M2)) * ((J : M2) * (V : M2))ᴴ = (J : M2) * (J : M2)ᴴ := by
    rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (V : M2), hV, Matrix.one_mul]
  refine Prod.ext (Subtype.ext ?_) (Subtype.ext ?_)
  · exact hc
  · change pisqrt (((J : M2) * (V : M2)) * ((J : M2) * (V : M2))ᴴ) * ((J : M2) * (V : M2))
      = pisqrt ((J : M2) * (J : M2)ᴴ) * (J : M2) * (V : M2)
    rw [hc, Matrix.mul_assoc]

open scoped MatrixOrder in
/-- G1.6 The closed-form root is Mathlib's continuous-functional-calculus square root:
`psqrt P = CFC.sqrt P` (uniqueness of the positive square root). -/
theorem psqrt_eq_cfc_sqrt {P : M2} (hP : P.PosDef) : psqrt P = CFC.sqrt P :=
  (CFC.sqrt_unique (psqrt_mul_self hP) (psqrt_posDef hP).posSemidef.nonneg).symm

open scoped MatrixOrder in
/-- G1.6 `(J J†)^{-1/2}` in the trivialisation is the inverse of the CFC square root. -/
theorem pisqrt_eq_inv_cfc_sqrt {P : M2} (hP : P.PosDef) : pisqrt P = (CFC.sqrt P)⁻¹ := by
  rw [← psqrt_eq_cfc_sqrt hP]
  exact (Matrix.inv_eq_right_inv (psqrt_mul_pisqrt hP)).symm

end CalChecks.Category

section AxiomCheck
open CalChecks.Category
#print axioms CalChecks.Category.cat_obs_frame_exists
#print axioms CalChecks.Category.cat_obs_purity
#print axioms CalChecks.Category.cat_obs_vel_indep
#print axioms CalChecks.Category.cat_born_stab_iff
#print axioms CalChecks.Category.cat_concU_stab
#print axioms CalChecks.Category.cat_born_stab_one_iff
#print axioms CalChecks.Category.cat_SL2_transitive_C2
#print axioms CalChecks.Category.cat_null_ray_transitive
#print axioms CalChecks.Category.cat_cone_congr_iff
#print axioms CalChecks.Category.cat_boundary_congr
#print axioms CalChecks.Category.cat_observers_disagree
#print axioms CalChecks.Category.cat_observers_agree_stratum
#print axioms CalChecks.Category.cat_mobius_finite
#print axioms CalChecks.Category.cat_mobius_infinity
#print axioms CalChecks.Category.cat_conc_one_iff
#print axioms CalChecks.Category.cat_conc_zero_iff_det
#print axioms CalChecks.Category.cat_det_zero_iff_vecMulVec
#print axioms CalChecks.Category.cat_det_zero_iff_rank
#print axioms CalChecks.Category.cat_conc_zero_iff_product
#print axioms CalChecks.Category.cat_rank_one_left_ideal
#print axioms CalChecks.Category.cat_rank_one_left_ideal_unique
#print axioms CalChecks.Category.cat_closure_posDef
#print axioms CalChecks.Category.cat_closure_onto_posDef
#print axioms CalChecks.Category.cat_closure_fiber
#print axioms CalChecks.Category.polarHomeomorph
#print axioms CalChecks.Category.cat_polar_fst
#print axioms CalChecks.Category.cat_polar_decomp
#print axioms CalChecks.Category.cat_polar_equivariant
#print axioms CalChecks.Category.psqrt_posDef
#print axioms CalChecks.Category.psqrt_eq_cfc_sqrt
#print axioms CalChecks.Category.pisqrt_eq_inv_cfc_sqrt
#print axioms CalChecks.Category.cat_vsq_scale
#print axioms CalChecks.Category.cat_vsq_single_channel_bound
#print axioms CalChecks.Category.cat_vsq_single_channel_tendsto
#print axioms CalChecks.Category.cat_vsq_not_monotone
#print axioms CalChecks.Category.cat_vsq_real_branch_tendsto
end AxiomCheck
