import Mathlib.LinearAlgebra.QuadraticForm.Signature
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Analysis.Complex.Polynomial.Basic
import CausalDynamics.Core

/-! # The invariant quadratic forms of a source, and what the closures leave of a connection

The results `thm:quadratic` and `prop:hidden` of the working draft "What a Dynamics of Causal Accumulation Cannot Be". -/

open Matrix Complex Custodes.BoostFlow

namespace CausalDynamics.Forms

/-! ## The invariant real quadratic forms -/

/-- `Q` does not change under a change of frame. -/
def Invariant (Q : QuadraticForm ℝ M) : Prop := ∀ G : M, G.det = 1 → ∀ K, Q (G * K) = Q K

theorem invariant_det {Q : QuadraticForm ℝ M} (hQ : Invariant Q) {K K' : M} (h : K.det = K'.det) (h0 : K'.det ≠ 0) :
    Q K = Q K' := by
  have hu : IsUnit K'.det := h0.isUnit
  have := hQ (K * K'⁻¹) (by rw [det_mul, det_nonsing_inv, h, Ring.inverse_eq_inv', mul_inv_cancel₀ h0]) K'
  rwa [Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.mul_one] at this

/-- `diag(a, b)`. -/
def dg (a b : ℂ) : M := !![a, 0; 0, b]

theorem det_dg (a b : ℂ) : (dg a b).det = a * b := by rw [dg, det_fin_two_of]; ring

theorem dg_add (a b a' b' : ℂ) : dg a b + dg a' b' = dg (a + a') (b + b') := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [dg]

theorem dg_smul (r : ℝ) (a b : ℂ) : r • dg a b = dg (r * a) (r * b) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [dg]

theorem dg_mul (a b a' b' : ℂ) : dg a b * dg a' b' = dg (a * a') (b * b') := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [dg, Matrix.mul_apply, Fin.sum_univ_two]

theorem invariant_left {Q : QuadraticForm ℝ M} (hQ : Invariant Q) (a : ℂ) : Q (dg a 0) = 0 := by
  have h1 := hQ (dg 2 (1 / 2)) (by rw [det_dg]; norm_num) (dg a 0)
  have h2 : dg 2 (1 / 2) * dg a 0 = (2 : ℝ) • dg a 0 := by rw [dg_mul, dg_smul]; simp
  rw [h2, QuadraticMap.map_smul, smul_eq_mul] at h1
  linarith

theorem invariant_right {Q : QuadraticForm ℝ M} (hQ : Invariant Q) (a : ℂ) : Q (dg 0 a) = 0 := by
  have h1 := hQ (dg (1 / 2) 2) (by rw [det_dg]; norm_num) (dg 0 a)
  have h2 : dg (1 / 2) 2 * dg 0 a = (2 : ℝ) • dg 0 a := by rw [dg_mul, dg_smul]; simp
  rw [h2, QuadraticMap.map_smul, smul_eq_mul] at h1
  linarith

theorem invariant_diag {Q : QuadraticForm ℝ M} (hQ : Invariant Q) :
    ∃ c : ℂ, ∀ d : ℂ, Q (dg 1 d) = (c * d).re := by
  have hp : ∀ d, Q (dg 1 d) = QuadraticMap.polar Q (dg 1 0) (dg 0 d) := fun d => by
    rw [QuadraticMap.polar, invariant_left hQ, invariant_right hQ, dg_add]; simp
  refine ⟨(Q (dg 1 1) : ℝ) - I * (Q (dg 1 I) : ℝ), fun d => ?_⟩
  have hd : dg 0 d = d.re • dg 0 1 + d.im • dg 0 I := by
    rw [dg_smul, dg_smul, dg_add]; congr 1 <;> simp
  rw [hp d, hp 1, hp I, hd, QuadraticMap.polar_add_right, QuadraticMap.polar_smul_right, QuadraticMap.polar_smul_right]
  simp; ring

/-- `K ↦ Re(c det K)` as a real quadratic form. -/
noncomputable def detForm (c : ℂ) : QuadraticForm ℝ M :=
  LinearMap.BilinMap.toQuadraticMap (LinearMap.mk₂ ℝ (fun K L : M => (c * (K 0 0 * L 1 1 - K 0 1 * L 1 0)).re)
    (fun _ _ _ => by simp; ring) (fun _ _ _ => by simp; ring) (fun _ _ _ => by simp; ring) (fun _ _ _ => by simp; ring))

theorem detForm_apply (c : ℂ) (K : M) : detForm c K = (c * K.det).re := by rw [det_fin_two]; rfl

/-- Theorem `thm:quadratic`, the classification: a real quadratic form `Q` on the complex 2x2 matrices satisfies `Q (G K) = Q K` for every `G`
with `det G = 1` exactly when it is `K ↦ Re(c det K)` for some complex `c`. -/
theorem quadratic_iff (Q : QuadraticForm ℝ M) : Invariant Q ↔ ∃ c : ℂ, ∀ K, Q K = (c * K.det).re := by
  constructor
  · intro hQ
    obtain ⟨c, hc⟩ := invariant_diag hQ
    have h1 : ∀ K : M, K.det ≠ 0 → Q K = (c * K.det).re := fun K hK => by
      have hd : (dg 1 K.det).det = K.det := by rw [det_dg, one_mul]
      rw [← hc, invariant_det hQ hd.symm (by rw [hd]; exact hK)]
    refine ⟨c, fun K => ?_⟩
    by_cases hK : K.det = 0
    · -- the singular `K`, by the parallelogram law with a real multiple of 1
      obtain ⟨s, hs⟩ : ∃ s : ℝ, s = ‖K.trace‖ + 1 := ⟨_, rfl⟩
      have hs0 : (0 : ℝ) < s := by rw [hs]; positivity
      have hsc : (s : ℂ) ≠ 0 := by exact_mod_cast hs0.ne'
      have hne : ∀ w : ℂ, ‖w‖ = ‖K.trace‖ → (s : ℂ) + w ≠ 0 := fun w hw h => by
        have h2 : ‖(s : ℂ)‖ = ‖w‖ := by rw [eq_neg_of_add_eq_zero_left h, norm_neg]
        rw [Complex.norm_real, Real.norm_of_nonneg hs0.le, hw] at h2
        linarith
      have e0 : K 0 0 * K 1 1 - K 0 1 * K 1 0 = 0 := by rw [← det_fin_two]; exact hK
      have d1 : (K + dg s s).det = s * (s + K.trace) := by
        rw [det_fin_two, trace_fin_two]; simp [dg]; linear_combination e0
      have d2 : (K - dg s s).det = s * (s + -K.trace) := by
        rw [det_fin_two, trace_fin_two]; simp [dg]; linear_combination e0
      have q1 := h1 _ (by rw [d1]; exact mul_ne_zero hsc (hne _ rfl))
      have q2 := h1 _ (by rw [d2]; exact mul_ne_zero hsc (hne _ (norm_neg _)))
      have q3 := h1 (dg s s) (by rw [det_dg]; exact mul_ne_zero hsc hsc)
      have p : Q (K + dg s s) + Q (K - dg s s) = 2 * Q K + 2 * Q (dg s s) := by
        have a1 := QuadraticMap.map_add Q K (dg s s)
        have a2 := QuadraticMap.map_add Q K (-dg s s)
        rw [QuadraticMap.polar_neg_right, QuadraticMap.map_neg, ← sub_eq_add_neg] at a2
        linarith
      rw [q1, q2, q3, d1, d2, det_dg] at p
      have e : (c * (s * (s + K.trace))).re + (c * (s * (s + -K.trace))).re = 2 * (c * (s * s)).re := by
        rw [← Complex.add_re, show c * (s * (s + K.trace)) + c * (s * (s + -K.trace)) = ((2 : ℝ) : ℂ) * (c * (s * s)) by
          push_cast; ring, Complex.re_ofReal_mul]
      rw [hK, mul_zero, Complex.zero_re]
      linarith
    · exact h1 K hK
  · rintro ⟨c, hc⟩ G hG K
    rw [hc, hc, det_mul, hG, one_mul]

/-- The channels multiplied by `w`, real parts first. -/
noncomputable def splitChannels {w : ℂ} (hw : w ≠ 0) : M ≃ₗ[ℝ] (Fin 4 ⊕ Fin 4 → ℝ) where
  toFun K := Sum.elim
    (fun a => (w * ![(K 0 0 + K 1 1) / 2, I * (K 0 1 + K 1 0) / 2, (K 1 0 - K 0 1) / 2, I * (K 0 0 - K 1 1) / 2] a).re)
    (fun a => (w * ![(K 0 0 + K 1 1) / 2, I * (K 0 1 + K 1 0) / 2, (K 1 0 - K 0 1) / 2, I * (K 0 0 - K 1 1) / 2] a).im)
  invFun v := src fun a => w⁻¹ * ((v (Sum.inl a) : ℂ) + I * (v (Sum.inr a) : ℂ))
  map_add' K L := by
    funext a
    rcases a with a | a <;> fin_cases a <;> simp <;> ring
  map_smul' r K := by
    funext a
    rcases a with a | a <;> fin_cases a <;> simp <;> ring
  left_inv K := by
    have e : ∀ z : ℂ, w⁻¹ * (((w * z).re : ℂ) + I * ((w * z).im : ℂ)) = z := fun z => by
      rw [mul_comm I, Complex.re_add_im, inv_mul_cancel_left₀ hw]
    simp only [Sum.elim_inl, Sum.elim_inr, e]
    rw [src_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring_nf <;> simp [I_sq] <;> ring
  right_inv v := by
    have e : ∀ x y : ℝ, w * (w⁻¹ * ((x : ℂ) + I * y)) = x + I * y := fun x y => mul_inv_cancel_left₀ hw _
    have key : ∀ Z : Fin 4 → ℂ, ![(src Z 0 0 + src Z 1 1) / 2, I * (src Z 0 1 + src Z 1 0) / 2, (src Z 1 0 - src Z 0 1) / 2,
        I * (src Z 0 0 - src Z 1 1) / 2] = Z := fun Z => by
      rw [src_eq]; funext i
      fin_cases i <;> simp <;> ring_nf <;> simp [I_sq]
    funext a
    simp only [key]
    rcases a with a | a <;> simp [e]

theorem det_channels (K : M) : K.det = ∑ a, (![(K 0 0 + K 1 1) / 2, I * (K 0 1 + K 1 0) / 2, (K 1 0 - K 0 1) / 2,
    I * (K 0 0 - K 1 1) / 2] a) ^ 2 := by
  rw [det_fin_two, Fin.sum_univ_four]
  simp
  linear_combination (-(K 0 1 + K 1 0) ^ 2 / 4 - (K 0 0 - K 1 1) ^ 2 / 4) * I_sq

/-- For `c ≠ 0` the form `Re(c det K)` is a sum of four squares minus four squares in real linear coordinates. -/
theorem detForm_equiv {c : ℂ} (hc : c ≠ 0) :
    QuadraticMap.Equivalent (detForm c)
      (QuadraticMap.weightedSumSquares ℝ (Sum.elim (fun _ => 1) (fun _ => -1) : Fin 4 ⊕ Fin 4 → ℝ)) := by
  obtain ⟨w, hw⟩ := IsAlgClosed.exists_pow_nat_eq c two_pos
  have hw0 : w ≠ 0 := fun h => hc (by rw [← hw, h]; norm_num)
  refine ⟨⟨splitChannels hw0, fun K => ?_⟩⟩
  rw [detForm_apply, det_channels, QuadraticMap.weightedSumSquares_apply, Fintype.sum_sum_type, Finset.mul_sum,
    Complex.re_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  generalize h : (![(K 0 0 + K 1 1) / 2, I * (K 0 1 + K 1 0) / 2, (K 1 0 - K 0 1) / 2, I * (K 0 0 - K 1 1) / 2] : Fin 4 → ℂ) a = z
  have e1 : splitChannels hw0 K (Sum.inl a) = (w * z).re := by rw [← h]; rfl
  have e2 : splitChannels hw0 K (Sum.inr a) = (w * z).im := by rw [← h]; rfl
  change (1 : ℝ) • (splitChannels hw0 K (Sum.inl a) * splitChannels hw0 K (Sum.inl a)) +
    (-1 : ℝ) • (splitChannels hw0 K (Sum.inr a) * splitChannels hw0 K (Sum.inr a)) = _
  rw [e1, e2, ← hw, ← mul_pow, sq, Complex.mul_re]
  simp [sub_eq_add_neg]

/-- Theorem `thm:quadratic`, the signature: for `c ≠ 0` the form `Re(c det K)` has the signature `(4, 4)`, on eight real dimensions. -/
theorem quadratic_signature {Q : QuadraticForm ℝ M} {c : ℂ} (hc : c ≠ 0) (hQ : ∀ K, Q K = (c * K.det).re) :
    sigPos Q = 4 ∧ sigNeg Q = 4 ∧ Module.finrank ℝ M = 8 := by
  have e : Q = detForm c := QuadraticMap.ext fun K => by rw [hQ, detForm_apply]
  subst e
  have h := detForm_equiv hc
  refine ⟨?_, ?_, ?_⟩
  · rw [QuadraticForm.sigPos_of_equiv_weightedSumSquares h, show {i | (0 : ℝ) < (Sum.elim (fun _ => 1) (fun _ => -1) :
      Fin 4 ⊕ Fin 4 → ℝ) i} = Sum.inl '' Set.univ by ext (i | i) <;> simp, Set.ncard_image_of_injective _ Sum.inl_injective]
    simp
  · rw [QuadraticForm.sigNeg_of_equiv_weightedSumSquares h, show {i | (Sum.elim (fun _ => 1) (fun _ => -1) :
      Fin 4 ⊕ Fin 4 → ℝ) i < 0} = Sum.inr '' Set.univ by ext (i | i) <;> simp, Set.ncard_image_of_injective _ Sum.inr_injective]
    simp
  · rw [(splitChannels one_ne_zero).finrank_eq, Module.finrank_fintype_fun_eq_card]; rfl

/-- Theorem `thm:quadratic`, the consequence: an invariant form other than 0 takes values above 0 and values below 0. -/
theorem quadratic_indefinite {Q : QuadraticForm ℝ M} (hQ : Invariant Q) (h0 : Q ≠ 0) :
    (∃ K, 0 < Q K) ∧ ∃ K, Q K < 0 := by
  obtain ⟨c, hc⟩ := (quadratic_iff Q).1 hQ
  have hc0 : c ≠ 0 := by
    rintro rfl
    exact h0 (QuadraticMap.ext fun K => by rw [hc]; simp)
  have hn : 0 < Complex.normSq c := Complex.normSq_pos.2 hc0
  have e : ∀ r : ℝ, Q (dg 1 (r * (starRingEnd ℂ) c)) = r * Complex.normSq c := fun r => by
    rw [hc, det_dg, one_mul, mul_left_comm, Complex.mul_conj, ← Complex.ofReal_mul, Complex.ofReal_re]
  exact ⟨⟨_, by rw [e 1]; linarith⟩, ⟨_, by rw [e (-1)]; linarith⟩⟩

/-! ## What the closures leave of a connection -/

/-- The elements `F` of trace 0 with `F ρ_i + ρ_i Fᴴ = 0` for all `i`, as a real vector space. -/
def hidden {ι : Type*} (ρ : ι → M) : Submodule ℝ M where
  carrier := {F | F.trace = 0 ∧ ∀ i, F * ρ i + ρ i * Fᴴ = 0}
  add_mem' {F G} hF hG := ⟨by rw [trace_add, hF.1, hG.1, add_zero], fun i => by
    rw [conjTranspose_add, Matrix.add_mul, Matrix.mul_add, add_add_add_comm, hF.2 i, hG.2 i, add_zero]⟩
  zero_mem' := ⟨by simp, fun i => by simp⟩
  smul_mem' r F hF := ⟨by rw [trace_smul, hF.1, smul_zero], fun i => by
    rw [conjTranspose_smul, star_trivial, smul_mul_assoc, Matrix.mul_smul, ← smul_add, hF.2 i, smul_zero]⟩

/-- The Hermitian matrix of a four-vector, as a linear map. -/
def hv : (Fin 4 → ℝ) →ₗ[ℝ] M where
  toFun v := pos (v 0) (v 1) (v 2) (v 3)
  map_add' v w := by
    rw [pos_eq, pos_eq, pos_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
  map_smul' r v := by
    rw [pos_eq, pos_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

theorem hv_injective : Function.Injective hv := fun v w h => by
  obtain ⟨h0, h1, h2, h3⟩ := pos_injective h
  funext i; fin_cases i <;> assumption

/-- The Minkowski form of two four-vectors, `t t' - x·x'`. -/
def mk (u w : Fin 4 → ℝ) : ℝ := u 0 * w 0 - u 1 * w 1 - u 2 * w 2 - u 3 * w 3

/-- The components of `(F X + X Fᴴ)` for `X = hv w` and `F` of trace 0. -/
def vec (F : M) (w : Fin 4 → ℝ) : Fin 4 → ℝ :=
  let a1 := (F 0 1).re + (F 1 0).re
  let a2 := (F 1 0).im - (F 0 1).im
  let a3 := (F 0 0).re - (F 1 1).re
  let b1 := -((F 0 1).im + (F 1 0).im)
  let b2 := (F 1 0).re - (F 0 1).re
  let b3 := (F 1 1).im - (F 0 0).im
  ![a1 * w 1 + a2 * w 2 + a3 * w 3, a1 * w 0 + b2 * w 3 - b3 * w 2, a2 * w 0 + b3 * w 1 - b1 * w 3,
    a3 * w 0 + b1 * w 2 - b2 * w 1]

theorem hv_vec {F : M} (hF : F.trace = 0) (w : Fin 4 → ℝ) : F * hv w + hv w * Fᴴ = hv (vec F w) := by
  have h : F 1 1 = -F 0 0 := by rw [trace_fin_two] at hF; linear_combination hF
  change F * pos _ _ _ _ + pos _ _ _ _ * Fᴴ = pos _ _ _ _
  rw [pos_eq, pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [vec, Matrix.mul_apply, Matrix.vecMul, dotProduct, Fin.sum_univ_two, h] <;> ring

/-- `ω(u, w) = η(u, F w)` as a bilinear form. -/
def omega : M →ₗ[ℝ] LinearMap.BilinForm ℝ (Fin 4 → ℝ) where
  toFun F := LinearMap.mk₂ ℝ (fun u w => mk u (vec F w)) (fun _ _ _ => by simp [mk]; ring) (fun _ _ _ => by simp [mk]; ring)
    (fun _ _ _ => by simp [mk, vec]; ring) (fun _ _ _ => by simp [mk, vec]; ring)
  map_add' F G := by ext u w; simp [mk, vec]; ring
  map_smul' r F := by ext u w; simp [mk, vec]; ring

theorem omega_apply (F : M) (u w : Fin 4 → ℝ) : omega F u w = mk u (vec F w) := rfl

theorem mk_zero {x : Fin 4 → ℝ} (h : ∀ u, mk u x = 0) : x = 0 := by
  have h0 := h ![1, 0, 0, 0]
  have h1 := h ![0, 1, 0, 0]
  have h2 := h ![0, 0, 1, 0]
  have h3 := h ![0, 0, 0, 1]
  simp [mk] at h0 h1 h2 h3
  funext i; fin_cases i <;> assumption

/-- The antisymmetric forms that vanish as soon as one argument is one of the `v_i`. -/
def skew {ι : Type*} (v : ι → Fin 4 → ℝ) : Submodule ℝ (LinearMap.BilinForm ℝ (Fin 4 → ℝ)) where
  carrier := {B | (∀ u w, B u w = -B w u) ∧ ∀ i u, B u (v i) = 0}
  add_mem' {A B} hA hB := ⟨fun u w => by
    rw [LinearMap.add_apply, LinearMap.add_apply, LinearMap.add_apply, LinearMap.add_apply, hA.1 u w, hB.1 u w]; ring,
    fun i u => by rw [LinearMap.add_apply, LinearMap.add_apply, hA.2, hB.2, add_zero]⟩
  zero_mem' := ⟨fun u w => by simp, fun i u => by simp⟩
  smul_mem' r A hA := ⟨fun u w => by
    rw [LinearMap.smul_apply, LinearMap.smul_apply, LinearMap.smul_apply, LinearMap.smul_apply, hA.1 u w, smul_neg],
    fun i u => by rw [LinearMap.smul_apply, LinearMap.smul_apply, hA.2, smul_zero]⟩

theorem omega_mem {ι : Type*} {v : ι → Fin 4 → ℝ} {F : M} (hF : F ∈ hidden fun i => hv (v i)) : omega F ∈ skew v := by
  refine ⟨fun u w => ?_, fun i u => ?_⟩
  · rw [omega_apply, omega_apply]; simp [mk, vec]; ring
  · have h1 := hF.2 i
    rw [hv_vec hF.1] at h1
    rw [omega_apply, hv_injective (h1.trans (map_zero hv).symm)]; simp [mk]

/-- Every antisymmetric form arises from one `F` of trace 0. -/
theorem omega_exists {B : LinearMap.BilinForm ℝ (Fin 4 → ℝ)} (hB : ∀ u w, B u w = -B w u) :
    ∃ F : M, F.trace = 0 ∧ omega F = B := by
  let s : Fin 4 → Fin 4 → ℝ := fun i => Pi.single i 1
  let b : Fin 4 → Fin 4 → ℝ := fun i j => B (s i) (s j)
  refine ⟨!![((b 0 3 : ℝ) - I * (b 1 2 : ℝ)) / 2, (((b 0 1 : ℝ) - I * (b 2 3 : ℝ)) - I * ((b 0 2 : ℝ) - I * (b 3 1 : ℝ))) / 2;
    (((b 0 1 : ℝ) - I * (b 2 3 : ℝ)) + I * ((b 0 2 : ℝ) - I * (b 3 1 : ℝ))) / 2, -(((b 0 3 : ℝ) - I * (b 1 2 : ℝ)) / 2)],
    by simp [trace_fin_two], ?_⟩
  have hb : ∀ i j, b i j = -b j i := fun i j => hB _ _
  refine LinearMap.BilinForm.ext_basis (Pi.basisFun ℝ (Fin 4)) fun i j => ?_
  rw [omega_apply, Pi.basisFun_apply, Pi.basisFun_apply]
  change _ = b i j
  have h00 := hb 0 0
  have h11 := hb 1 1
  have h22 := hb 2 2
  have h33 := hb 3 3
  have h01 := hb 0 1
  have h02 := hb 0 2
  have h03 := hb 0 3
  have h12 := hb 1 2
  have h13 := hb 1 3
  have h23 := hb 2 3
  fin_cases i <;> fin_cases j <;> simp [mk, vec] <;> linarith

theorem omega_injective {F : M} (hF : F.trace = 0) (h : omega F = 0) : F = 0 := by
  have hz : ∀ w, vec F w = 0 := fun w => mk_zero fun u => by rw [← omega_apply, h]; rfl
  have h0 := hz ![1, 0, 0, 0]
  have h1 := hz ![0, 1, 0, 0]
  have h2 := hz ![0, 0, 1, 0]
  have e1 := congrFun h0 1
  have e2 := congrFun h0 2
  have e3 := congrFun h0 3
  have e4 := congrFun h1 2
  have e5 := congrFun h1 3
  have e6 := congrFun h2 3
  simp [vec] at e1 e2 e3 e4 e5 e6
  rw [trace_fin_two] at hF
  have t1 := congrArg Complex.re hF
  have t2 := congrArg Complex.im hF
  simp at t1 t2
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;> simp <;> linarith

/-- The hidden elements are the antisymmetric forms on the quotient by the span of the `v_i`. -/
theorem finrank_hidden {ι : Type*} (v : ι → Fin 4 → ℝ) :
    Module.finrank ℝ (hidden fun i => hv (v i)) = Module.finrank ℝ (skew v) := by
  refine LinearEquiv.finrank_eq (LinearEquiv.ofBijective
    ((omega.domRestrict (hidden fun i => hv (v i))).codRestrict (skew v) fun F => omega_mem F.2) ⟨?_, ?_⟩)
  · refine (injective_iff_map_eq_zero _).2 fun F h => ?_
    exact Subtype.ext (omega_injective F.2.1 (congrArg Subtype.val h))
  · rintro ⟨B, hB⟩
    obtain ⟨F, hF, rfl⟩ := omega_exists hB.1
    refine ⟨⟨F, hF, fun i => ?_⟩, rfl⟩
    rw [hv_vec hF, mk_zero (x := vec F (v i)) fun u => hB.2 i u, map_zero]

theorem finrank_skew {k : ℕ} {v : Fin k → Fin 4 → ℝ} (hv : LinearIndependent ℝ v) :
    Module.finrank ℝ (skew v) = (4 - k).choose 2 := by
  classical
  -- a basis that begins with the `v_i`
  let b₀ := Module.Basis.sumExtend hv
  have hb₀ : ∀ i, b₀ (Sum.inl i) = v i := fun i => by simp [b₀, Module.Basis.sumExtend]; rfl
  have : Finite (Fin k ⊕ Module.Basis.sumExtendIndex hv) := Module.Finite.finite_basis b₀
  have : Finite (Module.Basis.sumExtendIndex hv) := Finite.of_injective (Sum.inr (α := Fin k)) Sum.inr_injective
  obtain ⟨m, ⟨em⟩⟩ := Finite.exists_equiv_fin (Module.Basis.sumExtendIndex hv)
  let b : Module.Basis (Fin k ⊕ Fin m) ℝ (Fin 4 → ℝ) := b₀.reindex (Equiv.sumCongr (Equiv.refl _) em)
  have hb : ∀ i, b (Sum.inl i) = v i := fun i => by simp [b, hb₀]
  have hm : k + m = 4 := by
    have := Module.finrank_eq_card_basis b
    simpa using this.symm
  -- the free entries
  let T : skew v →ₗ[ℝ] ({p : Fin m × Fin m // p.1 < p.2} → ℝ) :=
    { toFun := fun B p => B.1 (b (Sum.inr p.1.1)) (b (Sum.inr p.1.2))
      map_add' := fun A B => rfl
      map_smul' := fun r B => rfl }
  have hT : Function.Bijective T := by
    constructor
    · intro A B h
      refine Subtype.ext (LinearMap.BilinForm.ext_basis b fun i j => ?_)
      rcases j with j | j
      · rw [hb, A.2.2 j, B.2.2 j]
      rcases i with i | i
      · rw [A.2.1, B.2.1, hb, A.2.2 i, B.2.2 i]
      have h1 : ∀ i j : Fin m, i < j → A.1 (b (Sum.inr i)) (b (Sum.inr j)) = B.1 (b (Sum.inr i)) (b (Sum.inr j)) :=
        fun i j hij => congrFun h ⟨(i, j), hij⟩
      rcases lt_trichotomy i j with hij | rfl | hij
      · exact h1 i j hij
      · have h2 := A.2.1 (b (Sum.inr i)) (b (Sum.inr i))
        have h3 := B.2.1 (b (Sum.inr i)) (b (Sum.inr i))
        linarith
      · rw [A.2.1, B.2.1, h1 j i hij]
    · intro f
      let g : Fin m → Fin m → ℝ := fun i j => if h : i < j then f ⟨(i, j), h⟩ else if h : j < i then -f ⟨(j, i), h⟩ else 0
      have hg : ∀ i j, g i j = -g j i := fun i j => by
        simp only [g]
        rcases lt_trichotomy i j with hij | rfl | hij
        · simp [hij, hij.not_gt]
        · simp
        · simp [hij, hij.not_gt]
      let W : Matrix (Fin k ⊕ Fin m) (Fin k ⊕ Fin m) ℝ := fromBlocks 0 0 0 (of g)
      have hW : ∀ i j, W i j = -W j i := fun i j => by
        rcases i with i | i <;> rcases j with j | j <;> simp [W]
        exact hg i j
      let B := Matrix.toBilin b W
      have hB : ∀ i j, B (b i) (b j) = W i j := fun i j => by
        rw [← LinearMap.BilinForm.toMatrix_apply b B, LinearMap.BilinForm.toMatrix_toBilin]
      have hsk : B = -B.flip := LinearMap.BilinForm.ext_basis b fun i j => by
        change B (b i) (b j) = -B (b j) (b i)
        rw [hB, hB, hW]
      refine ⟨⟨B, fun u w => ?_, fun i u => ?_⟩, ?_⟩
      · exact congrFun (congrArg DFunLike.coe (LinearMap.congr_fun hsk u)) w
      · have : B.flip (v i) = 0 := b.ext fun j => by
          change B (b j) (v i) = 0
          rw [← hb i, hB]; rcases j with j | j <;> simp [W]
        exact LinearMap.congr_fun this u
      · funext p
        change B _ _ = f p
        rw [hB]; simp [W, g, p.2]
  rw [(LinearEquiv.ofBijective T hT).finrank_eq, Module.finrank_fintype_fun_eq_card]
  obtain rfl : m = 4 - k := by omega
  have hk : k ≤ 4 := by omega
  clear * - hk
  interval_cases k <;> decide

/-- Proposition `prop:hidden`, for Hermitian matrices in place of closures: if `ρ_1, …, ρ_k` are linearly independent over the reals, the
`F` of trace 0 with `F ρ_i + ρ_i Fᴴ = 0` for all `i` form a real vector space of dimension `(4 - k).choose 2`. -/
theorem hidden_hermitian {k : ℕ} {ρ : Fin k → M} (hρ : ∀ i, (ρ i).IsHermitian) (hi : LinearIndependent ℝ ρ) :
    Module.finrank ℝ (hidden ρ) = (4 - k).choose 2 := by
  have h : ∀ i, ∃ v, hv v = ρ i := fun i => by
    obtain ⟨t, x, y, z, h⟩ := (isHermitian_iff _).1 (hρ i)
    exact ⟨![t, x, y, z], h.symm⟩
  choose v hv' using h
  obtain rfl : (fun i => hv (v i)) = ρ := funext hv'
  rw [finrank_hidden, finrank_skew]
  exact LinearIndependent.of_comp hv hi

/-- Proposition `prop:hidden`: for closures `ρ_i = J_i J_iᴴ`, `i = 1, …, k`, that are linearly independent over the reals, the `F` of trace 0 with
`F ρ_i + ρ_i Fᴴ = 0` for all `i` form a real vector space of dimension `(4 - k).choose 2`, that is `3`, `1`, `0` for `k = 1, 2, 3`. The elements
`h f` with real `f` satisfy the equation for every closure. No `ρ_i` has to be time-like. -/
theorem hidden_dim :
    (∀ (k : ℕ) (J : Fin k → M), LinearIndependent ℝ (fun i => rho (J i)) →
      Module.finrank ℝ (hidden fun i => rho (J i)) = (4 - k).choose 2) ∧
    ((4 - 1).choose 2 = 3 ∧ (4 - 2).choose 2 = 1 ∧ (4 - 3).choose 2 = 0) ∧
    ∀ (f : ℝ) (J : M), ((I * f) • (1 : M)) * rho J + rho J * ((I * f) • (1 : M))ᴴ = 0 := by
  refine ⟨fun k J h => hidden_hermitian (fun i => rho_isHermitian _) h, by decide, fun f J => ?_⟩
  rw [conjTranspose_smul, conjTranspose_one, smul_mul_assoc, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, ← add_smul]
  simp

/-- The premise of `prop:hidden` can be met for every `k` up to 4: here with light-like closures only. -/
theorem hidden_premise {k : ℕ} (hk : k ≤ 4) :
    ∃ J : Fin k → M, (∀ i, (J i).det = 0) ∧ LinearIndependent ℝ fun i => rho (J i) := by
  let J : Fin 4 → M := ![!![1, 0; 0, 0], !![0, 0; 0, 1], !![1, 0; 1, 0], !![1, 0; I, 0]]
  have h4 : LinearIndependent ℝ fun i => rho (J i) := by
    rw [Fintype.linearIndependent_iff]
    intro g hg
    rw [Fin.sum_univ_four] at hg
    have a := congrFun (congrFun hg 0) 0
    have b := congrFun (congrFun hg 0) 1
    have c := congrFun (congrFun hg 1) 1
    simp [J, rho, Matrix.vecMul, dotProduct, Fin.sum_univ_two] at a b c
    have a' := congrArg Complex.re a
    have b1 := congrArg Complex.re b
    have b2 := congrArg Complex.im b
    have c' := congrArg Complex.re c
    simp at a' b1 b2 c'
    intro i; fin_cases i <;> simp <;> linarith
  have hd : ∀ j, (J j).det = 0 := fun j => by fin_cases j <;> simp [J, det_fin_two]
  exact ⟨fun i => J (Fin.castLE hk i), fun i => hd _, h4.comp _ (Fin.castLE_injective hk)⟩

end CausalDynamics.Forms
