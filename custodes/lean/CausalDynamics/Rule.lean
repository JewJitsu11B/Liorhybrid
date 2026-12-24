import CausalDynamics.Core
import Mathlib.LinearAlgebra.Matrix.Rank

/-! # The source rule in the frame of the accumulated closures

`U` is the accumulated closure, `T` the law's output, `X = Tᴴ U⁻¹ T` the closure of `T` read in `U`. The rule `J' = T (b X + r tr(X) 1)` is an
assumption of the draft; this file proves what the rule implies and which conditions leave only this form. No statement here says that `U` is a
metric or that the conditions hold in nature. -/

open Matrix Complex Custodes.BoostFlow
open scoped ComplexOrder

namespace CausalDynamics.Rule

/-! ## 1. The determinant of a sum of closures counts disagreement -/

section Pairs

variable {ι : Type*}

/-- `u ∧ v`, zero exactly if the two directions agree or one vector is zero. -/
def wedge (u v : Fin 2 → ℂ) : ℂ := u 0 * v 1 - u 1 * v 0

theorem wedge_self (u : Fin 2 → ℂ) : wedge u u = 0 := by rw [wedge]; ring

theorem normSq_wedge_comm (u v : Fin 2 → ℂ) : normSq (wedge u v) = normSq (wedge v u) := by
  rw [← normSq_neg (wedge v u)]; congr 1; rw [wedge, wedge]; ring

/-- `∑ w_i u_i u_iᴴ`. -/
def closureSum {n : ℕ} (s : Finset ι) (w : ι → ℝ) (u : ι → Fin n → ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  ∑ i ∈ s, (w i : ℂ) • vecMulVec (u i) (star (u i))

theorem closureSum_apply {n : ℕ} (s : Finset ι) (w : ι → ℝ) (u : ι → Fin n → ℂ) (a b : Fin n) :
    closureSum s w u a b = ∑ i ∈ s, (w i : ℂ) * (u i a * star (u i b)) := by
  simp [closureSum, Matrix.sum_apply, vecMulVec_apply]

/-- Sum over ordered pairs. The weights are any real numbers. -/
theorem two_det_closureSum (s : Finset ι) (w : ι → ℝ) (u : ι → Fin 2 → ℂ) :
    2 * (closureSum s w u).det = ((∑ i ∈ s, ∑ j ∈ s, w i * w j * normSq (wedge (u i) (u j)) : ℝ) : ℂ) := by
  have h1 : ∀ f g : ι → ℂ, (∑ i ∈ s, f i) * (∑ i ∈ s, g i) = ∑ i ∈ s, ∑ j ∈ s, f i * g j := fun f g => Finset.sum_mul_sum _ _ _ _
  have h2 : ∀ f g : ι → ℂ, (∑ i ∈ s, f i) * (∑ i ∈ s, g i) = ∑ i ∈ s, ∑ j ∈ s, f j * g i := fun f g => by rw [h1, Finset.sum_comm]
  rw [det_fin_two, two_mul]
  simp only [closureSum_apply]
  nth_rewrite 1 [h1, h1]
  rw [h2, h2]
  push_cast
  simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [← mul_conj, wedge]
  simp only [map_sub, map_mul, ← starRingEnd_apply]
  ring

/-- `det (∑ w_i u_i u_iᴴ) = ∑_{i<j} w_i w_j |u_i ∧ u_j|²`. -/
theorem det_closureSum [LinearOrder ι] (s : Finset ι) (w : ι → ℝ) (u : ι → Fin 2 → ℂ) :
    (closureSum s w u).det = ((∑ i ∈ s, ∑ j ∈ s with i < j, w i * w j * normSq (wedge (u i) (u j)) : ℝ) : ℂ) := by
  set f : ι → ι → ℝ := fun i j => w i * w j * normSq (wedge (u i) (u j)) with hf
  have hs : ∀ i j, f i j = f j i := fun i j => by simp only [hf]; rw [normSq_wedge_comm]; ring
  have h0 : ∀ i, f i i = 0 := fun i => by simp [hf, wedge_self]
  have h : ∑ i ∈ s, ∑ j ∈ s, f i j = 2 * ∑ i ∈ s, ∑ j ∈ s with i < j, f i j := by
    have h3 : ∀ i j, f i j = (if i < j then f i j else 0) + (if j < i then f j i else 0) := fun i j => by
      rcases lt_trichotomy i j with h | rfl | h
      · simp [h, h.not_gt]
      · simp [h0]
      · simp [h, h.not_gt, hs i j]
    simp only [Finset.sum_filter]
    calc _ = ∑ i ∈ s, ∑ j ∈ s, ((if i < j then f i j else 0) + (if j < i then f j i else 0)) :=
          Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => h3 i j
      _ = _ := by
          simp only [Finset.sum_add_distrib]
          rw [two_mul]; congr 1; exact Finset.sum_comm
  have h2 := two_det_closureSum s w u
  rw [show (∑ i ∈ s, ∑ j ∈ s, w i * w j * normSq (wedge (u i) (u j))) = ∑ i ∈ s, ∑ j ∈ s, f i j from rfl, h] at h2
  rw [ofReal_mul, ofReal_ofNat] at h2
  exact mul_left_cancel₀ two_ne_zero h2

/-- With positive weights the sum is singular exactly if all directions agree pairwise. -/
theorem det_closureSum_eq_zero_iff (s : Finset ι) {w : ι → ℝ} (hw : ∀ i ∈ s, 0 < w i) (u : ι → Fin 2 → ℂ) :
    (closureSum s w u).det = 0 ↔ ∀ i ∈ s, ∀ j ∈ s, wedge (u i) (u j) = 0 := by
  have hn : ∀ i ∈ s, ∀ j ∈ s, 0 ≤ w i * w j * normSq (wedge (u i) (u j)) := fun i hi j hj =>
    mul_nonneg (mul_pos (hw i hi) (hw j hj)).le (normSq_nonneg _)
  rw [show (closureSum s w u).det = 0 ↔ 2 * (closureSum s w u).det = 0 by simp, two_det_closureSum, ofReal_eq_zero,
    Finset.sum_eq_zero_iff_of_nonneg fun i hi => Finset.sum_nonneg (hn i hi)]
  refine forall₂_congr fun i hi => ?_
  rw [Finset.sum_eq_zero_iff_of_nonneg (hn i hi)]
  refine forall₂_congr fun j hj => ?_
  rw [mul_eq_zero, or_iff_right (mul_pos (hw i hi) (hw j hj)).ne', normSq_eq_zero]

end Pairs

/-! ## 2. The kernel of a sum of positive terms -/

section Kernel

variable {ι : Type*} {n : ℕ}

theorem closureSum_mulVec (s : Finset ι) (w : ι → ℝ) (a : ι → Fin n → ℂ) (x : Fin n → ℂ) :
    closureSum s w a *ᵥ x = ∑ k ∈ s, ((w k : ℂ) * (star (a k) ⬝ᵥ x)) • a k := by
  ext i
  simp only [mulVec, dotProduct, closureSum_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul, Finset.mul_sum, Pi.star_apply]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring

/-- `x` is in the kernel of `∑ c_k a_k a_kᴴ`, `c_k > 0`, exactly if it is orthogonal to every `a_k`. Any size, any finite number of terms. -/
theorem closureSum_mulVec_eq_zero_iff (s : Finset ι) {c : ι → ℝ} (hc : ∀ k ∈ s, 0 < c k) (a : ι → Fin n → ℂ) (x : Fin n → ℂ) :
    closureSum s c a *ᵥ x = 0 ↔ ∀ k ∈ s, star (a k) ⬝ᵥ x = 0 := by
  constructor
  · intro h
    have h1 : star x ⬝ᵥ (closureSum s c a *ᵥ x) = ((∑ k ∈ s, c k * normSq (star (a k) ⬝ᵥ x) : ℝ) : ℂ) := by
      rw [closureSum_mulVec, dotProduct_sum]
      push_cast
      refine Finset.sum_congr rfl fun k _ => ?_
      have : star x ⬝ᵥ a k = star (star (a k) ⬝ᵥ x) := star_dotProduct _ _
      rw [dotProduct_smul, this, smul_eq_mul, ← mul_conj, starRingEnd_apply]; ring
    rw [h, dotProduct_zero, eq_comm, ofReal_eq_zero,
      Finset.sum_eq_zero_iff_of_nonneg fun k hk => mul_nonneg (hc k hk).le (normSq_nonneg _)] at h1
    intro k hk
    have := h1 k hk
    rwa [mul_eq_zero, or_iff_right (hc k hk).ne', normSq_eq_zero] at this
  · intro h
    rw [closureSum_mulVec]
    exact Finset.sum_eq_zero fun k hk => by rw [h k hk, mul_zero, zero_smul]

/-- The sum is invertible exactly if the `a_k` span the whole space. -/
theorem isUnit_closureSum_iff (s : Finset ι) {c : ι → ℝ} (hc : ∀ k ∈ s, 0 < c k) (a : ι → Fin n → ℂ) :
    IsUnit (closureSum s c a) ↔ Submodule.span ℂ (a '' s) = ⊤ := by
  rw [isUnit_iff_isUnit_det, isUnit_iff_ne_zero, ← not_iff_not, not_not, ← exists_mulVec_eq_zero_iff]
  simp only [closureSum_mulVec_eq_zero_iff s hc]
  constructor
  · rintro ⟨x, hx, h⟩ ht
    let f : (Fin n → ℂ) →ₗ[ℂ] ℂ := dotProductBilin ℂ ℂ (star x)
    have hf : ∀ v, f v = star x ⬝ᵥ v := fun _ => rfl
    have hle : Submodule.span ℂ (a '' s) ≤ LinearMap.ker f := by
      rw [Submodule.span_le]
      rintro _ ⟨k, hk, rfl⟩
      rw [SetLike.mem_coe, LinearMap.mem_ker, hf]
      have : star x ⬝ᵥ a k = star (star (a k) ⬝ᵥ x) := star_dotProduct _ _
      rw [this, h k hk, star_zero]
    rw [ht] at hle
    exact hx (dotProduct_star_self_eq_zero.mp (hle (Submodule.mem_top (x := x))))
  · intro ht
    obtain ⟨f, hf, hle⟩ := Submodule.exists_le_ker_of_lt_top _ (lt_top_iff_ne_top.mpr ht)
    have hv : ∀ v, f v = ∑ i, v i * f (Pi.single i 1) := fun v => by
      conv_lhs => rw [pi_eq_sum_univ' v]
      simp [map_sum]
    refine ⟨fun i => star (f (Pi.single i 1)), fun h0 => hf ?_, fun k hk => ?_⟩
    · ext i
      have := congrFun h0 i
      simpa using this
    · have h1 : f (a k) = 0 := hle (Submodule.subset_span ⟨k, hk, rfl⟩)
      rw [hv] at h1
      have h2 := congrArg star h1
      rw [star_zero, star_sum] at h2
      rw [← h2, dotProduct]
      exact Finset.sum_congr rfl fun i _ => by rw [star_mul', Pi.star_apply]

end Kernel

/-! ## 3. The rule, and light-like outputs -/

section General

variable {n : ℕ}

/-- The closure of `T` read in `U`, `X = Tᴴ U⁻¹ T`. -/
noncomputable def read (T U : Matrix (Fin n) (Fin n) ℂ) : Matrix (Fin n) (Fin n) ℂ := Tᴴ * U⁻¹ * T

/-- The rule `T (b X + r tr(X) 1)`. The draft's form `b T (X + ρ tr(X) 1)` is `r = b ρ`; `b = 0` is `J' ∝ T`. -/
noncomputable def rule (b r : ℂ) (T U : Matrix (Fin n) (Fin n) ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  T * (b • read T U + (r * (read T U).trace) • 1)

/-- `T = u vᵀ`: `T Y T = tr(Y T) T` for every `Y`. -/
theorem outer_mul_mul (u v : Fin n → ℂ) (Y : Matrix (Fin n) (Fin n) ℂ) :
    vecMulVec u v * Y * vecMulVec u v = (Y * vecMulVec u v).trace • vecMulVec u v := by
  ext i j
  simp only [Matrix.mul_apply, vecMulVec_apply, trace, diag, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring

/-- A matrix of rank one is an outer product. -/
theorem exists_outer {T : Matrix (Fin n) (Fin n) ℂ} (hT : T.rank ≤ 1) : ∃ u v, T = vecMulVec u v := by
  obtain ⟨u, hu⟩ := finrank_le_one_iff.mp hT
  have h : ∀ j, ∃ c : ℂ, c • (u : Fin n → ℂ) = T.col j := fun j => by
    obtain ⟨c, hc⟩ := hu ⟨T.col j, ⟨Pi.single j 1, by simp⟩⟩
    exact ⟨c, congrArg Subtype.val hc⟩
  choose v hv using h
  refine ⟨u, v, ?_⟩
  ext i j
  have := congrFun (hv j) i
  simp only [Pi.smul_apply, smul_eq_mul, col_apply] at this
  rw [vecMulVec_apply, ← this, mul_comm]

/-- In size 2 "light-like", `det T = 0`, is rank at most one. -/
theorem rank_le_one_of_det {T : M} (hT : T.det = 0) : T.rank ≤ 1 := by
  obtain ⟨v, hv, h⟩ := exists_mulVec_eq_zero_iff.mpr hT
  have h1 := T.mulVecLin.finrank_range_add_finrank_ker
  have h2 : 1 ≤ Module.finrank ℂ (LinearMap.ker T.mulVecLin) :=
    Submodule.one_le_finrank_iff.mpr fun h0 => hv ((Submodule.mem_bot ℂ).mp (h0 ▸ (LinearMap.mem_ker.mpr h : v ∈ LinearMap.ker T.mulVecLin)))
  have h3 : Module.finrank ℂ (Fin 2 → ℂ) = 2 := by simp
  rw [Matrix.rank]
  omega

/-- If `T` has rank at most one, `T X = tr(X) T` for `X = Tᴴ S T`. `S` need not be Hermitian. Any size. -/
theorem mul_closure_of_rank_le_one {T : Matrix (Fin n) (Fin n) ℂ} (hT : T.rank ≤ 1) (S : Matrix (Fin n) (Fin n) ℂ) :
    T * (Tᴴ * S * T) = (Tᴴ * S * T).trace • T := by
  obtain ⟨u, v, rfl⟩ := exists_outer hT
  rw [← Matrix.mul_assoc]
  exact outer_mul_mul u v _

/-- For a light-like output every rule of the family gives a multiple of `T`; the constants enter only through `b + r`. -/
theorem rule_of_rank_le_one {T : Matrix (Fin n) (Fin n) ℂ} (hT : T.rank ≤ 1) (b r : ℂ) (U : Matrix (Fin n) (Fin n) ℂ) :
    rule b r T U = ((b + r) * (read T U).trace) • T := by
  have h : T * read T U = (read T U).trace • T := mul_closure_of_rank_le_one hT U⁻¹
  rw [rule, Matrix.mul_add, mul_smul_comm, mul_smul_comm, h, Matrix.mul_one, smul_smul, ← add_smul, add_mul]

/-- Two rules of the family agree up to one factor on a light-like output, if `b + r` is not zero for the second.
With `r = b ρ` the exception is `ρ = -1`, where the rule gives `0`. -/
theorem rules_agree {T : Matrix (Fin n) (Fin n) ℂ} (hT : T.rank ≤ 1) {b r b' r' : ℂ} (h : b' + r' ≠ 0) (U : Matrix (Fin n) (Fin n) ℂ) :
    rule b r T U = ((b + r) / (b' + r')) • rule b' r' T U := by
  rw [rule_of_rank_le_one hT, rule_of_rank_le_one hT, smul_smul, ← mul_assoc, div_mul_cancel₀ _ h]

/-! ## 4. Covariance -/

/-- The closure read in `U` does not see an invertible change of frame. Nothing is asked of `U`; it has its meaning where `U` is invertible. -/
theorem read_covariant {G : Matrix (Fin n) (Fin n) ℂ} (hG : IsUnit G.det) (V T U : Matrix (Fin n) (Fin n) ℂ) :
    read (G * T * V) (G * U * Gᴴ) = Vᴴ * read T U * V := by
  have hG' : IsUnit (Gᴴ).det := by rw [det_conjTranspose]; exact hG.star
  rw [read, read, Matrix.mul_inv_rev, Matrix.mul_inv_rev, conjTranspose_mul, conjTranspose_mul]
  calc _ = Vᴴ * Tᴴ * (Gᴴ * Gᴴ⁻¹) * U⁻¹ * (G⁻¹ * G) * T * V := by simp only [Matrix.mul_assoc]
    _ = _ := by rw [mul_nonsing_inv _ hG', nonsing_inv_mul _ hG]; simp only [Matrix.mul_assoc, Matrix.one_mul]

theorem trace_read_covariant {G V : Matrix (Fin n) (Fin n) ℂ} (hG : IsUnit G.det) (hV : V * Vᴴ = 1) (T U : Matrix (Fin n) (Fin n) ℂ) :
    (read (G * T * V) (G * U * Gᴴ)).trace = (read T U).trace := by
  rw [read_covariant hG, trace_mul_comm, ← Matrix.mul_assoc, hV, Matrix.one_mul]

/-- `rule (G T V, G U Gᴴ) = G rule(T, U) V` for `G` invertible and `V` unitary, for every `b` and `r`; `r = 0` is `T X`. -/
theorem rule_covariant {G V : Matrix (Fin n) (Fin n) ℂ} (hG : IsUnit G.det) (hV : V * Vᴴ = 1) (b r : ℂ) (T U : Matrix (Fin n) (Fin n) ℂ) :
    rule b r (G * T * V) (G * U * Gᴴ) = G * rule b r T U * V := by
  have h : V * (Vᴴ * read T U * V) = read T U * V := by rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hV, Matrix.one_mul]
  rw [rule, rule, trace_read_covariant hG hV, read_covariant hG]
  simp only [Matrix.mul_add, Matrix.add_mul, mul_smul_comm, smul_mul_assoc, Matrix.mul_one, Matrix.mul_assoc] at h ⊢
  rw [h]

end General

/-! ## 5. Real channels stay real -/

/-- `J` is a quaternion: its four channels are real. -/
def IsQuat (J : M) : Prop := ∃ q : Fin 4 → ℝ, J = src fun a => (q a : ℂ)

theorem isQuat_iff (J : M) : IsQuat J ↔ J 1 1 = star (J 0 0) ∧ J 1 0 = -star (J 0 1) := by
  constructor
  · rintro ⟨q, rfl⟩
    rw [src_eq]
    constructor <;> simp [Complex.ext_iff]
  · rintro ⟨h1, h2⟩
    refine ⟨![(J 0 0).re, -(J 0 1).im, -(J 0 1).re, -(J 0 0).im], ?_⟩
    rw [src_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp [h1, h2, Complex.ext_iff]

theorem IsQuat.add {A B : M} (hA : IsQuat A) (hB : IsQuat B) : IsQuat (A + B) := by
  rw [isQuat_iff] at *
  simp only [Matrix.add_apply, hA.1, hA.2, hB.1, hB.2, star_add, neg_add]; simp

theorem IsQuat.smul {A : M} (hA : IsQuat A) (c : ℝ) : IsQuat ((c : ℂ) • A) := by
  rw [isQuat_iff] at *
  simp [hA.1, hA.2]

theorem isQuat_zero : IsQuat 0 := by rw [isQuat_iff]; simp

theorem IsQuat.sum {ι : Type*} (s : Finset ι) {A : ι → M} (h : ∀ i ∈ s, IsQuat (A i)) : IsQuat (∑ i ∈ s, A i) :=
  Finset.sum_induction _ _ (fun _ _ => IsQuat.add) isQuat_zero h

theorem IsQuat.mul {A B : M} (hA : IsQuat A) (hB : IsQuat B) : IsQuat (A * B) := by
  rw [isQuat_iff] at *
  simp only [Matrix.mul_apply, Fin.sum_univ_two, hA.1, hA.2, hB.1, hB.2, star_add, star_mul', star_neg, star_star]
  constructor <;> ring

/-- `|q|²` as the squared length of the first row. -/
noncomputable def len (J : M) : ℝ := normSq (J 0 0) + normSq (J 0 1)

theorem len_nonneg (J : M) : 0 ≤ len J := add_nonneg (normSq_nonneg _) (normSq_nonneg _)

theorem IsQuat.closure {J : M} (h : IsQuat J) : rho J = (len J : ℂ) • 1 ∧ Jᴴ * J = (len J : ℂ) • 1 := by
  rw [isQuat_iff] at h
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [rho, len, Matrix.mul_apply, Fin.sum_univ_two, h.1, h.2, ← mul_conj] <;> ring

/-- `U = c 1` with `c` real: the closure of a quaternion read in `U` is a real multiple of `1`. -/
theorem IsQuat.read {T : M} (hT : IsQuat T) (c : ℝ) : Rule.read T ((c : ℂ) • 1) = ((c⁻¹ * len T : ℝ) : ℂ) • 1 := by
  have h : ((c : ℂ) • (1 : M))⁻¹ = (c : ℂ)⁻¹ • 1 := by
    by_cases hc : (c : ℂ) = 0
    · simp [hc]
    · refine inv_eq_right_inv ?_
      rw [smul_mul_smul_comm, mul_inv_cancel₀ hc, one_smul, Matrix.one_mul]
  rw [Rule.read, h, mul_smul_comm, Matrix.mul_one, smul_mul_assoc, hT.closure.2, smul_smul]
  push_cast; rfl

/-- Real channels and `U = c 1` give `J' = (b + 2 r) (|T|²/c) T`, so `J'` is a real multiple of `T`, a quaternion, and its closure is a nonnegative
multiple of `1`: no direction appears. `c > 0` is the case meant; the identity holds for every real `c` with `0⁻¹ = 0`. -/
theorem rule_quat {T : M} (hT : IsQuat T) (c b r : ℝ) :
    rule b r T ((c : ℂ) • 1) = (((b + 2 * r) * (c⁻¹ * len T) : ℝ) : ℂ) • T ∧ IsQuat (rule b r T ((c : ℂ) • 1)) ∧
      ∃ k : ℝ, 0 ≤ k ∧ rho (rule b r T ((c : ℂ) • 1)) = (k : ℂ) • 1 := by
  have h : rule b r T ((c : ℂ) • 1) = (((b + 2 * r) * (c⁻¹ * len T) : ℝ) : ℂ) • T := by
    rw [rule, hT.read]
    simp only [trace_smul, trace_one, Fintype.card_fin, smul_smul, ← add_smul, mul_smul_comm, Matrix.mul_one, smul_eq_mul]
    congr 1; push_cast; ring
  have hq : IsQuat (rule b r T ((c : ℂ) • 1)) := by rw [h]; exact hT.smul _
  exact ⟨h, hq, _, len_nonneg _, hq.closure.1⟩

/-- The update of the frame keeps the form: closures carried by quaternion links (SU(2) is the case of length 1) add up to a real multiple of `1`. -/
theorem frame_quat {ι : Type*} (s : Finset ι) (w c : ι → ℝ) (hw : ∀ i ∈ s, 0 ≤ w i) (hc : ∀ i ∈ s, 0 ≤ c i) {Q : ι → M}
    (hQ : ∀ i ∈ s, IsQuat (Q i)) {J : M} (hJ : IsQuat J) {p : ℝ} (hp : 0 ≤ p) :
    ∃ k : ℝ, 0 ≤ k ∧ ∑ i ∈ s, (w i : ℂ) • (Q i * ((c i : ℂ) • (1 : M)) * (Q i)ᴴ) + (p : ℂ) • rho J = (k : ℂ) • 1 := by
  refine ⟨∑ i ∈ s, w i * (c i * len (Q i)) + p * len J, add_nonneg (Finset.sum_nonneg fun i hi =>
    mul_nonneg (hw i hi) (mul_nonneg (hc i hi) (len_nonneg _))) (mul_nonneg hp (len_nonneg _)), ?_⟩
  push_cast
  rw [add_smul, Finset.sum_smul, hJ.closure.1, smul_smul]
  congr 1
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [mul_smul_comm, Matrix.mul_one, smul_mul_assoc, ← rho, (hQ i hi).closure.1, smul_smul, smul_smul, mul_assoc]

/-! ## 6. Which rules are left -/

/-- `V` is unitary. -/
def Unit2 (V : M) : Prop := Vᴴ * V = 1

/-- `(1 + e₁ + e₂ + e₃) / 2`, a turn that permutes the three axes. -/
noncomputable def turn : M := (1 / 2 : ℂ) • (1 + qi + qj + qk)

theorem unit2_units : Unit2 qi ∧ Unit2 qj ∧ Unit2 qk ∧ Unit2 turn := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rw [Unit2] <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [turn, qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;> norm_num

/-- `σ₁, σ₂, σ₃`. -/
def s1 : M := !![0, 1; 1, 0]
def s2 : M := !![0, -I; I, 0]
def s3 : M := !![1, 0; 0, -1]

theorem posDef_one_add {s : M} (h : s.IsHermitian) (h2 : s * s = 1) : ((2 : ℝ) • (1 : M) + s).PosDef := by
  have h3 : (1 + s).PosSemidef := by
    have : 1 + s = (1 / 2 : ℝ) • ((1 + s) * (1 + s)ᴴ) := by
      rw [conjTranspose_add, conjTranspose_one, h.eq, Matrix.mul_add, Matrix.add_mul, Matrix.add_mul, h2]
      simp only [Matrix.one_mul, Matrix.mul_one]
      module
    rw [this]
    exact (posSemidef_self_mul_conjTranspose _).smul (by norm_num)
  have : (2 : ℝ) • (1 : M) + s = 1 + (1 + s) := by module
  rw [this]
  exact PosDef.one.add_posSemidef h3

/-- A real-linear map on the closures that respects right unitary factors is `b X + r tr(X) 1`. Only positive definite `X` are used, and only the four
unitary matrices `e₁, e₂, e₃, (1+e₁+e₂+e₃)/2`. -/
theorem linear_covariant (L : M →ₗ[ℝ] M)
    (hL : ∀ V ∈ ({qi, qj, qk, turn} : Set M), ∀ X : M, X.PosDef → L (Vᴴ * X * V) = Vᴴ * L X * V) :
    ∃ b r : ℂ, ∀ X : M, X.IsHermitian → L X = b • X + (r * X.trace) • 1 := by
  have e1 : ∀ V ∈ ({qi, qj, qk, turn} : Set M), L (Vᴴ * V) = Vᴴ * L 1 * V := fun V hV => by
    simpa using hL V hV 1 PosDef.one
  have hU : ∀ V ∈ ({qi, qj, qk, turn} : Set M), Vᴴ * V = 1 := by
    obtain ⟨h1, h2, h3, h4⟩ := unit2_units
    rintro V (rfl | rfl | rfl | rfl) <;> assumption
  have e2 : ∀ V ∈ ({qi, qj, qk, turn} : Set M), ∀ s : M, s.IsHermitian → s * s = 1 → L (Vᴴ * s * V) = Vᴴ * L s * V := by
    intro V hV s hs hs2
    have h := hL V hV _ (posDef_one_add hs hs2)
    have h1 := e1 V hV
    rw [Matrix.mul_add, Matrix.add_mul, map_add, map_add, map_smul, mul_smul_comm, Matrix.mul_one, smul_mul_assoc, map_smul, h1,
      Matrix.mul_add, Matrix.add_mul, mul_smul_comm, smul_mul_assoc] at h
    exact add_left_cancel h
  have hs1 : s1.IsHermitian ∧ s1 * s1 = 1 := by
    constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;> simp [s1, Matrix.mul_apply]
  have hs3 : s3.IsHermitian ∧ s3 * s3 = 1 := by
    constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;> simp [s3, Matrix.mul_apply]
  have mi : qi ∈ ({qi, qj, qk, turn} : Set M) := by simp
  have mk : qk ∈ ({qi, qj, qk, turn} : Set M) := by simp
  have mt : turn ∈ ({qi, qj, qk, turn} : Set M) := by simp
  -- the image of 1
  have a1 := e1 qi mi; rw [hU _ mi] at a1
  have a2 := e1 qk mk; rw [hU _ mk] at a2
  -- the image of σ₃
  have b1 := e2 qk mk s3 hs3.1 hs3.2
  have b2 := e2 qi mi s3 hs3.1 hs3.2
  have c1 : qkᴴ * s3 * qk = s3 := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [s3, qk, Matrix.mul_apply, Fin.sum_univ_two]
  have c2 : qiᴴ * s3 * qi = -s3 := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [s3, qi, Matrix.mul_apply, Fin.sum_univ_two]
  rw [c1] at b1
  rw [c2, map_neg] at b2
  have k01 : ∀ A : M, (qkᴴ * A * qk) 0 1 = -A 0 1 ∧ (qkᴴ * A * qk) 1 0 = -A 1 0 := fun A => by
    constructor <;> simp [qk, Matrix.mul_apply, Fin.sum_univ_two] <;> ring_nf <;> simp
  have k11 : ∀ A : M, (qiᴴ * A * qi) 1 1 = A 0 0 := fun A => by
    simp [qi, Matrix.mul_apply, Fin.sum_univ_two]; ring_nf; simp
  have hone : L 1 = (L 1 0 0) • (1 : M) := by
    have q1 := k01 (L 1); rw [← a2] at q1
    have q2 := k11 (L 1); rw [← a1] at q2
    ext i j
    fin_cases i <;> fin_cases j <;> simp [self_eq_neg.mp q1.1, self_eq_neg.mp q1.2, q2]
  have hthree : L s3 = (L s3 0 0) • s3 := by
    have q1 := k01 (L s3); rw [← b1] at q1
    have q2 := k11 (L s3); rw [← b2] at q2
    have q3 : L s3 1 1 = -L s3 0 0 := by rw [← q2]; simp
    generalize L s3 = A at *
    ext i j
    fin_cases i <;> fin_cases j <;> simp [s3, self_eq_neg.mp q1.1, self_eq_neg.mp q1.2, q3]
  -- the turn carries σ₃ to σ₂ and σ₂ to σ₁
  have t2 : turnᴴ * s3 * turn = s2 := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [s3, s2, turn, qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;> norm_num
  have t1 : turnᴴ * s2 * turn = s1 := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [s1, s2, turn, qi, qj, qk, Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;> norm_num
  have hs2 : s2.IsHermitian ∧ s2 * s2 = 1 := by
    constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;> simp [s2, Matrix.mul_apply]
  have htwo : L s2 = (L s3 0 0) • s2 := by
    have h := e2 turn mt s3 hs3.1 hs3.2
    rw [t2, hthree, mul_smul_comm, smul_mul_assoc, t2] at h
    simpa [s3] using h
  have hfirst : L s1 = (L s3 0 0) • s1 := by
    have h := e2 turn mt s2 hs2.1 hs2.2
    rwa [t1, htwo, mul_smul_comm, smul_mul_assoc, t1] at h
  refine ⟨L s3 0 0, (L 1 0 0 - L s3 0 0) / 2, fun X hX => ?_⟩
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff X).1 hX
  have hp : pos t x y z = t • (1 : M) + x • s1 + y • s2 + z • s3 := by
    rw [pos_eq]; ext i j
    fin_cases i <;> fin_cases j <;> simp [s1, s2, s3] <;> ring
  have htr : (pos t x y z).trace = 2 * t := by rw [pos_eq, trace_fin_two_of]; ring
  rw [htr]
  generalize L 1 0 0 = α at *
  generalize L s3 0 0 = β at *
  rw [hp, map_add, map_add, map_add, map_smul, map_smul, map_smul, map_smul, hone, hfirst, htwo, hthree]
  ext i j
  simp only [Matrix.add_apply, Matrix.smul_apply, real_smul, smul_eq_mul]
  ring

/-- (a) Every invertible change of frame acts on `T` and `U` together. -/
def FrameCov (F : M → M → M) : Prop :=
  ∀ G T U : M, IsUnit G.det → IsUnit T.det → U.PosDef → F (G * T) (G * U * Gᴴ) = G * F T U

/-- (b) A common unitary right factor passes through. -/
def RightCov (F : M → M → M) : Prop :=
  ∀ V T U : M, Unit2 V → IsUnit T.det → U.PosDef → F (T * V) U = F T U * V

/-- (c) Apart from `T` itself, with any dependence on it, the present enters through `X = Tᴴ U⁻¹ T`, real-linearly. -/
def ClosureLinear (F : M → M → M) : Prop :=
  ∃ B : M → M →ₗ[ℝ] M, ∀ T U : M, IsUnit T.det → U.PosDef → F T U = B T (read T U)

theorem posDef_congr {A X : M} (hA : IsUnit A.det) (hX : X.PosDef) : (Aᴴ * X * A).PosDef :=
  hX.conjTranspose_mul_mul_same (mulVec_injective_of_isUnit ((isUnit_iff_isUnit_det _).mpr hA))

theorem posDef_read {T U : M} (hT : IsUnit T.det) (hU : U.PosDef) : (read T U).PosDef := posDef_congr hT hU.inv

/-- Condition (a) alone: `F(T, U) = T F(1, X⁻¹)`, so left of `T` nothing can stand. -/
theorem FrameCov.form {F : M → M → M} (ha : FrameCov F) {T U : M} (hT : IsUnit T.det) (hU : U.PosDef) :
    F T U = T * F 1 (read T U)⁻¹ := by
  have hT' : IsUnit (Tᴴ).det := by rw [det_conjTranspose]; exact hT.star
  have h := ha T 1 (read T U)⁻¹ hT (by simp) (posDef_read hT hU).inv
  have hu : IsUnit U.det := (isUnit_iff_isUnit_det _).mp hU.isUnit
  have h2 : T * (read T U)⁻¹ * Tᴴ = U := by
    rw [read, Matrix.mul_inv_rev, Matrix.mul_inv_rev, nonsing_inv_nonsing_inv _ hu]
    calc _ = (T * T⁻¹) * U * (Tᴴ⁻¹ * Tᴴ) := by simp only [Matrix.mul_assoc]
      _ = U := by rw [mul_nonsing_inv _ hT, nonsing_inv_mul _ hT', Matrix.one_mul, Matrix.mul_one]
  rwa [Matrix.mul_one, h2] at h

theorem Unit2.right {V : M} (hV : Unit2 V) : V * Vᴴ = 1 := mul_eq_one_comm.mp hV

theorem Unit2.isUnit {V : M} (hV : Unit2 V) : IsUnit V.det := (isUnit_iff_isUnit_det _).mp ⟨⟨V, Vᴴ, hV.right, hV⟩, rfl⟩

/-- Conditions (a) and (b): `g(X) = F(1, X⁻¹)` is carried along by every unitary matrix. -/
theorem turn_form {F : M → M → M} (ha : FrameCov F) (hb : RightCov F) {V X : M} (hV : Unit2 V) (hX : X.PosDef) :
    F 1 (Vᴴ * X * V)⁻¹ = Vᴴ * F 1 X⁻¹ * V := by
  have hV' : IsUnit (Vᴴ).det := by rw [det_conjTranspose]; exact hV.isUnit.star
  have h1 : (Vᴴ * X * V)⁻¹ = Vᴴ * X⁻¹ * Vᴴᴴ := by
    rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, inv_eq_left_inv hV, inv_eq_left_inv hV.right, conjTranspose_conjTranspose, Matrix.mul_assoc]
  have h2 := ha Vᴴ V X⁻¹ hV' hV.isUnit hX.inv
  have h3 := hb V 1 X⁻¹ hV (by simp) hX.inv
  rw [Matrix.one_mul] at h3
  rw [hV, h3, ← Matrix.mul_assoc] at h2
  rw [h1, h2]

/-- The classification in the linear form: on invertible `T` and positive definite `U`, conditions (a), (b), (c) hold together exactly for the
two-parameter family `T (b X + r tr(X) 1)`. The constants are complex. -/
theorem rule_forced_iff (F : M → M → M) :
    (FrameCov F ∧ RightCov F ∧ ClosureLinear F) ↔
      ∃ b r : ℂ, ∀ T U : M, IsUnit T.det → U.PosDef → F T U = rule b r T U := by
  constructor
  · rintro ⟨ha, hb, B, hB⟩
    have hL : ∀ X : M, X.PosDef → F 1 X⁻¹ = B 1 X := fun X hX => by
      rw [hB 1 X⁻¹ (by simp) hX.inv, read, conjTranspose_one, Matrix.one_mul, Matrix.mul_one,
        nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).mp hX.isUnit)]
    obtain ⟨b, r, h⟩ := linear_covariant (B 1) fun V hV X hX => by
      have hu : Unit2 V := by
        obtain ⟨h1, h2, h3, h4⟩ := unit2_units
        rcases hV with rfl | rfl | rfl | rfl <;> assumption
      rw [← hL _ (posDef_congr hu.isUnit hX), ← hL _ hX, turn_form ha hb hu hX]
    refine ⟨b, r, fun T U hT hU => ?_⟩
    have hp := posDef_read hT hU
    rw [ha.form hT hU, hL _ hp, h _ hp.isHermitian, rule]
  · rintro ⟨b, r, h⟩
    refine ⟨fun G T U hG hT hU => ?_, fun V T U hV hT hU => ?_, ?_⟩
    · have hU' : (G * U * Gᴴ).PosDef := by
        have := posDef_congr (A := Gᴴ) (by rw [det_conjTranspose]; exact hG.star) hU
        rwa [conjTranspose_conjTranspose] at this
      rw [h _ _ (by rw [det_mul]; exact hG.mul hT) hU', h _ _ hT hU]
      simpa using rule_covariant hG (V := 1) (by simp) b r T U
    · rw [h _ _ (by rw [det_mul]; exact hT.mul hV.isUnit) hU, h _ _ hT hU]
      simpa using rule_covariant (G := 1) (by simp) hV.right b r T U
    · refine ⟨fun T => (LinearMap.mulLeft ℝ T).comp (b • LinearMap.id +
        ((r • (traceLinearMap (Fin 2) ℂ ℂ)).restrictScalars ℝ).smulRight (1 : M)), fun T U hT hU => ?_⟩
      rw [h _ _ hT hU, rule]
      simp

/-- A matrix that every unitary symmetry of a Hermitian `X` leaves alone is `a 1 + b X`. -/
theorem commutant {X A : M} (hX : X.IsHermitian) (h : ∀ V : M, Unit2 V → Vᴴ * X * V = X → Vᴴ * A * V = A) :
    ∃ a b : ℂ, A = a • 1 + b • X := by
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff X).1 hX
  by_cases hd : x ^ 2 + y ^ 2 + z ^ 2 = 0
  · have hx : x = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hy : y = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hz : z = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    subst hx hy hz
    have h1 : pos t 0 0 0 = (t : ℂ) • (1 : M) := by simp [pos]
    have h2 : ∀ V : M, Unit2 V → Vᴴ * A * V = A := fun V hV => h V hV (by
      rw [h1, mul_smul_comm, Matrix.mul_one, smul_mul_assoc, hV])
    have q1 := h2 qi unit2_units.1
    have q2 := h2 qk unit2_units.2.2.1
    have p00 : A 1 1 = A 0 0 := by
      conv_lhs => rw [← q1]
      simp [qi, Matrix.mul_apply, Fin.sum_univ_two]; ring_nf; simp
    have p01 : A 0 1 = -A 0 1 := by
      conv_lhs => rw [← q2]
      simp [qk, Matrix.mul_apply, Fin.sum_univ_two]; ring_nf; simp
    have p10 : A 1 0 = -A 1 0 := by
      conv_lhs => rw [← q2]
      simp [qk, Matrix.mul_apply, Fin.sum_univ_two]; ring_nf; simp
    refine ⟨A 0 0, 0, ?_⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [p00, self_eq_neg.mp p01, self_eq_neg.mp p10]
  · have hd0 : 0 < x ^ 2 + y ^ 2 + z ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm hd)
    set d := √(x ^ 2 + y ^ 2 + z ^ 2) with hdd
    have hdp : 0 < d := Real.sqrt_pos.mpr hd0
    have hd2 : d * d = x ^ 2 + y ^ 2 + z ^ 2 := Real.mul_self_sqrt hd0.le
    set H : M := pos 0 x y z with hH
    have hHh : Hᴴ = H := (isHermitian_iff H).2 ⟨0, x, y, z, rfl⟩
    have hHH : H * H = ((d * d : ℝ) : ℂ) • 1 := by
      rw [hd2, hH, pos_eq]; ext i j
      fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two] <;> ring_nf <;> simp
    have hXH : pos t x y z = (t : ℂ) • 1 + H := by rw [hH, pos, pos]; simp
    have hdc : (d : ℂ) ≠ 0 := ofReal_ne_zero.mpr hdp.ne'
    set V : M := (d : ℂ)⁻¹ • H with hV
    have hVh : Vᴴ = V := by rw [hV, conjTranspose_smul, hHh]; simp
    have hVV : V * V = 1 := by
      rw [hV, smul_mul_smul_comm, hHH, smul_smul]; push_cast
      rw [show (d : ℂ)⁻¹ * (d : ℂ)⁻¹ * (d * d) = 1 by field_simp, one_smul]
    have hVH : V * H = H * V := by rw [hV, mul_smul_comm, smul_mul_assoc]
    clear_value V
    have hVX : V * pos t x y z = pos t x y z * V := by
      rw [hXH, Matrix.mul_add, Matrix.add_mul, hVH, mul_smul_comm, smul_mul_assoc, Matrix.mul_one, Matrix.one_mul]
    have hA := h V (by rw [Unit2, hVh, hVV]) (by rw [hVh, hVX, Matrix.mul_assoc, hVV, Matrix.mul_one])
    have hc : A * H = H * A := by
      have h1 : A * V = V * A := by
        calc A * V = V * V * (A * V) := by rw [hVV, Matrix.one_mul]
          _ = V * (Vᴴ * A * V) := by rw [hVh]; simp only [Matrix.mul_assoc]
          _ = V * A := by rw [hA]
      have h2 : H = (d : ℂ) • V := by rw [hV, smul_smul, mul_inv_cancel₀ hdc, one_smul]
      rw [h2, mul_smul_comm, smul_mul_assoc, h1]
    have hD : (z : ℂ) ^ 2 + (x - I * y) * (x + I * y) ≠ 0 := by
      have : (z : ℂ) ^ 2 + (x - I * y) * (x + I * y) = ((d * d : ℝ) : ℂ) := by
        rw [hd2]; push_cast; linear_combination (-(y : ℂ) ^ 2) * I_sq
      rw [this]; exact ofReal_ne_zero.mpr (mul_pos hdp hdp).ne'
    have g00 := congrFun (congrFun hc 0) 0
    have g01 := congrFun (congrFun hc 0) 1
    have g10 := congrFun (congrFun hc 1) 0
    simp only [hH, pos_eq, Matrix.mul_apply, Fin.sum_univ_two, of_apply, cons_val', cons_val_zero, cons_val_one, cons_val_fin_one,
      ofReal_zero, zero_add, zero_sub] at g00 g01 g10
    rw [pos_eq]
    generalize (x : ℂ) - I * y = w at *
    generalize (x : ℂ) + I * y = w' at *
    generalize (z : ℂ) = z' at *
    set b : ℂ := ((A 0 0 - A 1 1) * z' + A 0 1 * w' + A 1 0 * w) / (2 * (z' ^ 2 + w * w')) with hb
    have hbD : b * (2 * (z' ^ 2 + w * w')) = (A 0 0 - A 1 1) * z' + A 0 1 * w' + A 1 0 * w :=
      div_mul_cancel₀ _ (mul_ne_zero two_ne_zero hD)
    have hD2 := mul_ne_zero (two_ne_zero (α := ℂ)) hD
    have bz : 2 * (b * z') = A 0 0 - A 1 1 := mul_right_cancel₀ hD2 (by
      linear_combination 2 * z' * hbD - w' * g01 + w * g10)
    have bw : b * w = A 0 1 := mul_right_cancel₀ hD2 (by
      linear_combination w * hbD + z' * g01 - w * g00)
    have bw' : b * w' = A 1 0 := mul_right_cancel₀ hD2 (by
      linear_combination w' * hbD - z' * g10 + w' * g00)
    refine ⟨(A 0 0 + A 1 1) / 2 - b * t, b, ?_⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [bw, bw']
    · linear_combination (-1 / 2 : ℂ) * bz
    · linear_combination (1 / 2 : ℂ) * bz

/-- Without condition (c): at each `T` and `U` the next source is `T (a 1 + b X)`. That `a` and `b` can be written as functions of `tr X` and
`det X` alone is not proved here. -/
theorem rule_form_without_linearity {F : M → M → M} (ha : FrameCov F) (hb : RightCov F) {T U : M} (hT : IsUnit T.det) (hU : U.PosDef) :
    ∃ a b : ℂ, F T U = T * (a • 1 + b • read T U) := by
  have hp := posDef_read hT hU
  obtain ⟨a, b, h⟩ := commutant (A := F 1 (read T U)⁻¹) hp.isHermitian fun V hV hX => by
    rw [← turn_form ha hb hV hp, hX]
  exact ⟨a, b, by rw [ha.form hT hU, h]⟩

end CausalDynamics.Rule
