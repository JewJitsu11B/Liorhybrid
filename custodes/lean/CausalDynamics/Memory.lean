import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.FDeriv.Pi
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import CausalDynamics.Core

/-! # Exclusion 5: past-only memory from one history

`Theorem thm:memory` and `Proposition prop:ways` of the working draft. A history is a function `q : ι → V` on a finite set of times;
the configuration at one time is a point of a real normed space `V`, so it may have any number of components. -/

open Matrix Function

namespace CausalDynamics

section Partial

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
  {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The partial derivative `∂f/∂q_b` at the history `q`: only the configuration at time `b` is varied. -/
noncomputable def pd (f : (ι → V) → F) (b : ι) (q : ι → V) : V →L[ℝ] F :=
  fderiv ℝ (fun v => f (update q b v)) (q b)

/-- `f` depends on the configuration at time `b`: a change of `q_b` alone can change its value. -/
def Uses (f : (ι → V) → F) (b : ι) : Prop := ∃ (q : ι → V) (v : V), f (update q b v) ≠ f q

theorem hasFDerivAt_partial {f : (ι → V) → F} {q : ι → V} (hf : DifferentiableAt ℝ f q) (b : ι) :
    HasFDerivAt (fun v => f (update q b v)) ((fderiv ℝ f q).comp (ContinuousLinearMap.single ℝ (fun _ => V) b)) (q b) := by
  have h : HasFDerivAt (update q b) (ContinuousLinearMap.single ℝ (fun _ => V) b) (q b) := by
    convert hasFDerivAt_update q (q b) using 1
    ext v i
    by_cases hi : i = b
    · subst hi; simp
    · simp [hi]
  have hf' : HasFDerivAt f (fderiv ℝ f q) (update q b (q b)) := by simpa using hf.hasFDerivAt
  exact hf'.comp (q b) h

theorem pd_eq {f : (ι → V) → F} {q : ι → V} (hf : DifferentiableAt ℝ f q) (b : ι) :
    pd f b q = (fderiv ℝ f q).comp (ContinuousLinearMap.single ℝ (fun _ => V) b) := (hasFDerivAt_partial hf b).fderiv

theorem uses_iff {f : (ι → V) → F} (hf : Differentiable ℝ f) (b : ι) : Uses f b ↔ ∃ q, pd f b q ≠ 0 := by
  constructor
  · rintro ⟨q, v, h⟩
    by_contra hc
    push Not at hc
    refine h ?_
    have key : ∀ x, HasFDerivAt (fun v => f (update q b v)) (0 : V →L[ℝ] F) x := by
      intro x
      have h1 := hasFDerivAt_partial (hf (update q b x)) b
      rw [← pd_eq (hf _), hc] at h1
      simpa using h1
    have := is_const_of_fderiv_eq_zero (𝕜 := ℝ) (fun x => (key x).differentiableAt) (fun x => (key x).fderiv) v (q b)
    simpa using this
  · rintro ⟨q, h⟩
    by_contra hc
    simp only [Uses, not_exists, not_not] at hc
    refine h ?_
    have : (fun v => f (update q b v)) = fun _ => f q := funext (hc q)
    simp [pd, this]

omit [NormedAddCommGroup V] [NormedSpace ℝ V] [NormedAddCommGroup F] [NormedSpace ℝ F] in
/-- A function that uses only the time `a` has equal values at histories that agree at `a`. -/
theorem eq_of_not_uses {f : (ι → V) → F} {a : ι} (h : ∀ b, b ≠ a → ¬ Uses f b) {q q' : ι → V} (ha : q a = q' a) :
    f q = f q' := by
  have key : ∀ s : Finset ι, a ∉ s → f (fun i => if i ∈ s then q' i else q i) = f q := by
    intro s
    induction s using Finset.induction_on with
    | empty => intro _; simp
    | insert b s hb ih =>
      intro has
      have hba : b ≠ a := by rintro rfl; simp at has
      have h1 := h b hba
      simp only [Uses, not_exists, not_not] at h1
      rw [← ih (fun h => has (Finset.mem_insert_of_mem h)), ← h1 (fun i => if i ∈ s then q' i else q i) (q' b)]
      congr 1
      ext i
      by_cases hi : i = b
      · subst hi; simp
      · simp [hi]
  rw [← key (Finset.univ.erase a) (by simp)]
  congr 1
  ext i
  by_cases hi : i = a
  · subst hi; simp [ha]
  · simp [hi]

variable {S : (ι → V) → ℝ}

theorem contDiff_pd (hS : ContDiff ℝ 2 S) (a : ι) : ContDiff ℝ 1 (pd S a) := by
  have h : pd S a = fun q => (fderiv ℝ S q).comp (ContinuousLinearMap.single ℝ (fun _ => V) a) :=
    funext fun q => pd_eq (hS.differentiable (by norm_num) q) a
  rw [h]
  exact (hS.fderiv_right (m := 1) (by norm_num)).clm_comp contDiff_const

/-- The second partial derivatives of an action commute. -/
theorem pd_pd_symm (hS : ContDiff ℝ 2 S) (a b : ι) (q : ι → V) (v w : V) :
    pd (pd S a) b q v w = pd (pd S b) a q w v := by
  have hd : Differentiable ℝ (fderiv ℝ S) := (hS.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  have key : ∀ (a b : ι) (v w : V), pd (pd S a) b q v w = fderiv ℝ (fderiv ℝ S) q (Pi.single b v) (Pi.single a w) := by
    intro a b v w
    rw [pd_eq ((contDiff_pd hS a).differentiable (by norm_num) q)]
    have h : pd S a = fun q => (fderiv ℝ S q).comp (ContinuousLinearMap.single ℝ (fun _ => V) a) :=
      funext fun q => pd_eq (hS.differentiable (by norm_num) q) a
    have h2 : HasFDerivAt (pd S a)
        (((ContinuousLinearMap.compL ℝ V (ι → V) ℝ).flip (ContinuousLinearMap.single ℝ (fun _ => V) a)).comp
          (fderiv ℝ (fderiv ℝ S) q)) q := by
      rw [h]
      exact ((ContinuousLinearMap.compL ℝ V (ι → V) ℝ).flip
        (ContinuousLinearMap.single ℝ (fun _ => V) a)).hasFDerivAt.comp q (hd q).hasFDerivAt
    rw [h2.fderiv]
    simp
  rw [key, key]
  exact (hS.contDiffAt.isSymmSndFDerivAt (by simp)).eq _ _

end Partial

section Theorem

variable {n : ℕ} {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- **Theorem `thm:memory`.** Let `S(q_0, …, q_n)` be twice continuously differentiable and `E_a = ∂S/∂q_a` (here `pd S a`). Then
`∂E_a/∂q_b = ∂E_b/∂q_a`, as bilinear forms with the two slots exchanged; if the equation at time `a` depends on the configuration at
an earlier time `b`, the equation at time `b` depends on the configuration at the later time `a`; and if every `E_a` depends only on
the `q_b` with `b ≤ a`, then `E_a` depends on `q_a` alone. -/
theorem memory {S : (Fin (n + 1) → V) → ℝ} (hS : ContDiff ℝ 2 S) :
    (∀ a b q v w, pd (pd S a) b q v w = pd (pd S b) a q w v) ∧
    (∀ a b, b < a → Uses (pd S a) b → Uses (pd S b) a) ∧
    ((∀ a q q', (∀ b ≤ a, q b = q' b) → pd S a q = pd S a q') → ∀ a q q', q a = q' a → pd S a q = pd S a q') := by
  have h2 : ∀ a b, Uses (pd S a) b → Uses (pd S b) a := by
    intro a b h
    rw [uses_iff ((contDiff_pd hS _).differentiable (by norm_num))] at h ⊢
    obtain ⟨q, hq⟩ := h
    refine ⟨q, fun h0 => hq ?_⟩
    ext v w
    rw [pd_pd_symm hS, h0]
    simp
  refine ⟨pd_pd_symm hS, fun a b _ => h2 a b, fun h a q q' ha => eq_of_not_uses (fun b hb hu => ?_) ha⟩
  have later : ∀ a b, a < b → ¬ Uses (pd S a) b := by
    rintro a b hab ⟨q, v, hq⟩
    exact hq (h a _ _ fun c hc => by simp [(hc.trans_lt hab).ne])
  rcases lt_or_gt_of_ne hb with hb | hb
  · exact later b a hb (h2 a b hu)
  · exact later a b hb hu

/-- The remark after Theorem `thm:memory`: for `S = q_0 q_1` the equation at time `1` contains only `q_0`, and the equation at time `0`
only `q_1`. So a single equation need not look equally into past and future. -/
theorem memory_example (q : Fin 2 → ℝ) (v : ℝ) :
    pd (fun q : Fin 2 → ℝ => q 0 * q 1) 1 q v = q 0 * v ∧ pd (fun q : Fin 2 → ℝ => q 0 * q 1) 0 q v = q 1 * v := by
  constructor
  · have h : HasFDerivAt (fun x : ℝ => q 0 * x) (q 0 • ContinuousLinearMap.id ℝ ℝ) (q 1) := (hasFDerivAt_id (q 1)).const_mul (q 0)
    simp [pd, h.fderiv]
  · have h : HasFDerivAt (fun x : ℝ => x * q 1) (q 1 • ContinuousLinearMap.id ℝ ℝ) (q 0) := (hasFDerivAt_id (q 0)).mul_const (q 1)
    simp [pd, h.fderiv]

end Theorem

section Doubled

variable {ι : Type*} [Fintype ι] {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The doubled action `S = ∑_{a,b} Δ_a k_{ab} q_b`; the kernel `k_{ab}` pairs a configuration at `b` with a difference at `a`. -/
noncomputable def doubled (k : ι → ι → V →L[ℝ] V →L[ℝ] ℝ) (Δ q : ι → V) : ℝ := ∑ a, ∑ b, k a b (q b) (Δ a)

theorem hasFDerivAt_doubled (k : ι → ι → V →L[ℝ] V →L[ℝ] ℝ) (Δ q : ι → V) :
    HasFDerivAt (fun Δ => doubled k Δ q)
      (∑ a, (∑ b, k a b (q b)).comp (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => V) a)) Δ := by
  convert (∑ a, (∑ b, k a b (q b)).comp (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => V) a)).hasFDerivAt using 1
  ext Δ
  simp [doubled]

/-- **Proposition `prop:ways` (i).** For the doubled action, the variation with respect to `Δ` at `Δ = 0` vanishes if and only if
`∑_b k_{ab} q_b = 0` for every `a`; the derivative in the component `Δ_a` is this sum. If `k_{ab} = 0` for `b > a`, the equation at
`a` uses no later time. -/
theorem ways_doubled [LinearOrder ι] (k : ι → ι → V →L[ℝ] V →L[ℝ] ℝ) :
    (∀ q a, pd (fun Δ => doubled k Δ q) a 0 = ∑ b, k a b (q b)) ∧
    (∀ q, fderiv ℝ (fun Δ => doubled k Δ q) 0 = 0 ↔ ∀ a, ∑ b, k a b (q b) = 0) ∧
    ((∀ a b, a < b → k a b = 0) → ∀ a (q q' : ι → V), (∀ b ≤ a, q b = q' b) → ∑ b, k a b (q b) = ∑ b, k a b (q' b)) := by
  have h1 : ∀ q a, pd (fun Δ => doubled k Δ q) a 0 = ∑ b, k a b (q b) := by
    intro q a
    rw [pd_eq (hasFDerivAt_doubled k 0 q).differentiableAt, (hasFDerivAt_doubled k 0 q).fderiv]
    ext v
    simp only [ContinuousLinearMap.comp_apply, _root_.sum_apply, ContinuousLinearMap.single_apply,
      ContinuousLinearMap.proj_apply]
    rw [Finset.sum_eq_single a]
    · simp
    · intro b _ hb
      simp [hb]
    · simp
  refine ⟨h1, fun q => ⟨fun h a => ?_, fun h => ?_⟩, fun hk a q q' hq => Finset.sum_congr rfl fun b _ => ?_⟩
  · rw [← h1 q a, pd_eq (hasFDerivAt_doubled k 0 q).differentiableAt, h]
    simp
  · rw [(hasFDerivAt_doubled k 0 q).fderiv]
    simp [h]
  · rcases le_or_gt b a with hb | hb
    · rw [hq b hb]
    · simp [hk a b hb]

/-- Proposition `prop:ways` (i), in terms of the two histories `q₁, q₂` with mean `q = (q₁ + q₂)/2` and difference `Δ = q₁ - q₂`: at a pair
of equal histories the doubled action is stationary under independent variations of both if and only if `∑_b k_{ab} q_b = 0` for all `a`. -/
theorem ways_two_histories (k : ι → ι → V →L[ℝ] V →L[ℝ] ℝ) (q : ι → V) :
    HasFDerivAt (fun p : (ι → V) × (ι → V) => doubled k (p.1 - p.2)
      ((1 / 2 : ℝ) • (p.1 + p.2))) (0 : (ι → V) × (ι → V) →L[ℝ] ℝ) (q, q) ↔
      ∀ a, ∑ b, k a b (q b) = 0 := by
  classical
  set T : (ι → V) →L[ℝ] ℝ := ∑ a, (∑ b, k a b (q b)).comp (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => V) a) with hT
  have key : HasFDerivAt (fun p : (ι → V) × (ι → V) => doubled k (p.1 - p.2) ((1 / 2 : ℝ) • (p.1 + p.2)))
      (T.comp (ContinuousLinearMap.fst ℝ _ _ - ContinuousLinearMap.snd ℝ _ _)) (q, q) := by
    unfold doubled
    have hs : ∀ a b, HasFDerivAt (fun p : (ι → V) × (ι → V) => k a b (((1 / 2 : ℝ) • (p.1 + p.2)) b) ((p.1 - p.2) a))
        ((k a b (q b)).comp ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => V) a).comp
          (ContinuousLinearMap.fst ℝ _ _ - ContinuousLinearMap.snd ℝ _ _))) (q, q) := by
      intro a b
      let pa : (ι → V) →L[ℝ] V := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => V) a
      let pb : (ι → V) →L[ℝ] V := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => V) b
      let f1 : (ι → V) × (ι → V) →L[ℝ] V := pa.comp (ContinuousLinearMap.fst ℝ _ _ - ContinuousLinearMap.snd ℝ _ _)
      let f2 : (ι → V) × (ι → V) →L[ℝ] V := (1 / 2 : ℝ) • pb.comp (ContinuousLinearMap.fst ℝ _ _ + ContinuousLinearMap.snd ℝ _ _)
      have e1 := f1.hasFDerivAt (x := (q, q))
      have e2 := ((k a b).comp f2).hasFDerivAt (x := (q, q))
      have h1 : f1 (q, q) = 0 := by simp [f1]
      have h2 : f2 (q, q) = q b := by simp [f2, pb, ← add_smul]; norm_num
      convert e2.clm_apply e1 using 1
      · rfl
      refine ContinuousLinearMap.ext fun p => ?_
      simp only [ContinuousLinearMap.comp_apply, h1, h2, map_zero, add_zero]
      rfl
    convert HasFDerivAt.fun_sum fun a _ => HasFDerivAt.fun_sum fun b _ => hs a b using 1
    ext p <;> simp [hT, _root_.sum_apply, Finset.sum_sub_distrib]
  constructor
  · intro h a
    have h0 := h.unique key
    ext v
    have := DFunLike.congr_fun h0 (Pi.single a v, 0)
    simp only [hT, _root_.zero_apply, ContinuousLinearMap.comp_apply, _root_.sub_apply,
      ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', sub_zero, _root_.sum_apply,
      ContinuousLinearMap.proj_apply] at this
    rw [Finset.sum_eq_single a (fun b _ hb => by simp [hb]) (by simp)] at this
    simpa using this.symm
  · intro h
    have : T = 0 := by simp [hT, h]
    simpa [this] using key

end Doubled

section Auxiliary

variable {κ ι : Type*} [Fintype κ] [DecidableEq κ] [Fintype ι]

/-- An ordinary quadratic action `S = ½ ξᵀ C ξ + ξᵀ B q + ½ qᵀ A q` with auxiliary variables `ξ`. The paper writes the case `A = 0`. -/
noncomputable def auxAction (C : Matrix κ κ ℝ) (B : Matrix κ ι ℝ) (A : Matrix ι ι ℝ) (ξ : κ → ℝ) (q : ι → ℝ) : ℝ :=
  1 / 2 * (ξ ⬝ᵥ C *ᵥ ξ) + ξ ⬝ᵥ B *ᵥ q + 1 / 2 * (q ⬝ᵥ A *ᵥ q)

omit [DecidableEq κ] in
theorem hasDerivAt_auxAction {C : Matrix κ κ ℝ} (hC : Cᵀ = C) (B : Matrix κ ι ℝ) (A : Matrix ι ι ℝ) (ξ η : κ → ℝ) (q : ι → ℝ) :
    HasDerivAt (fun t : ℝ => auxAction C B A (ξ + t • η) q) (η ⬝ᵥ (C *ᵥ ξ + B *ᵥ q)) 0 := by
  have e : (fun t : ℝ => auxAction C B A (ξ + t • η) q) =
      fun t => auxAction C B A ξ q + t * (η ⬝ᵥ (C *ᵥ ξ + B *ᵥ q)) + t ^ 2 * (1 / 2 * (η ⬝ᵥ C *ᵥ η)) := by
    ext t
    have s : ξ ⬝ᵥ C *ᵥ η = η ⬝ᵥ C *ᵥ ξ := by
      rw [dotProduct_mulVec, ← mulVec_transpose, hC, dotProduct_comm]
    simp only [auxAction, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, s]
    ring
  rw [e]
  have h1 := (((hasDerivAt_id (0 : ℝ)).mul_const (η ⬝ᵥ (C *ᵥ ξ + B *ᵥ q))).const_add (auxAction C B A ξ q)).add
    (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const (1 / 2 * (η ⬝ᵥ C *ᵥ η)))
  convert h1 using 1
  · ext t; simp
  · simp

/-- **Proposition `prop:ways` (ii).** Auxiliary variables `ξ` with an invertible symmetric `C` are stationary, that is, all
directional derivatives of the action in `ξ` vanish, exactly at `ξ = -C⁻¹ B q`; there the action is `½ qᵀ K q` with
`K = A - Bᵀ C⁻¹ B`, and `K` is symmetric. `A` is the symmetric kernel that the action may already contain; `A = 0` is the case written in
the paper. The indices of `q` and `ξ` run over finite sets, for example times and components. -/
theorem ways_auxiliary {C : Matrix κ κ ℝ} (hC : Cᵀ = C) (hu : IsUnit C.det) (B : Matrix κ ι ℝ) {A : Matrix ι ι ℝ} (hA : Aᵀ = A) :
    (∀ ξ q, (∀ η : κ → ℝ, HasDerivAt (fun t : ℝ => auxAction C B A (ξ + t • η) q) 0 0) ↔ ξ = -(C⁻¹ *ᵥ (B *ᵥ q))) ∧
    (∀ q, auxAction C B A (-(C⁻¹ *ᵥ (B *ᵥ q))) q = 1 / 2 * (q ⬝ᵥ (A - Bᵀ * C⁻¹ * B) *ᵥ q)) ∧
    (A - Bᵀ * C⁻¹ * B)ᵀ = A - Bᵀ * C⁻¹ * B := by
  have hC' : (C⁻¹)ᵀ = C⁻¹ := by rw [transpose_nonsing_inv, hC]
  refine ⟨fun ξ q => ⟨fun h => ?_, fun h η => ?_⟩, fun q => ?_, ?_⟩
  · have h0 : C *ᵥ ξ + B *ᵥ q = 0 := by
      have := (hasDerivAt_auxAction hC B A ξ (C *ᵥ ξ + B *ᵥ q) q).unique (h _)
      exact dotProduct_self_eq_zero.mp this
    have : C⁻¹ *ᵥ (C *ᵥ ξ + B *ᵥ q) = 0 := by rw [h0, mulVec_zero]
    rw [mulVec_add, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec] at this
    exact eq_neg_of_add_eq_zero_left this
  · have := hasDerivAt_auxAction hC B A ξ η q
    have h0 : C *ᵥ ξ + B *ᵥ q = 0 := by
      rw [h, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec, neg_add_cancel]
    simpa [h0] using this
  · have e0 : C *ᵥ (C⁻¹ *ᵥ (B *ᵥ q)) = B *ᵥ q := by rw [mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
    have e : (C⁻¹ *ᵥ (B *ᵥ q)) ⬝ᵥ (B *ᵥ q) = q ⬝ᵥ (Bᵀ * C⁻¹ * B) *ᵥ q := by
      rw [dotProduct_comm, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec q Bᵀ, vecMul_transpose]
    simp only [auxAction, mulVec_neg, e0, neg_dotProduct, dotProduct_neg, e,
      sub_mulVec, dotProduct_sub]
    ring
  · simp [transpose_mul, hC', hA, Matrix.mul_assoc]

end Auxiliary

end CausalDynamics
