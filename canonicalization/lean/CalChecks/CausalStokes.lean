import Mathlib

/-
Difference in differences as a boundary integral: Stokes' theorem on boxes in every dimension, and a check of every
mathematical statement on the poster "The People v. Difference-in-Differences".

Clause index (poster panel → theorem):
* ST1  Exhibit A, the definition, on any rectangle        `did`, `corners_two`
* ST2  Exhibit B, the iterated integral                   `did_iterated`
* ST3  Calculus, the fundamental theorem twice            `did_calculus`
* ST4  `ω = (∂f/∂v) dv`, `dω = (∂²f/∂u∂v) du ∧ dv`        `d_om`, `area_form`
* ST5  Stokes, `DiD = ∬ dω = ∮ ω`; the operator view      `did_stokes`, `did_area`, `boundary_ccw`
* ST6  Generalized Stokes, on boxes, for every degree     `stokes_box`
       (a box of dimension 2 or more has corners, so it is not a smooth manifold with boundary as printed; the proof is
       for boxes directly)
* ST7  Higher order and dimension                         `corners_eq_integral`, `did_stokes_all`, `d_didForm`
* ST8  `d² = 0`; the boundary integral of `dη` is zero    `boundary_of_exact`, `loop_exact`
* ST9  `ω` as a potential: only `dω` matters              `boundary_gauge`, `other_potential`
       "2-form (curvature)": true if `ω` is read as the connection form of `d + ω` on the trivial line bundle   `wedge_self`
* ST10 Parallel trends and identification                 `parallel_trends_iff`, `did_att`, `did_identifies_iff`
* ST11 Identification is not a property of the operator   `same_data_different_effect`
* ST12 Marginal effects                                   `marginal_effect`
* ST13 Iterated differences in any order, `2^n` corners   `diffs_perm`, `corner_count`, `difference_chain`
* ST14 The boundary of a boundary vanishes (cubes)        `bd_bd`
Statements that are wrong as drawn, with the correct version:
* ER1  courtroom square: its arrows give `-DiD`           `upper_square`; correct: `boundary_ccw`
* ER2  lower square: its arrows are not a loop            `lower_square_not_closed`; correct: `loop_exact`
* ER3  "Δ_x Δ_y = ∫_Ω d(·)" with `d` applied twice is 0   `diagram_as_drawn`; correct: `did_stokes`.  In the square
       itself the lower path is `∫_Ω Δ_x Δ_y f`, not `Δ_x Δ_y f`, and does not agree with the upper one:
       `square_as_drawn`; its second arrow `d` has values in two-forms, not in `ℝ`
* ER4  the two printed formulas for `dω`, `∑_(|J|=r) (∂f_I/∂x^J) dx^J ∧ dx^I` (courtroom) and `∑_(|J|=r) (∂f_I/∂x_J) dx^J`
       (lower panel), differentiate by a multi-index `J` and do not sum over `I`.  For `r ≥ 2` the terms of the first
       have degree `2r-1`, not `r`; correct: a sum over `I` and one coordinate `j`, `d_coordinates`
* ER5  "d² = 0 (exactness)": `d² = 0` makes a complex and does not imply exactness   `closed_not_exact`.  Closed one-forms
       on a convex set such as the open rectangle are exact, by the shape of the set   `closed_exact_convex`
* ER6  folder "Parallel Trends", `Δ_g Δ_t E[Y(0) | G = g] = 0`: with no period on `Y` this always holds
       `folder_is_vacuous`; correct: `E[Y_t(0) | G = g]`, as in the identification panel, `parallel_trends_iff`
In `CausalDifferences`: regression discontinuity (`jump_eq_effect`), interaction (`mixed_zero_iff_separable`,
`interaction_coefficient`), the mixed derivative as a limit (`mixed_limit`), an extension of four numbers by a
polynomial (`bilinear_extends`).
-/

namespace CausalStokes

open MeasureTheory Set Finset

/-- Coordinate space. -/
abbrev V (n : ℕ) := Fin n → ℝ

/-- Differential forms of degree `k` on `V n`. -/
abbrev Form (n k : ℕ) := V n → V n [⋀^Fin k]→L[ℝ] ℝ

/-- The standard basis. -/
def e {n : ℕ} (i : Fin n) : V n := Pi.single i 1

/-- The integral of an `n`-form over the box `[a, b]` in `V n`, positively oriented. -/
noncomputable def boxInt {n : ℕ} (η : Form n n) (a b : V n) : ℝ := ∫ x in Icc a b, η x e

/-- The integral of an `n`-form over the boundary of the box `[a, b]` in `V (n+1)`: the two faces normal to
coordinate `i` enter with opposite signs, and the pair with sign `(-1)^i`. -/
noncomputable def bdryInt {n : ℕ} (ω : Form (n + 1) n) (a b : V (n + 1)) : ℝ :=
  ∑ i : Fin (n + 1), (-1 : ℝ) ^ (i : ℕ) *
    ((∫ x in Icc (a ∘ i.succAbove) (b ∘ i.succAbove), ω (i.insertNth (b i) x) (i.removeNth e)) -
      ∫ x in Icc (a ∘ i.succAbove) (b ∘ i.succAbove), ω (i.insertNth (a i) x) (i.removeNth e))

theorem contDiff_eval {n k : ℕ} {r : WithTop ℕ∞} {ω : Form n k} (h : ContDiff ℝ r ω) (w : Fin k → V n) :
    ContDiff ℝ r fun x => ω x w :=
  (ContinuousAlternatingMap.apply ℝ (V n) ℝ w).contDiff.comp h

/-- Stokes' theorem on a box of any dimension. -/
theorem stokes_box {n : ℕ} {ω : Form (n + 1) n} (hω : ContDiff ℝ 1 ω) {a b : V (n + 1)} (hab : a ≤ b) :
    boxInt (extDeriv ω) a b = bdryInt ω a b := by
  have hd : ∀ x, DifferentiableAt ℝ ω x := fun x => (hω.differentiable one_ne_zero) x
  have h1 : ∀ i : Fin (n + 1), ContDiff ℝ 1 fun x => (-1 : ℝ) ^ (i : ℕ) * ω x (i.removeNth e) := fun i =>
    contDiff_const.mul (contDiff_eval hω _)
  have key := integral_divergence_of_hasFDerivAt_off_countable' a b hab
    (fun i x => (-1 : ℝ) ^ (i : ℕ) * ω x (i.removeNth e))
    (fun i x => fderiv ℝ (fun x => (-1 : ℝ) ^ (i : ℕ) * ω x (i.removeNth e)) x) ∅ countable_empty
    (fun i => (h1 i).continuous.continuousOn)
    (fun x _ i => ((h1 i).differentiable one_ne_zero x).hasFDerivAt)
    ((continuous_finsetSum _ fun i _ =>
      ((h1 i).continuous_fderiv one_ne_zero).clm_apply continuous_const).continuousOn.integrableOn_Icc)
  unfold boxInt bdryInt
  have lhs : ∀ x, extDeriv ω x e =
      ∑ i : Fin (n + 1), fderiv ℝ (fun x => (-1 : ℝ) ^ (i : ℕ) * ω x (i.removeNth e)) x (Pi.single i 1) := by
    intro x
    rw [extDeriv_apply (hd x)]
    refine sum_congr rfl fun i _ => ?_
    rw [fderiv_const_mul ((contDiff_eval hω _).differentiable one_ne_zero x), smul_apply, zsmul_eq_mul, smul_eq_mul]
    push_cast
    rfl
  simp_rw [lhs]
  rw [key]
  refine sum_congr rfl fun i _ => ?_
  rw [integral_const_mul, integral_const_mul, mul_sub]

/-- `dx^0 ∧ … ∧ dx^(n-1)`: the determinant. -/
noncomputable def vol (n : ℕ) : V n [⋀^Fin n]→L[ℝ] ℝ :=
  { (Matrix.detRowAlternating : (V n) [⋀^Fin n]→ₗ[ℝ] ℝ) with
    cont := by
      change Continuous fun M : Matrix (Fin n) (Fin n) ℝ => M.det
      exact continuous_id.matrix_det }

theorem vol_apply {n : ℕ} (v : Fin n → V n) : vol n v = Matrix.det (Matrix.of v) := rfl

/-- Forget coordinate `0`. -/
noncomputable def tailL (n : ℕ) : V (n + 1) →L[ℝ] V n :=
  ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj i.succ

/-- `dx^1 ∧ … ∧ dx^n` on `V (n+1)`. -/
noncomputable def volTail (n : ℕ) : V (n + 1) [⋀^Fin n]→L[ℝ] ℝ := (vol n).compContinuousLinearMap (tailL n)

theorem vol_basis (n : ℕ) : vol n e = 1 := by
  rw [vol_apply]
  convert Matrix.det_one (n := Fin n) (R := ℝ)
  ext i j
  simp [e, Matrix.one_apply, Pi.single_apply, eq_comm]

theorem tail_succ {n : ℕ} (i : Fin n) : tailL n (e i.succ) = e i := by
  ext j
  simp [tailL, e, Pi.single_apply]

theorem tail_zero (n : ℕ) : tailL n (e 0) = 0 := by
  ext j
  simp [tailL, e]

theorem volTail_zero (n : ℕ) : volTail n (Fin.tail e) = 1 := by
  have : (tailL n) ∘ Fin.tail e = e := funext fun i => tail_succ i
  rw [volTail, ContinuousAlternatingMap.compContinuousLinearMap_apply, this, vol_basis]

theorem volTail_succ {n : ℕ} (i : Fin n) : volTail n (i.succ.removeNth e) = 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by have := i.pos; omega⟩
  rw [volTail, ContinuousAlternatingMap.compContinuousLinearMap_apply]
  refine ContinuousAlternatingMap.map_coord_zero _ (0 : Fin (m + 1)) ?_
  have : i.succ.succAbove 0 = 0 := by simp
  simp only [Function.comp_apply, Fin.removeNth, this]
  exact tail_zero _

/-- The signed sum over the corners of the box: `+` when an even number of coordinates sit at the lower end. -/
noncomputable def corners {n : ℕ} (f : V n → ℝ) (a b : V n) : ℝ :=
  ∑ σ : Fin n → Bool, (∏ i, if σ i then (1 : ℝ) else -1) * f fun i => if σ i then b i else a i

theorem corners_zero (f : V 0 → ℝ) (a b : V 0) : corners f a b = f a := by
  have h : ∀ σ : Fin 0 → Bool, (fun i => if σ i then b i else a i) = a := fun σ => Subsingleton.elim _ _
  simp [corners, h]

/-- The mixed partial derivative `∂_0 ∂_1 … ∂_(n-1) f`. -/
noncomputable def mixedPartial {n : ℕ} (f : V n → ℝ) (x : V n) : ℝ := iteratedFDeriv ℝ n f x e

/-- `ω_f = (∂_1 … ∂_n f) dx^1 ∧ … ∧ dx^n`. -/
noncomputable def didForm {n : ℕ} (f : V (n + 1) → ℝ) : Form (n + 1) n := fun x =>
  iteratedFDeriv ℝ n f x (fun i => e i.succ) • volTail n

theorem corners_succ {n : ℕ} (f : V (n + 1) → ℝ) (a b : V (n + 1)) :
    corners f a b = corners (fun y => f (Fin.cons (b 0) y)) (Fin.tail a) (Fin.tail b) -
      corners (fun y => f (Fin.cons (a 0) y)) (Fin.tail a) (Fin.tail b) := by
  unfold corners
  rw [← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type, Fintype.sum_bool, ← sum_sub_distrib,
    ← sum_add_distrib]
  refine sum_congr rfl fun σ _ => ?_
  have h : ∀ (c : Bool), (fun i => if (Fin.cons c σ : Fin (n + 1) → Bool) i then b i else a i) =
      Fin.cons (if c then b 0 else a 0) fun i => if σ i then Fin.tail b i else Fin.tail a i := by
    intro c
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp [Fin.tail]
  simp only [Fin.consEquiv_apply, Fin.prod_univ_succ, h, Fin.cons_zero, Fin.cons_succ]
  simp
  ring

theorem contDiff_iter {n : ℕ} {f : V n → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (k : ℕ) (w : Fin k → V n) :
    ContDiff ℝ (⊤ : ℕ∞) fun x => iteratedFDeriv ℝ k f x w :=
  (ContinuousMultilinearMap.apply ℝ (fun _ : Fin k => V n) ℝ w).contDiff.comp
    (hf.iteratedFDeriv_right (by simp))

theorem slice_iter {n : ℕ} {f : V (n + 1) → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (t : ℝ) (k : ℕ) (y : V n)
    (w : Fin k → V n) :
    iteratedFDeriv ℝ k (fun y => f (Fin.cons t y)) y w =
      iteratedFDeriv ℝ k f (Fin.cons t y) fun i => Fin.cons 0 (w i) := by
  let L : V n →L[ℝ] V (n + 1) := ContinuousLinearMap.pi fun i => Fin.cases 0 (fun j => ContinuousLinearMap.proj j) i
  have hL : ∀ y, L y = Fin.cons 0 y := by
    intro y
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp [L]
  let c : V (n + 1) := Fin.cons t 0
  have hc : ∀ y, L y + c = Fin.cons t y := by
    intro y
    rw [hL]
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp [c]
  have h1 : (fun y => f (Fin.cons t y)) = (fun z => f (z + c)) ∘ L := by
    funext y
    simp [hc]
  have hs : ContDiff ℝ (⊤ : ℕ∞) fun z => f (z + c) := hf.comp (contDiff_id.add contDiff_const)
  rw [h1, L.iteratedFDeriv_comp_right hs y (by exact_mod_cast le_top),
    ContinuousMultilinearMap.compContinuousLinearMap_apply, iteratedFDeriv_comp_add_right, hc]
  simp only [hL]

theorem didForm_smooth {n : ℕ} {f : V (n + 1) → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) : ContDiff ℝ (⊤ : ℕ∞) (didForm f) :=
  (contDiff_iter hf _ _).smul contDiff_const

/-- `dω_f` is the mixed partial derivative times the volume form. -/
theorem d_didForm {n : ℕ} {f : V (n + 1) → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (x : V (n + 1)) :
    extDeriv (didForm f) x e = mixedPartial f x := by
  have hd := (didForm_smooth hf).differentiable (by simp) x
  have hg := (contDiff_iter hf n fun i => e i.succ).differentiable (by simp) x
  rw [extDeriv_apply hd, Fin.sum_univ_succ]
  have h0 : ∀ i : Fin n, (-1 : ℤ) ^ ((i.succ : Fin (n + 1)) : ℕ) •
      fderiv ℝ (fun y => didForm f y (i.succ.removeNth e)) x (e i.succ) = 0 := by
    intro i
    have : (fun y => didForm f y (i.succ.removeNth e)) = fun _ => 0 := by
      funext y
      simp [didForm, volTail_succ]
    rw [this]
    simp
  have h1 : (fun y => didForm f y ((0 : Fin (n + 1)).removeNth e)) =
      fun y => iteratedFDeriv ℝ n f y fun i => e i.succ := by
    funext y
    simp [didForm, volTail_zero]
  rw [sum_eq_zero fun i _ => h0 i, h1]
  unfold mixedPartial
  rw [iteratedFDeriv_succ_apply_left]
  have hm := (hf.iteratedFDeriv_right (m := (⊤ : ℕ∞)) (i := n) (by simp)).differentiable (by simp) x
  rw [fderiv_continuousMultilinear_apply_const_apply hm]
  simp [Fin.tail_def]

/-- The induction step: if in dimension `n` the integral of the mixed partial derivative is the signed corner sum
(hypothesis `IH`, proved in `corners_eq_integral`), then in dimension `n + 1` the boundary integral of `ω_f` is the
signed corner sum. -/
theorem corners_eq_boundary {n : ℕ} {f : V (n + 1) → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) {a b : V (n + 1)}
    (IH : ∀ {g : V n → ℝ}, ContDiff ℝ (⊤ : ℕ∞) g → ∀ {a b : V n}, a ≤ b →
      ∫ x in Icc a b, mixedPartial g x = corners g a b) (hab : a ≤ b) :
    bdryInt (didForm f) a b = corners f a b := by
  have slice : ∀ t, ContDiff ℝ (⊤ : ℕ∞) fun y : V n => f (Fin.cons t y) := fun t =>
    hf.comp (contDiff_pi.2 fun i => by
      refine Fin.cases ?_ (fun j => ?_) i
      · simpa using contDiff_const
      · simp only [Fin.cons_succ]
        exact (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin n => ℝ) j).contDiff)
  have tl : Fin.tail a ≤ Fin.tail b := fun i => hab i.succ
  have face : ∀ t (y : V n), didForm f ((0 : Fin (n + 1)).insertNth t y) ((0 : Fin (n + 1)).removeNth e) =
      mixedPartial (fun y => f (Fin.cons t y)) y := by
    intro t y
    have : (fun i : Fin n => (Fin.cons 0 (e i) : V (n + 1))) = fun i => e i.succ := by
      funext i j
      refine Fin.cases ?_ (fun k => ?_) j <;> simp [e, Pi.single_apply]
    unfold mixedPartial
    rw [slice_iter hf, this]
    simp [didForm, volTail_zero]
  rw [corners_succ, ← IH (slice _) tl, ← IH (slice _) tl, bdryInt, Fin.sum_univ_succ, sum_eq_zero fun i _ => ?_]
  · simp only [face]
    have ea : a ∘ (0 : Fin (n + 1)).succAbove = Fin.tail a := by funext i; simp [Fin.tail]
    have eb : b ∘ (0 : Fin (n + 1)).succAbove = Fin.tail b := by funext i; simp [Fin.tail]
    rw [ea, eb]
    simp
  · simp [didForm, volTail_succ]

/-- Difference in differences to order `n`: the signed corner sum is the integral of the mixed partial. -/
theorem corners_eq_integral {n : ℕ} : ∀ {f : V n → ℝ}, ContDiff ℝ (⊤ : ℕ∞) f → ∀ {a b : V n}, a ≤ b →
    ∫ x in Icc a b, mixedPartial f x = corners f a b := by
  induction n with
  | zero =>
    intro f hf a b hab
    have : Icc a b = Set.univ := by
      ext x
      simp [Subsingleton.elim x a, Subsingleton.elim b a]
    rw [this, Measure.restrict_univ, volume_pi, Measure.pi_of_empty _ a, integral_dirac]
    rw [corners_zero]
    simp only [mixedPartial, iteratedFDeriv_zero_apply]
  | succ n IH =>
    intro f hf a b hab
    have h := stokes_box ((didForm_smooth hf).of_le (by simp)) hab
    rw [corners_eq_boundary hf IH hab] at h
    rw [← h]
    simp only [boxInt, d_didForm hf]

/-- Stokes for the `(n+1)`-fold difference in differences. -/
theorem did_stokes_all {n : ℕ} {f : V (n + 1) → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) {a b : V (n + 1)} (hab : a ≤ b) :
    corners f a b = boxInt (extDeriv (didForm f)) a b ∧
      boxInt (extDeriv (didForm f)) a b = bdryInt (didForm f) a b := by
  have h := stokes_box ((didForm_smooth hf).of_le (by simp)) hab
  exact ⟨by rw [h, corners_eq_boundary hf corners_eq_integral hab], h⟩


theorem extDeriv_smooth {m n : ℕ} {η : Form m n} (hη : ContDiff ℝ (⊤ : ℕ∞) η) : ContDiff ℝ 1 (extDeriv η) := by
  have h1 : ContDiff ℝ 1 (fderiv ℝ η) := hη.fderiv_right (m := 1) (by norm_num)
  exact (ContinuousAlternatingMap.alternatizeUncurryFinCLM ℝ (V m) ℝ).contDiff.comp h1

/-- `d² = 0` and Stokes: the boundary integral of an exact form is zero, in every dimension. -/
theorem boundary_of_exact {n : ℕ} {η : Form (n + 2) n} (hη : ContDiff ℝ (⊤ : ℕ∞) η) {a b : V (n + 2)} (hab : a ≤ b) :
    extDeriv (extDeriv η) = 0 ∧ bdryInt (extDeriv η) a b = 0 := by
  have dd : extDeriv (extDeriv η) = 0 := extDeriv_extDeriv hη (by simp [minSmoothness_of_isRCLikeNormedField])
  refine ⟨dd, ?_⟩
  rw [← stokes_box (extDeriv_smooth hη) hab, dd]
  simp [boxInt]

/-- Adding an exact form does not change the boundary integral. -/
theorem boundary_gauge {n : ℕ} {ω : Form (n + 2) (n + 1)} {η : Form (n + 2) n} (hω : ContDiff ℝ 1 ω)
    (hη : ContDiff ℝ (⊤ : ℕ∞) η) {a b : V (n + 2)} (hab : a ≤ b) :
    bdryInt (fun x => ω x + extDeriv η x) a b = bdryInt ω a b := by
  have h1 := extDeriv_smooth hη
  rw [← stokes_box (hω.add h1) hab, ← stokes_box hω hab]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  have h2 : extDeriv (fun x => ω x + extDeriv η x) x = extDeriv ω x + extDeriv (extDeriv η) x :=
    extDeriv_fun_add (hω.differentiable one_ne_zero x) (h1.differentiable one_ne_zero x)
  simp only [h2, (boundary_of_exact hη hab).1]
  simp

/-- The wedge product of a one-form with a `k`-form (constant coefficients). -/
noncomputable def wedge {n k : ℕ} (θ : V n →L[ℝ] ℝ) (φ : V n [⋀^Fin k]→L[ℝ] ℝ) : V n [⋀^Fin (k + 1)]→L[ℝ] ℝ :=
  ContinuousAlternatingMap.alternatizeUncurryFin (θ.smulRight φ)

/-- `(θ ∧ φ)(v_0, …, v_k) = ∑_i (-1)^i θ(v_i) φ(v_0, …, omit v_i, …, v_k)`. -/
theorem wedge_apply {n k : ℕ} (θ : V n →L[ℝ] ℝ) (φ : V n [⋀^Fin k]→L[ℝ] ℝ) (v : Fin (k + 1) → V n) :
    wedge θ φ v = ∑ i : Fin (k + 1), (-1 : ℝ) ^ (i : ℕ) * (θ (v i) * φ (i.removeNth v)) := by
  simp [wedge, ContinuousAlternatingMap.alternatizeUncurryFin_apply]

/-- `θ ∧ θ = 0` for a one-form `θ`.  So the curvature `dω + ω ∧ ω` of the connection `d + ω` on the trivial line bundle is
`dω`.  In this sense, once `ω` is read as a connection form, the two-form `dω` is a curvature. -/
theorem wedge_self {n : ℕ} (θ : V n →L[ℝ] ℝ) :
    wedge θ (ContinuousAlternatingMap.ofSubsingleton ℝ (V n) ℝ (0 : Fin 1) θ) = 0 := by
  ext v
  simp [wedge_apply, Fin.sum_univ_two, Fin.removeNth]
  ring

/-- The exterior derivative in coordinates: for `ω = ∑_I f_I φ_I` with constant forms `φ_I`,
`dω = ∑_I ∑_j (∂f_I/∂x^j) dx^j ∧ φ_I`.  One coordinate `j` at a time; the outer sum runs over the indices of `ω`. -/
theorem d_coordinates {n k : ℕ} {ι : Type*} (s : Finset ι) (f : ι → V n → ℝ) (φ : ι → V n [⋀^Fin k]→L[ℝ] ℝ) (x : V n)
    (hf : ∀ I ∈ s, DifferentiableAt ℝ (f I) x) :
    extDeriv (fun y => ∑ I ∈ s, f I y • φ I) x =
      ∑ I ∈ s, ∑ j, fderiv ℝ (f I) x (e j) • wedge (ContinuousLinearMap.proj j) (φ I) := by
  have h1 : HasFDerivAt (fun y => ∑ I ∈ s, f I y • φ I) (∑ I ∈ s, (fderiv ℝ (f I) x).smulRight (φ I)) x :=
    HasFDerivAt.fun_sum fun I hI => (hf I hI).hasFDerivAt.smul_const (φ I)
  have h2 : ∀ (L : V n →L[ℝ] ℝ) (φ : V n [⋀^Fin k]→L[ℝ] ℝ),
      L.smulRight φ = ∑ j, L (e j) • (ContinuousLinearMap.proj j : V n →L[ℝ] ℝ).smulRight φ := by
    intro L φ
    refine ContinuousLinearMap.ext fun v => ?_
    have : L v = ∑ j, L (e j) * v j := by
      conv_lhs => rw [show v = ∑ j, v j • (e j : V n) from by ext i; simp [e, Pi.single_apply]]
      simp [mul_comm]
    simp only [ContinuousLinearMap.smulRight_apply, _root_.sum_apply, _root_.smul_apply, this, sum_smul,
      ContinuousLinearMap.proj_apply, smul_smul]
  have h3 : ∀ L : V n →L[ℝ] V n [⋀^Fin k]→L[ℝ] ℝ, ContinuousAlternatingMap.alternatizeUncurryFin L =
      ContinuousAlternatingMap.alternatizeUncurryFinCLM ℝ (V n) ℝ L := fun _ => rfl
  rw [extDeriv, h1.fderiv, h3, map_sum]
  refine sum_congr rfl fun I _ => ?_
  rw [h2, map_sum]
  exact sum_congr rfl fun j _ => map_smul _ _ _

/-! ### The two-by-two case: the poster -/

/-- Exhibit A: `DiD = f(1,1) - f(1,0) - f(0,1) + f(0,0)`, on any rectangle. -/
def did (f : V 2 → ℝ) (a b : V 2) : ℝ := f ![b 0, b 1] - f ![b 0, a 1] - f ![a 0, b 1] + f ![a 0, a 1]

theorem corners_two (f : V 2 → ℝ) (a b : V 2) : corners f a b = did f a b := by
  have h : ∀ s t : ℝ, (Fin.cons s (Fin.cons t default) : V 2) = ![s, t] := by
    intro s t
    funext i
    fin_cases i <;> rfl
  have h0 : ∀ (g : V 1 → ℝ) (a b : V 1), corners g a b = g ![b 0] - g ![a 0] := by
    intro g a b
    have k : ∀ (t : ℝ) (z : V 0), (Fin.cons t z : V 1) = ![t] := fun t z => by
      funext i
      fin_cases i
      rfl
    rw [corners_succ, corners_zero, corners_zero, k, k]
  have k : ∀ s t : ℝ, (Fin.cons s ![t] : V 2) = ![s, t] := fun s t => rfl
  rw [corners_succ, h0, h0]
  simp only [k, did, Fin.tail, Fin.succ_zero_eq_one]
  ring

/-- The one-form `dx^i` on the plane. -/
noncomputable def dx (i : Fin 2) : V 2 [⋀^Fin 1]→L[ℝ] ℝ :=
  ContinuousAlternatingMap.ofSubsingleton ℝ (V 2) ℝ (0 : Fin 1) (ContinuousLinearMap.proj i)

theorem dx_apply (i : Fin 2) (w : Fin 1 → V 2) : dx i w = w 0 i := rfl

/-- The poster's one-form `ω = (∂f/∂v) dv`. -/
noncomputable def om (f : V 2 → ℝ) : Form 2 1 := fun x => fderiv ℝ f x (e 1) • dx 1

theorem didForm_one (f : V 2 → ℝ) : didForm (n := 1) f = om f := by
  funext x
  ext w
  have : volTail 1 w = w 0 1 := by
    rw [volTail, ContinuousAlternatingMap.compContinuousLinearMap_apply, vol_apply, Matrix.det_unique]
    simp [tailL]
  simp only [didForm, om, ContinuousAlternatingMap.smul_apply, this, dx_apply, iteratedFDeriv_one_apply]
  rfl

/-- `dω = (∂²f/∂u∂v) du ∧ dv`. -/
theorem d_om {f : V 2 → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (x : V 2) :
    extDeriv (om f) x = fderiv ℝ (fun y => fderiv ℝ f y (e 1)) x (e 0) • wedge (ContinuousLinearMap.proj 0) (dx 1) := by
  have h1 : ContDiff ℝ (⊤ : ℕ∞) fun y => fderiv ℝ f y (e 1) :=
    (hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply contDiff_const
  have h := d_coordinates (Finset.univ : Finset (Fin 1)) (fun _ => fun y => fderiv ℝ f y (e 1)) (fun _ => dx 1) x
    fun _ _ => h1.differentiable (by simp) x
  have z : wedge (ContinuousLinearMap.proj 1) (dx 1) = 0 := by
    ext v
    simp [wedge_apply, Fin.sum_univ_two, dx_apply, Fin.removeNth]
    ring
  simp only [Fin.sum_univ_two, Finset.univ_unique, sum_singleton, z, smul_zero, add_zero] at h
  exact h

/-- `du ∧ dv` is the area form. -/
theorem area_form : wedge (ContinuousLinearMap.proj 0) (dx 1) e = 1 := by
  simp [wedge_apply, Fin.sum_univ_two, dx_apply, Fin.removeNth, e]

/-- Integral over a one-dimensional box. -/
theorem line_integral (g : V 1 → ℝ) (α β : V 1) (h : α 0 ≤ β 0) :
    ∫ x in Icc α β, g x = ∫ t in (α 0)..(β 0), g ![t] := by
  have mp := (volume_preserving_funUnique (Fin 1) ℝ).symm
  refine (mp.setIntegral_preimage_emb (MeasurableEquiv.measurableEmbedding _) g (Icc α β)).symm.trans ?_
  rw [intervalIntegral.integral_of_le h,
    ← integral_Icc_eq_integral_Ioc]
  have hs : ∀ t : ℝ, (MeasurableEquiv.funUnique (Fin 1) ℝ).symm t = ![t] := by
    intro t
    funext i
    fin_cases i
    rfl
  have : (MeasurableEquiv.funUnique (Fin 1) ℝ).symm ⁻¹' Icc α β = Icc (α 0) (β 0) := by
    ext t
    simp only [Set.mem_preimage, hs, Set.mem_Icc, Pi.le_def, Fin.forall_fin_one]
    simp
  rw [this]
  simp only [hs]

/-- The integral of `P du + Q dv` along the four edges of the rectangle.  The signs `sb, sr, st, sl` are the arrows on
the bottom, right, top and left edge: `1` for rightward or upward, `-1` for leftward or downward. -/
noncomputable def edges (ω : Form 2 1) (a b : V 2) (sb sr st sl : ℝ) : ℝ :=
  sb * (∫ t in (a 0)..(b 0), ω ![t, a 1] fun _ => e 0) + sr * (∫ t in (a 1)..(b 1), ω ![b 0, t] fun _ => e 1) +
    st * (∫ t in (a 0)..(b 0), ω ![t, b 1] fun _ => e 0) + sl * (∫ t in (a 1)..(b 1), ω ![a 0, t] fun _ => e 1)

/-- The boundary integral in the plane is the counterclockwise one: bottom →, right ↑, top ←, left ↓. -/
theorem boundary_ccw (ω : Form 2 1) {a b : V 2} (hab : a ≤ b) : bdryInt ω a b = edges ω a b 1 1 (-1) (-1) := by
  have i0 : ∀ s t : ℝ, ((0 : Fin 2).insertNth s ![t] : V 2) = ![s, t] := fun s t => by
    funext i; fin_cases i <;> rfl
  have i1 : ∀ s t : ℝ, ((1 : Fin 2).insertNth s ![t] : V 2) = ![t, s] := fun s t => by
    funext i; fin_cases i <;> rfl
  have r0 : ((0 : Fin 2).removeNth e : Fin 1 → V 2) = fun _ => e 1 := by
    funext i; fin_cases i; rfl
  have r1 : ((1 : Fin 2).removeNth e : Fin 1 → V 2) = fun _ => e 0 := by
    funext i; fin_cases i; rfl
  have s0 : (0 : Fin 2).succAbove 0 = 1 := rfl
  have s1 : (1 : Fin 2).succAbove 0 = 0 := rfl
  unfold bdryInt edges
  rw [Fin.sum_univ_two, line_integral _ _ _ (by simpa using hab 1), line_integral _ _ _ (by simpa using hab 1),
    line_integral _ _ _ (by simpa using hab 0), line_integral _ _ _ (by simpa using hab 0)]
  simp only [i0, i1, r0, r1, Function.comp_apply, s0, s1]
  simp
  ring

/-- The fundamental theorem of calculus along a line in direction `i`. -/
theorem ftc {f : V 2 → ℝ} (hf : ContDiff ℝ 1 f) (p : ℝ → V 2) (i : Fin 2) (hp : ∀ t, HasDerivAt p (e i) t) (c d : ℝ) :
    ∫ t in c..d, fderiv ℝ f (p t) (e i) = f (p d) - f (p c) := by
  have h : ∀ t, HasDerivAt (fun t => f (p t)) (fderiv ℝ f (p t) (e i)) t := fun t =>
    (hf.differentiable one_ne_zero (p t)).hasFDerivAt.comp_hasDerivAt t (hp t)
  have hpc : Continuous p := continuous_iff_continuousAt.2 fun t => (hp t).continuousAt
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => h t)
    ((((hf.continuous_fderiv one_ne_zero).comp hpc).clm_apply continuous_const).intervalIntegrable _ _)

theorem path_v (u t : ℝ) : HasDerivAt (fun t => (![u, t] : V 2)) (e 1) t := by
  rw [hasDerivAt_pi]
  intro i
  fin_cases i
  · simpa [e] using hasDerivAt_const t u
  · simpa [e] using hasDerivAt_id' t

theorem path_u (v t : ℝ) : HasDerivAt (fun t => (![t, v] : V 2)) (e 0) t := by
  rw [hasDerivAt_pi]
  intro i
  fin_cases i
  · simpa [e] using hasDerivAt_id' t
  · simpa [e] using hasDerivAt_const t v

/-- Only the vertical edges contribute to `ω = (∂f/∂v) dv`, whatever the arrows on the horizontal ones. -/
theorem edges_om {f : V 2 → ℝ} (hf : ContDiff ℝ 1 f) (a b : V 2) (sb sr st sl : ℝ) :
    edges (om f) a b sb sr st sl =
      sr * (f ![b 0, b 1] - f ![b 0, a 1]) + sl * (f ![a 0, b 1] - f ![a 0, a 1]) := by
  have h0 : ∀ x, om f x (fun _ => e 0) = 0 := fun x => by simp [om, dx_apply, e]
  have h1 : ∀ x, om f x (fun _ => e 1) = fderiv ℝ f x (e 1) := fun x => by simp [om, dx_apply, e]
  unfold edges
  simp only [h0, h1, ftc hf _ 1 (path_v _), intervalIntegral.integral_zero]
  ring

/-- The poster's main identity: `DiD = ∬_Ω dω = ∮_∂Ω ω` with `ω = (∂f/∂v) dv`. -/
theorem did_stokes {f : V 2 → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) {a b : V 2} (hab : a ≤ b) :
    did f a b = boxInt (extDeriv (om f)) a b ∧ boxInt (extDeriv (om f)) a b = bdryInt (om f) a b := by
  rw [← didForm_one, ← corners_two]
  exact did_stokes_all hf hab

/-- The area form of the identity: `DiD = ∬_Ω ∂²f/∂u∂v dA`. -/
theorem did_area {f : V 2 → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) {a b : V 2} (hab : a ≤ b) :
    did f a b = ∫ x in Icc a b, fderiv ℝ (fun y => fderiv ℝ f y (e 1)) x (e 0) := by
  rw [(did_stokes hf hab).1]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp only [d_om hf, ContinuousAlternatingMap.smul_apply, area_form, smul_eq_mul, mul_one]

/-- The outer integral of the poster's calculus panel: the fundamental theorem in the first coordinate, along the two
horizontal edges.  The inner integral, in the second coordinate, is in `did_iterated`. -/
theorem did_calculus {f : V 2 → ℝ} (hf : ContDiff ℝ 1 f) (a b : V 2) :
    ∫ x in (a 0)..(b 0), (fderiv ℝ f ![x, b 1] (e 0) - fderiv ℝ f ![x, a 1] (e 0)) = did f a b := by
  have hc : ∀ v, Continuous fun x => fderiv ℝ f ![x, v] (e 0) := fun v =>
    ((hf.continuous_fderiv one_ne_zero).comp
      (continuous_iff_continuousAt.2 fun t => (path_u v t).continuousAt)).clm_apply continuous_const
  rw [intervalIntegral.integral_sub ((hc _).intervalIntegrable _ _) ((hc _).intervalIntegrable _ _),
    ftc hf _ 0 (path_u _), ftc hf _ 0 (path_u _)]
  unfold did
  ring

/-- Exhibit B: the iterated integral of `∂²f/∂x∂y`, first in `y` and then in `x`. -/
theorem did_iterated {f : V 2 → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (a b : V 2) :
    ∫ x in (a 0)..(b 0), ∫ y in (a 1)..(b 1), fderiv ℝ (fun z => fderiv ℝ f z (e 1)) ![x, y] (e 0) = did f a b := by
  have h0 : ContDiff ℝ (⊤ : ℕ∞) fun z => fderiv ℝ f z (e 0) :=
    (hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply contDiff_const
  have hd : Differentiable ℝ (fderiv ℝ f) := (hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).differentiable (by simp)
  have sym : ∀ z, fderiv ℝ (fun z => fderiv ℝ f z (e 1)) z (e 0) = fderiv ℝ (fun z => fderiv ℝ f z (e 0)) z (e 1) := by
    intro z
    rw [fderiv_clm_apply (hd z) (differentiableAt_const _), fderiv_clm_apply (hd z) (differentiableAt_const _)]
    simpa using (hf.contDiffAt.isSymmSndFDerivAt (by simp [minSmoothness_of_isRCLikeNormedField]) : IsSymmSndFDerivAt ℝ f z) (e 0) (e 1)
  simp only [sym, ftc (h0.of_le (by simp)) _ 1 (path_v _)]
  exact did_calculus (hf.of_le (by simp)) a b

/-! ### The drawings -/

/-- The square in the courtroom panel: left edge up, right edge down.  Whatever the arrows on the horizontal edges,
the boundary integral is `-DiD`. -/
theorem upper_square {f : V 2 → ℝ} (hf : ContDiff ℝ 1 f) (a b : V 2) (sb st : ℝ) :
    edges (om f) a b sb (-1) st 1 = -did f a b := by
  rw [edges_om hf]
  unfold did
  ring

/-- The square in the lower panel: bottom left, right up, top right, left down.  The integral of `ω` is right … -/
theorem lower_square {f : V 2 → ℝ} (hf : ContDiff ℝ 1 f) (a b : V 2) : edges (om f) a b (-1) 1 1 (-1) = did f a b := by
  rw [edges_om hf]
  unfold did
  ring

/-- A function as a form of degree zero. -/
noncomputable def zeroForm (g : V 2 → ℝ) : Form 2 0 := fun x => ContinuousAlternatingMap.constOfIsEmpty ℝ (V 2) (Fin 0) (g x)

theorem d_zeroForm (g : V 2 → ℝ) (x : V 2) (w : V 2) : extDeriv (zeroForm g) x (fun _ => w) = fderiv ℝ g x w := by
  unfold zeroForm
  rw [extDeriv_constOfIsEmpty]
  rfl

theorem zeroForm_smooth {g : V 2 → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) : ContDiff ℝ (⊤ : ℕ∞) (zeroForm g) :=
  (ContinuousAlternatingMap.constOfIsEmptyLIE ℝ (V 2) ℝ (Fin 0)).contDiff.comp hg

/-- … but those four arrows are not a loop: the integral of an exact form `dg` along them is `2 DiD(g)`, not `0`. -/
theorem lower_square_not_closed {g : V 2 → ℝ} (hg : ContDiff ℝ 1 g) (a b : V 2) :
    edges (extDeriv (zeroForm g)) a b (-1) 1 1 (-1) = 2 * did g a b := by
  unfold edges
  simp only [d_zeroForm, ftc hg _ 0 (path_u _), ftc hg _ 1 (path_v _)]
  unfold did
  ring

/-- Around the correct loop the integral of `dg` is zero. -/
theorem loop_exact {g : V 2 → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) {a b : V 2} (hab : a ≤ b) :
    bdryInt (extDeriv (zeroForm g)) a b = 0 :=
  (boundary_of_exact (zeroForm_smooth hg) hab).2

/-- `f(u,v) = uv` has double difference `1` on the unit square. -/
theorem did_uv : did (fun x => x 0 * x 1) 0 1 = 1 := by simp [did]

/-- The "commutative structure" panel prints `Δ_x Δ_y = ∫_Ω d(·)` next to a square whose top arrow is `d`.  With that arrow
in place of `(·)` the line reads `Δ_x Δ_y = ∫_Ω d(d ·)`.  The right side is always zero, so the identity
fails for `f(u,v) = uv`.  The correct triangle is `did_stokes`: replace the first `d` by `f ↦ (∂f/∂v) dv`. -/
theorem diagram_as_drawn : (∀ f : V 2 → ℝ, ContDiff ℝ (⊤ : ℕ∞) f → ∀ a b, boxInt (extDeriv (extDeriv (zeroForm f))) a b = 0) ∧
    ¬ ∀ f : V 2 → ℝ, ContDiff ℝ (⊤ : ℕ∞) f → ∀ a b, a ≤ b → did f a b = boxInt (extDeriv (extDeriv (zeroForm f))) a b := by
  have h : ∀ f : V 2 → ℝ, ContDiff ℝ (⊤ : ℕ∞) f → ∀ a b, boxInt (extDeriv (extDeriv (zeroForm f))) a b = 0 := by
    intro f hf a b
    rw [(boundary_of_exact (zeroForm_smooth hf) (le_refl a)).1]
    simp [boxInt]
  refine ⟨h, fun H => ?_⟩
  have hs : ContDiff ℝ (⊤ : ℕ∞) fun x : V 2 => x 0 * x 1 := by fun_prop
  have := H _ hs 0 1 (by intro i; simp)
  rw [did_uv, h _ hs] at this
  exact one_ne_zero this

/-- The "commutative structure" square with all four arrows as drawn: down and then right is `f ↦ ∫_Ω Δ_x Δ_y f`, the
integral of the double difference as a function of its base point, and right and then down is `d(df)`, here integrated
over `Ω` to give a number.  For `f(u,v) = uv` with unit steps on the unit square the first is `1` and the second `0`. -/
theorem square_as_drawn : ∃ f : V 2 → ℝ, ContDiff ℝ (⊤ : ℕ∞) f ∧
    ∫ x in Icc (0 : V 2) 1, did f x (x + 1) = 1 ∧ boxInt (extDeriv (extDeriv (zeroForm f))) 0 1 = 0 := by
  have hs : ContDiff ℝ (⊤ : ℕ∞) fun x : V 2 => x 0 * x 1 := by fun_prop
  refine ⟨_, hs, ?_, diagram_as_drawn.1 _ hs 0 1⟩
  have h : ∀ x : V 2, did (fun x => x 0 * x 1) x (x + 1) = 1 := fun x => by simp [did]; ring
  simp only [h]
  simp [Measure.real, Real.volume_Icc_pi]

/-- The other potential: `-(∂f/∂u) du` differs from `ω` by `-df` and has the same boundary integral. -/
theorem other_potential {f : V 2 → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) {a b : V 2} (hab : a ≤ b) :
    (∀ x, -fderiv ℝ f x (e 0) • dx 0 = om f x - extDeriv (zeroForm f) x) ∧
      bdryInt (fun x => -fderiv ℝ f x (e 0) • dx 0) a b = did f a b := by
  constructor
  · intro x
    ext w
    have hw : w = fun _ => w 0 := funext fun i => by rw [Subsingleton.elim i 0]
    have hv : w 0 = w 0 0 • e 0 + w 0 1 • e 1 := by
      ext i
      fin_cases i <;> simp [e]
    have h : extDeriv (zeroForm f) x w = w 0 0 * fderiv ℝ f x (e 0) + w 0 1 * fderiv ℝ f x (e 1) := by
      rw [hw, d_zeroForm, hv, map_add, map_smul, map_smul, ← hv]
      rfl
    rw [ContinuousAlternatingMap.sub_apply, h]
    simp only [om, ContinuousAlternatingMap.smul_apply, dx_apply, smul_eq_mul]
    ring
  rw [boundary_ccw _ hab]
  have h0 : ∀ x, (-fderiv ℝ f x (e 0) • dx 0) (fun _ => e 0) = -fderiv ℝ f x (e 0) := fun x => by simp [dx_apply, e]
  have h1 : ∀ x, (-fderiv ℝ f x (e 0) • dx 0) (fun _ => e 1) = 0 := fun x => by simp [dx_apply, e]
  unfold edges
  simp only [h0, h1, intervalIntegral.integral_neg, ftc (hf.of_le (by simp)) _ 0 (path_u _), intervalIntegral.integral_zero]
  unfold did
  ring

/-! ### Parallel trends -/

section Trends

open ProbabilityTheory

variable {W : Type*} [MeasurableSpace W] {μ : Measure W}

/-- The conditional mean `E[Z | G = g]`. -/
noncomputable def meanIn (μ : Measure W) (G : W → Bool) (g : Bool) (Z : W → ℝ) : ℝ := ∫ w, Z w ∂μ[|G ⁻¹' {g}]

theorem integrable_in [IsFiniteMeasure μ] {G : W → Bool} {g : Bool} (hg : μ (G ⁻¹' {g}) ≠ 0) {Z : W → ℝ} (hZ : Integrable Z μ) :
    Integrable Z μ[|G ⁻¹' {g}] :=
  hZ.restrict.smul_measure (ENNReal.inv_ne_top.2 hg)

theorem meanIn_sub [IsFiniteMeasure μ] {G : W → Bool} {g : Bool} (hg : μ (G ⁻¹' {g}) ≠ 0) {Z Z' : W → ℝ}
    (hZ : Integrable Z μ) (hZ' : Integrable Z' μ) :
    meanIn μ G g (fun w => Z w - Z' w) = meanIn μ G g Z - meanIn μ G g Z' :=
  integral_sub (integrable_in hg hZ) (integrable_in hg hZ')

/-- The double difference of a table of means, group first and period second. -/
def table (m : Bool → Bool → ℝ) : ℝ := m true true - m true false - m false true + m false false

/-- The poster's equivalence: with `μ₀(g,t) = E[Y_t(0) | G = g]`, the double difference of `μ₀` is zero iff
`E[Y_1(0) - Y_0(0) | G = 1] = E[Y_1(0) - Y_0(0) | G = 0]`. -/
theorem parallel_trends_iff [IsFiniteMeasure μ] {G : W → Bool} (hG : ∀ g, μ (G ⁻¹' {g}) ≠ 0) {Y0 : Bool → W → ℝ}
    (hY : ∀ t, Integrable (Y0 t) μ) :
    table (fun g t => meanIn μ G g (Y0 t)) = 0 ↔
      meanIn μ G true (fun w => Y0 true w - Y0 false w) = meanIn μ G false (fun w => Y0 true w - Y0 false w) := by
  rw [meanIn_sub (hG _) (hY _) (hY _), meanIn_sub (hG _) (hY _) (hY _)]
  unfold table
  constructor <;> intro h <;> linarith

/-- The folder "Parallel Trends" prints `Δ_g Δ_t E[Y(0) | G = g] = 0` without a period on `Y`.  Read as printed, the mean
does not depend on `t` and the equation always holds, so it is not the assumption of `parallel_trends_iff`. -/
theorem folder_is_vacuous (μ : Measure W) (G : W → Bool) (Z : W → ℝ) : table (fun g _ => meanIn μ G g Z) = 0 := by
  unfold table
  ring

/-- The observed outcome: untreated in the first period (no anticipation), and in the second period treated exactly
in group `1` (with no effect of that treatment on group `0`). -/
def seen (G : W → Bool) (Y0 Y1 : Bool → W → ℝ) (t : Bool) (w : W) : ℝ := if t && G w then Y1 t w else Y0 t w

theorem seen_mean {G : W → Bool} (hG : Measurable G) (Y0 Y1 : Bool → W → ℝ) (g t : Bool) :
    meanIn μ G g (seen G Y0 Y1 t) = meanIn μ G g (if t && g then Y1 t else Y0 t) := by
  refine integral_congr_ae (ae_cond_of_forall_mem (hG (measurableSet_singleton g)) fun w hw => ?_)
  have : G w = g := hw
  simp only [seen, this]
  split_ifs <;> rfl

/-- The observed double difference is the average effect on the treated plus the double difference of the untreated
means.  This holds with or without parallel trends. -/
theorem did_att [IsFiniteMeasure μ] {G : W → Bool} (hG : Measurable G) (hp : ∀ g, μ (G ⁻¹' {g}) ≠ 0)
    {Y0 Y1 : Bool → W → ℝ} (h0 : ∀ t, Integrable (Y0 t) μ) (h1 : ∀ t, Integrable (Y1 t) μ) :
    table (fun g t => meanIn μ G g (seen G Y0 Y1 t)) =
      meanIn μ G true (fun w => Y1 true w - Y0 true w) + table fun g t => meanIn μ G g (Y0 t) := by
  rw [meanIn_sub (hp _) (h1 _) (h0 _)]
  simp only [table, seen_mean hG]
  simp
  ring

/-- Hence it equals the average effect on the treated iff trends are parallel. -/
theorem did_identifies_iff [IsFiniteMeasure μ] {G : W → Bool} (hG : Measurable G) (hp : ∀ g, μ (G ⁻¹' {g}) ≠ 0)
    {Y0 Y1 : Bool → W → ℝ} (h0 : ∀ t, Integrable (Y0 t) μ) (h1 : ∀ t, Integrable (Y1 t) μ) :
    table (fun g t => meanIn μ G g (seen G Y0 Y1 t)) = meanIn μ G true (fun w => Y1 true w - Y0 true w) ↔
      meanIn μ G true (fun w => Y0 true w - Y0 false w) = meanIn μ G false (fun w => Y0 true w - Y0 false w) := by
  rw [← parallel_trends_iff hp h0, did_att hG hp h0 h1, add_eq_left]

end Trends

/-- Parallel trends is an assumption about the world and not a property of the operator: two worlds with the same four
observed means can have different effects on the treated. -/
theorem same_data_different_effect : ∃ y0 y1 z0 z1 : Bool → Bool → ℝ,
    (∀ g t, (if t && g then y1 g t else y0 g t) = if t && g then z1 g t else z0 g t) ∧
      table y0 = 0 ∧ table z0 ≠ 0 ∧ y1 true true - y0 true true ≠ z1 true true - z0 true true := by
  refine ⟨fun _ _ => 0, fun _ _ => 1, fun g t => if t && g then 1 else 0, fun _ _ => 1, ?_, ?_, ?_, ?_⟩
  · intro g t
    cases g <;> cases t <;> simp
  · simp [table]
  · simp [table]
  · simp

/-- "Marginal effects (partial derivatives)": the single difference quotient tends to the partial derivative. -/
theorem marginal_effect {f : V 2 → ℝ} (hf : ContDiff ℝ 1 f) (u v : ℝ) :
    Filter.Tendsto (fun h : ℝ => (f ![u + h, v] - f ![u, v]) / h) (nhdsWithin 0 {0}ᶜ) (nhds (fderiv ℝ f ![u, v] (e 0))) := by
  have h : HasDerivAt (fun t => f ![t, v]) (fderiv ℝ f ![u, v] (e 0)) u :=
    (hf.differentiable one_ne_zero ![u, v]).hasFDerivAt.comp_hasDerivAt u (path_u v u)
  refine (hasDerivAt_iff_tendsto_slope_zero.1 h).congr fun t => ?_
  rw [smul_eq_mul, div_eq_inv_mul]

/-! ### Iterated differences, cubical chains, and closed forms that are not exact -/

/-- The difference operator `Δ_h` in coordinate `i`: `(Δ f)(x) = f(x + h e_i) - f(x)`. -/
def diffOp {n : ℕ} (h : V n) (i : Fin n) (f : V n → ℝ) : V n → ℝ := fun x => f (Function.update x i (x i + h i)) - f x

theorem diffOp_comm {n : ℕ} (h : V n) (i j : Fin n) (f : V n → ℝ) :
    diffOp h i (diffOp h j f) = diffOp h j (diffOp h i f) := by
  rcases eq_or_ne i j with rfl | hij
  · rfl
  · funext x
    simp only [diffOp, Function.update_of_ne hij, Function.update_of_ne hij.symm]
    rw [Function.update_comm hij]
    ring

/-- The composite of the difference operators in the coordinates of a list: the last one in the list acts first.  For
a permutation of `List.finRange n` every coordinate is used once. -/
def diffs {n : ℕ} (h : V n) (l : List (Fin n)) (f : V n → ℝ) : V n → ℝ := l.foldr (diffOp h) f

theorem diffs_succ {n : ℕ} (h : V (n + 1)) (l : List (Fin n)) (f : V (n + 1) → ℝ) (t : ℝ) (y : V n) :
    diffs h (l.map Fin.succ) f (Fin.cons t y) = diffs (Fin.tail h) l (fun y => f (Fin.cons t y)) y := by
  induction l generalizing y with
  | nil => rfl
  | cons i l ih =>
    change diffOp h i.succ (diffs h (l.map Fin.succ) f) (Fin.cons t y) = _
    simp only [diffOp, Fin.cons_succ, ← Fin.cons_update, ih]
    rfl

/-- The `n`-fold difference is the signed corner sum. -/
theorem diffs_eq_corners {n : ℕ} : ∀ (h : V n) (f : V n → ℝ) (x : V n),
    diffs h (List.finRange n) f x = corners f x (x + h) := by
  induction n with
  | zero =>
    intro h f x
    rw [corners_zero]
    rfl
  | succ n ih =>
    intro h f x
    have ht : Fin.tail (x + h) = Fin.tail x + Fin.tail h := rfl
    have e1 : Function.update x 0 (x 0 + h 0) = Fin.cons (x 0 + h 0) (Fin.tail x) := by
      conv_lhs => rw [← Fin.cons_self_tail x, Fin.update_cons_zero]
      simp
    rw [List.finRange_succ, corners_succ, ht]
    change diffOp h 0 (diffs h ((List.finRange n).map Fin.succ) f) x = _
    have e2 : diffs h ((List.finRange n).map Fin.succ) f x =
        diffs h ((List.finRange n).map Fin.succ) f (Fin.cons (x 0) (Fin.tail x)) := by rw [Fin.cons_self_tail]
    simp only [diffOp]
    rw [e1, e2, diffs_succ, diffs_succ, ih, ih]
    rfl

/-- The order of the differences does not matter. -/
theorem diffs_perm {n : ℕ} (h : V n) {l : List (Fin n)} (hl : l.Perm (List.finRange n)) (f : V n → ℝ) (x : V n) :
    diffs h l f x = corners f x (x + h) := by
  have : LeftCommutative (diffOp h : Fin n → (V n → ℝ) → V n → ℝ) := ⟨fun i j f => diffOp_comm h i j f⟩
  rw [← diffs_eq_corners, diffs, diffs, hl.foldr_eq]

/-- A box of dimension `n` with `a_i < b_i` for every `i` has `2^n` different corners. -/
theorem corner_count {n : ℕ} {a b : V n} (hab : ∀ i, a i < b i) :
    (Finset.univ.image fun (σ : Fin n → Bool) (i : Fin n) => if σ i then b i else a i).card = 2 ^ n := by
  rw [Finset.card_image_of_injective, Finset.card_univ]
  · simp
  · intro σ τ h
    funext i
    have := congrFun h i
    have hi := (hab i).ne
    cases hs : σ i <;> cases ht : τ i <;> simp_all

/-- The full chain: iterated differences in any order, the integral of the mixed partial derivative, the integral of
`dω`, and the boundary integral of `ω`. -/
theorem difference_chain {n : ℕ} {f : V (n + 1) → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) {h : V (n + 1)} (hh : 0 ≤ h)
    {l : List (Fin (n + 1))} (hl : l.Perm (List.finRange (n + 1))) (x : V (n + 1)) :
    diffs h l f x = ∫ y in Icc x (x + h), mixedPartial f y ∧
      diffs h l f x = boxInt (extDeriv (didForm f)) x (x + h) ∧ diffs h l f x = bdryInt (didForm f) x (x + h) := by
  have hab : x ≤ x + h := le_add_of_nonneg_right hh
  have k := did_stokes_all hf hab
  rw [diffs_perm h hl]
  exact ⟨(corners_eq_integral hf hab).symm, k.1, k.1.trans k.2⟩

/-- The unit cube `[0,1]^n`. -/
abbrev Cube (n : ℕ) := Fin n → unitInterval

/-- Cubical chains of dimension `n` in a type `X`, with integer coefficients.  A cube is any map `[0,1]^n → X`, with no
continuity assumed. -/
abbrev Chains (X : Type*) (n : ℕ) := (Cube n → X) →₀ ℤ

/-- The face of a cube at end `c` (`0` or `1`) of coordinate `i`. -/
def face {X : Type*} {n : ℕ} (s : Cube (n + 1) → X) (i : Fin (n + 1)) (c : Bool) : Cube n → X :=
  fun y => s (i.insertNth (if c then 1 else 0) y)

/-- The cubical boundary: `∂s = ∑_i (-1)^i (face at 1 - face at 0)`, extended linearly. -/
noncomputable def bd {X : Type*} {n : ℕ} : Chains X (n + 1) →ₗ[ℤ] Chains X n :=
  Finsupp.lsum ℤ fun s => LinearMap.toSpanSingleton ℤ _
    (∑ i : Fin (n + 1), ∑ c : Bool, ((-1 : ℤ) ^ (i : ℕ) * if c then 1 else -1) • Finsupp.single (face s i c) 1)

theorem bd_single {X : Type*} {n : ℕ} (s : Cube (n + 1) → X) :
    bd (Finsupp.single s 1) =
      ∑ i : Fin (n + 1), ∑ c : Bool, ((-1 : ℤ) ^ (i : ℕ) * if c then 1 else -1) • Finsupp.single (face s i c) (1 : ℤ) := by
  simp [bd]

/-- Two faces of a face, taken in the other order. -/
theorem face_face {X : Type*} {n : ℕ} (s : Cube (n + 2) → X) (i : Fin (n + 2)) (j : Fin (n + 1)) (c d : Bool) :
    face (face s i c) j d = face (face s (i.succAbove j) d) (j.predAbove i) c := by
  funext y
  unfold face
  congr 1
  generalize (if c then (1 : unitInterval) else 0) = a
  generalize (if d then (1 : unitInterval) else 0) = b
  funext k
  refine Fin.succAboveCases i ?_ (fun l => ?_) k
  · have h : ((i.succAbove j).insertNth b ((j.predAbove i).insertNth a y) : Cube (n + 2))
        ((i.succAbove j).succAbove (j.predAbove i)) = a := by
      rw [Fin.insertNth_apply_succAbove, Fin.insertNth_apply_same]
    rw [Fin.succAbove_succAbove_predAbove] at h
    rw [h, Fin.insertNth_apply_same]
  · refine Fin.succAboveCases j ?_ (fun m => ?_) l
    · rw [Fin.insertNth_apply_succAbove, Fin.insertNth_apply_same, Fin.insertNth_apply_same]
    · rw [Fin.insertNth_apply_succAbove, Fin.insertNth_apply_succAbove,
        ← Fin.succAbove_succAbove_succAbove_predAbove i j m, Fin.insertNth_apply_succAbove,
        Fin.insertNth_apply_succAbove]

/-- The boundary of a boundary vanishes. -/
theorem bd_bd {X : Type*} {n : ℕ} (z : Chains X (n + 2)) : bd (bd z) = 0 := by
  have h : ∀ s : Cube (n + 2) → X, bd (bd (Finsupp.single s 1)) = 0 := by
    intro s
    simp only [bd_single, map_sum, map_zsmul, smul_sum, smul_smul]
    rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
    refine Finset.sum_involution
      (fun p _ => (((p.1.1.1.succAbove p.1.2, p.2), p.1.2.predAbove p.1.1.1), p.1.1.2)) ?_ ?_ ?_ ?_
    · rintro ⟨⟨⟨i, c⟩, j⟩, d⟩ -
      dsimp only
      rw [← face_face s i j c d, ← add_smul]
      have := Fin.neg_one_pow_succAbove_add_predAbove (R := ℤ) i j
      rw [pow_add, pow_add] at this
      convert zero_smul ℤ _
      linear_combination ((if c then 1 else -1) * (if d then 1 else -1) : ℤ) * this
    · rintro ⟨⟨⟨i, c⟩, j⟩, d⟩ - - h
      simp only [Prod.mk.injEq] at h
      exact Fin.succAbove_ne i j h.1.1.1
    · intros
      exact Finset.mem_univ _
    · rintro ⟨⟨⟨i, c⟩, j⟩, d⟩ -
      simp only [Fin.succAbove_succAbove_predAbove, Fin.predAbove_predAbove_succAbove]
  have : (bd ∘ₗ bd : Chains X (n + 2) →ₗ[ℤ] Chains X n) = 0 := by
    refine Finsupp.lhom_ext' fun s => LinearMap.ext_ring ?_
    simpa using h s
  exact LinearMap.congr_fun this z

/-- The angular form `(-v du + u dv)/(u² + v²)` on the plane without the origin. -/
noncomputable def angular : Form 2 1 := fun x =>
  (-x 1 / (x 0 ^ 2 + x 1 ^ 2)) • dx 0 + (x 0 / (x 0 ^ 2 + x 1 ^ 2)) • dx 1

/-- `d² = 0` makes the sequence of differential forms a complex; it does not make it exact.  Away from the origin the
angular form satisfies `dω = 0`, but it is not `dg` for any function `g` there. -/
theorem closed_not_exact : (∀ x : V 2, x ≠ 0 → extDeriv angular x = 0) ∧
    ¬ ∃ g : V 2 → ℝ, ∀ x : V 2, x ≠ 0 → DifferentiableAt ℝ g x ∧ extDeriv (zeroForm g) x = angular x := by
  constructor
  · intro x hx
    have hr : x 0 ^ 2 + x 1 ^ 2 ≠ 0 := by
      intro h
      apply hx
      have h0 : x 0 = 0 := by nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]
      have h1 : x 1 = 0 := by nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]
      funext i
      fin_cases i
      · exact h0
      · exact h1
    let c : Fin 2 → V 2 → ℝ := ![fun y => -y 1 / (y 0 ^ 2 + y 1 ^ 2), fun y => y 0 / (y 0 ^ 2 + y 1 ^ 2)]
    have hcd : ∀ I, DifferentiableAt ℝ (c I) x := by
      intro I
      fin_cases I
      · change DifferentiableAt ℝ (fun y : V 2 => -y 1 / (y 0 ^ 2 + y 1 ^ 2)) x
        fun_prop (disch := exact hr)
      · change DifferentiableAt ℝ (fun y : V 2 => y 0 / (y 0 ^ 2 + y 1 ^ 2)) x
        fun_prop (disch := exact hr)
    have hsum : angular = fun y => ∑ I : Fin 2, c I y • dx I := by
      funext y
      simp [angular, c, Fin.sum_univ_two]
    have hx2 : (![x 0, x 1] : V 2) = x := by
      funext i
      fin_cases i <;> rfl
    -- the two partial derivatives that enter `dω`
    have d1 : fderiv ℝ (c 1) x (e 0) = (x 1 ^ 2 - x 0 ^ 2) / (x 0 ^ 2 + x 1 ^ 2) ^ 2 := by
      have k := (hx2.symm ▸ (hcd 1).hasFDerivAt : HasFDerivAt (c 1) (fderiv ℝ (c 1) x) ![x 0, x 1]).comp_hasDerivAt
        (x 0) (path_u (x 1) (x 0))
      have k' : HasDerivAt (fun t : ℝ => t / (t ^ 2 + x 1 ^ 2)) ((x 1 ^ 2 - x 0 ^ 2) / (x 0 ^ 2 + x 1 ^ 2) ^ 2) (x 0) := by
        convert (hasDerivAt_id' (x 0)).div (((hasDerivAt_id' (x 0)).pow 2).add_const (x 1 ^ 2)) hr using 1
        simp only [Pi.pow_apply]
        ring
      exact k.unique k'
    have d0 : fderiv ℝ (c 0) x (e 1) = (x 1 ^ 2 - x 0 ^ 2) / (x 0 ^ 2 + x 1 ^ 2) ^ 2 := by
      have k := (hx2.symm ▸ (hcd 0).hasFDerivAt : HasFDerivAt (c 0) (fderiv ℝ (c 0) x) ![x 0, x 1]).comp_hasDerivAt
        (x 1) (path_v (x 0) (x 1))
      have k' : HasDerivAt (fun t : ℝ => -t / (x 0 ^ 2 + t ^ 2)) ((x 1 ^ 2 - x 0 ^ 2) / (x 0 ^ 2 + x 1 ^ 2) ^ 2) (x 1) := by
        convert (hasDerivAt_id' (x 1)).neg.div (((hasDerivAt_id' (x 1)).pow 2).const_add (x 0 ^ 2)) hr using 1
        simp only [Pi.pow_apply, Pi.neg_apply]
        ring
      exact k.unique k'
    rw [hsum, d_coordinates _ c dx x fun I _ => hcd I]
    ext w
    simp only [Fin.sum_univ_two, d0, d1, ContinuousAlternatingMap.add_apply, ContinuousAlternatingMap.smul_apply,
      wedge_apply, dx_apply, Fin.removeNth, ContinuousLinearMap.proj_apply, smul_eq_mul]
    simp
    ring
  · rintro ⟨g, hg⟩
    have hc : ∀ t : ℝ, (![Real.cos t, Real.sin t] : V 2) ≠ 0 := by
      intro t h
      have h0 : Real.cos t = 0 := congrFun h 0
      have h1 : Real.sin t = 0 := congrFun h 1
      have := Real.sin_sq_add_cos_sq t
      rw [h0, h1] at this
      norm_num at this
    have hp : ∀ t : ℝ, HasDerivAt (fun t => (![Real.cos t, Real.sin t] : V 2)) ![-Real.sin t, Real.cos t] t := by
      intro t
      rw [hasDerivAt_pi]
      intro i
      fin_cases i
      · simpa using Real.hasDerivAt_cos t
      · simpa using Real.hasDerivAt_sin t
    have hd : ∀ t : ℝ, HasDerivAt (fun t => g ![Real.cos t, Real.sin t]) 1 t := by
      intro t
      have h1 := (hg _ (hc t)).1.hasFDerivAt.comp_hasDerivAt t (hp t)
      have h2 : fderiv ℝ g ![Real.cos t, Real.sin t] ![-Real.sin t, Real.cos t] = 1 := by
        rw [← d_zeroForm, (hg _ (hc t)).2]
        simp [angular, dx_apply]
        nlinarith [Real.sin_sq_add_cos_sq t]
      rwa [h2] at h1
    have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := 2 * Real.pi) (fun t _ => hd t)
      (continuous_const.intervalIntegrable _ _)
    simp at h

/-- On an open convex set, such as the plane or an open rectangle, a one-form with `dω = 0` is `dg` for some `g`.  This is
the Poincaré lemma and uses the shape of the set; `d² = 0` alone does not give it (`closed_not_exact`). -/
theorem closed_exact_convex {s : Set (V 2)} (hs : Convex ℝ s) (ho : IsOpen s) {ω : Form 2 1} (hω : DifferentiableOn ℝ ω s)
    (hd : ∀ x ∈ s, extDeriv ω x = 0) :
    ∃ g : V 2 → ℝ, ∀ x ∈ s, DifferentiableAt ℝ g x ∧ extDeriv (zeroForm g) x = ω x := by
  let L : (V 2 [⋀^Fin 1]→L[ℝ] ℝ) →L[ℝ] V 2 →L[ℝ] ℝ :=
    (ContinuousAlternatingMap.ofSubsingletonLIE (𝕜 := ℝ) (E := V 2) (F := ℝ) (0 : Fin 1)).symm.toContinuousLinearEquiv.toContinuousLinearMap
  have hL : ∀ φ v, L φ v = φ fun _ => v := fun φ v => rfl
  have hda : ∀ x ∈ s, DifferentiableAt ℝ ω x := fun x hx => hω.differentiableAt (ho.mem_nhds hx)
  obtain ⟨g, hg⟩ := hs.exists_forall_hasFDerivAt_of_fderiv_symmetric (ω := fun x => L (ω x)) ho
    (L.differentiable.comp_differentiableOn hω) (by
      intro x hx v w
      have h := congrArg (fun φ => φ ![v, w]) (hd x hx)
      have h1 : fderiv ℝ (fun x => L (ω x)) x = L ∘L fderiv ℝ ω x := (L.hasFDerivAt.comp x (hda x hx).hasFDerivAt).fderiv
      simp [extDeriv, ContinuousAlternatingMap.alternatizeUncurryFin_apply, Fin.sum_univ_two] at h
      have e1 : (![w] : Fin 1 → V 2) = fun _ => w := by funext j; fin_cases j; rfl
      have e2 : ((1 : Fin 2).removeNth ![v, w] : Fin 1 → V 2) = fun _ => v := by funext j; fin_cases j; rfl
      rw [e2, e1] at h
      rw [h1]
      simp only [ContinuousLinearMap.comp_apply, hL]
      linarith)
  refine ⟨g, fun x hx => ⟨(hg x hx).differentiableAt, ?_⟩⟩
  ext w
  have : w = fun _ => w 0 := by funext j; fin_cases j; rfl
  rw [this, d_zeroForm, (hg x hx).fderiv, hL]

end CausalStokes

#print axioms CausalStokes.contDiff_eval
#print axioms CausalStokes.stokes_box
#print axioms CausalStokes.vol_apply
#print axioms CausalStokes.vol_basis
#print axioms CausalStokes.tail_succ
#print axioms CausalStokes.tail_zero
#print axioms CausalStokes.volTail_zero
#print axioms CausalStokes.volTail_succ
#print axioms CausalStokes.corners_zero
#print axioms CausalStokes.corners_succ
#print axioms CausalStokes.contDiff_iter
#print axioms CausalStokes.slice_iter
#print axioms CausalStokes.didForm_smooth
#print axioms CausalStokes.d_didForm
#print axioms CausalStokes.corners_eq_boundary
#print axioms CausalStokes.corners_eq_integral
#print axioms CausalStokes.did_stokes_all
#print axioms CausalStokes.extDeriv_smooth
#print axioms CausalStokes.boundary_of_exact
#print axioms CausalStokes.boundary_gauge
#print axioms CausalStokes.wedge_apply
#print axioms CausalStokes.d_coordinates
#print axioms CausalStokes.corners_two
#print axioms CausalStokes.dx_apply
#print axioms CausalStokes.didForm_one
#print axioms CausalStokes.d_om
#print axioms CausalStokes.area_form
#print axioms CausalStokes.line_integral
#print axioms CausalStokes.boundary_ccw
#print axioms CausalStokes.ftc
#print axioms CausalStokes.path_v
#print axioms CausalStokes.path_u
#print axioms CausalStokes.edges_om
#print axioms CausalStokes.did_stokes
#print axioms CausalStokes.did_area
#print axioms CausalStokes.did_calculus
#print axioms CausalStokes.did_iterated
#print axioms CausalStokes.upper_square
#print axioms CausalStokes.lower_square
#print axioms CausalStokes.d_zeroForm
#print axioms CausalStokes.zeroForm_smooth
#print axioms CausalStokes.lower_square_not_closed
#print axioms CausalStokes.loop_exact
#print axioms CausalStokes.did_uv
#print axioms CausalStokes.diagram_as_drawn
#print axioms CausalStokes.other_potential
#print axioms CausalStokes.integrable_in
#print axioms CausalStokes.meanIn_sub
#print axioms CausalStokes.parallel_trends_iff
#print axioms CausalStokes.seen_mean
#print axioms CausalStokes.did_att
#print axioms CausalStokes.did_identifies_iff
#print axioms CausalStokes.same_data_different_effect
#print axioms CausalStokes.marginal_effect
#print axioms CausalStokes.diffOp_comm
#print axioms CausalStokes.diffs_succ
#print axioms CausalStokes.diffs_eq_corners
#print axioms CausalStokes.diffs_perm
#print axioms CausalStokes.corner_count
#print axioms CausalStokes.difference_chain
#print axioms CausalStokes.bd_single
#print axioms CausalStokes.face_face
#print axioms CausalStokes.bd_bd
#print axioms CausalStokes.closed_not_exact
#print axioms CausalStokes.wedge_self
#print axioms CausalStokes.square_as_drawn
#print axioms CausalStokes.folder_is_vacuous
#print axioms CausalStokes.closed_exact_convex
