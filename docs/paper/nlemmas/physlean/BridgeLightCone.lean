import Mathlib.Analysis.Matrix.PosDef
import Physlib.Relativity.Causality.Basic
import Physlib.Relativity.PauliMatrices.SelfAdjoint
import Physlib.Relativity.LorentzGroup.Boosts.Axis
import QuantumInfo.States.Mixed.MState

/-!
# Cross-check of Propositions 3.9, 3.13 and 3.14 against PhysLean (Physlib)

The paper writes `G ∈ Herm(2)` as
`G(ζ) = [[ζ₀+ζ₃, ζ₁−iζ₂], [ζ₁+iζ₂, ζ₀−ζ₃]]` (definition `herm2` of `su3/LinAlg2.lean`,
restated verbatim below as `H`, with `ζ : Lorentz.Vector 3`, time index `Sum.inl 0`).
Here each physics claim is restated with PhysLean's own definitions:

* `PauliMatrix.pauliMatrix`, `PauliMatrix.pauliBasis` (the contravariant Pauli basis
  `(σ₀, σ₁, σ₂, σ₃)`), and `PauliMatrix.pauliBasis'` (the covariant basis `(σ₀, −σ₁, −σ₂, −σ₃)`,
  the one PhysLean's `SL2C.toLorentzGroup` is built on);
* the Minkowski product `⟪p, q⟫ₘ` (signature `(+,−,−,−)`);
* `Lorentz.Vector.causallyFollows`, `interiorFutureLightCone`, `futureLightConeBoundary`;
* `LorentzGroup.boostAxis`, `Lorentz.SL2C.boostAxis`.

Convention finding (`boost_convention`): PhysLean's Lorentz matrix of `h ∈ SL(2,ℂ)` acts on
covariant Pauli coordinates; the paper's `ζ` are contravariant. For the paper's
`h = diag(e^{α/2}, e^{−α/2})` PhysLean's matrix has `(0,3)` entry `−sinh α`, while the matrix
by which `h` moves the paper's `ζ` has `(0,3)` entry `+sinh α`; the two are conjugate by `η`.
-/

open Matrix Lorentz Lorentz.Vector PauliMatrix
open scoped PauliMatrix ComplexOrder

namespace PhysleanBridge

noncomputable section

/-- The paper's `G(ζ)` (`LinAlg2.herm2`), indexed by PhysLean's `Lorentz.Vector 3`. -/
def H (ζ : Lorentz.Vector 3) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![((ζ (Sum.inl 0) + ζ (Sum.inr 2) : ℝ) : ℂ),
      (ζ (Sum.inr 0) : ℂ) - Complex.I * (ζ (Sum.inr 1) : ℂ);
     (ζ (Sum.inr 0) : ℂ) + Complex.I * (ζ (Sum.inr 1) : ℂ),
      ((ζ (Sum.inl 0) - ζ (Sum.inr 2) : ℝ) : ℂ)]

/-! ## Coordinates: the paper's `ζ` are PhysLean's contravariant Pauli coordinates -/

/-- `G(ζ) = Σ_μ ζ^μ σ_μ` with PhysLean's Pauli matrices. -/
theorem H_eq_sum_pauliMatrix (ζ : Lorentz.Vector 3) :
    H ζ = ∑ μ, (ζ μ : ℂ) • pauliMatrix μ := by
  simp only [Fintype.sum_sum_type, Finset.univ_unique, Fin.default_eq_zero,
    Finset.sum_singleton, Fin.sum_univ_three]
  ext a b
  fin_cases a <;> fin_cases b <;>
    simp [H, pauliMatrix, Complex.ext_iff]
  ring

theorem H_isSelfAdjoint (ζ : Lorentz.Vector 3) : IsSelfAdjoint (H ζ) := by
  rw [H_eq_sum_pauliMatrix]
  refine isSelfAdjoint_sum _ fun μ _ => ?_
  have h1 : IsSelfAdjoint (ζ μ : ℂ) := Complex.conj_ofReal _
  exact h1.smul (PauliMatrix.pauliMatrix_selfAdjoint μ)

/-- `G(ζ)` as an element of PhysLean's `selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)`. -/
def Hsa (ζ : Lorentz.Vector 3) : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ) :=
  ⟨H ζ, H_isSelfAdjoint ζ⟩

/-- The paper's coordinates `ζ` of `G` are exactly its coordinates in PhysLean's
(contravariant) Pauli basis `pauliBasis = (σ₀, σ₁, σ₂, σ₃)`. -/
theorem pauliBasis_repr_H (ζ : Lorentz.Vector 3) :
    ⇑(PauliMatrix.pauliBasis.repr (Hsa ζ)) = ζ := by
  have : Hsa ζ = ∑ μ, ζ μ • PauliMatrix.pauliBasis μ := by
    apply Subtype.ext
    simp only [Hsa, PauliMatrix.pauliBasis, Module.Basis.coe_mk, AddSubgroup.val_finsetSum,
      selfAdjoint.val_smul, PauliMatrix.pauliSelfAdjoint]
    rw [H_eq_sum_pauliMatrix]
    refine Finset.sum_congr rfl fun μ _ => ?_
    rw [Complex.coe_smul]
  rw [this, Module.Basis.repr_sum_self]

/-- In PhysLean's covariant basis `pauliBasis' = (σ₀, −σ₁, −σ₂, −σ₃)` (the one underlying
`SL2C.toLorentzGroup`), the coordinates of `G(ζ)` are `ηζ`, not `ζ`. -/
theorem pauliBasis'_repr_H (ζ : Lorentz.Vector 3) :
    ⇑(PauliMatrix.pauliBasis'.repr (Hsa ζ)) = minkowskiMatrix *ᵥ ζ := by
  have pb : ∀ i, ((PauliMatrix.pauliBasis' i : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) :
      Matrix (Fin 2) (Fin 2) ℂ) = (PauliMatrix.pauliSelfAdjoint' i).1 := by
    intro i; rw [PauliMatrix.pauliBasis', Module.Basis.coe_mk]
  have p0 : (PauliMatrix.pauliSelfAdjoint' (Sum.inl 0)).1 = !![1, 0; 0, 1] := by
    show (1 : Matrix (Fin 2) (Fin 2) ℂ) = _
    ext a b; fin_cases a <;> fin_cases b <;> rfl
  have p1 : (PauliMatrix.pauliSelfAdjoint' (Sum.inr 0)).1 = -!![0, 1; 1, 0] := rfl
  have p2 : (PauliMatrix.pauliSelfAdjoint' (Sum.inr 1)).1 =
    -!![0, -Complex.I; Complex.I, 0] := rfl
  have p3 : (PauliMatrix.pauliSelfAdjoint' (Sum.inr 2)).1 = -!![1, 0; 0, -1] := rfl
  have hm : H ζ = ∑ μ, (minkowskiMatrix *ᵥ ζ) μ •
      ((PauliMatrix.pauliBasis' μ : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) :
        Matrix (Fin 2) (Fin 2) ℂ) := by
    simp only [pb, Fintype.sum_sum_type, Finset.univ_unique, Fin.default_eq_zero,
      Finset.sum_singleton, Fin.sum_univ_three, minkowskiMatrix.mulVec_inl_0,
      minkowskiMatrix.mulVec_inr_i]
    rw [p0, p1, p2, p3]
    ext a b
    fin_cases a <;> fin_cases b <;> simp [H, Complex.ext_iff] <;> ring_nf
  have : Hsa ζ = ∑ μ, (minkowskiMatrix *ᵥ ζ) μ • PauliMatrix.pauliBasis' μ := by
    apply Subtype.ext
    simp only [Hsa, AddSubgroup.val_finsetSum, selfAdjoint.val_smul]
    exact hm
  rw [this, Module.Basis.repr_sum_self]

/-! ## Prop 3.13(a): determinant = Minkowski norm, PSD = closed future light cone -/

/-- `det G(ζ) = ⟪ζ, ζ⟫ₘ` with PhysLean's Minkowski product (signature `(+,−,−,−)`). -/
theorem H_det (ζ : Lorentz.Vector 3) : (H ζ).det = ((⟪ζ, ζ⟫ₘ : ℝ) : ℂ) := by
  rw [minkowskiProduct_toCoord, H, det_fin_two_of, Fin.sum_univ_three]
  push_cast
  ring_nf
  rw [Complex.I_sq]
  ring

/-- The paper's coordinate description of the closed future cone (`0 ≤ ζ₀`, `|ζ|² ≤ ζ₀²`, as in
`LinAlg2.herm2_posSemidef_iff`) is PhysLean's `causallyFollows 0 ζ`. -/
theorem paper_cone_iff_causallyFollows (ζ : Lorentz.Vector 3) :
    (0 ≤ ζ (Sum.inl 0) ∧
      ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2 ≤ ζ (Sum.inl 0) ^ 2) ↔
      causallyFollows 0 ζ := by
  have hm : ⟪ζ, ζ⟫ₘ = ζ (Sum.inl 0) ^ 2 -
      (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) := by
    rw [minkowskiProduct_toCoord, Fin.sum_univ_three]; ring
  simp only [causallyFollows, interiorFutureLightCone, futureLightConeBoundary, sub_zero,
    Set.mem_ofPred_eq, causalCharacter, hm]
  constructor
  · rintro ⟨h0, h1⟩
    by_cases he : ζ (Sum.inl 0) ^ 2 -
        (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) = 0
    · right; simp [he, h0]
    · left
      have hp : 0 < ζ (Sum.inl 0) ^ 2 -
          (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) :=
        lt_of_le_of_ne (by linarith) (Ne.symm he)
      refine ⟨by simp [he, hp], lt_of_le_of_ne h0 ?_⟩
      intro h; rw [← h] at hp
      nlinarith [sq_nonneg (ζ (Sum.inr 0)), sq_nonneg (ζ (Sum.inr 1)),
        sq_nonneg (ζ (Sum.inr 2))]
  · rintro (⟨hc, ht⟩ | ⟨hc, ht⟩)
    · refine ⟨ht.le, ?_⟩
      split_ifs at hc with h1 h2
      · linarith
    · refine ⟨ht, ?_⟩
      split_ifs at hc with h1 h2
      · linarith

/-- Restated from `LinAlg2.herm2_posSemidef_iff` (same proof): `G(ζ) ≥ 0` iff `ζ₀ ≥ |ζ|`. -/
theorem H_posSemidef_iff_coords (ζ : Lorentz.Vector 3) :
    (H ζ).PosSemidef ↔ (0 ≤ ζ (Sum.inl 0) ∧
      ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2 ≤ ζ (Sum.inl 0) ^ 2) := by
  set z0 := ζ (Sum.inl 0); set z1 := ζ (Sum.inr 0); set z2 := ζ (Sum.inr 1)
  set z3 := ζ (Sum.inr 2)
  have hdet : (H ζ).det = ((z0 ^ 2 - z1 ^ 2 - z2 ^ 2 - z3 ^ 2 : ℝ) : ℂ) := by
    rw [H_det, minkowskiProduct_toCoord, Fin.sum_univ_three]; push_cast; ring
  constructor
  · intro h
    have d0 : (0 : ℂ) ≤ H ζ 0 0 := h.diag_nonneg
    have d1 : (0 : ℂ) ≤ H ζ 1 1 := h.diag_nonneg
    have dd : (0 : ℂ) ≤ (H ζ).det := h.det_nonneg
    rw [hdet] at dd
    have e0 : H ζ 0 0 = ((z0 + z3 : ℝ) : ℂ) := by simp [H, z0, z3]
    have e1 : H ζ 1 1 = ((z0 - z3 : ℝ) : ℂ) := by simp [H, z0, z3]
    rw [e0, Complex.zero_le_real] at d0
    rw [e1, Complex.zero_le_real] at d1
    rw [Complex.zero_le_real] at dd
    constructor <;> linarith
  · rintro ⟨h0, h1⟩
    refine PosSemidef.of_dotProduct_mulVec_nonneg (H_isSelfAdjoint ζ) fun x => ?_
    set a := (x 0).re; set b := (x 0).im; set c := (x 1).re; set d := (x 1).im
    have hre : (star x ⬝ᵥ (H ζ *ᵥ x)).re
        = z0 * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) + z1 * (2 * a * c + 2 * b * d)
          + z2 * (2 * a * d - 2 * b * c) + z3 * (a ^ 2 + b ^ 2 - c ^ 2 - d ^ 2) := by
      simp [H, dotProduct, mulVec, Fin.sum_univ_two, Complex.mul_re, Complex.mul_im,
        a, b, c, d, z0, z1, z2, z3]
      ring
    have him : (star x ⬝ᵥ (H ζ *ᵥ x)).im = 0 := by
      simp [H, dotProduct, mulVec, Fin.sum_univ_two, Complex.mul_re, Complex.mul_im]
      ring
    rw [Complex.le_def, hre, him]
    refine ⟨?_, rfl⟩
    simp only [Complex.zero_re]
    set N := a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2
    set m := a ^ 2 + b ^ 2 - c ^ 2 - d ^ 2
    set X := 2 * a * c + 2 * b * d
    set Y := 2 * a * d - 2 * b * c
    have hbloch : m ^ 2 + X ^ 2 + Y ^ 2 = N ^ 2 := by simp only [m, X, Y, N]; ring
    have hcs : (z1 * X + z2 * Y + z3 * m) ^ 2 ≤ (z0 * N) ^ 2 := by
      have l : (z1 * X + z2 * Y + z3 * m) ^ 2 ≤
          (z1 ^ 2 + z2 ^ 2 + z3 ^ 2) * (X ^ 2 + Y ^ 2 + m ^ 2) := by
        nlinarith [sq_nonneg (z1 * Y - z2 * X), sq_nonneg (z1 * m - z3 * X),
          sq_nonneg (z2 * m - z3 * Y)]
      have hN : 0 ≤ X ^ 2 + Y ^ 2 + m ^ 2 := by positivity
      calc _ ≤ _ := l
        _ ≤ z0 ^ 2 * (X ^ 2 + Y ^ 2 + m ^ 2) := mul_le_mul_of_nonneg_right h1 hN
        _ = (z0 * N) ^ 2 := by rw [mul_pow, ← hbloch]; ring
    have hN0 : 0 ≤ z0 * N := mul_nonneg h0 (by positivity)
    have := (abs_le_of_sq_le_sq' hcs hN0).1
    linarith

/-- **Prop 3.13(a), cross-checked.** `G(ζ)` is positive semidefinite iff `ζ` lies in PhysLean's
closed causal future of the origin (`causallyFollows 0 ζ`: interior of the future light cone
or its future boundary). -/
theorem H_posSemidef_iff_causallyFollows (ζ : Lorentz.Vector 3) :
    (H ζ).PosSemidef ↔ causallyFollows 0 ζ :=
  (H_posSemidef_iff_coords ζ).trans (paper_cone_iff_causallyFollows ζ)

/-- The apex: `G(ζ) = 0` iff `ζ = 0`. -/
theorem H_eq_zero_iff (ζ : Lorentz.Vector 3) : H ζ = 0 ↔ ζ = 0 := by
  constructor
  · intro h
    have e00 := congrFun (congrFun h 0) 0
    have e11 := congrFun (congrFun h 1) 1
    have e10 := congrFun (congrFun h 1) 0
    simp [H, Complex.ext_iff] at e00 e11 e10
    funext μ
    rcases μ with μ | μ <;> fin_cases μ
    · show ζ (Sum.inl 0) = 0; linarith
    · exact e10.1
    · exact e10.2
    · show ζ (Sum.inr 2) = 0; linarith
  · rintro rfl
    ext a b; fin_cases a <;> fin_cases b <;> simp [H]

/-- **Prop 3.13(a), timelike part.** `G(ζ)` is positive definite (positive semidefinite of rank
two) iff `ζ` is in PhysLean's open future light cone `interiorFutureLightCone 0`. -/
theorem H_posDef_iff_interiorFutureLightCone (ζ : Lorentz.Vector 3) :
    (H ζ).PosDef ↔ ζ ∈ interiorFutureLightCone 0 := by
  have hm : ⟪ζ, ζ⟫ₘ = ζ (Sum.inl 0) ^ 2 -
      (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) := by
    rw [minkowskiProduct_toCoord, Fin.sum_univ_three]; ring
  simp only [interiorFutureLightCone, Set.mem_ofPred_eq, sub_zero, causalCharacter, hm]
  constructor
  · intro h
    have hpsd := (H_posSemidef_iff_coords ζ).1 h.posSemidef
    have hu : IsUnit (H ζ) := (h.posSemidef.posDef_iff_isUnit).1 h
    have hd : (H ζ).det ≠ 0 := ((isUnit_iff_isUnit_det _).1 hu).ne_zero
    rw [H_det, hm, Ne, Complex.ofReal_eq_zero] at hd
    have hp : 0 < ζ (Sum.inl 0) ^ 2 -
        (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) :=
      lt_of_le_of_ne (by linarith [hpsd.2]) (Ne.symm hd)
    refine ⟨by simp [hd, hp], lt_of_le_of_ne hpsd.1 ?_⟩
    intro h0; rw [← h0] at hp
    nlinarith [sq_nonneg (ζ (Sum.inr 0)), sq_nonneg (ζ (Sum.inr 1)),
      sq_nonneg (ζ (Sum.inr 2))]
  · rintro ⟨hc, ht⟩
    have hp : 0 < ζ (Sum.inl 0) ^ 2 -
        (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) := by
      split_ifs at hc with h1 h2
      · exact h2
    have hpsd : (H ζ).PosSemidef := (H_posSemidef_iff_coords ζ).2 ⟨ht.le, by linarith⟩
    rw [hpsd.posDef_iff_isUnit, isUnit_iff_isUnit_det, H_det, hm, isUnit_iff_ne_zero, Ne,
      Complex.ofReal_eq_zero]
    exact hp.ne'

/-- **Prop 3.13(a), null part.** For `G(ζ) ≥ 0`: `det G = 0` and `G ≠ 0` (the paper's rank-one
case, by `LinAlg2.rank_one_iff_of_psd`) iff `ζ ≠ 0` lies on PhysLean's future light-cone
boundary. -/
theorem H_null_iff_futureLightConeBoundary (ζ : Lorentz.Vector 3) (hG : (H ζ).PosSemidef) :
    ((H ζ).det = 0 ∧ H ζ ≠ 0) ↔ (ζ ∈ futureLightConeBoundary 0 ∧ ζ ≠ 0) := by
  have hm : ⟪ζ, ζ⟫ₘ = ζ (Sum.inl 0) ^ 2 -
      (ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2) := by
    rw [minkowskiProduct_toCoord, Fin.sum_univ_three]; ring
  have hpsd := (H_posSemidef_iff_coords ζ).1 hG
  rw [H_det, Complex.ofReal_eq_zero, Ne, H_eq_zero_iff]
  simp only [futureLightConeBoundary, Set.mem_ofPred_eq, sub_zero, causalCharacter]
  constructor
  · rintro ⟨hd, hn⟩
    exact ⟨⟨by simp [hd], hpsd.1⟩, hn⟩
  · rintro ⟨⟨hc, _⟩, hn⟩
    refine ⟨?_, hn⟩
    by_contra hd
    simp only [hd, ↓reduceIte] at hc
    split_ifs at hc

/-! ## Prop 3.14: the trace-one slice (Bloch ball) in PhysLean's coordinates -/

/-- `tr G(ζ) = 2ζ₀ = 2 · timeComponent ζ`; PhysLean's `scalarCoeff` of `G(ζ)` is `ζ₀`. -/
theorem H_trace (ζ : Lorentz.Vector 3) :
    (H ζ).trace = 2 * (ζ.timeComponent : ℂ) ∧
      PauliMatrix.scalarCoeff (Hsa ζ) = ζ.timeComponent := by
  refine ⟨?_, ?_⟩
  · simp [H, trace, Fin.sum_univ_two, timeComponent]; ring
  · have h := PauliMatrix.trace_eq_two_mul_scalarCoeff (Hsa ζ)
    have h2 : (H ζ).trace = 2 * (ζ.timeComponent : ℂ) := by
      simp [H, trace, Fin.sum_univ_two, timeComponent]; ring
    change (H ζ).trace = _ at h
    rw [h2] at h
    exact_mod_cast (mul_left_cancel₀ two_ne_zero h).symm

/-- **Prop 3.14, cross-checked.** On the slice `ζ₀ = ½` (trace one), `G(ζ) ≥ 0` iff the
Euclidean norm of PhysLean's `spatialPart ζ` is at most `½` (the Bloch ball; Bloch vector `2ζ`). -/
theorem bloch_ball_spatialPart (ζ : Lorentz.Vector 3) (h0 : ζ.timeComponent = 1 / 2) :
    (H ζ).PosSemidef ↔ ‖ζ.spatialPart‖ ≤ 1 / 2 := by
  rw [H_posSemidef_iff_coords ζ]
  have h0' : ζ (Sum.inl 0) = 1 / 2 := h0
  have hn : ‖ζ.spatialPart‖ ^ 2 =
      ζ (Sum.inr 0) ^ 2 + ζ (Sum.inr 1) ^ 2 + ζ (Sum.inr 2) ^ 2 := by
    rw [EuclideanSpace.norm_eq, Real.sq_sqrt (by positivity), Fin.sum_univ_three]
    simp
  rw [h0', ← hn]
  constructor
  · rintro ⟨-, h⟩
    nlinarith [norm_nonneg ζ.spatialPart]
  · intro h
    exact ⟨by norm_num, by nlinarith [norm_nonneg ζ.spatialPart]⟩

/-! ## Prop 3.13(c): the boost `diag(e^{α/2}, e^{−α/2})` against PhysLean's `boostAxis` -/

/-- The paper's `h = diag(e^{α/2}, e^{−α/2})` (`LinAlg2.boost`). -/
def paperBoost (α : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  diagonal fun k => ((![Real.exp (α / 2), Real.exp (-(α / 2))] k : ℝ) : ℂ)

lemma exp_half_ne (α : ℝ) : Real.exp (α / 2) ≠ 0 := (Real.exp_pos _).ne'

/-- The paper's `h` is PhysLean's `SL(2,ℂ)` lift `SL2C.boostAxis 2 t` with `t = e^{α/2}`. -/
theorem paperBoost_eq_SL2C_boostAxis (α : ℝ) :
    paperBoost α = (Lorentz.SL2C.boostAxis 2 (Real.exp (α / 2)) (exp_half_ne α)).1 := by
  ext i j
  rw [Lorentz.SL2C.boostAxis_two_apply]
  have hinv : (Real.exp (α / 2) : ℂ)⁻¹ = (Real.exp (-(α / 2)) : ℂ) := by
    rw [Real.exp_neg, Complex.ofReal_inv]
  fin_cases i <;> fin_cases j <;> simp [paperBoost, Complex.exp_neg]

lemma sq_exp_half (α : ℝ) : Real.exp (α / 2) ^ 2 = Real.exp α := by
  rw [sq, ← Real.exp_add]; ring_nf

lemma inv_sq_exp_half (α : ℝ) : (Real.exp (α / 2))⁻¹ ^ 2 = Real.exp (-α) := by
  rw [← Real.exp_neg, sq, ← Real.exp_add]; ring_nf

/-- **Convention finding for Prop 3.13(c).**
(1) PhysLean's Lorentz matrix `Λ = LorentzGroup.boostAxis 2 (e^{α/2})` of the paper's `h` has
`Λ₀₀ = cosh α` and `Λ₀₃ = −sinh α` (PhysLean's `toLorentzGroup` acts on covariant Pauli
coordinates).
(2) The matrix that moves the paper's contravariant `ζ`, `h G(ζ) h† = G(ηΛη ζ)`, has
`(ηΛη)₀₀ = cosh α`, `(ηΛη)₀₃ = +sinh α`, `(ηΛη)₃₀ = +sinh α`: the boost of rapidity `+α` along
`ζ₃` of the paper. So the paper's statement holds with `ηΛη`, not with PhysLean's `Λ` itself. -/
theorem boost_convention (α : ℝ) (ζ : Lorentz.Vector 3) :
    let Λ := (LorentzGroup.boostAxis 2 (Real.exp (α / 2)) (exp_half_ne α)).1
    Λ (Sum.inl 0) (Sum.inl 0) = Real.cosh α ∧
    Λ (Sum.inl 0) (Sum.inr 2) = -Real.sinh α ∧
    (@minkowskiMatrix 3 * Λ * @minkowskiMatrix 3) (Sum.inl 0) (Sum.inr 2) = Real.sinh α ∧
    paperBoost α * H ζ * (paperBoost α)ᴴ =
      H ((@minkowskiMatrix 3 * Λ * @minkowskiMatrix 3) *ᵥ ζ) := by
  intro Λ
  have hc : (Real.exp (α / 2) ^ 2 + (Real.exp (α / 2) ^ 2)⁻¹) / 2 = Real.cosh α := by
    rw [sq_exp_half, ← Real.exp_neg, Real.cosh_eq]
  have hs : (Real.exp (α / 2) ^ 2 - (Real.exp (α / 2) ^ 2)⁻¹) / 2 = Real.sinh α := by
    rw [sq_exp_half, ← Real.exp_neg, Real.sinh_eq]
  have hΛ : ∀ a b, Λ a b =
      if a = Sum.inl 0 ∧ b = Sum.inl 0 then Real.cosh α
      else if a = Sum.inl 0 ∧ b = Sum.inr 2 then -Real.sinh α
      else if a = Sum.inr 2 ∧ b = Sum.inl 0 then -Real.sinh α
      else if a = Sum.inr 2 ∧ b = Sum.inr 2 then Real.cosh α
      else if a = b then 1 else 0 := by
    intro a b
    show (LorentzGroup.boostAxis 2 (Real.exp (α / 2)) (exp_half_ne α)).1 a b = _
    rw [LorentzGroup.boostAxis_apply 2 _ (exp_half_ne α) a b, inv_pow, hc, hs]
  have hηΛη : ∀ a b, (@minkowskiMatrix 3 * Λ * @minkowskiMatrix 3) a b =
      @minkowskiMatrix 3 a a * Λ a b * @minkowskiMatrix 3 b b := by
    intro a b
    rw [minkowskiMatrix.as_diagonal, mul_diagonal, diagonal_mul]
    simp only [diagonal_apply_eq]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hΛ]; simp
  · rw [hΛ]; simp
  · rw [hηΛη, hΛ]; simp [minkowskiMatrix.inl_0_inl_0, minkowskiMatrix.inr_i_inr_i]
  · have hv : (@minkowskiMatrix 3 * Λ * @minkowskiMatrix 3) *ᵥ ζ =
        Sum.elim (fun _ => ζ (Sum.inl 0) * Real.cosh α + ζ (Sum.inr 2) * Real.sinh α)
          ![ζ (Sum.inr 0), ζ (Sum.inr 1),
            ζ (Sum.inl 0) * Real.sinh α + ζ (Sum.inr 2) * Real.cosh α] := by
      funext μ
      simp only [mulVec, dotProduct, hηΛη, hΛ, Fintype.sum_sum_type, Finset.univ_unique,
        Fin.default_eq_zero, Finset.sum_singleton, Fin.sum_univ_three]
      rcases μ with μ | μ <;> fin_cases μ <;>
        simp [minkowskiMatrix.inl_0_inl_0, minkowskiMatrix.inr_i_inr_i] <;> ring
    rw [hv]
    have hA : Complex.exp (α : ℂ) = Complex.exp ((α : ℂ) / 2) * Complex.exp ((α : ℂ) / 2) := by
      rw [← Complex.exp_add]; ring_nf
    have hB : Complex.exp (-(α : ℂ)) =
        Complex.exp (-((α : ℂ) / 2)) * Complex.exp (-((α : ℂ) / 2)) := by
      rw [← Complex.exp_add]; ring_nf
    have hC : Complex.exp ((α : ℂ) / 2) * Complex.exp (-((α : ℂ) / 2)) = 1 := by
      rw [← Complex.exp_add]; simp
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [paperBoost, H, mul_apply, diagonal_apply, Real.cosh_eq, Real.sinh_eq, hA, hB]
    · ring
    · linear_combination ((ζ (Sum.inr 0) : ℂ) - Complex.I * (ζ (Sum.inr 1) : ℂ)) * hC
    · linear_combination ((ζ (Sum.inr 0) : ℂ) + Complex.I * (ζ (Sum.inr 1) : ℂ)) * hC
    · ring

/-! ## Prop 3.14 against QuantumInfo's qubit states `MState (Fin 2)` -/

/-- **Prop 3.14, cross-checked with QuantumInfo.** The paper's states `G(ζ)` with `ζ₀ = ½` and
`|ζ| ≤ ½` are exactly QuantumInfo's qubit density matrices: every `ρ : MState (Fin 2)` is
`G(ζ)` for PhysLean's Pauli coefficients `ζ = pauliCoeff ρ`, which have `ζ₀ = ½` and `|ζ| ≤ ½`;
conversely each such `G(ζ)` is (the matrix of) an `MState`. -/
theorem qubit_MState_iff_bloch_ball :
    (∀ ρ : MState (Fin 2), ∃ ζ : Lorentz.Vector 3, ρ.m = H ζ ∧ ζ.timeComponent = 1 / 2 ∧
        ‖ζ.spatialPart‖ ≤ 1 / 2) ∧
    (∀ ζ : Lorentz.Vector 3, ζ.timeComponent = 1 / 2 → ‖ζ.spatialPart‖ ≤ 1 / 2 →
        ∃ ρ : MState (Fin 2), ρ.m = H ζ) := by
  refine ⟨fun ρ => ?_, fun ζ h0 hb => ?_⟩
  · let A : selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ) := ⟨ρ.m, ρ.Hermitian⟩
    let ζ : Lorentz.Vector 3 := PauliMatrix.pauliCoeff A
    have hA : ρ.m = H ζ := by
      have h := congrArg Subtype.val (PauliMatrix.sum_pauliCoeff A)
      simp only [AddSubgroup.val_finsetSum, selfAdjoint.val_smul,
        PauliMatrix.pauliSelfAdjoint] at h
      rw [H_eq_sum_pauliMatrix]
      calc ρ.m = (A : Matrix (Fin 2) (Fin 2) ℂ) := rfl
        _ = _ := h.symm
        _ = _ := Finset.sum_congr rfl fun μ _ => (Complex.coe_smul _ _).symm
    have htr : ζ.timeComponent = 1 / 2 := by
      have h1 := (H_trace ζ).1
      rw [← hA, MState.tr'] at h1
      have : ((ζ.timeComponent : ℝ) : ℂ) = ((1 / 2 : ℝ) : ℂ) := by
        push_cast; linear_combination -h1 / 2
      exact_mod_cast this
    refine ⟨ζ, hA, htr, ?_⟩
    rw [← bloch_ball_spatialPart ζ htr, ← hA]
    exact ρ.psd
  · have hpsd : (H ζ).PosSemidef := (bloch_ball_spatialPart ζ h0).2 hb
    let M : HermitianMat (Fin 2) ℂ := ⟨H ζ, H_isSelfAdjoint ζ⟩
    refine ⟨⟨M, HermitianMat.zero_le_iff.mpr hpsd, ?_⟩, rfl⟩
    rw [HermitianMat.trace_eq_one_iff]
    show (H ζ).trace = 1
    rw [(H_trace ζ).1, h0]; norm_num

end

end PhysleanBridge

#print axioms PhysleanBridge.H_eq_sum_pauliMatrix
#print axioms PhysleanBridge.H_isSelfAdjoint
#print axioms PhysleanBridge.pauliBasis_repr_H
#print axioms PhysleanBridge.pauliBasis'_repr_H
#print axioms PhysleanBridge.H_det
#print axioms PhysleanBridge.paper_cone_iff_causallyFollows
#print axioms PhysleanBridge.H_posSemidef_iff_coords
#print axioms PhysleanBridge.H_posSemidef_iff_causallyFollows
#print axioms PhysleanBridge.H_eq_zero_iff
#print axioms PhysleanBridge.H_posDef_iff_interiorFutureLightCone
#print axioms PhysleanBridge.H_null_iff_futureLightConeBoundary
#print axioms PhysleanBridge.H_trace
#print axioms PhysleanBridge.bloch_ball_spatialPart
#print axioms PhysleanBridge.paperBoost_eq_SL2C_boostAxis
#print axioms PhysleanBridge.boost_convention
#print axioms PhysleanBridge.qubit_MState_iff_bloch_ball
