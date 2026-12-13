/-
Transport of certificates checked over exact fields to the fields the mathematics lives in:
ℚ(i) → ℂ along `QI.toC`, and ℚ → ℝ along the cast. Includes positive definiteness from an
LDL† certificate.
-/
import Mathlib.Analysis.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.PosDef
import Custodes.Scalar.QI
import Custodes.Matrix.Basic

namespace Custodes.Cert

open Matrix
open scoped ComplexOrder

noncomputable section

variable {n m p : ℕ}

/-- Entrywise image of a ℚ(i) matrix in ℂ. -/
abbrev toCM {m n : Type*} (A : Matrix m n QI) : Matrix m n ℂ := A.map QI.toC

lemma toCM_mul (A : Matrix (Fin n) (Fin m) QI) (B : Matrix (Fin m) (Fin p) QI) :
    toCM (A * B) = toCM A * toCM B := Matrix.map_mul (f := QI.toCHom)

lemma toCM_one : toCM (1 : Matrix (Fin n) (Fin n) QI) = 1 :=
  Matrix.map_one _ QI.toC_zero QI.toC_one

lemma toCM_conjTranspose (A : Matrix (Fin n) (Fin m) QI) : toCM Aᴴ = (toCM A)ᴴ :=
  conjTranspose_map _ (fun a => QI.toC_star a)

lemma toCM_det (A : Matrix (Fin n) (Fin n) QI) : (toCM A).det = QI.toC A.det :=
  (RingHom.map_det QI.toCHom A).symm

lemma toCM_trace (A : Matrix (Fin n) (Fin n) QI) : (toCM A).trace = QI.toC A.trace := by
  simp only [trace, diag, map_apply]
  exact (map_sum QI.toCHom _ _).symm

lemma toCM_mulVec (A : Matrix (Fin n) (Fin m) QI) (x : Fin m → QI) :
    toCM A *ᵥ (QI.toC ∘ x) = QI.toC ∘ (A *ᵥ x) :=
  funext fun i => (RingHom.map_mulVec QI.toCHom A x i).symm

lemma toCM_injective : Function.Injective (toCM : Matrix (Fin n) (Fin m) QI → _) :=
  fun _ _ h => Matrix.ext fun i j => QI.toC_injective (congrFun (congrFun h i) j)

/-! ### Certificates over ℚ(i), read in ℂ -/

theorem mul_C {A : Matrix (Fin n) (Fin m) QI} {B : Matrix (Fin m) (Fin p) QI}
    {C : Matrix (Fin n) (Fin p) QI} (h : checkMul A B C = true) : toCM A * toCM B = toCM C := by
  rw [← toCM_mul, checkMul_sound h]

theorem hermitian_C {A : Matrix (Fin n) (Fin n) QI} (h : checkHermitian A = true) :
    (toCM A).IsHermitian := by
  unfold IsHermitian; rw [← toCM_conjTranspose, checkHermitian_sound h]

theorem unitary_C {A : Matrix (Fin n) (Fin n) QI} (h : checkUnitary A = true) :
    toCM A ∈ unitaryGroup (Fin n) ℂ := by
  have h1 : A * Aᴴ = 1 := of_decide_eq_true h
  refine (mem_unitaryGroup_iff).mpr ?_
  rw [star_eq_conjTranspose, ← toCM_conjTranspose, ← toCM_mul, h1, toCM_one]

theorem det_C {A : Matrix (Fin n) (Fin n) QI} {d : QI} (h : checkDet A d = true) :
    (toCM A).det = QI.toC d := by rw [toCM_det, checkDet_sound h]

theorem detLU_C {A L U : Matrix (Fin n) (Fin n) QI} {d : QI} (h : checkLU A L U d = true) :
    (toCM A).det = QI.toC d := by rw [toCM_det, checkLU_sound h]

theorem inv_C {A B : Matrix (Fin n) (Fin n) QI} (h : checkInv A B = true) :
    (toCM A)⁻¹ = toCM B := by
  have hAB := (checkInv_sound h).1
  exact inv_eq_right_inv (by rw [← toCM_mul, hAB, toCM_one])

theorem uniqueSol_C {A : Matrix (Fin n) (Fin m) QI} {B : Matrix (Fin m) (Fin n) QI}
    {x : Fin m → QI} {b : Fin n → QI} (h : checkUniqueSol A B x b = true) :
    toCM A *ᵥ (QI.toC ∘ x) = QI.toC ∘ b ∧
      ∀ y : Fin m → ℂ, toCM A *ᵥ y = QI.toC ∘ b → y = QI.toC ∘ x := by
  obtain ⟨hx, -⟩ := checkUniqueSol_sound h
  have hBA : B * A = 1 := by
    simp only [checkUniqueSol, Bool.and_eq_true, decide_eq_true_eq] at h; exact h.2
  refine ⟨by rw [toCM_mulVec, hx], fun y hy => ?_⟩
  have hBAc : toCM B * toCM A = 1 := by
    rw [← toCM_mul, hBA]; exact Matrix.map_one _ QI.toC_zero QI.toC_one
  have e1 := congrArg (toCM B *ᵥ ·) hy
  have e2 : toCM B *ᵥ (toCM A *ᵥ (QI.toC ∘ x)) = toCM B *ᵥ (QI.toC ∘ b) := by
    rw [toCM_mulVec, hx]
  simp only [mulVec_mulVec, hBAc, one_mulVec] at e1 e2
  rw [e1, ← e2]

/-! ### Positive definiteness from LDL† -/

/-- LDL† certificate: `A = L * diagonal d * Lᴴ` with `L` unit lower triangular. -/
def checkLDL {K : Type*} [Field K] [DecidableEq K] [StarRing K]
    (A L : Matrix (Fin n) (Fin n) K) (d : Fin n → K) : Bool :=
  decide (A = L * diagonal d * Lᴴ) && decide (∀ ij : Fin n × Fin n, ij.2 ≤ ij.1 ∨ L ij.1 ij.2 = 0)
    && decide (∀ i, L i i = 1)

/-- Generic: if the image of an LDL† certificate under a star-ring hom into `𝕜` has positive
pivots, the image of `A` is positive definite. -/
theorem posDef_of_LDL {K 𝕜 : Type*} [Field K] [DecidableEq K] [StarRing K] [RCLike 𝕜]
    (f : K →+* 𝕜) (hf : ∀ a, f (star a) = star (f a))
    {A L : Matrix (Fin n) (Fin n) K} {d : Fin n → K} (h : checkLDL A L d = true)
    (hd : ∀ i, 0 < f (d i)) : (A.map f).PosDef := by
  simp only [checkLDL, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hA, hlow⟩, hdiag⟩ := h
  have hLdet : L.det = 1 := by
    rw [det_of_isLowerTriangular (M := L) (fun i j hij => (hlow (i, j)).resolve_left (not_le.mpr hij))]
    simp [hdiag]
  set B : Matrix (Fin n) (Fin n) 𝕜 := (L.map f)ᴴ
  have hmap : A.map f = Bᴴ * diagonal (fun i => f (d i)) * B := by
    rw [hA, Matrix.map_mul (f := f), Matrix.map_mul (f := f), diagonal_map (map_zero f),
      conjTranspose_map _ (fun a => hf a)]
    simp [B]
  have hD : (diagonal (fun i => f (d i))).PosDef := posDef_diagonal_iff.mpr hd
  have hBdet : B.det = 1 := by
    rw [det_conjTranspose, show (L.map f).det = f L.det from (RingHom.map_det f L).symm, hLdet,
      map_one, star_one]
  have hBinj : Function.Injective B.mulVec :=
    (mulVec_injective_iff_isUnit).mpr ((isUnit_iff_isUnit_det B).mpr (by rw [hBdet]; exact isUnit_one))
  rw [hmap]
  exact hD.conjTranspose_mul_mul_same hBinj

/-- Over ℚ(i), read in ℂ: pivots must be real and positive. -/
def checkLDL_QI (A L : Matrix (Fin n) (Fin n) QI) (d : Fin n → QI) : Bool :=
  checkLDL A L d && decide (∀ i, (d i).im = 0 ∧ 0 < (d i).re)

theorem posDef_C {A L : Matrix (Fin n) (Fin n) QI} {d : Fin n → QI}
    (h : checkLDL_QI A L d = true) : (toCM A).PosDef := by
  simp only [checkLDL_QI, Bool.and_eq_true, decide_eq_true_eq] at h
  refine posDef_of_LDL QI.toCHom QI.toC_star h.1 (fun i => ?_)
  rw [QI.toCHom_apply, Complex.lt_def]
  refine ⟨by simpa using (h.2 i).2, ?_⟩
  simp [(h.2 i).1]

/-- Over ℚ, read in ℝ. -/
def checkLDL_Q (A L : Matrix (Fin n) (Fin n) ℚ) (d : Fin n → ℚ) : Bool :=
  checkLDL A L d && decide (∀ i, 0 < d i)

theorem posDef_R {A L : Matrix (Fin n) (Fin n) ℚ} {d : Fin n → ℚ}
    (h : checkLDL_Q A L d = true) : (A.map (Rat.cast : ℚ → ℝ)).PosDef := by
  simp only [checkLDL_Q, Bool.and_eq_true, decide_eq_true_eq] at h
  have := posDef_of_LDL (Rat.castHom ℝ) (fun a => by simp) h.1 (fun i => by simpa using h.2 i)
  simpa using this

end

end Custodes.Cert
