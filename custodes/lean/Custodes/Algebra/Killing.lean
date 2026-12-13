/-
Killing forms of gl(n), computable, with a bridge to Mathlib's `killingForm`.

`adMat X` is the matrix of ad_X = ⁅X, ·⁆ on gl(n) in the elementary basis E_kl;
`kill X Y = tr(adMat X · adMat Y)`. `kill_eq_killingForm` proves this is Mathlib's
`killingForm K (Matrix (Fin n) (Fin n) K)`, the object `CalChecks/ThreeWay.lean` uses.
`kill_closed` gives κ(X, Y) = 2n·tr(XY) − 2·tr X·tr Y.
-/
import Mathlib.Algebra.Lie.TraceForm
import Custodes.Algebra.Pauli

namespace Custodes.Killing

open Matrix

-- the same Lie structure on matrices as `CalChecks/ThreeWay.lean`
attribute [local instance] LieRing.ofAssociativeRing LieAlgebra.ofAssociativeAlgebra

variable {K : Type*} [Field K] {n : ℕ}

/-- Matrix of ad_X in the elementary basis: (XY − YX)_{ij} = Σ_{kl} adMat X (i,j) (k,l) · Y_{kl}. -/
def adMat (X : Matrix (Fin n) (Fin n) K) : Matrix (Fin n × Fin n) (Fin n × Fin n) K :=
  fun ij kl => (if ij.2 = kl.2 then X ij.1 kl.1 else 0) - (if ij.1 = kl.1 then X kl.2 ij.2 else 0)

/-- The Killing form, computed. -/
def kill (X Y : Matrix (Fin n) (Fin n) K) : K := (adMat X * adMat Y).trace

noncomputable section

/-- Coordinates of a matrix, as a linear equivalence. -/
def coordEquiv : Matrix (Fin n) (Fin n) K ≃ₗ[K] (Fin n × Fin n → K) :=
  (Matrix.ofLinearEquiv K).symm.trans (LinearEquiv.curry K K (Fin n) (Fin n)).symm

/-- The elementary basis, with coordinates read off by `coordEquiv`. -/
def elemBasis : Module.Basis (Fin n × Fin n) K (Matrix (Fin n) (Fin n) K) :=
  Module.Basis.ofEquivFun coordEquiv

lemma elemBasis_repr (M : Matrix (Fin n) (Fin n) K) (ij : Fin n × Fin n) :
    elemBasis.repr M ij = M ij.1 ij.2 := by
  rw [elemBasis, Module.Basis.ofEquivFun_repr_apply]; rfl

lemma elemBasis_apply (kl : Fin n × Fin n) :
    (elemBasis kl : Matrix (Fin n) (Fin n) K) = Matrix.single kl.1 kl.2 1 := by
  rw [elemBasis, Module.Basis.coe_ofEquivFun]
  ext p q
  change Function.update (0 : Fin n × Fin n → K) kl 1 (p, q) = _
  simp only [Function.update_apply, Matrix.single_apply, Pi.zero_apply, Prod.ext_iff]
  by_cases h1 : kl.1 = p <;> by_cases h2 : kl.2 = q <;> simp_all [eq_comm]

theorem adMat_eq_toMatrix (X : Matrix (Fin n) (Fin n) K) :
    LinearMap.toMatrix elemBasis elemBasis (LieAlgebra.ad K _ X) = adMat X := by
  ext ij kl
  rw [LinearMap.toMatrix_apply, elemBasis_repr, elemBasis_apply, LieAlgebra.ad_apply,
    Ring.lie_def]
  simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.single_apply, adMat]
  simp only [mul_ite, ite_mul, mul_one, one_mul, mul_zero, zero_mul]
  by_cases h1 : kl.1 = ij.1 <;> by_cases h2 : kl.2 = ij.2 <;>
    simp [h1, h2, ite_and, Finset.sum_ite_eq, Finset.sum_ite_eq'] <;>
    simp_all [eq_comm]

theorem kill_eq_killingForm (X Y : Matrix (Fin n) (Fin n) K) :
    killingForm K (Matrix (Fin n) (Fin n) K) X Y = kill X Y := by
  rw [killingForm_apply_apply, LinearMap.trace_eq_matrix_trace K elemBasis,
    LinearMap.toMatrix_comp elemBasis elemBasis elemBasis]
  simp only [adMat_eq_toMatrix, kill]

end

/-- Closed form on gl(2): κ(X, Y) = 4 tr(XY) − 2 tr X tr Y. -/
theorem kill_closed_two (X Y : Matrix (Fin 2) (Fin 2) K) :
    kill X Y = 4 * (X * Y).trace - 2 * X.trace * Y.trace := by
  simp [kill, adMat, trace, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_two]
  ring

/-- Closed form on gl(3): κ(X, Y) = 6 tr(XY) − 2 tr X tr Y. -/
theorem kill_closed_three (X Y : Matrix (Fin 3) (Fin 3) K) :
    kill X Y = 6 * (X * Y).trace - 2 * X.trace * Y.trace := by
  simp [kill, adMat, trace, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_three]
  ring

/-! ### su(3): Gell-Mann matrices over ℚ(i)

λ₈ has entries 1/√3, outside ℚ(i). We use λ₈' = √3 λ₈ = diag(1, 1, −2); statements
involving λ₈ follow by the scaling. -/

noncomputable section

open Custodes

abbrev M3 := Matrix (Fin 3) (Fin 3) QI

def gm : Fin 8 → M3 := ![
  !![0, 1, 0; 1, 0, 0; 0, 0, 0],
  !![0, -QI.I, 0; QI.I, 0, 0; 0, 0, 0],
  !![1, 0, 0; 0, -1, 0; 0, 0, 0],
  !![0, 0, 1; 0, 0, 0; 1, 0, 0],
  !![0, 0, -QI.I; 0, 0, 0; QI.I, 0, 0],
  !![0, 0, 0; 0, 0, 1; 0, 1, 0],
  !![0, 0, 0; 0, 0, -QI.I; 0, QI.I, 0],
  !![1, 0, 0; 0, 1, 0; 0, 0, -2]]

theorem gm_hermitian : ∀ a, (gm a)ᴴ = gm a := by decide +kernel
theorem gm_traceless : ∀ a, (gm a).trace = 0 := by decide +kernel

/-- tr(λₐλ_b) = 2 δ_ab, except tr(λ₈'λ₈') = 6 (= 3 · 2 from the scaling). -/
theorem gm_trace_pairs : ∀ ab : Fin 8 × Fin 8, (gm ab.1 * gm ab.2).trace =
    if ab.1 = ab.2 then (if ab.1 = 7 then 6 else 2) else 0 := by decide +kernel

/-- Killing form of su(3) on the Gell-Mann basis, computed with the 9×9 ad-matrices:
κ(λₐ, λ_b) = 12 δ_ab (36 for λ₈'). -/
theorem gm_killing : ∀ ab : Fin 8 × Fin 8, kill (gm ab.1) (gm ab.2) =
    if ab.1 = ab.2 then (if ab.1 = 7 then 36 else 12) else 0 := by decide +kernel

/-- The same values for Mathlib's `killingForm` on gl(3, ℚ(i)). -/
theorem gm_killingForm (a b : Fin 8) :
    killingForm QI (Matrix (Fin 3) (Fin 3) QI) (gm a) (gm b) =
      if a = b then (if a = 7 then 36 else 12) else 0 := by
  rw [kill_eq_killingForm]; simpa using gm_killing (a, b)

/-! ### su(2) on the Pauli basis -/

open Custodes.Pauli in
/-- κ(σᵢ, σⱼ) = 8 δᵢⱼ on gl(2), hence κ(iσᵢ, iσⱼ) = −8 δᵢⱼ on su(2). -/
theorem pauli_killing : kill σx σx = 8 ∧ kill σy σy = 8 ∧ kill σz σz = 8 ∧
    kill σx σy = 0 ∧ kill σx σz = 0 ∧ kill σy σz = 0 := by decide +kernel

end

end Custodes.Killing
