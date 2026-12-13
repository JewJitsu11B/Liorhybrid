import Mathlib.Algebra.BigOperators.Fin
import Custodes.Matrix.IntList

/-! # Determinant, inverse and unique-solution certificates on integer lists

The rational matrices in the conclusions are `ratMat Az dA` etc.: integer rows over a common positive
denominator, the exact encoding the emitter writes for the certificate's rationals. The kernel does the
`O(n³)` work only in `mulL` on `List ℤ`. Every other check is `O(n²)` in `allIdx`/`wf`. -/

namespace Custodes.Cert

open Matrix

/-- Identity as integer rows. -/
def idL (n : ℕ) : List (List ℤ) :=
  (List.range n).map fun i => (List.range n).map fun j => if i = j then 1 else 0

def isIdL (M : List (List ℤ)) (n : ℕ) : Bool :=
  wf M n n && allIdx (fun i j v => v == if i = j then 1 else 0) 0 M

theorem ratMat_one_of_isIdL {M : List (List ℤ)} {n : ℕ} (h : isIdL M n = true) :
    (ratMat M 1 : Matrix (Fin n) (Fin n) ℚ) = 1 := by
  simp only [isIdL, Bool.and_eq_true] at h
  refine Matrix.ext fun i j => ?_
  have e := allIdx_toMat h.1 h.2 i j
  simp only [beq_iff_eq] at e
  simp only [ratMat, Matrix.map_apply, Nat.cast_one, div_one, Matrix.one_apply, Fin.ext_iff]
  rw [e]
  split_ifs <;> simp

/-- Lower-triangular check (`j > i ⇒ 0`). -/
def lowerL (M : List (List ℤ)) : Bool := allIdx (fun i j v => decide (j ≤ i) || v == 0) 0 M

theorem lowerL_spec {M : List (List ℤ)} {n : ℕ} (hw : wf M n n = true) (h : lowerL M = true)
    (i j : Fin n) (hij : i < j) : (toMat M : Matrix (Fin n) (Fin n) ℤ) i j = 0 := by
  have e := allIdx_toMat (p := fun i j v => decide (j ≤ i) || v == 0) hw h i j
  simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at e
  exact e.resolve_left (Nat.not_le_of_lt hij)

def diagEqL (M : List (List ℤ)) (c : ℤ) : Bool := allIdx (fun i j v => i != j || v == c) 0 M

theorem diagEqL_spec {M : List (List ℤ)} {n : ℕ} {c : ℤ} (hw : wf M n n = true)
    (h : diagEqL M c = true) (i : Fin n) : (toMat M : Matrix (Fin n) (Fin n) ℤ) i i = c := by
  have e := allIdx_toMat (p := fun i j v => i != j || v == c) hw h i i
  simpa using e

/-! ### Determinant from an integer LU certificate

`A = Az/dA`, `L = Lz/dL` (unit lower), `U = Utᵀ/dU` (`Ut` lower, so `U` upper), `d = dz/dd`. -/

def checkDetZ (n : ℕ) (Az Lz Ut : List (List ℤ)) (dA dL dU : ℕ) (dz : ℤ) (dd : ℕ) : Bool :=
  (dA != 0 && dL != 0 && dU != 0 && dd != 0) && wf Az n n && wf Lz n n && wf Ut n n &&
    decide (mulL (scaleL dA Lz) Ut = scaleL ((dL : ℤ) * dU) Az) &&
    lowerL Lz && diagEqL Lz dL && lowerL Ut &&
    decide ((List.ofFn fun i : Fin n => (toMat Ut : Matrix (Fin n) (Fin n) ℤ) i i).prod * dd =
      dz * (dU : ℤ) ^ n)

theorem det_of_intLU {n : ℕ} {Az Lz Ut : List (List ℤ)} {dA dL dU : ℕ} {dz : ℤ} {dd : ℕ}
    (h : checkDetZ n Az Lz Ut dA dL dU dz dd = true) :
    (ratMat Az dA : Matrix (Fin n) (Fin n) ℚ).det = (dz : ℚ) / dd := by
  simp only [checkDetZ, Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hA0, hL0⟩, hU0⟩, hd0⟩, hwA⟩, hwL⟩, hwU⟩, hmul⟩, hLlow⟩, hLdiag⟩, hUlow⟩, hprod⟩ := h
  set L : Matrix (Fin n) (Fin n) ℚ := ratMat Lz dL
  set U : Matrix (Fin n) (Fin n) ℚ := (ratMat Ut dU : Matrix (Fin n) (Fin n) ℚ)ᵀ
  have hLU : L * U = ratMat Az dA := ratMat_mul hL0 hU0 hA0 hwL hwU hmul
  have hdL : (dL : ℚ) ≠ 0 := by exact_mod_cast hL0
  have hdU : (dU : ℚ) ≠ 0 := by exact_mod_cast hU0
  have hLdet : L.det = 1 := by
    rw [det_of_isLowerTriangular (M := L) (fun i j hij => by
      simp [L, ratMat, lowerL_spec hwL hLlow i j hij])]
    refine Finset.prod_eq_one fun i _ => ?_
    simp [L, ratMat, diagEqL_spec hwL hLdiag i, hdL]
  have hUdet : U.det = ∏ i, ((toMat Ut : Matrix (Fin n) (Fin n) ℤ) i i : ℚ) / dU := by
    rw [det_of_isUpperTriangular (M := U) (fun i j hij => by
      simp [U, ratMat, lowerL_spec hwU hUlow j i hij])]
    rfl
  rw [← hLU, det_mul, hLdet, one_mul, hUdet, Finset.prod_div_distrib, Finset.prod_const,
    Finset.card_univ, Fintype.card_fin]
  have hp := congrArg (Int.cast : ℤ → ℚ) hprod
  rw [List.prod_ofFn] at hp
  push_cast at hp
  have hdd : (dd : ℚ) ≠ 0 := by exact_mod_cast hd0
  rw [div_eq_div_iff (pow_ne_zero _ hdU) hdd]
  linear_combination hp

/-! ### Inverse: `A · B = 1` with `A = Az/dA`, `B = Btᵀ/dB` -/

def checkInvZ (n : ℕ) (Az Bt : List (List ℤ)) (dA dB : ℕ) : Bool :=
  (dA != 0 && dB != 0) && wf Az n n && wf Bt n n && isIdL (idL n) n &&
    decide (mulL (scaleL 1 Az) Bt = scaleL ((dA : ℤ) * dB) (idL n))

theorem inv_of_intZ {n : ℕ} {Az Bt : List (List ℤ)} {dA dB : ℕ}
    (h : checkInvZ n Az Bt dA dB = true) :
    let A : Matrix (Fin n) (Fin n) ℚ := ratMat Az dA
    let B : Matrix (Fin n) (Fin n) ℚ := (ratMat Bt dB : Matrix (Fin n) (Fin n) ℚ)ᵀ
    A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det := by
  intro A B
  simp only [checkInvZ, Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hA0, hB0⟩, hwA⟩, hwB⟩, hid⟩, hmul⟩ := h
  have hAB : A * B = 1 := by
    have := ratMat_mul (c := 1) hA0 hB0 one_ne_zero hwA hwB (by simpa using hmul)
    rw [ratMat_one_of_isIdL hid] at this
    exact this
  exact ⟨hAB, mul_eq_one_comm.mp hAB, inv_eq_right_inv hAB, isUnit_det_of_right_inverse hAB⟩

/-! ### Unique solution: `A x = b` and `A B = 1` -/

/-- The rational vector `v / d`. -/
def ratVec {n : ℕ} (v : List ℤ) (d : ℕ) : Fin n → ℚ := fun k => (v.getD k 0 : ℚ) / d

/-- A vector as a column (one-element rows). -/
def colL (v : List ℤ) : List (List ℤ) := v.map fun z => [z]

lemma colL_getD (v : List ℤ) (i : ℕ) : ((colL v).getD i []).getD 0 0 = v.getD i 0 := by
  simp only [colL, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases v[i]? <;> simp

def checkSolZ (n : ℕ) (Az Bt : List (List ℤ)) (xz bz : List ℤ) (dA dB dx db : ℕ) : Bool :=
  checkInvZ n Az Bt dA dB && (dx != 0 && db != 0) && wf [xz] 1 n && wf (colL bz) n 1 &&
    decide (mulL (scaleL db Az) [xz] = scaleL ((dA : ℤ) * dx) (colL bz))

theorem uniqueSol_of_intZ {n : ℕ} {Az Bt : List (List ℤ)} {xz bz : List ℤ} {dA dB dx db : ℕ}
    (h : checkSolZ n Az Bt xz bz dA dB dx db = true) :
    let A : Matrix (Fin n) (Fin n) ℚ := ratMat Az dA
    let x : Fin n → ℚ := ratVec xz dx
    let b : Fin n → ℚ := ratVec bz db
    A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x := by
  intro A x b
  simp only [checkSolZ, Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hinv, hx0, hb0⟩, hwx⟩, hwb⟩, hmul⟩ := h
  have hwA : wf Az n n = true := by
    simp only [checkInvZ, Bool.and_eq_true] at hinv; exact hinv.1.1.1.2
  have hA0 : dA ≠ 0 := by
    simp only [checkInvZ, Bool.and_eq_true, bne_iff_ne, ne_eq] at hinv; exact hinv.1.1.1.1.1
  have hM := ratMat_mul (n := n) (p := n) (m := 1) hA0 hx0 hb0 hwA hwx hmul
  have hAx : A *ᵥ x = b := by
    funext i
    have e := congrFun (congrFun hM i) 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply] at e
    simp only [Matrix.mulVec, dotProduct, A, x, b, ratVec]
    convert e using 2
    · simp [ratMat, toMat]
    · simp only [ratMat, toMat, Matrix.map_apply, Matrix.of_apply, colL_getD, Fin.val_zero]
  have hBA : (ratMat Bt dB : Matrix (Fin n) (Fin n) ℚ)ᵀ * A = 1 := (inv_of_intZ hinv).2.1
  refine ⟨hAx, fun y hy => ?_⟩
  have := congrArg ((ratMat Bt dB : Matrix (Fin n) (Fin n) ℚ)ᵀ *ᵥ ·) (hy.trans hAx.symm)
  simpa [mulVec_mulVec, hBA] using this

end Custodes.Cert
