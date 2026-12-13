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

/-! ### Elimination certificate for the determinant: `M A = U`, per-row denominators

`M = L⁻¹` (unit lower) and `U` (upper) are given row by row over their own denominators `μᵢ`, `νᵢ`.
Fraction-free elimination makes row `i` of each divide `Δᵢ₋₁` (a leading minor), so no common
denominator across rows is needed. `A = (At / dA)ᵀ` is given by columns. -/

/-- Row `i` of `M` over the denominator `ds[i]`. -/
def ratMatR {n m : ℕ} (M : List (List ℤ)) (ds : List ℕ) : Matrix (Fin n) (Fin m) ℚ :=
  Matrix.of fun i j => ((toMat M : Matrix (Fin n) (Fin m) ℤ) i j : ℚ) / (ds.getD i 0 : ℕ)

/-- Multiply row `i` by `cs[i]`. -/
def scaleRows (cs : List ℤ) (M : List (List ℤ)) : List (List ℤ) :=
  List.zipWith (fun c r => r.map (c * ·)) cs M

lemma scaleRows_getD {cs : List ℤ} {M : List (List ℤ)} (hl : cs.length = M.length) (i : ℕ) :
    (scaleRows cs M).getD i [] = (M.getD i []).map (cs.getD i 0 * ·) := by
  rcases Nat.lt_or_ge i M.length with hi | hi
  · have hz : i < (scaleRows cs M).length := by simp [scaleRows, hl, hi]
    rw [List.getD_eq_getElem _ _ hz, List.getD_eq_getElem _ _ hi,
      List.getD_eq_getElem _ _ (hl ▸ hi)]
    simp [scaleRows]
  · have hz : (scaleRows cs M).length ≤ i := by simp [scaleRows, hl, hi]
    rw [List.getD_eq_default _ _ hz, List.getD_eq_default _ _ hi]
    rfl

theorem scaleRows_toMat {cs : List ℤ} {M : List (List ℤ)} {n m : ℕ} (hl : cs.length = M.length)
    (i : Fin n) (j : Fin m) :
    (toMat (scaleRows cs M) : Matrix (Fin n) (Fin m) ℤ) i j =
      cs.getD i 0 * (toMat M : Matrix (Fin n) (Fin m) ℤ) i j := by
  simp only [toMat, Matrix.of_apply, scaleRows_getD hl]
  rcases Nat.lt_or_ge (j : ℕ) (M.getD i []).length with hj | hj
  · exact getD_map_of_lt _ _ 0 0 hj
  · rw [List.getD_eq_default _ _ (by simpa using hj), List.getD_eq_default _ _ hj, mul_zero]

def posL (ds : List ℕ) (n : ℕ) : Bool := ds.length == n && ds.all (· != 0)

theorem posL_spec {ds : List ℕ} {n : ℕ} (h : posL ds n = true) (i : Fin n) : ds.getD i 0 ≠ 0 := by
  simp only [posL, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, bne_iff_ne, ne_eq] at h
  have hi : (i : ℕ) < ds.length := h.1 ▸ i.isLt
  rw [List.getD_eq_getElem _ _ hi]
  exact h.2 _ (List.getElem_mem hi)

/-- `upper`: `j < i ⇒ 0`. -/
def upperL (M : List (List ℤ)) : Bool := allIdx (fun i j v => decide (i ≤ j) || v == 0) 0 M

theorem upperL_spec {M : List (List ℤ)} {n : ℕ} (hw : wf M n n = true) (h : upperL M = true)
    (i j : Fin n) (hij : j < i) : (toMat M : Matrix (Fin n) (Fin n) ℤ) i j = 0 := by
  have e := allIdx_toMat (p := fun i j v => decide (i ≤ j) || v == 0) hw h i j
  simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at e
  exact e.resolve_left (Nat.not_le_of_lt hij)

/-- Diagonal of `M` equals its row denominators (unit diagonal). -/
def unitDiagR (M : List (List ℤ)) (ds : List ℕ) : Bool :=
  allIdx (fun i j v => i != j || v == (ds.getD i 0 : ℤ)) 0 M

def checkDetElim (n : ℕ) (At Mz Uz : List (List ℤ)) (dA : ℕ) (mu nu : List ℕ) (dz : ℤ) (dd : ℕ) :
    Bool :=
  (dA != 0 && dd != 0) && posL mu n && posL nu n && wf At n n && wf Mz n n && wf Uz n n &&
    decide (scaleRows (nu.map (↑)) (mulL Mz At) = scaleRows ((mu.map (↑)).map ((dA : ℤ) * ·)) Uz) &&
    lowerL Mz && unitDiagR Mz mu && upperL Uz &&
    decide ((List.ofFn fun i : Fin n => (toMat Uz : Matrix (Fin n) (Fin n) ℤ) i i).prod * dd =
      dz * (List.ofFn fun i : Fin n => ((nu.getD i 0 : ℕ) : ℤ)).prod)

theorem det_of_elim {n : ℕ} {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} {dz : ℤ} {dd : ℕ}
    (h : checkDetElim n At Mz Uz dA mu nu dz dd = true) :
    ((ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ).det = (dz : ℚ) / dd := by
  simp only [checkDetElim, Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hA0, hd0⟩, hmu⟩, hnu⟩, hwA⟩, hwM⟩, hwU⟩, hrow⟩, hMlow⟩, hMdiag⟩, hUup⟩, hprod⟩ := h
  set A : Matrix (Fin n) (Fin n) ℚ := (ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ
  set M : Matrix (Fin n) (Fin n) ℚ := ratMatR Mz mu
  set U : Matrix (Fin n) (Fin n) ℚ := ratMatR Uz nu
  have hdA : (dA : ℚ) ≠ 0 := by exact_mod_cast hA0
  obtain ⟨hMl, -⟩ := wf_spec hwM
  obtain ⟨hUl, -⟩ := wf_spec hwU
  have hmul_len : (mulL Mz At).length = n := by simp [mulL, hMl]
  have hmuL : mu.length = n := by
    have h := hmu; simp only [posL, Bool.and_eq_true, beq_iff_eq] at h; exact h.1
  have hnuL : nu.length = n := by
    have h := hnu; simp only [posL, Bool.and_eq_true, beq_iff_eq] at h; exact h.1
  -- M A = U, entrywise
  have hMA : M * A = U := by
    refine Matrix.ext fun i j => ?_
    have e : (toMat (scaleRows (nu.map (↑)) (mulL Mz At)) : Matrix (Fin n) (Fin n) ℤ) i j =
        (toMat (scaleRows ((mu.map (↑)).map ((dA : ℤ) * ·)) Uz) : Matrix (Fin n) (Fin n) ℤ) i j := by
      rw [hrow]
    rw [scaleRows_toMat (by simp [hnuL, hmul_len]), scaleRows_toMat (by simp [hmuL, hUl]),
      mulL_toMat hwM hwA] at e
    simp only [Matrix.mul_apply, Matrix.transpose_apply, List.getD_eq_getElem?_getD,
      List.getElem?_map] at e
    have hi : (i : ℕ) < mu.length := hmuL ▸ i.isLt
    have hi' : (i : ℕ) < nu.length := hnuL ▸ i.isLt
    rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi'] at e
    simp only [Option.map_some, Option.getD_some] at e
    have hmu0 : (mu[(i : ℕ)] : ℚ) ≠ 0 := by
      have := posL_spec hmu i; rw [List.getD_eq_getElem _ _ hi] at this; exact_mod_cast this
    have hnu0 : (nu[(i : ℕ)] : ℚ) ≠ 0 := by
      have := posL_spec hnu i; rw [List.getD_eq_getElem _ _ hi'] at this; exact_mod_cast this
    simp only [M, U, A, ratMatR, ratMat, Matrix.mul_apply, Matrix.of_apply, Matrix.transpose_apply,
      Matrix.map_apply, List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hi']
    have eQ := congrArg (Int.cast : ℤ → ℚ) e
    push_cast at eQ
    have hsum : ∑ k, (((toMat Mz : Matrix (Fin n) (Fin n) ℤ) i k : ℤ) : ℚ) / (mu[(i : ℕ)] : ℚ) *
        ((((toMat At : Matrix (Fin n) (Fin n) ℤ) j k : ℤ) : ℚ) / dA) =
        (∑ k, (((toMat Mz : Matrix (Fin n) (Fin n) ℤ) i k : ℤ) : ℚ) *
          (((toMat At : Matrix (Fin n) (Fin n) ℤ) j k : ℤ) : ℚ)) / ((mu[(i : ℕ)] : ℚ) * dA) := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [div_mul_div_comm]
    rw [hsum, div_eq_div_iff (mul_ne_zero hmu0 hdA) hnu0]
    linear_combination eQ
  have hMdet : M.det = 1 := by
    rw [det_of_isLowerTriangular (M := M) (fun i j hij => by
      simp [M, ratMatR, lowerL_spec hwM hMlow i j hij])]
    refine Finset.prod_eq_one fun i _ => ?_
    have e := allIdx_toMat (p := fun i j v => i != j || v == (mu.getD i 0 : ℤ)) hwM hMdiag i i
    simp only [bne_self_eq_false, Bool.false_or, beq_iff_eq] at e
    have h0 : ((mu.getD i 0 : ℕ) : ℚ) ≠ 0 := by exact_mod_cast posL_spec hmu i
    simp only [M, ratMatR, Matrix.of_apply, e]
    push_cast
    exact div_self h0
  have hUdet : U.det = ∏ i : Fin n, (((toMat Uz : Matrix (Fin n) (Fin n) ℤ) i i : ℤ) : ℚ) /
      ((nu.getD i 0 : ℕ) : ℚ) := by
    rw [det_of_isUpperTriangular (M := U) (fun i j hij => by
      simp [U, ratMatR, upperL_spec hwU hUup i j hij])]
    rfl
  have hAdet : A.det = U.det := by rw [← hMA, det_mul, hMdet, one_mul]
  rw [hAdet, hUdet, Finset.prod_div_distrib]
  have hp := congrArg (Int.cast : ℤ → ℚ) hprod
  rw [List.prod_ofFn, List.prod_ofFn] at hp
  push_cast at hp
  have hdd : (dd : ℚ) ≠ 0 := by exact_mod_cast hd0
  have hnuP : ∏ i : Fin n, ((nu.getD i 0 : ℕ) : ℚ) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun i _ => by exact_mod_cast posL_spec hnu i
  rw [div_eq_div_iff hnuP hdd]
  linear_combination hp

/-! ### Row-split elimination check

The product equation of `checkDetElim` is the costly part of the kernel check. `RowsOK` carries it one
row at a time, so each row is a separate `decide` declaration and the kernel never caches the whole
product. `checkDetElim` is then recovered propositionally (no kernel evaluation). -/

/-- Row `r` of `M`, with row denominators `m` (of `M`) and `v` (of `U`): `v · (r Aᵀ) = dA·m · u`. -/
def rowEq (At : List (List ℤ)) (dA : ℕ) (r : List ℤ) (m v : ℕ) (u : List ℤ) : Bool :=
  decide ((At.map fun c => dotL r c).map (((v : ℕ) : ℤ) * ·) = u.map (((dA : ℤ) * ((m : ℕ) : ℤ)) * ·))

inductive RowsOK (At : List (List ℤ)) (dA : ℕ) :
    List (List ℤ) → List ℕ → List ℕ → List (List ℤ) → Prop
  | nil : RowsOK At dA [] [] [] []
  | cons {r m v u rs ms vs us} : rowEq At dA r m v u = true → RowsOK At dA rs ms vs us →
      RowsOK At dA (r :: rs) (m :: ms) (v :: vs) (u :: us)

theorem rows_eq {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} (h : RowsOK At dA Mz mu nu Uz) :
    scaleRows (nu.map (↑)) (mulL Mz At) = scaleRows ((mu.map (↑)).map ((dA : ℤ) * ·)) Uz := by
  induction h with
  | nil => rfl
  | cons hr _ ih =>
    simp only [rowEq, decide_eq_true_eq] at hr
    simp only [scaleRows, mulL, List.map_cons, List.zipWith_cons_cons] at ih ⊢
    rw [hr, ih]

def checkDetElimRest (n : ℕ) (At Mz Uz : List (List ℤ)) (dA : ℕ) (mu nu : List ℕ) (dz : ℤ) (dd : ℕ) :
    Bool :=
  (dA != 0 && dd != 0) && posL mu n && posL nu n && wf At n n && wf Mz n n && wf Uz n n &&
    lowerL Mz && unitDiagR Mz mu && upperL Uz &&
    decide ((List.ofFn fun i : Fin n => (toMat Uz : Matrix (Fin n) (Fin n) ℤ) i i).prod * dd =
      dz * (List.ofFn fun i : Fin n => ((nu.getD i 0 : ℕ) : ℤ)).prod)

theorem checkDetElim_of_rows {n : ℕ} {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} {dz : ℤ}
    {dd : ℕ} (hrest : checkDetElimRest n At Mz Uz dA mu nu dz dd = true)
    (hrows : RowsOK At dA Mz mu nu Uz) : checkDetElim n At Mz Uz dA mu nu dz dd = true := by
  have e := rows_eq hrows
  simp only [checkDetElim, checkDetElimRest, Bool.and_eq_true] at hrest ⊢
  refine ⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩
  · exact ⟨⟨⟨⟨⟨⟨hrest.1.1.1.1.1.1.1.1.1, hrest.1.1.1.1.1.1.1.1.2⟩, hrest.1.1.1.1.1.1.1.2⟩,
      hrest.1.1.1.1.1.1.2⟩, hrest.1.1.1.1.1.2⟩, hrest.1.1.1.1.2⟩, decide_eq_true e⟩
  · exact hrest.1.1.1.2
  · exact hrest.1.1.2
  · exact hrest.1.2
  · exact hrest.2

theorem det_of_elimRows {n : ℕ} {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} {dz : ℤ}
    {dd : ℕ} (hrest : checkDetElimRest n At Mz Uz dA mu nu dz dd = true)
    (hrows : RowsOK At dA Mz mu nu Uz) :
    ((ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ).det = (dz : ℚ) / dd :=
  det_of_elim (checkDetElim_of_rows hrest hrows)

/-! ### Row-split product check for the inverse and the solve certificates -/

/-- Row `r` of `X`: `(c·r) Ytᵀ = k·z`. -/
def rowMul (Yt : List (List ℤ)) (c k : ℤ) (r z : List ℤ) : Bool :=
  decide ((Yt.map fun col => dotL (r.map (c * ·)) col) = z.map (k * ·))

inductive RowsMul (Yt : List (List ℤ)) (c k : ℤ) : List (List ℤ) → List (List ℤ) → Prop
  | nil : RowsMul Yt c k [] []
  | cons {r z rs zs} : rowMul Yt c k r z = true → RowsMul Yt c k rs zs → RowsMul Yt c k (r :: rs) (z :: zs)

theorem mul_of_rows {Yt X Z : List (List ℤ)} {c k : ℤ} (h : RowsMul Yt c k X Z) :
    mulL (scaleL c X) Yt = scaleL k Z := by
  induction h with
  | nil => rfl
  | cons hr _ ih =>
    simp only [rowMul, decide_eq_true_eq] at hr
    simp only [scaleL, mulL, List.map_cons] at ih ⊢
    rw [hr, ih]

/-- Row `i` of the `n × n` identity (`idL n` is the list of these rows). -/
def idRow (n i : ℕ) : List ℤ := (List.range n).map fun j => if i = j then 1 else 0

def checkInvRest (n : ℕ) (Az Bt : List (List ℤ)) (dA dB : ℕ) : Bool :=
  (dA != 0 && dB != 0) && wf Az n n && wf Bt n n && isIdL (idL n) n

theorem checkInvZ_of_rows {n : ℕ} {Az Bt : List (List ℤ)} {dA dB : ℕ}
    (hrest : checkInvRest n Az Bt dA dB = true)
    (hrows : RowsMul Bt 1 ((dA : ℤ) * dB) Az (idL n)) : checkInvZ n Az Bt dA dB = true := by
  simp only [checkInvRest] at hrest
  simp only [checkInvZ, hrest, Bool.true_and, decide_eq_true_eq]
  exact mul_of_rows hrows

def checkSolTail (n : ℕ) (Az : List (List ℤ)) (xz bz : List ℤ) (dA dx db : ℕ) : Bool :=
  (dx != 0 && db != 0) && wf [xz] 1 n && wf (colL bz) n 1 &&
    decide (mulL (scaleL db Az) [xz] = scaleL ((dA : ℤ) * dx) (colL bz))

theorem checkSolZ_of {n : ℕ} {Az Bt : List (List ℤ)} {xz bz : List ℤ} {dA dB dx db : ℕ}
    (hinv : checkInvZ n Az Bt dA dB = true) (htail : checkSolTail n Az xz bz dA dx db = true) :
    checkSolZ n Az Bt xz bz dA dB dx db = true := by
  simp only [checkSolTail, Bool.and_assoc] at htail
  simp only [checkSolZ, hinv, Bool.true_and, Bool.and_assoc, htail]

end Custodes.Cert
