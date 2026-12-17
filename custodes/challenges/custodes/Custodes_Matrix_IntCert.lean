import Mathlib.Algebra.BigOperators.Fin
import Challenge.Custodes_Matrix_IntList
-- Challenge definitions mirroring Custodes.Matrix.IntCert, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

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

lemma ratMat_one_of_isIdL {M : List (List ℤ)} {n : ℕ} (h : isIdL M n = true) :
    (ratMat M 1 : Matrix (Fin n) (Fin n) ℚ) = 1 := sorry
/-- Lower-triangular check (`j > i ⇒ 0`). -/
def lowerL (M : List (List ℤ)) : Bool := allIdx (fun i j v => decide (j ≤ i) || v == 0) 0 M

lemma lowerL_spec {M : List (List ℤ)} {n : ℕ} (hw : wf M n n = true) (h : lowerL M = true)
    (i j : Fin n) (hij : i < j) : (toMat M : Matrix (Fin n) (Fin n) ℤ) i j = 0 := sorry
def diagEqL (M : List (List ℤ)) (c : ℤ) : Bool := allIdx (fun i j v => i != j || v == c) 0 M

lemma diagEqL_spec {M : List (List ℤ)} {n : ℕ} {c : ℤ} (hw : wf M n n = true)
    (h : diagEqL M c = true) (i : Fin n) : (toMat M : Matrix (Fin n) (Fin n) ℤ) i i = c := sorry
/-! ### Determinant from an integer LU certificate

`A = Az/dA`, `L = Lz/dL` (unit lower), `U = Utᵀ/dU` (`Ut` lower, so `U` upper), `d = dz/dd`. -/

def checkDetZ (n : ℕ) (Az Lz Ut : List (List ℤ)) (dA dL dU : ℕ) (dz : ℤ) (dd : ℕ) : Bool :=
  (dA != 0 && dL != 0 && dU != 0 && dd != 0) && wf Az n n && wf Lz n n && wf Ut n n &&
    decide (mulL (scaleL dA Lz) Ut = scaleL ((dL : ℤ) * dU) Az) &&
    lowerL Lz && diagEqL Lz dL && lowerL Ut &&
    decide ((List.ofFn fun i : Fin n => (toMat Ut : Matrix (Fin n) (Fin n) ℤ) i i).prod * dd =
      dz * (dU : ℤ) ^ n)

lemma det_of_intLU {n : ℕ} {Az Lz Ut : List (List ℤ)} {dA dL dU : ℕ} {dz : ℤ} {dd : ℕ}
    (h : checkDetZ n Az Lz Ut dA dL dU dz dd = true) :
    (ratMat Az dA : Matrix (Fin n) (Fin n) ℚ).det = (dz : ℚ) / dd := sorry
/-! ### Inverse: `A · B = 1` with `A = Az/dA`, `B = Btᵀ/dB` -/

def checkInvZ (n : ℕ) (Az Bt : List (List ℤ)) (dA dB : ℕ) : Bool :=
  (dA != 0 && dB != 0) && wf Az n n && wf Bt n n && isIdL (idL n) n &&
    decide (mulL (scaleL 1 Az) Bt = scaleL ((dA : ℤ) * dB) (idL n))

lemma inv_of_intZ {n : ℕ} {Az Bt : List (List ℤ)} {dA dB : ℕ}
    (h : checkInvZ n Az Bt dA dB = true) :
    let A : Matrix (Fin n) (Fin n) ℚ := ratMat Az dA
    let B : Matrix (Fin n) (Fin n) ℚ := (ratMat Bt dB : Matrix (Fin n) (Fin n) ℚ)ᵀ
    A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det := sorry
/-! ### Unique solution: `A x = b` and `A B = 1` -/

/-- The rational vector `v / d`. -/
def ratVec {n : ℕ} (v : List ℤ) (d : ℕ) : Fin n → ℚ := fun k => (v.getD k 0 : ℚ) / d

/-- A vector as a column (one-element rows). -/
def colL (v : List ℤ) : List (List ℤ) := v.map fun z => [z]

lemma colL_getD (v : List ℤ) (i : ℕ) : ((colL v).getD i []).getD 0 0 = v.getD i 0 := sorry
def checkSolZ (n : ℕ) (Az Bt : List (List ℤ)) (xz bz : List ℤ) (dA dB dx db : ℕ) : Bool :=
  checkInvZ n Az Bt dA dB && (dx != 0 && db != 0) && wf [xz] 1 n && wf (colL bz) n 1 &&
    decide (mulL (scaleL db Az) [xz] = scaleL ((dA : ℤ) * dx) (colL bz))

lemma uniqueSol_of_intZ {n : ℕ} {Az Bt : List (List ℤ)} {xz bz : List ℤ} {dA dB dx db : ℕ}
    (h : checkSolZ n Az Bt xz bz dA dB dx db = true) :
    let A : Matrix (Fin n) (Fin n) ℚ := ratMat Az dA
    let x : Fin n → ℚ := ratVec xz dx
    let b : Fin n → ℚ := ratVec bz db
    A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x := sorry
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
    (scaleRows cs M).getD i [] = (M.getD i []).map (cs.getD i 0 * ·) := sorry
lemma scaleRows_toMat {cs : List ℤ} {M : List (List ℤ)} {n m : ℕ} (hl : cs.length = M.length)
    (i : Fin n) (j : Fin m) :
    (toMat (scaleRows cs M) : Matrix (Fin n) (Fin m) ℤ) i j =
      cs.getD i 0 * (toMat M : Matrix (Fin n) (Fin m) ℤ) i j := sorry
def posL (ds : List ℕ) (n : ℕ) : Bool := ds.length == n && ds.all (· != 0)

lemma posL_spec {ds : List ℕ} {n : ℕ} (h : posL ds n = true) (i : Fin n) : ds.getD i 0 ≠ 0 := sorry
/-- `upper`: `j < i ⇒ 0`. -/
def upperL (M : List (List ℤ)) : Bool := allIdx (fun i j v => decide (i ≤ j) || v == 0) 0 M

lemma upperL_spec {M : List (List ℤ)} {n : ℕ} (hw : wf M n n = true) (h : upperL M = true)
    (i j : Fin n) (hij : j < i) : (toMat M : Matrix (Fin n) (Fin n) ℤ) i j = 0 := sorry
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

lemma det_of_elim {n : ℕ} {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} {dz : ℤ} {dd : ℕ}
    (h : checkDetElim n At Mz Uz dA mu nu dz dd = true) :
    ((ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ).det = (dz : ℚ) / dd := sorry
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

lemma rows_eq {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} (h : RowsOK At dA Mz mu nu Uz) :
    scaleRows (nu.map (↑)) (mulL Mz At) = scaleRows ((mu.map (↑)).map ((dA : ℤ) * ·)) Uz := sorry
def checkDetElimRest (n : ℕ) (At Mz Uz : List (List ℤ)) (dA : ℕ) (mu nu : List ℕ) (dz : ℤ) (dd : ℕ) :
    Bool :=
  (dA != 0 && dd != 0) && posL mu n && posL nu n && wf At n n && wf Mz n n && wf Uz n n &&
    lowerL Mz && unitDiagR Mz mu && upperL Uz &&
    decide ((List.ofFn fun i : Fin n => (toMat Uz : Matrix (Fin n) (Fin n) ℤ) i i).prod * dd =
      dz * (List.ofFn fun i : Fin n => ((nu.getD i 0 : ℕ) : ℤ)).prod)

lemma checkDetElim_of_rows {n : ℕ} {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} {dz : ℤ}
    {dd : ℕ} (hrest : checkDetElimRest n At Mz Uz dA mu nu dz dd = true)
    (hrows : RowsOK At dA Mz mu nu Uz) : checkDetElim n At Mz Uz dA mu nu dz dd = true := sorry
lemma det_of_elimRows {n : ℕ} {At Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ} {dz : ℤ}
    {dd : ℕ} (hrest : checkDetElimRest n At Mz Uz dA mu nu dz dd = true)
    (hrows : RowsOK At dA Mz mu nu Uz) :
    ((ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ).det = (dz : ℚ) / dd := sorry
/-! ### Row-split product check for the inverse and the solve certificates -/

/-- Row `r` of `X`: `(c·r) Ytᵀ = k·z`. -/
def rowMul (Yt : List (List ℤ)) (c k : ℤ) (r z : List ℤ) : Bool :=
  decide ((Yt.map fun col => dotL (r.map (c * ·)) col) = z.map (k * ·))

inductive RowsMul (Yt : List (List ℤ)) (c k : ℤ) : List (List ℤ) → List (List ℤ) → Prop
  | nil : RowsMul Yt c k [] []
  | cons {r z rs zs} : rowMul Yt c k r z = true → RowsMul Yt c k rs zs → RowsMul Yt c k (r :: rs) (z :: zs)

lemma mul_of_rows {Yt X Z : List (List ℤ)} {c k : ℤ} (h : RowsMul Yt c k X Z) :
    mulL (scaleL c X) Yt = scaleL k Z := sorry
/-- Row `i` of the `n × n` identity (`idL n` is the list of these rows). -/
def idRow (n i : ℕ) : List ℤ := (List.range n).map fun j => if i = j then 1 else 0

def checkInvRest (n : ℕ) (Az Bt : List (List ℤ)) (dA dB : ℕ) : Bool :=
  (dA != 0 && dB != 0) && wf Az n n && wf Bt n n && isIdL (idL n) n

lemma checkInvZ_of_rows {n : ℕ} {Az Bt : List (List ℤ)} {dA dB : ℕ}
    (hrest : checkInvRest n Az Bt dA dB = true)
    (hrows : RowsMul Bt 1 ((dA : ℤ) * dB) Az (idL n)) : checkInvZ n Az Bt dA dB = true := sorry
def checkSolTail (n : ℕ) (Az : List (List ℤ)) (xz bz : List ℤ) (dA dx db : ℕ) : Bool :=
  (dx != 0 && db != 0) && wf [xz] 1 n && wf (colL bz) n 1 &&
    decide (mulL (scaleL db Az) [xz] = scaleL ((dA : ℤ) * dx) (colL bz))

lemma checkSolZ_of {n : ℕ} {Az Bt : List (List ℤ)} {xz bz : List ℤ} {dA dB dx db : ℕ}
    (hinv : checkInvZ n Az Bt dA dB = true) (htail : checkSolTail n Az xz bz dA dx db = true) :
    checkSolZ n Az Bt xz bz dA dB dx db = true := sorry
end Custodes.Cert
