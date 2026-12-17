import Challenge.Custodes_Algebra_Refine
import Challenge.Custodes_Matrix_IntCert
-- Challenge definitions mirroring Custodes.Algebra.RefineZ, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Refinement certificates on integer lists

The certificate of `H1map_bijective_htpy` with integer entries, checked by the `List ℤ` engine
(`checkMulL`) so that the kernel never unfolds `Matrix ℚ` at the size of a subdivision. Each check
is a separate `Bool`, so a caller proves them as separate declarations. The integer matrices are
then cast to `ℚ` (`qMat`); products survive the cast (`Matrix.map_mul`). -/

namespace Custodes.Gluing

open Matrix Custodes.Cert

/-- The rational matrix of an integer list. -/
def qMat {n m : ℕ} (M : List (List ℤ)) : Matrix (Fin n) (Fin m) ℚ :=
  (toMat M).map (Int.cast : ℤ → ℚ)

/-- Entry `(i, j)` of `M` equals entry `(j, i)` of `Mt`. -/
def transPred (Mt : List (List ℤ)) (i j : ℕ) (v : ℤ) : Bool := v == (Mt.getD j []).getD i 0

/-- `Mt` is the transpose of `M`. -/
def isTransL (M Mt : List (List ℤ)) (n m : ℕ) : Bool :=
  wf M n m && wf Mt m n && allIdx (transPred Mt) 0 M

lemma toMat_of_isTransL {M Mt : List (List ℤ)} {n m : ℕ} (h : isTransL M Mt n m = true) :
    (toMat M : Matrix (Fin n) (Fin m) ℤ) = (toMat Mt : Matrix (Fin m) (Fin n) ℤ)ᵀ := sorry
lemma toMat_one_of_isIdL {M : List (List ℤ)} {n : ℕ} (h : isIdL M n = true) :
    (toMat M : Matrix (Fin n) (Fin n) ℤ) = 1 := sorry
/-- `P = 1 + Q + R` entrywise. -/
def sumPred (Q R : List (List ℤ)) (i j : ℕ) (v : ℤ) : Bool :=
  v == ((if i = j then 1 else 0) + (Q.getD i []).getD j 0 + (R.getD i []).getD j 0)

def isSum3L (P Q R : List (List ℤ)) (n : ℕ) : Bool :=
  wf P n n && allIdx (sumPred Q R) 0 P

lemma toMat_of_isSum3L {P Q R : List (List ℤ)} {n : ℕ} (h : isSum3L P Q R n = true) :
    (toMat P : Matrix (Fin n) (Fin n) ℤ) = 1 + toMat Q + toMat R := sorry
lemma qMat_mul {n p m : ℕ} (A : Matrix (Fin n) (Fin p) ℤ) (B : Matrix (Fin p) (Fin m) ℤ) :
    (A * B).map (Int.cast : ℤ → ℚ) = A.map Int.cast * B.map Int.cast := sorry
/-- From two product checks with a common right-hand side, `A Bᵀ = C Dᵀ` over `ℚ`. -/
lemma prod_eq {n p q m : ℕ} {A Bt C Dt P : List (List ℤ)}
    (h1 : checkMulL A Bt P n p m = true) (h2 : checkMulL C Dt P n q m = true) :
    (qMat A : Matrix (Fin n) (Fin p) ℚ) * (toMat Bt : Matrix (Fin m) (Fin p) ℤ)ᵀ.map Int.cast =
      (qMat C : Matrix (Fin n) (Fin q) ℚ) * (toMat Dt : Matrix (Fin m) (Fin q) ℤ)ᵀ.map Int.cast := sorry
/-! ### Row-split entrywise checks -/

inductive RowsAll (p : ℕ → ℕ → ℤ → Bool) : ℕ → List (List ℤ) → Prop
  | nil (i : ℕ) : RowsAll p i []
  | cons {i r rs} : allIdxRow (p i) 0 r = true → RowsAll p (i + 1) rs → RowsAll p i (r :: rs)

lemma allIdx_of_rowsAll {p : ℕ → ℕ → ℤ → Bool} {i : ℕ} {M : List (List ℤ)}
    (h : RowsAll p i M) : allIdx p i M = true := sorry
lemma isTransL_of_rows {M Mt : List (List ℤ)} {n m : ℕ} (hw : (wf M n m && wf Mt m n) = true)
    (h : RowsAll (transPred Mt) 0 M) : isTransL M Mt n m = true := sorry
lemma isSum3L_of_rows {P Q R : List (List ℤ)} {n : ℕ} (hw : wf P n n = true)
    (h : RowsAll (sumPred Q R) 0 P) : isSum3L P Q R n = true := sorry
/-! ### Row-split product checks: one kernel evaluation per row -/

/-- Row `r` of `A` against `Bt` gives row `z` of `C`. -/
def rowProd (Bt : List (List ℤ)) (r z : List ℤ) : Bool := decide ((Bt.map fun c => dotL r c) = z)

inductive RowsProd (Bt : List (List ℤ)) : List (List ℤ) → List (List ℤ) → Prop
  | nil : RowsProd Bt [] []
  | cons {r z rs zs} : rowProd Bt r z = true → RowsProd Bt rs zs → RowsProd Bt (r :: rs) (z :: zs)

lemma mulL_of_rowsProd {A Bt C : List (List ℤ)} (h : RowsProd Bt A C) : mulL A Bt = C := sorry
/-- Shapes for a row-split product; the rows themselves are checked by `RowsProd`. -/
def checkMulShape (A Bt C : List (List ℤ)) (n p m : ℕ) : Bool := wf A n p && wf Bt m p && wf C n m

lemma checkMulL_of_rows {A Bt C : List (List ℤ)} {n p m : ℕ}
    (hs : checkMulShape A Bt C n p m = true) (h : RowsProd Bt A C) : checkMulL A Bt C n p m = true := sorry
section
variable {n0 n1 n2 m0 m1 m2 : ℕ}
  {d0 d0t d1 d1t e0 e0t e1 e1t φ0t φ1 φ1t φ2 ψ0t ψ1 ψ1t ψ2 K0t K1 A B C D I P Q R :
    List (List ℤ)}

/-- `Mᵀ` cast to `ℚ`, for factors given by their transposed list. -/
abbrev qMatT {n m : ℕ} (Mt : List (List ℤ)) : Matrix (Fin n) (Fin m) ℚ :=
  (toMat Mt : Matrix (Fin m) (Fin n) ℤ)ᵀ.map (Int.cast : ℤ → ℚ)

lemma qMat_of_trans {n m : ℕ} {M Mt : List (List ℤ)} (h : isTransL M Mt n m = true) :
    (qMat M : Matrix (Fin n) (Fin m) ℚ) = qMatT Mt := sorry
lemma refZ_h0 (td0 : isTransL d0 d0t n1 n0 = true)
    (a1 : checkMulL e0 φ0t A m1 m0 n0 = true) (a2 : checkMulL φ1 d0t A m1 n1 n0 = true) :
    (qMat e0 : Matrix (Fin m1) (Fin m0) ℚ) * (qMatT φ0t : Matrix (Fin m0) (Fin n0) ℚ) =
      (qMat φ1 : Matrix (Fin m1) (Fin n1) ℚ) * (qMat d0 : Matrix (Fin n1) (Fin n0) ℚ) := sorry
lemma refZ_h1 (td1 : isTransL d1 d1t n2 n1 = true) (tφ1 : isTransL φ1 φ1t m1 n1 = true)
    (b1 : checkMulL e1 φ1t B m2 m1 n1 = true) (b2 : checkMulL φ2 d1t B m2 n2 n1 = true) :
    (qMat e1 : Matrix (Fin m2) (Fin m1) ℚ) * (qMat φ1 : Matrix (Fin m1) (Fin n1) ℚ) =
      (qMat φ2 : Matrix (Fin m2) (Fin n2) ℚ) * (qMat d1 : Matrix (Fin n2) (Fin n1) ℚ) := sorry
/-- **Integer refinement certificate.** If every check holds, the map on `Ȟ¹` induced by the
refinement cochain map is a bijection. -/
lemma refineZ_bijective
    (td0 : isTransL d0 d0t n1 n0 = true) (td1 : isTransL d1 d1t n2 n1 = true)
    (te0 : isTransL e0 e0t m1 m0 = true) (te1 : isTransL e1 e1t m2 m1 = true)
    (tφ1 : isTransL φ1 φ1t m1 n1 = true) (tψ1 : isTransL ψ1 ψ1t n1 m1 = true)
    (a1 : checkMulL e0 φ0t A m1 m0 n0 = true) (a2 : checkMulL φ1 d0t A m1 n1 n0 = true)
    (b1 : checkMulL e1 φ1t B m2 m1 n1 = true) (b2 : checkMulL φ2 d1t B m2 n2 n1 = true)
    (c1 : checkMulL ψ1 e0t C n1 m1 m0 = true) (c2 : checkMulL d0 ψ0t C n1 n0 m0 = true)
    (g1 : checkMulL d1 ψ1t D n2 n1 m1 = true) (g2 : checkMulL ψ2 e1t D n2 m2 m1 = true)
    (l1 : checkMulL ψ1 φ1t I n1 m1 n1 = true) (l2 : isIdL I n1 = true)
    (r1 : checkMulL φ1 ψ1t P m1 n1 m1 = true) (r2 : checkMulL e0 K0t Q m1 m0 m1 = true)
    (r3 : checkMulL K1 e1t R m1 m2 m1 = true) (r4 : isSum3L P Q R m1 = true) :
    Function.Bijective (H1map (qMat d0 : Matrix (Fin n1) (Fin n0) ℚ)
      (qMat d1 : Matrix (Fin n2) (Fin n1) ℚ) (qMat e0 : Matrix (Fin m1) (Fin m0) ℚ)
      (qMat e1 : Matrix (Fin m2) (Fin m1) ℚ) (qMatT φ0t : Matrix (Fin m0) (Fin n0) ℚ)
      (qMat φ1 : Matrix (Fin m1) (Fin n1) ℚ) (qMat φ2 : Matrix (Fin m2) (Fin n2) ℚ)
      (refZ_h0 td0 a1 a2) (refZ_h1 td1 tφ1 b1 b2)) := sorry
end

end Custodes.Gluing
