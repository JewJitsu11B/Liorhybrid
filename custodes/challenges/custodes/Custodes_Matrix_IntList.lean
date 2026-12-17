import Mathlib.Data.List.GetD
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.LinearCombination
import Challenge.Custodes_Matrix_Basic
-- Challenge definitions mirroring Custodes.Matrix.IntList, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Integer-list certificates: the scalable kernel path

Deciding `A * B = C` through `Matrix`, `Finset.sum` and `Fintype` makes the kernel reduce multiset
quotients and cache every intermediate. At n = 48 that needs more than 11 GB. Here the `O(n³)` work is
plain structural recursion on `List ℤ`, which the kernel evaluates with GMP. The bridge to
`Matrix` is proved once:

* `toMat M : Matrix (Fin n) (Fin m) ℤ` reads a list of rows;
* `mulL_toMat`: for well-formed lists, `toMat (mulL A Bt) = toMat A * (toMat Bt)ᵀ`;
* `allIdx_spec`: one index-walking checker for every `O(n²)` entrywise condition;
* `ratMat M d = (toMat M).map (· / d)` is how a rational matrix with common denominator `d` is given.

The certificate theorems at the end (`det_of_intLU`, `inv_of_int`, `uniqueSol_of_int`) state their
conclusions about `ratMat`, a `Matrix (Fin n) (Fin n) ℚ`. -/

namespace Custodes.Cert

open Matrix

/-! ### Lists -/

def dotL : List ℤ → List ℤ → ℤ
  | a :: as, b :: bs => a * b + dotL as bs
  | _, _ => 0

/-- Rows of `A` against rows of `Bt` (the columns of `B`). -/
def mulL (A Bt : List (List ℤ)) : List (List ℤ) := A.map fun r => Bt.map fun c => dotL r c

def scaleL (c : ℤ) (M : List (List ℤ)) : List (List ℤ) := M.map (List.map (c * ·))

/-- `M` has `n` rows, each of length `m`. -/
def wf (M : List (List ℤ)) (n m : ℕ) : Bool := M.length == n && M.all (·.length == m)

def allIdxRow (p : ℕ → ℤ → Bool) : ℕ → List ℤ → Bool
  | _, [] => true
  | j, a :: as => p j a && allIdxRow p (j + 1) as

/-- `p i j Mᵢⱼ` at every position. -/
def allIdx (p : ℕ → ℕ → ℤ → Bool) : ℕ → List (List ℤ) → Bool
  | _, [] => true
  | i, r :: rs => allIdxRow (p i) 0 r && allIdx p (i + 1) rs

def toMat {n m : ℕ} (M : List (List ℤ)) : Matrix (Fin n) (Fin m) ℤ :=
  Matrix.of fun i j => (M.getD i []).getD j 0

/-! ### Specifications -/

lemma getD_map_of_lt {α β : Type*} (f : α → β) (l : List α) (d : α) (d' : β) {i : ℕ}
    (h : i < l.length) : (l.map f).getD i d' = f (l.getD i d) := sorry
lemma dotL_eq : ∀ (r c : List ℤ) (p : ℕ), r.length = p → c.length = p →
    dotL r c = ∑ k : Fin p, r.getD k 0 * c.getD k 0 := sorry
lemma wf_spec {M : List (List ℤ)} {n m : ℕ} (h : wf M n m = true) :
    M.length = n ∧ ∀ i, i < n → (M.getD i []).length = m := sorry
lemma allIdxRow_spec {p : ℕ → ℤ → Bool} :
    ∀ (r : List ℤ) (j0 : ℕ), allIdxRow p j0 r = true →
      ∀ k, k < r.length → p (j0 + k) (r.getD k 0) = true := sorry
lemma allIdx_spec {p : ℕ → ℕ → ℤ → Bool} :
    ∀ (M : List (List ℤ)) (i0 : ℕ), allIdx p i0 M = true →
      ∀ i, i < M.length → ∀ k, k < (M.getD i []).length →
        p (i0 + i) k ((M.getD i []).getD k 0) = true := sorry
/-- Entrywise reading of `allIdx` on a well-formed matrix. -/
lemma allIdx_toMat {p : ℕ → ℕ → ℤ → Bool} {M : List (List ℤ)} {n m : ℕ}
    (hw : wf M n m = true) (h : allIdx p 0 M = true) (i : Fin n) (j : Fin m) :
    p i j (toMat M i j) = true := sorry
lemma mulL_toMat {A Bt : List (List ℤ)} {n p m : ℕ} (hA : wf A n p = true)
    (hB : wf Bt m p = true) :
    (toMat (mulL A Bt) : Matrix (Fin n) (Fin m) ℤ) = toMat A * (toMat Bt : Matrix (Fin m) (Fin p) ℤ)ᵀ := sorry
lemma scaleL_toMat {M : List (List ℤ)} {n m : ℕ} (c : ℤ) :
    (toMat (scaleL c M) : Matrix (Fin n) (Fin m) ℤ) = c • toMat M := sorry
/-- A product check that also verifies the shapes. -/
def checkMulL (A Bt C : List (List ℤ)) (n p m : ℕ) : Bool :=
  wf A n p && wf Bt m p && wf C n m && decide (mulL A Bt = C)

lemma checkMulL_sound {A Bt C : List (List ℤ)} {n p m : ℕ} (h : checkMulL A Bt C n p m = true) :
    (toMat A : Matrix (Fin n) (Fin p) ℤ) * (toMat Bt : Matrix (Fin m) (Fin p) ℤ)ᵀ = toMat C := sorry
/-! ### Rational matrices with a common denominator -/

/-- The rational matrix `M / d`. -/
def ratMat {n m : ℕ} (M : List (List ℤ)) (d : ℕ) : Matrix (Fin n) (Fin m) ℚ :=
  (toMat M).map fun z => (z : ℚ) / d

lemma ratMat_eq {n m : ℕ} (M : List (List ℤ)) (d : ℕ) :
    (ratMat M d : Matrix (Fin n) (Fin m) ℚ) = ((d : ℚ)⁻¹) • (toMat M).map (Int.cast : ℤ → ℚ) := sorry
lemma map_mul_int {n p m : ℕ} (X : Matrix (Fin n) (Fin p) ℤ) (Y : Matrix (Fin p) (Fin m) ℤ) :
    (X * Y).map (Int.cast : ℤ → ℚ) = X.map (Int.cast : ℤ → ℚ) * Y.map Int.cast := sorry
/-- `(X / a) * (Yᵀ / b) = Z / c` from the integer identity `c · (X Yᵀ) = (a b) · Z`. -/
lemma ratMat_mul {X Yt Z : List (List ℤ)} {n p m : ℕ} {a b c : ℕ} (ha : a ≠ 0) (hb : b ≠ 0)
    (hc : c ≠ 0) (hX : wf X n p = true) (hY : wf Yt m p = true)
    (h : mulL (scaleL c X) Yt = scaleL (a * b) Z) :
    (ratMat X a : Matrix (Fin n) (Fin p) ℚ) * (ratMat Yt b : Matrix (Fin m) (Fin p) ℚ)ᵀ =
      (ratMat Z c : Matrix (Fin n) (Fin m) ℚ) := sorry
end Custodes.Cert
