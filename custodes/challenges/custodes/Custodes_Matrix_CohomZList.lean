import Challenge.Custodes_Matrix_CohomZ
import Challenge.Custodes_Algebra_RefineZ
-- Challenge definitions mirroring Custodes.Matrix.CohomZList, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Cohomology certificates on integer lists, and simplicial cochains from a facet list

The hypotheses of `cohom_equiv_int` and `ker_eq_range_of_split` as `Bool` checks on `List ℤ`
data (`checkMulL`, `isTransL`, `isSum3L`), so the kernel evaluates list arithmetic rather than
unfolding `Matrix` at the size of a triangulation.

`cobL lo hi` is the simplicial coboundary between the `k`-simplices `lo` and the `(k+1)`-simplices
`hi` (sorted vertex lists): entry `(τ, σ)` is `(-1)^i` if `σ` is `τ` with its `i`-th vertex removed,
else `0`. `facesOK facets k S` says `S` is exactly the set of `k`-faces of the facets, without
repetition. `cupVal` evaluates the Alexander–Whitney square `⟨x ⌣ x, F⟩ = Σ_f F_f x(f₀…f_k) x(f_k…f_{2k})`
for vertex-ordered `2k`-simplices `f`. -/

namespace Custodes.Cert

open Matrix Custodes.Gluing

/-- The vector of a list. -/
def vecL {n : ℕ} (v : List ℤ) : Fin n → ℤ := fun i => v.getD i 0

def zerosL (n m : ℕ) : List (List ℤ) := List.replicate n (List.replicate m 0)

lemma toMat_zerosL {n m : ℕ} : (toMat (zerosL n m) : Matrix (Fin n) (Fin m) ℤ) = 0 := sorry
lemma toMat_colL_mul {n : ℕ} (r z : List ℤ) :
    (toMat (colL r) : Matrix (Fin n) (Fin 1) ℤ) * (toMat (colL z) : Matrix (Fin n) (Fin 1) ℤ)ᵀ =
      vecMulVec (vecL r) (vecL z) := sorry
/-- All hypotheses of `cohom_equiv_int`, on lists. -/
def checkCohomZ (n m p : ℕ) (A At B Bt R Lt P Q S : List (List ℤ)) (r z x : List ℤ) : Bool :=
  isTransL A At m n && isTransL B Bt n p && checkMulL R At P n m n && checkMulL B Lt Q n p n &&
    checkMulL (colL r) (colL z) S n 1 n && isSum3L P Q S n &&
    checkMulL [z] Bt [List.replicate p 0] 1 n p &&
    checkMulL A [x] (colL (List.replicate m 0)) m n 1 && dotL z x == 1 &&
    z.length == n && x.length == n

lemma cohom_equiv_int_of_check_challenge_stmt {n m p : ℕ} {A At B Bt R Lt P Q S : List (List ℤ)}
    {r z x : List ℤ} (h : checkCohomZ n m p A At B Bt R Lt P Q S r z x = true) :
    ∃ e : Cohom (toMat A : Matrix (Fin m) (Fin n) ℤ) (toMat B : Matrix (Fin n) (Fin p) ℤ) ≃ₗ[ℤ] ℤ,
      ∀ y, e (Submodule.Quotient.mk y) = vecL z ⬝ᵥ (y : Fin n → ℤ) := sorry
/-- The hypotheses of `ker_eq_range_of_split`, on lists. -/
def checkExactZ (n m p : ℕ) (A At B Bt R Lt P Q Z : List (List ℤ)) : Bool :=
  isTransL A At m n && isTransL B Bt n p && checkMulL R At P n m n && checkMulL B Lt Q n p n &&
    isSum3L P Q (zerosL n n) n && checkMulL A Bt Z m n p && Z == zerosL m p

lemma ker_eq_range_of_check_challenge_stmt {n m p : ℕ} {A At B Bt R Lt P Q Z : List (List ℤ)}
    (h : checkExactZ n m p A At B Bt R Lt P Q Z = true) :
    LinearMap.ker (toLin' (toMat A : Matrix (Fin m) (Fin n) ℤ)) =
      LinearMap.range (toLin' (toMat B : Matrix (Fin n) (Fin p) ℤ)) := sorry
/-! ### Simplicial data from a facet list -/

/-- `(-1)^i` if `s` is `t` without its `i`-th vertex. -/
def faceSign (t s : List ℕ) : ℤ :=
  match (List.range t.length).find? (fun i => t.eraseIdx i == s) with
  | some i => (-1) ^ i
  | none => 0

/-- Coboundary `C^k → C^{k+1}`: rows the `(k+1)`-simplices `hi`, columns the `k`-simplices `lo`. -/
def cobL (lo hi : List (List ℕ)) : List (List ℤ) := hi.map fun t => lo.map fun s => faceSign t s

/-- `S` lists, without repetition and with increasing vertices, exactly the `k`-faces of `facets`. -/
def facesOK (facets S : List (List ℕ)) (k : ℕ) : Bool :=
  S.Nodup && S.all (fun s => s.length == k + 1 && decide (s.Pairwise (· < ·)) &&
      facets.any (fun f => decide (s.Sublist f))) &&
    facets.all (fun f => decide (f.Pairwise (· < ·)) && (f.sublistsLen (k + 1)).all (· ∈ S))

/-- The Alexander–Whitney cup square `x ⌣ x` on the vertex-ordered `2k`-simplices `top`. -/
def cupVec (Sk : List (List ℕ)) (x : List ℤ) (top : List (List ℕ)) (k : ℕ) : List ℤ :=
  top.map fun f => x.getD (Sk.idxOf (f.take (k + 1))) 0 * x.getD (Sk.idxOf (f.drop k)) 0

end Custodes.Cert
