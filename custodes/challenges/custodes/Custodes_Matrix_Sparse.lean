import Challenge.Custodes_Matrix_CohomZList
-- Challenge definitions mirroring Custodes.Matrix.Sparse, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Sparse simplicial (co)chains with kernel-checkable certificates

For complexes too large for dense coboundary matrices. A simplex is a strictly increasing
`List ℕ`; the simplices of the complex `K` (a list of facets) are the sublists of facets. A sparse
(co)chain is a list of (simplex, coefficient) pairs; its value at `s` is the sum of the
coefficients listed for `s`.

* `cob x σ = Σⱼ (-1)ʲ x(σ ∖ σⱼ)` is the simplicial coboundary; `cocycle_of_check` proves
  `cob x σ = 0` for every simplex `σ` of `K` of the given dimension, by a check that runs facet by
  facet (every coboundary value only needs `x` on the faces of one facet).
* `bnd c τ = Σ_{σ} Σⱼ [σ ∖ σⱼ = τ] (-1)ʲ c(σ)` is the simplicial boundary; `cycle_of_check`
  proves `bnd c τ = 0` for every `τ` by sorting the face terms (any order works for soundness:
  the sort is only proved to be a permutation) and checking that they cancel in adjacent pairs.
* `pair x z = Σ z(σ) x(σ)` and `cupPair x F k = Σ F(σ) x(σ₀…σₖ) x(σₖ…σ₂ₖ)`, the Alexander–Whitney
  cup square paired with a chain. -/

namespace Custodes.Sparse

/-- A sparse (co)chain. -/
abbrev Chain := List (List ℕ × ℤ)

/-- Value of a sparse (co)chain at a simplex. -/
def val (c : Chain) (s : List ℕ) : ℤ := ((c.filter fun p => p.1 == s).map Prod.snd).sum

/-- `(-1)ʲ`. -/
def sgn (j : ℕ) : ℤ := if j % 2 = 0 then 1 else -1

/-- Simplicial coboundary of the cochain `x` at `σ`. -/
def cob (x : Chain) (σ : List ℕ) : ℤ :=
  ((List.range σ.length).map fun j => sgn j * val x (σ.eraseIdx j)).sum

/-- The face terms of a chain: `(σ ∖ σⱼ, (-1)ʲ c(σ))`. -/
def faceTerms (c : Chain) : Chain :=
  c.flatMap fun p => (List.range p.1.length).map fun j => (p.1.eraseIdx j, sgn j * p.2)

/-- Simplicial boundary of the chain `c` at `τ`. -/
def bnd (c : Chain) (τ : List ℕ) : ℤ := val (faceTerms c) τ

/-- Kronecker pairing of a cochain with a chain. -/
def pair (x z : Chain) : ℤ := (z.map fun p => p.2 * val x p.1).sum

/-- The Alexander–Whitney cup square of the `k`-cochain `x`, paired with the `2k`-chain `F`. -/
def cupPair (x F : Chain) (k : ℕ) : ℤ :=
  (F.map fun p => p.2 * val x (p.1.take (k + 1)) * val x (p.1.drop k)).sum

/-! ### Cocycles, facet by facet -/

/-- For each facet `f`, restrict `x` to the faces of `f` and check `cob = 0` on the
`(k+2)`-element sublists of `f`. -/
def cocycleCheck (K : List (List ℕ)) (x : Chain) (k : ℕ) : Bool :=
  K.all fun f => (f.sublistsLen (k + 2)).all fun σ =>
    cob (x.filter fun p => p.1.isSublist f) σ == 0

lemma val_filter (x : Chain) (P : List ℕ → Bool) (s : List ℕ) (h : P s = true) :
    val (x.filter fun p => P p.1) s = val x s := sorry
lemma cocycle_of_check {K : List (List ℕ)} {x : Chain} {k : ℕ} (h : cocycleCheck K x k = true) :
    ∀ f ∈ K, ∀ σ : List ℕ, σ.Sublist f → σ.length = k + 2 → cob x σ = 0 := sorry
/-! ### Cycles, by sorting the face terms -/

/-- Lexicographic comparison (used only to group the face terms; soundness does not use it). -/
def ltB : List ℕ → List ℕ → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => decide (a < b) || (a == b && ltB as bs)

/-- Merge with fuel. -/
def merge : ℕ → Chain → Chain → Chain
  | 0, a, b => a ++ b
  | _ + 1, [], b => b
  | _ + 1, p :: a, [] => p :: a
  | n + 1, p :: a, q :: b =>
    if ltB q.1 p.1 then q :: merge n (p :: a) b else p :: merge n a (q :: b)

/-- Merge sort with fuel. -/
def msort : ℕ → Chain → Chain
  | 0, l => l
  | n + 1, l =>
    if l.length ≤ 1 then l
    else merge l.length (msort n (l.take (l.length / 2))) (msort n (l.drop (l.length / 2)))

lemma merge_perm : ∀ n a b, (merge n a b).Perm (a ++ b) := sorry
lemma msort_perm : ∀ n l, (msort n l).Perm l := sorry
/-- Adjacent pairs with equal simplices and cancelling coefficients. -/
def pairsOK : Chain → Bool
  | [] => true
  | [_] => false
  | p :: q :: rest => (p.1 == q.1 && p.2 + q.2 == 0) && pairsOK rest

lemma val_zero_of_pairsOK : ∀ S : Chain, pairsOK S = true → ∀ τ, val S τ = 0 := sorry
lemma val_perm {c d : Chain} (h : c.Perm d) (s : List ℕ) : val c s = val d s := sorry
/-- `n` is the sorting fuel (`⌈log₂⌉` of the number of face terms suffices). -/
def cycleCheck (c : Chain) (n : ℕ) : Bool := pairsOK (msort n (faceTerms c))

lemma cycle_of_check {c : Chain} {n : ℕ} (h : cycleCheck c n = true) : ∀ τ, bnd c τ = 0 := sorry
lemma cocycleCheck_append (A B : List (List ℕ)) (x : Chain) (k : ℕ) :
    cocycleCheck (A ++ B) x k = (cocycleCheck A x k && cocycleCheck B x k) := sorry
lemma cupPair_append (x A B : Chain) (k : ℕ) :
    cupPair x (A ++ B) k = cupPair x A k + cupPair x B k := sorry
end Custodes.Sparse
