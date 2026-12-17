import Custodes.Matrix.Basic

/-! # Banded product checks

A single `decide +kernel` on `A * B = C` makes the kernel hold every intermediate of an `n×p×m`
reduction at once (P1: 13 GB at n = 40). Here the check is split into row bands `[lo, hi)`. Each
band is its own declaration, so the kernel's caches are dropped between bands. The bands are chained
by `mulRows_trans`, which is a lemma: nothing is recomputed. `mulRows_sound` turns the full band
`[0, n)` into `A * B = C`.

`shapeLU` carries the cheap `O(n²)` part of the LU certificate (triangularity, unit diagonal,
`∏ Uᵢᵢ = d`), and `det_of_bands` combines the two. -/

namespace Custodes.Cert

open Matrix

variable {K : Type*} [Field K] [DecidableEq K] {n m p : ℕ}

/-- Rows `lo ≤ i < hi` of `A * B` equal those of `C`. -/
def mulRows (A : Matrix (Fin n) (Fin p) K) (B : Matrix (Fin p) (Fin m) K)
    (C : Matrix (Fin n) (Fin m) K) (lo hi : ℕ) : Bool :=
  decide (∀ ij : Fin n × Fin m, lo ≤ ij.1.val → ij.1.val < hi → (A * B) ij.1 ij.2 = C ij.1 ij.2)

theorem mulRows_trans {A : Matrix (Fin n) (Fin p) K} {B : Matrix (Fin p) (Fin m) K}
    {C : Matrix (Fin n) (Fin m) K} {a b c : ℕ}
    (h1 : mulRows A B C a b = true) (h2 : mulRows A B C b c = true) :
    mulRows A B C a c = true := by
  unfold mulRows at *
  have e1 := of_decide_eq_true h1
  have e2 := of_decide_eq_true h2
  refine decide_eq_true fun ij ha hc => ?_
  by_cases hb : ij.1.val < b
  · exact e1 ij ha hb
  · exact e2 ij (Nat.le_of_not_lt hb) hc

theorem mulRows_sound {A : Matrix (Fin n) (Fin p) K} {B : Matrix (Fin p) (Fin m) K}
    {C : Matrix (Fin n) (Fin m) K} {hi : ℕ} (hn : n ≤ hi) (h : mulRows A B C 0 hi = true) :
    A * B = C := by
  unfold mulRows at h
  have e := of_decide_eq_true h
  exact Matrix.ext fun i j => e (i, j) (Nat.zero_le _) (lt_of_lt_of_le i.isLt hn)

/-- The `O(n²)` part of an LU certificate. -/
def shapeLU (L U : Matrix (Fin n) (Fin n) K) (d : K) : Bool :=
  decide (∀ ij : Fin n × Fin n, ij.2 ≤ ij.1 ∨ L ij.1 ij.2 = 0) && decide (∀ i, L i i = 1) &&
    decide (∀ ij : Fin n × Fin n, ij.1 ≤ ij.2 ∨ U ij.1 ij.2 = 0) && decide (∏ i, U i i = d)

theorem det_of_bands {A L U : Matrix (Fin n) (Fin n) K} {d : K} {hi : ℕ} (hn : n ≤ hi)
    (hb : mulRows L U A 0 hi = true) (hs : shapeLU L U d = true) : A.det = d := by
  have hA : L * U = A := mulRows_sound hn hb
  simp only [shapeLU, Bool.and_eq_true, decide_eq_true_eq] at hs
  obtain ⟨⟨⟨hLlow, hLdiag⟩, hUup⟩, hd⟩ := hs
  have hL : L.det = 1 := by
    rw [det_of_isLowerTriangular (M := L) (fun i j hij => (hLlow (i, j)).resolve_left (not_le.mpr hij))]
    simp [hLdiag]
  have hU : U.det = ∏ i, U i i :=
    det_of_isUpperTriangular (M := U) (fun i j hij => (hUup (i, j)).resolve_left (not_le.mpr hij))
  rw [← hA, det_mul, hL, hU, one_mul, hd]

/-- Inverse from bands of `A * B = 1`. -/
theorem inv_of_bands {A B : Matrix (Fin n) (Fin n) K} {hi : ℕ} (hn : n ≤ hi)
    (hb : mulRows A B 1 0 hi = true) :
    A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det := by
  have hAB : A * B = 1 := mulRows_sound hn hb
  exact ⟨hAB, mul_eq_one_comm.mp hAB, inv_eq_right_inv hAB, isUnit_det_of_right_inverse hAB⟩

/-- Unique solution from bands of `B * A = 1` and `A x = b` (the latter is `O(n²)`). -/
theorem uniqueSol_of_bands {A : Matrix (Fin n) (Fin m) K} {B : Matrix (Fin m) (Fin n) K}
    {x : Fin m → K} {b : Fin n → K} {hi : ℕ} (hm : m ≤ hi) (hb : mulRows B A 1 0 hi = true)
    (hx : checkSol A x b = true) : A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x := by
  have hBA : B * A = 1 := mulRows_sound hm hb
  have hAx := checkSol_sound hx
  refine ⟨hAx, fun y hy => ?_⟩
  have := congrArg (B *ᵥ ·) (hy.trans hAx.symm)
  simpa [mulVec_mulVec, hBA] using this

end Custodes.Cert
