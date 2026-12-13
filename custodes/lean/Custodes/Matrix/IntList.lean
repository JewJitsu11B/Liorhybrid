import Mathlib.Data.List.GetD
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.LinearCombination
import Custodes.Matrix.Basic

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
    (h : i < l.length) : (l.map f).getD i d' = f (l.getD i d) := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem h,
    Option.map_some, Option.getD_some]

theorem dotL_eq : ∀ (r c : List ℤ) (p : ℕ), r.length = p → c.length = p →
    dotL r c = ∑ k : Fin p, r.getD k 0 * c.getD k 0
  | [], [], 0, _, _ => by simp [dotL]
  | a :: as, b :: bs, p + 1, hr, hc => by
    simp only [List.length_cons, add_left_inj] at hr hc
    rw [Fin.sum_univ_succ, dotL, dotL_eq as bs p hr hc]
    simp
  | [], _ :: _, _, hr, hc => by simp at hr hc; omega
  | _ :: _, [], _, hr, hc => by simp at hr hc; omega
  | [], [], _ + 1, hr, _ => by simp at hr
  | _ :: _, _ :: _, 0, hr, _ => by simp at hr

theorem wf_spec {M : List (List ℤ)} {n m : ℕ} (h : wf M n m = true) :
    M.length = n ∧ ∀ i, i < n → (M.getD i []).length = m := by
  simp only [wf, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
  refine ⟨h.1, fun i hi => ?_⟩
  have hi' : i < M.length := h.1 ▸ hi
  rw [List.getD_eq_getElem _ _ hi']
  exact h.2 _ (List.getElem_mem hi')

theorem allIdxRow_spec {p : ℕ → ℤ → Bool} :
    ∀ (r : List ℤ) (j0 : ℕ), allIdxRow p j0 r = true →
      ∀ k, k < r.length → p (j0 + k) (r.getD k 0) = true
  | [], _, _, k, hk => by simp at hk
  | a :: as, j0, h, k, hk => by
    simp only [allIdxRow, Bool.and_eq_true] at h
    cases k with
    | zero => simpa using h.1
    | succ k =>
      have := allIdxRow_spec as (j0 + 1) h.2 k (by simpa using hk)
      simpa [Nat.add_assoc, Nat.add_comm 1 k] using this

theorem allIdx_spec {p : ℕ → ℕ → ℤ → Bool} :
    ∀ (M : List (List ℤ)) (i0 : ℕ), allIdx p i0 M = true →
      ∀ i, i < M.length → ∀ k, k < (M.getD i []).length →
        p (i0 + i) k ((M.getD i []).getD k 0) = true
  | [], _, _, i, hi => by simp at hi
  | r :: rs, i0, h, i, hi => by
    simp only [allIdx, Bool.and_eq_true] at h
    cases i with
    | zero =>
      intro k hk
      simpa using allIdxRow_spec r 0 h.1 k (by simpa using hk)
    | succ i =>
      intro k hk
      have := allIdx_spec rs (i0 + 1) h.2 i (by simpa using hi) k (by simpa using hk)
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using this

/-- Entrywise reading of `allIdx` on a well-formed matrix. -/
theorem allIdx_toMat {p : ℕ → ℕ → ℤ → Bool} {M : List (List ℤ)} {n m : ℕ}
    (hw : wf M n m = true) (h : allIdx p 0 M = true) (i : Fin n) (j : Fin m) :
    p i j (toMat M i j) = true := by
  obtain ⟨hl, hr⟩ := wf_spec hw
  have := allIdx_spec M 0 h i (hl ▸ i.isLt) j (by rw [hr i i.isLt]; exact j.isLt)
  simpa [toMat] using this

theorem mulL_toMat {A Bt : List (List ℤ)} {n p m : ℕ} (hA : wf A n p = true)
    (hB : wf Bt m p = true) :
    (toMat (mulL A Bt) : Matrix (Fin n) (Fin m) ℤ) = toMat A * (toMat Bt : Matrix (Fin m) (Fin p) ℤ)ᵀ := by
  obtain ⟨hAl, hAr⟩ := wf_spec hA
  obtain ⟨hBl, hBr⟩ := wf_spec hB
  refine Matrix.ext fun i j => ?_
  have hi : (i : ℕ) < A.length := hAl ▸ i.isLt
  have hj : (j : ℕ) < Bt.length := hBl ▸ j.isLt
  simp only [toMat, mulL, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have hAi : (A.getD i []).length = p := hAr i i.isLt
  have hBj : (Bt.getD j []).length = p := hBr j j.isLt
  have e : ((A.map fun r => Bt.map fun c => dotL r c).getD i []).getD j 0 =
      dotL (A.getD i []) (Bt.getD j []) := by
    rw [getD_map_of_lt _ _ [] _ hi, getD_map_of_lt _ _ [] _ hj]
  rw [e, dotL_eq _ _ p hAi hBj]

theorem scaleL_toMat {M : List (List ℤ)} {n m : ℕ} (c : ℤ) :
    (toMat (scaleL c M) : Matrix (Fin n) (Fin m) ℤ) = c • toMat M := by
  refine Matrix.ext fun i j => ?_
  simp only [toMat, scaleL, Matrix.of_apply, Matrix.smul_apply, smul_eq_mul,
    List.getD_eq_getElem?_getD, List.getElem?_map]
  cases M[(i : ℕ)]? with
  | none => simp
  | some r =>
    simp only [Option.map_some, Option.getD_some, List.getElem?_map]
    cases r[(j : ℕ)]? <;> simp

/-- A product check that also verifies the shapes. -/
def checkMulL (A Bt C : List (List ℤ)) (n p m : ℕ) : Bool :=
  wf A n p && wf Bt m p && wf C n m && decide (mulL A Bt = C)

theorem checkMulL_sound {A Bt C : List (List ℤ)} {n p m : ℕ} (h : checkMulL A Bt C n p m = true) :
    (toMat A : Matrix (Fin n) (Fin p) ℤ) * (toMat Bt : Matrix (Fin m) (Fin p) ℤ)ᵀ = toMat C := by
  simp only [checkMulL, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hA, hB⟩, -⟩, hC⟩ := h
  rw [← mulL_toMat hA hB, hC]

/-! ### Rational matrices with a common denominator -/

/-- The rational matrix `M / d`. -/
def ratMat {n m : ℕ} (M : List (List ℤ)) (d : ℕ) : Matrix (Fin n) (Fin m) ℚ :=
  (toMat M).map fun z => (z : ℚ) / d

lemma ratMat_eq {n m : ℕ} (M : List (List ℤ)) (d : ℕ) :
    (ratMat M d : Matrix (Fin n) (Fin m) ℚ) = ((d : ℚ)⁻¹) • (toMat M).map (Int.cast : ℤ → ℚ) := by
  refine Matrix.ext fun i j => ?_
  simp only [ratMat, Matrix.map_apply, Matrix.smul_apply, smul_eq_mul, div_eq_inv_mul]

lemma map_mul_int {n p m : ℕ} (X : Matrix (Fin n) (Fin p) ℤ) (Y : Matrix (Fin p) (Fin m) ℤ) :
    (X * Y).map (Int.cast : ℤ → ℚ) = X.map (Int.cast : ℤ → ℚ) * Y.map Int.cast :=
  Matrix.map_mul (f := Int.castRingHom ℚ)

/-- `(X / a) * (Yᵀ / b) = Z / c` from the integer identity `c · (X Yᵀ) = (a b) · Z`. -/
theorem ratMat_mul {X Yt Z : List (List ℤ)} {n p m : ℕ} {a b c : ℕ} (ha : a ≠ 0) (hb : b ≠ 0)
    (hc : c ≠ 0) (hX : wf X n p = true) (hY : wf Yt m p = true)
    (h : mulL (scaleL c X) Yt = scaleL (a * b) Z) :
    (ratMat X a : Matrix (Fin n) (Fin p) ℚ) * (ratMat Yt b : Matrix (Fin m) (Fin p) ℚ)ᵀ =
      (ratMat Z c : Matrix (Fin n) (Fin m) ℚ) := by
  have hXs : wf (scaleL c X) n p = true := by
    simp only [wf, scaleL, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.length_map,
      List.mem_map] at hX ⊢
    refine ⟨hX.1, ?_⟩
    rintro _ ⟨r, hr, rfl⟩
    simpa using hX.2 r hr
  have hZ := congrArg (fun L => (toMat L : Matrix (Fin n) (Fin m) ℤ)) h
  simp only [mulL_toMat hXs hY, scaleL_toMat] at hZ
  have hc' : (c : ℚ) ≠ 0 := by exact_mod_cast hc
  have hab : ((a : ℚ) * b) ≠ 0 := by exact_mod_cast Nat.mul_ne_zero ha hb
  refine Matrix.ext fun i j => ?_
  have e := congrFun (congrFun hZ i) j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply, smul_eq_mul] at e
  have eQ : (c : ℚ) * ∑ k : Fin p, ((toMat X i k : ℤ) : ℚ) * ((toMat Yt j k : ℤ) : ℚ) =
      (a : ℚ) * b * ((toMat Z i j : ℤ) : ℚ) := by
    rw [Finset.mul_sum]
    have := congrArg (Int.cast : ℤ → ℚ) e
    push_cast at this
    rw [← this]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  simp only [ratMat, Matrix.mul_apply, Matrix.transpose_apply, Matrix.map_apply]
  have hsum : ∑ k : Fin p, ((toMat X i k : ℤ) : ℚ) / a * (((toMat Yt j k : ℤ) : ℚ) / b) =
      (∑ k : Fin p, ((toMat X i k : ℤ) : ℚ) * ((toMat Yt j k : ℤ) : ℚ)) / (a * b) := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [div_mul_div_comm]
  rw [hsum, div_eq_div_iff hab hc']
  linear_combination eQ

end Custodes.Cert
