import Custodes.Matrix.IntCert

/-! # Row pivoting for the elimination determinant certificate

A certificate for `det A` with pivoting is `P A = L U`, where `P` is given as the sequence of row swaps
made during elimination. The kernel:

* checks the swap indices are `< n` (`swapsOK`),
* builds the row order `π` from the swaps on lists (`piL`, `O(n²)`),
* checks that the emitted `AtP` is `At` with the rows of `A` permuted by `π` (`permCols`),
* runs the existing row-split elimination check on `AtP`, against the numerator `(-1)^k · dz`, where `k`
  is the number of nontrivial swaps.

`det_of_elimPiv` concludes `det A = dz / dd`. The permutation is a product of `Equiv.swap`s, so it is a
permutation by construction; its sign is `(-1)^k` by `sign_mul` and `sign_swap`, and `det_permute` moves
it across. -/

namespace Custodes.Cert

open Matrix Equiv

/-- Swap positions `i` and `j` of a list. -/
def swapL (i j : ℕ) (l : List ℕ) : List ℕ := (l.set i (l.getD j 0)).set j (l.getD i 0)

/-- The row order after the swaps `sw`, applied in order to `0, …, n-1`. -/
def piL (sw : List (ℕ × ℕ)) (n : ℕ) : List ℕ := sw.foldl (fun acc p => swapL p.1 p.2 acc) (List.range n)

def swapsOK (sw : List (ℕ × ℕ)) (n : ℕ) : Bool := sw.all fun p => decide (p.1 < n) && decide (p.2 < n)

/-- Number of nontrivial swaps. -/
def nSwap (sw : List (ℕ × ℕ)) : ℕ := (sw.filter fun p => p.1 != p.2).length

/-- Columns of `A` (rows of `At`) with their entries reordered by `π`: the rows of `A` permuted. -/
def permCols (π : List ℕ) (At : List (List ℤ)) : List (List ℤ) :=
  At.map fun c => π.map fun k => c.getD k 0

/-- One swap as a permutation of `Fin n` (identity if an index is out of range). -/
def fswap {n : ℕ} (p : ℕ × ℕ) : Perm (Fin n) :=
  if h : p.1 < n ∧ p.2 < n then swap ⟨p.1, h.1⟩ ⟨p.2, h.2⟩ else 1

def permOf (n : ℕ) (sw : List (ℕ × ℕ)) : Perm (Fin n) := (sw.map fswap).prod

lemma swapL_length (i j : ℕ) (l : List ℕ) : (swapL i j l).length = l.length := by
  simp [swapL]

lemma swapL_getD {n : ℕ} (l : List ℕ) (hl : l.length = n) (i j k : Fin n) :
    (swapL i j l).getD k 0 = l.getD (swap i j k) 0 := by
  have hi : (i : ℕ) < l.length := hl ▸ i.isLt
  have hj : (j : ℕ) < l.length := hl ▸ j.isLt
  have hk : (k : ℕ) < l.length := hl ▸ k.isLt
  rw [swap_apply_def]
  simp only [swapL, List.getD_eq_getElem?_getD, List.getElem?_set, List.length_set]
  by_cases hkj : k = j
  · subst hkj
    rcases eq_or_ne k i with h | h <;> simp [h, hk, hi, List.getElem?_eq_getElem hi]
  · have hkj' : (j : ℕ) ≠ k := fun h => hkj (Fin.ext h.symm)
    by_cases hki : k = i
    · subst hki
      simp [hkj', hk, List.getElem?_eq_getElem hj]
    · have hki' : (i : ℕ) ≠ k := fun h => hki (Fin.ext h.symm)
      simp [hkj', hki', hkj, hki]

lemma foldl_getD {n : ℕ} (sw : List (ℕ × ℕ)) (hsw : swapsOK sw n = true) :
    ∀ (acc : List ℕ), acc.length = n → ∀ k : Fin n,
      (sw.foldl (fun acc p => swapL p.1 p.2 acc) acc).getD k 0 = acc.getD (permOf n sw k) 0 := by
  induction sw with
  | nil => intro acc _ k; simp [permOf]
  | cons p sw ih =>
    intro acc hacc k
    simp only [swapsOK, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hsw
    obtain ⟨⟨h1, h2⟩, hrest⟩ := hsw
    rw [List.foldl_cons, ih hrest _ (by rw [swapL_length, hacc]) k]
    have := swapL_getD acc hacc ⟨p.1, h1⟩ ⟨p.2, h2⟩ (permOf n sw k)
    simp only at this
    rw [this]
    simp [permOf, fswap, h1, h2, Perm.mul_apply]

lemma piL_getD {n : ℕ} (sw : List (ℕ × ℕ)) (hsw : swapsOK sw n = true) (k : Fin n) :
    (piL sw n).getD k 0 = (permOf n sw k : ℕ) := by
  rw [piL, foldl_getD sw hsw _ (List.length_range) k, List.getD_eq_getElem _ _ (by simp),
    List.getElem_range]

lemma piL_length {n : ℕ} (sw : List (ℕ × ℕ)) : (piL sw n).length = n := by
  unfold piL
  suffices ∀ acc : List ℕ, (sw.foldl (fun acc p => swapL p.1 p.2 acc) acc).length = acc.length by
    rw [this, List.length_range]
  induction sw with
  | nil => intro; rfl
  | cons p sw ih => intro acc; rw [List.foldl_cons, ih, swapL_length]

lemma sign_permOf {n : ℕ} (sw : List (ℕ × ℕ)) :
    Perm.sign (permOf n sw) = (-1) ^ (sw.filter fun p => decide (p.1 < n ∧ p.2 < n) && p.1 != p.2).length := by
  induction sw with
  | nil => simp [permOf]
  | cons p sw ih =>
    have e : permOf n (p :: sw) = fswap p * permOf n sw := by simp [permOf]
    rw [e, Perm.sign_mul, ih, List.filter_cons]
    by_cases h : p.1 < n ∧ p.2 < n
    · by_cases hne : p.1 = p.2
      · simp [fswap, h, hne]
      · have hne' : (⟨p.1, h.1⟩ : Fin n) ≠ ⟨p.2, h.2⟩ := fun e => hne (Fin.mk.inj_iff.mp e)
        simp [fswap, h, hne, Perm.sign_swap hne', pow_succ, mul_comm]
    · simp [fswap, h]

/-- With all swaps in range, the filter above is `nSwap`. -/
lemma nSwap_eq {n : ℕ} (sw : List (ℕ × ℕ)) (hsw : swapsOK sw n = true) :
    (sw.filter fun p => decide (p.1 < n ∧ p.2 < n) && p.1 != p.2).length = nSwap sw := by
  unfold nSwap
  congr 1
  apply List.filter_congr
  intro p hp
  simp only [swapsOK, List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hsw
  simp [hsw p hp]

lemma toMat_permCols {n : ℕ} (sw : List (ℕ × ℕ)) (hsw : swapsOK sw n = true) (At : List (List ℤ))
    (i j : Fin n) :
    (toMat (permCols (piL sw n) At) : Matrix (Fin n) (Fin n) ℤ) j i =
      (toMat At : Matrix (Fin n) (Fin n) ℤ) j (permOf n sw i) := by
  simp only [toMat, Matrix.of_apply, permCols]
  have hi : (i : ℕ) < (piL sw n).length := by rw [piL_length]; exact i.isLt
  by_cases hj : (j : ℕ) < At.length
  · rw [getD_map_of_lt _ _ [] [] hj, getD_map_of_lt _ _ 0 0 hi, piL_getD sw hsw]
  · have h1 : (At.map fun c => (piL sw n).map fun k => c.getD k 0).getD j [] = [] :=
      List.getD_eq_default _ _ (by simpa using hj)
    have h2 : At.getD j [] = [] := List.getD_eq_default _ _ (by simpa using hj)
    rw [h1, h2]
    simp

def checkDetPiv (n : ℕ) (At AtP : List (List ℤ)) (sw : List (ℕ × ℕ)) : Bool :=
  swapsOK sw n && decide (permCols (piL sw n) At = AtP)

theorem det_of_elimPiv {n : ℕ} {At AtP Mz Uz : List (List ℤ)} {dA : ℕ} {mu nu : List ℕ}
    {sw : List (ℕ × ℕ)} {dz : ℤ} {dd : ℕ}
    (hpiv : checkDetPiv n At AtP sw = true)
    (hrest : checkDetElimRest n AtP Mz Uz dA mu nu ((-1) ^ nSwap sw * dz) dd = true)
    (hrows : RowsOK AtP dA Mz mu nu Uz) :
    ((ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ).det = (dz : ℚ) / dd := by
  simp only [checkDetPiv, Bool.and_eq_true, decide_eq_true_eq] at hpiv
  obtain ⟨hsw, hP⟩ := hpiv
  have hPA := det_of_elimRows hrest hrows
  set A : Matrix (Fin n) (Fin n) ℚ := (ratMat At dA : Matrix (Fin n) (Fin n) ℚ)ᵀ
  have hsub : (ratMat AtP dA : Matrix (Fin n) (Fin n) ℚ)ᵀ = A.submatrix (permOf n sw) id := by
    ext i j
    simp only [A, Matrix.transpose_apply, Matrix.submatrix_apply, id, ratMat, Matrix.map_apply]
    rw [← hP, toMat_permCols sw hsw]
  rw [hsub, det_permute, sign_permOf, nSwap_eq sw hsw] at hPA
  push_cast at hPA
  have hs : ((-1 : ℚ) ^ nSwap sw) ≠ 0 := pow_ne_zero _ (by norm_num)
  have hsq : ((-1 : ℚ) ^ nSwap sw) * (-1) ^ nSwap sw = 1 := by
    rw [← mul_pow]; norm_num
  have := congrArg (fun x => (-1 : ℚ) ^ nSwap sw * x) hPA
  simp only [← mul_assoc, hsq, one_mul] at this
  rw [this, mul_div_assoc', ← mul_assoc, hsq, one_mul]

end Custodes.Cert

/-! ### Row-split permutation check

`checkDetPiv` in one `decide` makes the kernel cache `O(n³)` list steps. Instead: the row order `pi` is
checked once against the swaps (`O(n²)`), and each row of `AtP` in its own declaration. -/

namespace Custodes.Cert

def rowPerm (pi : List ℕ) (c c' : List ℤ) : Bool := decide (pi.map (fun k => c.getD k 0) = c')

inductive PermRows (pi : List ℕ) : List (List ℤ) → List (List ℤ) → Prop
  | nil : PermRows pi [] []
  | cons {c c' cs cs'} : rowPerm pi c c' = true → PermRows pi cs cs' → PermRows pi (c :: cs) (c' :: cs')

theorem permCols_of_rows {pi : List ℕ} {At AtP : List (List ℤ)} (h : PermRows pi At AtP) :
    permCols pi At = AtP := by
  induction h with
  | nil => rfl
  | cons hr _ ih =>
    simp only [rowPerm, decide_eq_true_eq] at hr
    simp only [permCols, List.map_cons] at ih ⊢
    rw [hr, ih]

def checkPiOK (n : ℕ) (sw : List (ℕ × ℕ)) (pi : List ℕ) : Bool := swapsOK sw n && decide (piL sw n = pi)

theorem checkDetPiv_of_rows {n : ℕ} {At AtP : List (List ℤ)} {sw : List (ℕ × ℕ)} {pi : List ℕ}
    (hpi : checkPiOK n sw pi = true) (hrows : PermRows pi At AtP) : checkDetPiv n At AtP sw = true := by
  simp only [checkPiOK, Bool.and_eq_true, decide_eq_true_eq] at hpi
  simp only [checkDetPiv, hpi.1, Bool.true_and, decide_eq_true_eq, hpi.2]
  exact permCols_of_rows hrows

end Custodes.Cert

/-! ### Singularity: a nonzero integer kernel vector -/

namespace Custodes.Cert

open Matrix

def checkKerZ (n : ℕ) (Az : List (List ℤ)) (xz : List ℤ) (dA dx : ℕ) : Bool :=
  (dA != 0 && dx != 0) && wf Az n n && wf [xz] 1 n && xz.any (· != 0) &&
    decide (mulL Az [xz] = colL (List.replicate n 0))

theorem singular_of_intZ {n : ℕ} {Az : List (List ℤ)} {xz : List ℤ} {dA dx : ℕ}
    (h : checkKerZ n Az xz dA dx = true) :
    let A : Matrix (Fin n) (Fin n) ℚ := ratMat Az dA
    let x : Fin n → ℚ := ratVec xz dx
    x ≠ 0 ∧ A *ᵥ x = 0 ∧ A.det = 0 := by
  intro A x
  simp only [checkKerZ, Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hA0, hx0⟩, hwA⟩, hwx⟩, hnz⟩, hmul⟩ := h
  have hmul' : mulL (scaleL 1 Az) [xz] = scaleL ((dA : ℤ) * dx) (colL (List.replicate n 0)) := by
    have e1 : scaleL 1 Az = Az := by simp [scaleL]
    have e2 : scaleL ((dA : ℤ) * dx) (colL (List.replicate n 0)) = colL (List.replicate n 0) := by
      simp [scaleL, colL]
    rw [e1, e2, hmul]
  have hM := ratMat_mul (n := n) (p := n) (m := 1) hA0 hx0 one_ne_zero hwA hwx (by simpa using hmul')
  have hAx : A *ᵥ x = 0 := by
    funext i
    have e := congrFun (congrFun hM i) 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply] at e
    simp only [Matrix.mulVec, dotProduct, A, x, ratVec, Pi.zero_apply]
    convert e using 2
    · simp [ratMat, toMat]
    · simp only [ratMat, toMat, Matrix.map_apply, Matrix.of_apply, colL_getD, Fin.val_zero]
      simp
  have hxne : x ≠ 0 := by
    obtain ⟨z, hz, hz0⟩ := List.any_eq_true.mp hnz
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hz
    have hlen : xz.length = n := by
      simp only [wf, Bool.and_eq_true, beq_iff_eq, List.all_cons, List.all_nil, Bool.and_true,
        List.length_singleton] at hwx
      exact hwx.2
    intro hx
    have := congrFun hx ⟨k, hlen ▸ hk⟩
    simp only [x, ratVec, Pi.zero_apply, List.getD_eq_getElem _ _ hk] at this
    have hdx : (dx : ℚ) ≠ 0 := by exact_mod_cast hx0
    rw [div_eq_zero_iff] at this
    rcases this with h | h
    · exact (bne_iff_ne.mp hz0) (by exact_mod_cast h)
    · exact hdx h
  refine ⟨hxne, hAx, ?_⟩
  by_contra hd
  have hu : IsUnit A := (isUnit_iff_isUnit_det A).mpr (isUnit_iff_ne_zero.mpr hd)
  exact hxne ((mulVec_injective_iff_isUnit).mpr hu (hAx.trans (mulVec_zero A).symm))

end Custodes.Cert
