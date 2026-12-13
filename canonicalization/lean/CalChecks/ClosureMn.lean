import Mathlib

/-!
# The closure `c(J) = J Jᴴ` for a carrier `J ∈ Mₙ(ℂ)`

General `n` (any finite index type), unless a statement names `Fin 2` or `Fin 3`.

* `clo_left`, `clo_right_unitary`, `clo_posSemidef`, `det_clo`, `clo_herm_split` : naturality, gauge, cone, determinant,
  Hermitian split.
* `toMatrix_ad`, `killing_eq_kappa`, `kappa_eq` : Mathlib's Killing form of `gl(n,ℂ)` is
  `2n tr(AB) - 2 trA trB`.
* `e2_readout` : `e₂(X) = (n-1)/(2n) (tr X)² + κ(iX₀, iX₀)/(4n)` for every complex `X`.
* `e2_eq_det_two`, `e2_ne_det_three` : `e₂ = det` at `n = 2`, not at `n = 3`.
* `e2_one`, `e2_polar_one_traceless`, `e2_traceless_neg` : `e₂` is Lorentzian on `Herm(n)`.
* `e2_psd_nonneg`, `clo_future` : every closure lies in the closed future cone of `e₂`.
* `e2_rankOne`, `three_null_not_psd`, `three_timelike_not_psd` : cones.
* `clo_fromBlocks`, `e2_fromBlocks`, `embed_*`, `clo_kronecker`, `kron_one_*` : enlargements.
* `law_bound`, `law_surj`, `law_unit_disk` : the component law reaches exactly the closed unit disk
  when `A ∈ [0,1]`, and all of `ℂ` when only `A + B = 1`.
-/

open Matrix Complex
open scoped Kronecker ComplexOrder

namespace ClosureMn

attribute [local instance] LieRing.ofAssociativeRing LieAlgebra.ofAssociativeAlgebra

variable {n m : Type*} [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m]

/-- The closure. -/
def clo (J : Matrix n n ℂ) : Matrix n n ℂ := J * Jᴴ

/-- Second elementary symmetric polynomial of the eigenvalues. -/
noncomputable def e2 (X : Matrix n n ℂ) : ℂ := ((trace X) ^ 2 - trace (X * X)) / 2

/-! ## Naturality, gauge, cone, determinant -/

theorem clo_left (g J : Matrix n n ℂ) : clo (g * J) = g * clo J * gᴴ := by
  simp [clo, conjTranspose_mul, Matrix.mul_assoc]

theorem clo_right_unitary (J U : Matrix n n ℂ) (hU : U ∈ unitaryGroup n ℂ) :
    clo (J * U) = clo J := by
  have h : U * Uᴴ = 1 := (mem_unitaryGroup_iff).1 hU
  simp only [clo, conjTranspose_mul]
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc U, h, Matrix.one_mul]

theorem clo_posSemidef (J : Matrix n n ℂ) : (clo J).PosSemidef :=
  posSemidef_self_mul_conjTranspose J

theorem det_clo (J : Matrix n n ℂ) : (clo J).det = J.det * star J.det := by
  simp [clo, det_mul, det_conjTranspose]

theorem clo_herm_split (H K : Matrix n n ℂ) (hH : H.IsHermitian) (hK : K.IsHermitian) :
    clo (H + I • K) = H * H + K * K - I • (H * K - K * H) := by
  have e1 : (H + I • K)ᴴ = H - I • K := by
    rw [conjTranspose_add, conjTranspose_smul, hH.eq, hK.eq]
    simp [sub_eq_add_neg, neg_smul]
  rw [clo, e1]
  simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul, smul_sub]
  match_scalars <;> ring_nf <;> simp [I_sq]

/-! ## The Killing form of `gl(n, ℂ)` -/

/-- Matrix of `ad A` in the coordinate basis `E_{ij}` (indices `n × n`). -/
def adMat (A : Matrix n n ℂ) : Matrix (n × n) (n × n) ℂ := A ⊗ₖ 1 - 1 ⊗ₖ Aᵀ

/-- `κ(A,B) = tr(ad_A ad_B)`, computed from the coordinate matrices. -/
def kappa (A B : Matrix n n ℂ) : ℂ := trace (adMat A * adMat B)

/-- Coordinate basis `E_{ij}` of `Matrix n n ℂ`, with coordinates `X ↦ (X i j)`. -/
noncomputable def coordBasis : Module.Basis (n × n) ℂ (Matrix n n ℂ) :=
  Module.Basis.ofEquivFun ((Matrix.ofLinearEquiv ℂ).symm ≪≫ₗ (LinearEquiv.curry ℂ ℂ n n).symm)

theorem coordBasis_repr (X : Matrix n n ℂ) (p : n × n) :
    (coordBasis (n := n)).repr X p = X p.1 p.2 := by
  rw [coordBasis, Module.Basis.ofEquivFun_repr_apply]; rfl

theorem coordBasis_apply (p : n × n) : (coordBasis (n := n)) p = single p.1 p.2 1 := by
  rw [coordBasis, Module.Basis.coe_ofEquivFun]
  ext i j
  by_cases h : i = p.1 <;> by_cases h' : j = p.2 <;>
    simp [LinearEquiv.curry, single, Pi.single_apply, h, h'] <;> aesop

/-- `adMat A` is the matrix of Mathlib's `ad A` in the coordinate basis. -/
theorem toMatrix_ad (A : Matrix n n ℂ) :
    LinearMap.toMatrix coordBasis coordBasis (LieAlgebra.ad ℂ (Matrix n n ℂ) A) = adMat A := by
  ext ⟨i1, i2⟩ ⟨j1, j2⟩
  rw [LinearMap.toMatrix_apply, coordBasis_apply, coordBasis_repr]
  simp only [LieAlgebra.ad_apply, Ring.lie_def, adMat, Matrix.sub_apply, kroneckerMap_apply,
    one_apply, transpose_apply]
  simp [Matrix.mul_apply, single, ite_and]
  by_cases h1 : i1 = j1 <;> by_cases h2 : i2 = j2 <;> simp [h1, h2, eq_comm]

/-- Mathlib's Killing form of `gl(n,ℂ)` equals `kappa`. -/
theorem killing_eq_kappa (A B : Matrix n n ℂ) :
    killingForm ℂ (Matrix n n ℂ) A B = kappa A B := by
  rw [killingForm_apply_apply, LinearMap.trace_eq_matrix_trace ℂ (coordBasis (n := n)),
    LinearMap.toMatrix_comp (coordBasis (n := n)) (coordBasis (n := n)) (coordBasis (n := n)),
    toMatrix_ad, toMatrix_ad]
  rfl

theorem kappa_eq (A B : Matrix n n ℂ) :
    kappa A B = 2 * (Fintype.card n : ℂ) * trace (A * B) - 2 * trace A * trace B := by
  simp only [kappa, adMat, Matrix.sub_mul, Matrix.mul_sub, ← mul_kronecker_mul, Matrix.one_mul,
    Matrix.mul_one, trace_sub, trace_kronecker, trace_one, trace_transpose, ← transpose_mul]
  rw [trace_mul_comm B A]
  ring

/-! ## The readout relation for `e₂`, every `n` -/

/-- Traceless part. -/
noncomputable def tl (X : Matrix n n ℂ) : Matrix n n ℂ := X - (trace X / Fintype.card n) • 1

theorem trace_tl [Nonempty n] (X : Matrix n n ℂ) : trace (tl X) = 0 := by
  have : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp [tl, trace_sub, trace_smul, trace_one, this]

theorem e2_readout [Nonempty n] (X : Matrix n n ℂ) :
    e2 X = ((Fintype.card n : ℂ) - 1) / (2 * Fintype.card n) * (trace X) ^ 2
      + kappa (I • tl X) (I • tl X) / (4 * Fintype.card n) := by
  have hn : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [kappa_eq]
  simp only [trace_smul, trace_tl, smul_eq_mul, mul_zero, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    I_mul_I]
  simp only [e2, tl, Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
    Matrix.mul_one, smul_smul, trace_sub, trace_smul, trace_one, smul_eq_mul]
  field_simp
  ring

theorem e2_eq_det_two (X : Matrix (Fin 2) (Fin 2) ℂ) : e2 X = X.det := by
  simp [e2, det_fin_two, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two]
  ring

theorem e2_ne_det_three :
    e2 ((2 : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)) = 12 ∧ ((2 : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)).det = 8 := by
  constructor
  · simp [e2, trace_smul, trace_one, smul_smul]; norm_num
  · simp [det_smul]; norm_num

/-! ## `e₂` is Lorentzian on `Herm(n)`: `+` on the identity, `-` on the traceless Hermitian part -/

theorem e2_one : e2 (1 : Matrix n n ℂ) =
    (Fintype.card n : ℂ) * ((Fintype.card n : ℂ) - 1) / 2 := by
  simp [e2, trace_one]; ring

/-- The polarization `B(X,Y) = (trX trY - tr XY)/2` pairs the identity with a traceless matrix to `0`. -/
theorem e2_polar_one_traceless (Y : Matrix n n ℂ) (hY : trace Y = 0) :
    (trace (1 : Matrix n n ℂ) * trace Y - trace (1 * Y)) / 2 = 0 := by
  simp [hY]

theorem e2_traceless_neg (Y : Matrix n n ℂ) (hY : Y.IsHermitian) (h0 : trace Y = 0) (hne : Y ≠ 0) :
    (e2 Y).re < 0 ∧ (e2 Y).im = 0 := by
  have hsq : trace (Y * Y) = ∑ i, ∑ j, ((Complex.normSq (Y i j) : ℝ) : ℂ) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hY.apply j i]
    show Y i j * (starRingEnd ℂ) (Y i j) = _
    rw [Complex.mul_conj]
  have hpos : 0 < ∑ i, ∑ j, Complex.normSq (Y i j) := by
    obtain ⟨i, j, hij⟩ : ∃ i j, Y i j ≠ 0 := by
      by_contra h; push Not at h; exact hne (Matrix.ext h)
    refine lt_of_lt_of_le (Complex.normSq_pos.2 hij) ?_
    calc Complex.normSq (Y i j) ≤ ∑ j', Complex.normSq (Y i j') :=
          Finset.single_le_sum (f := fun j' => Complex.normSq (Y i j')) (fun _ _ => Complex.normSq_nonneg _)
            (Finset.mem_univ j)
      _ ≤ ∑ i', ∑ j', Complex.normSq (Y i' j') :=
          Finset.single_le_sum (f := fun i' => ∑ j', Complex.normSq (Y i' j'))
            (fun _ _ => Finset.sum_nonneg fun _ _ => Complex.normSq_nonneg _) (Finset.mem_univ i)
  have hc : trace (Y * Y) = ((∑ i, ∑ j, Complex.normSq (Y i j) : ℝ) : ℂ) := by
    rw [hsq]; push_cast; rfl
  simp only [e2, h0, hc]
  constructor
  · simp; linarith
  · simp

/-! ## Cones -/

theorem e2_rankOne (v : n → ℂ) : e2 (vecMulVec v (star v)) = 0 := by
  have hsq : vecMulVec v (star v) * vecMulVec v (star v) = (star v ⬝ᵥ v) • vecMulVec v (star v) := by
    ext i j
    simp [Matrix.mul_apply, vecMulVec_apply, dotProduct, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  have htr : trace (vecMulVec v (star v)) = star v ⬝ᵥ v := by
    simp [trace, vecMulVec_apply, dotProduct, mul_comm]
  simp [e2, hsq, trace_smul, htr, sq]

theorem trace_sq_eigen (X : Matrix n n ℂ) (hX : X.IsHermitian) :
    trace (X * X) = ∑ i, ((hX.eigenvalues i : ℝ) : ℂ) ^ 2 := by
  set U := hX.eigenvectorUnitary
  set D : Matrix n n ℂ := diagonal (RCLike.ofReal ∘ hX.eigenvalues)
  have hs : X = (U : Matrix n n ℂ) * D * star (U : Matrix n n ℂ) := by
    conv_lhs => rw [hX.spectral_theorem]
    rfl
  have hu : star (U : Matrix n n ℂ) * (U : Matrix n n ℂ) = 1 := Unitary.coe_star_mul_self U
  have : X * X = (U : Matrix n n ℂ) * (D * D) * star (U : Matrix n n ℂ) := by
    rw [hs]
    calc (U : Matrix n n ℂ) * D * star (U : Matrix n n ℂ) * ((U : Matrix n n ℂ) * D * star (U : Matrix n n ℂ))
        = (U : Matrix n n ℂ) * D * (star (U : Matrix n n ℂ) * (U : Matrix n n ℂ)) * D * star (U : Matrix n n ℂ) := by
          simp only [Matrix.mul_assoc]
      _ = _ := by rw [hu]; simp only [Matrix.mul_one, Matrix.mul_assoc]
  rw [this, trace_mul_comm, ← Matrix.mul_assoc, hu, Matrix.one_mul]
  simp [D, trace, diagonal_mul_diagonal, sq]

theorem e2_psd_nonneg (X : Matrix n n ℂ) (hX : X.PosSemidef) :
    0 ≤ (e2 X).re ∧ (e2 X).im = 0 := by
  have hH := hX.isHermitian
  set l := hH.eigenvalues
  have hl : ∀ i, 0 ≤ l i := hX.eigenvalues_nonneg
  have key : e2 X = (((∑ i, l i) ^ 2 - ∑ i, l i ^ 2) / 2 : ℝ) := by
    rw [e2, hH.trace_eq_sum_eigenvalues, trace_sq_eigen X hH]; push_cast; rfl
  have hineq : ∑ i, l i ^ 2 ≤ (∑ i, l i) ^ 2 := by
    rw [sq, Finset.sum_mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [sq]
    exact Finset.single_le_sum (f := fun j => l i * l j) (fun j _ => mul_nonneg (hl i) (hl j))
      (Finset.mem_univ i)
  rw [key, Complex.ofReal_re, Complex.ofReal_im]
  exact ⟨by linarith, rfl⟩

/-- Every closure is in the closed future cone of `e₂`: `e₂(J Jᴴ) ≥ 0` and `tr(J Jᴴ) ≥ 0`. -/
theorem clo_future (J : Matrix n n ℂ) :
    0 ≤ (e2 (clo J)).re ∧ (e2 (clo J)).im = 0 ∧ 0 ≤ trace (clo J) :=
  ⟨(e2_psd_nonneg _ (clo_posSemidef J)).1, (e2_psd_nonneg _ (clo_posSemidef J)).2,
    (clo_posSemidef J).trace_nonneg⟩

private lemma not_psd_of (N : Matrix (Fin 3) (Fin 3) ℂ) (h : N 2 2 = -(1 / 10 : ℂ) ∨ N 2 2 = -1) :
    ¬ N.PosSemidef := by
  intro hN
  have := hN.diag_nonneg (i := 2)
  rcases h with h | h <;> rw [h] at this <;> norm_num [Complex.le_def] at this

theorem three_null_not_psd :
    let N : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![2, 2, -1]
    e2 N = 0 ∧ trace N = 3 ∧ ¬ N.PosSemidef := by
  intro N
  refine ⟨?_, ?_, not_psd_of N (Or.inr (by simp [N]))⟩
  · simp [N, e2, trace, diagonal_mul_diagonal, Fin.sum_univ_three]; norm_num
  · simp [N, trace, Fin.sum_univ_three]; norm_num

theorem three_timelike_not_psd :
    let T : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![1, 1, -(1 / 10)]
    e2 T = 4 / 5 ∧ trace T = 19 / 10 ∧ ¬ T.PosSemidef := by
  intro T
  refine ⟨?_, ?_, not_psd_of T (Or.inl (by simp [T]))⟩
  · simp [T, e2, trace, diagonal_mul_diagonal, Fin.sum_univ_three]; norm_num
  · simp [T, trace, Fin.sum_univ_three]; norm_num

/-! ## Enlargements: direct sums and tensor products -/

theorem clo_fromBlocks (J : Matrix n n ℂ) (K : Matrix m m ℂ) :
    clo (fromBlocks J 0 0 K) = fromBlocks (clo J) 0 0 (clo K) := by
  simp [clo, fromBlocks_conjTranspose, fromBlocks_multiply]

theorem e2_fromBlocks (X : Matrix n n ℂ) (Y : Matrix m m ℂ) :
    e2 (fromBlocks X 0 0 Y) = e2 X + e2 Y + trace X * trace Y := by
  simp [e2, fromBlocks_multiply, trace, Fintype.sum_sum_type]
  ring

theorem det_fromBlocks_diag (X : Matrix n n ℂ) (Y : Matrix m m ℂ) :
    (fromBlocks X 0 0 Y).det = X.det * Y.det :=
  det_fromBlocks_zero₂₁ X 0 Y

/-- The embedding `J ↦ J ⊕ 0` keeps trace and `e₂` of the closure ... -/
theorem embed_trace_e2 (J : Matrix n n ℂ) :
    trace (clo (fromBlocks J 0 0 (0 : Matrix m m ℂ))) = trace (clo J) ∧
    e2 (clo (fromBlocks J 0 0 (0 : Matrix m m ℂ))) = e2 (clo J) := by
  rw [clo_fromBlocks]
  refine ⟨by simp [trace, Fintype.sum_sum_type, clo], by rw [e2_fromBlocks]; simp [e2, clo]⟩

/-- ... but sends the determinant to `0` and is not unital. -/
theorem embed_det_nonunital [Nonempty m] (J : Matrix n n ℂ) :
    (clo (fromBlocks J 0 0 (0 : Matrix m m ℂ))).det = 0 ∧
    fromBlocks (1 : Matrix n n ℂ) 0 0 (0 : Matrix m m ℂ) ≠ 1 := by
  refine ⟨?_, ?_⟩
  · rw [clo_fromBlocks, det_fromBlocks_diag]; simp [clo, det_zero]
  · intro h
    obtain ⟨k⟩ := ‹Nonempty m›
    have := congrFun (congrFun h (Sum.inr k)) (Sum.inr k)
    simp at this

theorem clo_kronecker (J : Matrix n n ℂ) (K : Matrix m m ℂ) :
    clo (J ⊗ₖ K) = clo J ⊗ₖ clo K := by
  simp [clo, conjTranspose_kronecker, mul_kronecker_mul]

/-- A Kronecker product is a product carrier: its entries factor across the `n | m` split. -/
theorem kronecker_entries (J : Matrix n n ℂ) (K : Matrix m m ℂ) (p q : n × m) :
    (J ⊗ₖ K) p q = J p.1 q.1 * K p.2 q.2 := rfl

/-- The unital embedding `J ↦ J ⊗ 1ₘ` scales the trace by `m` and raises det to the power `m`. -/
theorem kron_one_trace_det (J : Matrix n n ℂ) :
    trace (clo (J ⊗ₖ (1 : Matrix m m ℂ))) = Fintype.card m * trace (clo J) ∧
    (clo (J ⊗ₖ (1 : Matrix m m ℂ))).det = (clo J).det ^ Fintype.card m := by
  rw [clo_kronecker]
  have h1 : clo (1 : Matrix m m ℂ) = 1 := by simp [clo]
  rw [h1]
  refine ⟨by rw [trace_kronecker, trace_one]; ring, by rw [det_kronecker]; simp⟩


/-! ## Closing the gaps of the poster audit -/

/-- `e₂` of a Hermitian matrix in terms of its eigenvalues. -/
theorem e2_eigen (X : Matrix n n ℂ) (hH : X.IsHermitian) :
    e2 X = (((∑ i, hH.eigenvalues i) ^ 2 - ∑ i, hH.eigenvalues i ^ 2) / 2 : ℝ) := by
  rw [e2, hH.trace_eq_sum_eigenvalues, trace_sq_eigen X hH]; push_cast; rfl

/-- At `n = 2` the closed future cone of `e₂` is exactly `Herm₊(2)`. -/
theorem two_cone_eq (X : Matrix (Fin 2) (Fin 2) ℂ) (hH : X.IsHermitian)
    (he : 0 ≤ (e2 X).re) (ht : 0 ≤ (trace X).re) : X.PosSemidef := by
  rw [hH.posSemidef_iff_eigenvalues_nonneg]
  have h1 := e2_eigen X hH
  have h2 := hH.trace_eq_sum_eigenvalues
  set a := hH.eigenvalues 0
  set b := hH.eigenvalues 1
  have hab : 0 ≤ a * b := by
    rw [h1, Complex.ofReal_re] at he; simp only [Fin.sum_univ_two] at he; nlinarith
  have hs : 0 ≤ a + b := by
    rw [h2] at ht; simpa [Fin.sum_univ_two] using ht
  have ha : 0 ≤ a := by nlinarith
  have hb : 0 ≤ b := by nlinarith
  intro i; fin_cases i
  · exact ha
  · exact hb

/-- For every `n = 3 + k`: a future-pointing null matrix that is not semidefinite, so
`Herm₊(n)` is a proper subcone of the future cone of `e₂`. -/
theorem null_not_psd_general (k : Type*) [Fintype k] [DecidableEq k] :
    let N : Matrix (Fin 3 ⊕ k) (Fin 3 ⊕ k) ℂ := fromBlocks (diagonal ![2, 2, -1]) 0 0 0
    e2 N = 0 ∧ trace N = 3 ∧ ¬ N.PosSemidef := by
  intro N
  refine ⟨?_, ?_, ?_⟩
  · simp only [N]; rw [e2_fromBlocks]
    simp [e2, trace, diagonal_mul_diagonal, Fin.sum_univ_three]; norm_num
  · simp [N, trace, Fintype.sum_sum_type, Fin.sum_univ_three]; norm_num
  · intro hN
    have := hN.diag_nonneg (i := Sum.inl 2)
    simp [N] at this
    norm_num [Complex.le_def] at this

/-- `SL(3,ℂ)` congruence is not an `e₂`-isometry: `g = diag(2, 1/2, 1)`, `det g = 1`,
sends the null future `diag(2,2,-1)` to `e₂ = -9/2`. `Herm₊` itself stays invariant (`clo_left`). -/
theorem three_sl_not_isometry :
    let g : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![2, 1 / 2, 1]
    let N : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![2, 2, -1]
    g.det = 1 ∧ e2 N = 0 ∧ e2 (g * N * gᴴ) = -9 / 2 := by
  intro g N
  refine ⟨?_, ?_, ?_⟩
  · norm_num [g, det_diagonal, Fin.prod_univ_three]
  · simp [N, e2, trace, diagonal_mul_diagonal, Fin.sum_univ_three]; norm_num
  · simp [g, N, e2, trace, diagonal_conjTranspose, diagonal_mul_diagonal, Fin.sum_univ_three, map_ofNat]
    norm_num

/-- `e₂` splits along `Herm(n) = ℝ·1 ⊕ Herm₀(n)`: with `e2_one` (positive for `n ≥ 2`) and
`e2_traceless_neg` this is the signature `(1, n² - 1)`. -/
theorem e2_split (a : ℂ) (Y : Matrix n n ℂ) (hY : trace Y = 0) :
    e2 (a • 1 + Y) = a ^ 2 * e2 (1 : Matrix n n ℂ) + e2 Y := by
  simp [e2, trace_add, trace_smul, trace_one, hY, Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul,
    Matrix.mul_smul, smul_smul]
  ring

/-- `J ↦ J ⊕ 0` is a `*`-homomorphism `Mₙ(ℂ) → M_{n+k}(ℂ)`. -/
theorem embed_star_hom (J K : Matrix n n ℂ) (c : ℂ) :
    fromBlocks (J * K) 0 0 (0 : Matrix m m ℂ) =
      fromBlocks J 0 0 (0 : Matrix m m ℂ) * fromBlocks K 0 0 (0 : Matrix m m ℂ) ∧
    fromBlocks (J + K) 0 0 (0 : Matrix m m ℂ) =
      fromBlocks J 0 0 (0 : Matrix m m ℂ) + fromBlocks K 0 0 (0 : Matrix m m ℂ) ∧
    fromBlocks (c • J) 0 0 (0 : Matrix m m ℂ) = c • fromBlocks J 0 0 (0 : Matrix m m ℂ) ∧
    fromBlocks Jᴴ 0 0 (0 : Matrix m m ℂ) = (fromBlocks J 0 0 (0 : Matrix m m ℂ))ᴴ := by
  refine ⟨by simp [fromBlocks_multiply], by simp [fromBlocks_add], by simp [fromBlocks_smul],
    by simp [fromBlocks_conjTranspose]⟩

/-! ## The component law `Z = A e^{-H/τ} + B e^{iS/ħ}`, `A + B = 1`

Write `r = e^{-H/τ} ∈ (0,1]` (for `H ≥ 0`) and `w = e^{iS/ħ}`, `‖w‖ = 1`. -/

theorem law_bound (A r : ℝ) (w : ℂ) (hA0 : 0 ≤ A) (hA1 : A ≤ 1) (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hw : ‖w‖ = 1) : ‖(A : ℂ) * r + (1 - A) * w‖ ≤ 1 := by
  calc ‖(A : ℂ) * r + (1 - A) * w‖ ≤ ‖(A : ℂ) * r‖ + ‖((1 : ℂ) - A) * w‖ := norm_add_le _ _
    _ = A * r + (1 - A) := by
        rw [norm_mul, norm_mul, hw]
        have : ((1 : ℂ) - A) = ((1 - A : ℝ) : ℂ) := by push_cast; ring
        rw [this, Complex.norm_real, Complex.norm_real, Complex.norm_real, Real.norm_of_nonneg hA0,
          Real.norm_of_nonneg hr0, Real.norm_of_nonneg (by linarith)]
        ring
    _ ≤ 1 := by nlinarith

/-- If `‖z - A r‖ = |1 - A|` and `A ≠ 1`, a phase `S` completes the law. -/
theorem law_of_norm (z : ℂ) (A r : ℝ) (hA : A ≠ 1)
    (h : Complex.normSq (z - (A : ℂ) * r) = (1 - A) ^ 2) :
    ∃ S : ℝ, (A : ℂ) * r + (1 - A) * exp (S * I) = z := by
  have h1 : ((1 : ℂ) - A) ≠ 0 := by
    intro h0; apply hA; exact_mod_cast (sub_eq_zero.1 h0).symm
  set w := (z - (A : ℂ) * r) / (1 - A) with hw
  have hn : ‖w‖ = 1 := by
    have : Complex.normSq w = 1 := by
      rw [hw, Complex.normSq_div, h]
      have : Complex.normSq ((1 : ℂ) - A) = (1 - A) ^ 2 := by
        rw [show ((1 : ℂ) - A) = ((1 - A : ℝ) : ℂ) by push_cast; ring, Complex.normSq_ofReal]; ring
      rw [this]; field_simp [show (1 - A) ≠ 0 from sub_ne_zero.2 (Ne.symm hA)]
    rw [Complex.normSq_eq_norm_sq] at this
    nlinarith [norm_nonneg w]
  refine ⟨arg w, ?_⟩
  have he : exp (arg w * I) = w := by
    have := Complex.norm_mul_exp_arg_mul_I w; rw [hn] at this; simpa using this
  rw [he, hw]; field_simp; ring

/-- The closed unit disk is reached with `H = 0` (`r = 1`) and `A ∈ [0,1]`:
`A = (1 - |z|²) / (2 (1 - Re z))`. -/
theorem law_unit_disk (z : ℂ) (hz : ‖z‖ ≤ 1) :
    ∃ A S : ℝ, 0 ≤ A ∧ A ≤ 1 ∧ (A : ℂ) * (1 : ℝ) + (1 - A) * exp (S * I) = z := by
  by_cases h1 : z = 1
  · exact ⟨1, 0, by norm_num, le_rfl, by simp [h1]⟩
  have hns : Complex.normSq z ≤ 1 := by
    rw [Complex.normSq_eq_norm_sq]; nlinarith [norm_nonneg z]
  have hre : z.re < 1 := by
    have hle : z.re ≤ 1 := le_trans (Complex.re_le_norm z) hz
    rcases lt_or_eq_of_le hle with h | h
    · exact h
    · exfalso; apply h1
      have : z.im ^ 2 ≤ 0 := by
        have := hns; rw [Complex.normSq_apply] at this; nlinarith
      have him : z.im = 0 := by nlinarith [sq_nonneg z.im]
      exact Complex.ext (by simp [h]) (by simp [him])
  have hd : 0 < 1 - z.re := by linarith
  set A : ℝ := (1 - Complex.normSq z) / (2 * (1 - z.re)) with hA
  have hA0 : 0 ≤ A := div_nonneg (by linarith) (by linarith)
  have hA1 : A ≤ 1 := by
    rw [hA, div_le_one (by linarith)]
    have : 0 ≤ Complex.normSq (z - 1) := Complex.normSq_nonneg _
    rw [Complex.normSq_apply] at this ⊢; simp at this; nlinarith
  have hA1' : A ≠ 1 := by
    intro hA1e
    have : Complex.normSq (z - 1) = 0 := by
      have e : 1 - Complex.normSq z = 2 * (1 - z.re) := by
        rw [hA] at hA1e; field_simp at hA1e; linarith
      rw [Complex.normSq_apply] at e ⊢; simp; nlinarith
    exact h1 (sub_eq_zero.1 (Complex.normSq_eq_zero.1 this))
  obtain ⟨S, hS⟩ := law_of_norm z A 1 hA1' (by
    have key : A * (2 * (1 - z.re)) = 1 - Complex.normSq z := by
      rw [hA]; field_simp
    rw [Complex.normSq_apply] at key ⊢; simp; nlinarith)
  exact ⟨A, S, hA0, hA1, hS⟩

/-- With only `A + B = 1` (`A` any real), every `z ∈ ℂ` is reached, with `r ∈ (0,1]`. -/
theorem law_surj (z : ℂ) :
    ∃ A r S : ℝ, 0 < r ∧ r ≤ 1 ∧ (A : ℂ) * r + (1 - A) * exp (S * I) = z := by
  by_cases h1 : z = 1
  · exact ⟨1, 1, 0, one_pos, le_rfl, by simp [h1]⟩
  by_cases hre : z.re = 1
  · -- the line Re z = 1 needs r < 1; take r = 1/2, A = -t with (3/4) t² + t = (Im z)²
    set y := z.im
    set t : ℝ := (Real.sqrt (1 + 3 * y ^ 2) - 1) * (2 / 3) with ht
    have hs : Real.sqrt (1 + 3 * y ^ 2) ^ 2 = 1 + 3 * y ^ 2 := Real.sq_sqrt (by positivity)
    have hs1 : 1 ≤ Real.sqrt (1 + 3 * y ^ 2) := by
      have := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 1 + 3 * y ^ 2 by nlinarith [sq_nonneg y])
      rwa [Real.sqrt_one] at this
    have ht0 : 0 ≤ t := by rw [ht]; nlinarith
    obtain ⟨S, hS⟩ := law_of_norm z (-t) (1 / 2) (by linarith) (by
      rw [Complex.normSq_apply]; simp [hre]
      rw [ht]; nlinarith [hs])
    exact ⟨-t, 1 / 2, S, by norm_num, by norm_num, hS⟩
  · set A : ℝ := (1 - Complex.normSq z) / (2 * (1 - z.re)) with hA
    have hd : 1 - z.re ≠ 0 := sub_ne_zero.2 (Ne.symm hre)
    have key : A * (2 * (1 - z.re)) = 1 - Complex.normSq z := by rw [hA]; field_simp
    have hA1 : A ≠ 1 := by
      intro hA1e
      rw [hA1e, Complex.normSq_apply] at key
      have : (z.re - 1) ^ 2 + z.im ^ 2 = 0 := by nlinarith
      have hr : z.re = 1 := by nlinarith [sq_nonneg (z.re - 1), sq_nonneg z.im]
      exact hre hr
    obtain ⟨S, hS⟩ := law_of_norm z A 1 hA1 (by
      rw [Complex.normSq_apply] at key ⊢; simp; nlinarith)
    exact ⟨A, 1, S, one_pos, le_rfl, hS⟩

#print axioms clo_left
#print axioms clo_right_unitary
#print axioms clo_posSemidef
#print axioms det_clo
#print axioms clo_herm_split
#print axioms coordBasis_repr
#print axioms coordBasis_apply
#print axioms toMatrix_ad
#print axioms killing_eq_kappa
#print axioms kappa_eq
#print axioms trace_tl
#print axioms e2_readout
#print axioms e2_eq_det_two
#print axioms e2_ne_det_three
#print axioms e2_one
#print axioms e2_polar_one_traceless
#print axioms e2_traceless_neg
#print axioms e2_rankOne
#print axioms trace_sq_eigen
#print axioms e2_psd_nonneg
#print axioms clo_future
#print axioms three_null_not_psd
#print axioms three_timelike_not_psd
#print axioms clo_fromBlocks
#print axioms e2_fromBlocks
#print axioms det_fromBlocks_diag
#print axioms embed_trace_e2
#print axioms embed_det_nonunital
#print axioms clo_kronecker
#print axioms kronecker_entries
#print axioms kron_one_trace_det
#print axioms law_bound
#print axioms law_of_norm
#print axioms law_unit_disk
#print axioms law_surj
#print axioms e2_eigen
#print axioms two_cone_eq
#print axioms null_not_psd_general
#print axioms three_sl_not_isometry
#print axioms e2_split
#print axioms embed_star_hom
end ClosureMn
