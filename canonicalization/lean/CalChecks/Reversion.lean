/-
The reversion lemma: when reversion is positive, and what goes wrong in Cl(1,2).

Everything is stated in the real algebra; no inner-product space is used.

1. Any quadratic form. For vectors v₁,…,v_k, `(v₁⋯v_k) · rev(v₁⋯v_k) = Q v₁ ⋯ Q v_k`.
   Orthogonality is not needed.
2. Any quadratic form. Suppose a real-algebra map `φ : Cl(Q) → Mₙ(ℂ)` turns reversion into
   conjugate transpose. Then `Q v ≥ 0` for every `v`. In particular no such map exists when `Q`
   takes a negative value.
3. Cl(3,0). `cliffordToM2` turns reversion into conjugate transpose, so
   `Re tr φ(x · rev x) ≥ 0`, with equality only at `φ x = 0`.
4. Cl(1,2), with generators `σ₁, iσ₂, iσ₃` and signature `diag(1,-1,-1)`:
   * reversion is `X ↦ σ₁ X† σ₁`;
   * `e₂ · rev e₂ = -1`;
   * no real-algebra map `Cl(1,2) → Mₙ(ℂ)` turns reversion into conjugate transpose;
   * `B_t = cosh t + sinh t · e₃e₁` satisfies `B_t · rev B_t = 1` for every real `t`. Its image
     has `(0,0)` entry `cosh t`, so the group `{B : B rev B = 1}` that leaves the closure
     `J ↦ J rev J` unchanged is not bounded.
5. Any quadratic form. If `B rev B = 1`, then `(J B) rev (J B) = J rev J`.
6. PhysLean. The Cl(1,2) generators and its reversion, written with PhysLean's
   `PauliMatrix.pauliMatrix`, and the PhysLean Pauli matrices are self-adjoint, as part 2
   requires for the Cl(3,0) generators.
-/
import Mathlib
import CalChecks.Extras
import Physlib.Relativity.PauliMatrices.Basic

open Matrix Complex
open scoped ComplexOrder

namespace CalChecks

noncomputable section

/-! ## 1. Blade norms under reversion (any quadratic form) -/

section General

variable {M : Type*} [AddCommGroup M] [Module ℝ M] (Q : QuadraticForm ℝ M)

theorem ι_mul_reverse_ι (v : M) :
    CliffordAlgebra.ι Q v * CliffordAlgebra.reverse (CliffordAlgebra.ι Q v)
      = algebraMap ℝ (CliffordAlgebra Q) (Q v) := by
  rw [CliffordAlgebra.reverse_ι, CliffordAlgebra.ι_sq_scalar]

/-- `(v₁⋯v_k) · rev(v₁⋯v_k) = ∏ Q vᵢ`, for any vectors. -/
theorem blade_mul_reverse (l : List M) :
    (l.map (CliffordAlgebra.ι Q)).prod * CliffordAlgebra.reverse (l.map (CliffordAlgebra.ι Q)).prod
      = algebraMap ℝ (CliffordAlgebra Q) (l.map Q).prod := by
  induction l with
  | nil => simp
  | cons v l ih =>
    simp only [List.map_cons, List.prod_cons, CliffordAlgebra.reverse.map_mul,
      CliffordAlgebra.reverse_ι]
    calc CliffordAlgebra.ι Q v * (l.map (CliffordAlgebra.ι Q)).prod *
          (CliffordAlgebra.reverse (l.map (CliffordAlgebra.ι Q)).prod * CliffordAlgebra.ι Q v)
        = CliffordAlgebra.ι Q v * ((l.map (CliffordAlgebra.ι Q)).prod *
          CliffordAlgebra.reverse (l.map (CliffordAlgebra.ι Q)).prod) * CliffordAlgebra.ι Q v := by
          simp only [mul_assoc]
      _ = algebraMap ℝ _ (l.map Q).prod * (CliffordAlgebra.ι Q v * CliffordAlgebra.ι Q v) := by
          rw [ih, ← Algebra.commutes, mul_assoc]
      _ = algebraMap ℝ _ (Q v * (l.map Q).prod) := by
          rw [CliffordAlgebra.ι_sq_scalar, ← map_mul, mul_comm]

/-- The closure `J ↦ J · rev J` does not change under `J ↦ J B` when `B · rev B = 1`. -/
theorem closure_invariant (J B : CliffordAlgebra Q)
    (hB : B * CliffordAlgebra.reverse B = 1) :
    (J * B) * CliffordAlgebra.reverse (J * B) = J * CliffordAlgebra.reverse J := by
  rw [CliffordAlgebra.reverse.map_mul]
  calc J * B * (CliffordAlgebra.reverse B * CliffordAlgebra.reverse J)
      = J * (B * CliffordAlgebra.reverse B) * CliffordAlgebra.reverse J := by
        simp only [mul_assoc]
    _ = J * CliffordAlgebra.reverse J := by rw [hB, mul_one]

/-! ## 2. Turning reversion into conjugate transpose forces `Q ≥ 0` -/

/-- If a real-algebra map `φ : Cl(Q) → Mₙ(ℂ)` turns reversion into conjugate transpose, then
`Q v ≥ 0` for every `v`. Reason: `H = φ v` is fixed by conjugate transpose and `H² = Q v`, so
`n · Q v = tr(H Hᴴ) ≥ 0`. -/
theorem nonneg_of_reverse_eq_conjTranspose {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]
    (φ : CliffordAlgebra Q →ₐ[ℝ] Matrix n n ℂ)
    (hφ : ∀ x, φ (CliffordAlgebra.reverse x) = (φ x)ᴴ) (v : M) : 0 ≤ Q v := by
  set H := φ (CliffordAlgebra.ι Q v) with hH
  have hherm : Hᴴ = H := by
    rw [hH, ← hφ, CliffordAlgebra.reverse_ι]
  have hsq : H * Hᴴ = algebraMap ℝ (Matrix n n ℂ) (Q v) := by
    rw [hherm, hH, ← map_mul, CliffordAlgebra.ι_sq_scalar, AlgHom.commutes]
  have hpsd : 0 ≤ (H * Hᴴ).trace := (Matrix.posSemidef_self_mul_conjTranspose H).trace_nonneg
  rw [hsq, Matrix.algebraMap_eq_diagonal, Matrix.trace_diagonal] at hpsd
  simp only [Pi.algebraMap_apply, Finset.sum_const, Finset.card_univ] at hpsd
  have hc : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
  have h2 : (0 : ℂ) ≤ ((Fintype.card n * Q v : ℝ) : ℂ) := by
    convert hpsd using 1
    simp [Algebra.algebraMap_eq_smul_one, nsmul_eq_mul]
  rw [Complex.zero_le_real] at h2
  by_contra hneg
  rw [not_le] at hneg
  nlinarith [mul_neg_of_pos_of_neg hc hneg]

end General

/-! ## 3. Cl(3,0): reversion is conjugate transpose, hence positive -/

theorem rev_algebraMap_conjTranspose (r : ℝ) : (algebraMap ℝ M2 r)ᴴ = algebraMap ℝ M2 r := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.algebraMap_matrix_apply, conjTranspose_apply]

theorem rev_dotσ_hermitian (v : Fin 3 → ℝ) : (dotσ v)ᴴ = dotσ v := by
  rw [dotσ_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [conjTranspose_apply] <;> ring

theorem cl30_reverse (q : CliffordAlgebra Q3) :
    cliffordToM2 (CliffordAlgebra.reverse q) = (cliffordToM2 q)ᴴ := by
  induction q using CliffordAlgebra.induction with
  | algebraMap r =>
    simp only [CliffordAlgebra.reverse.commutes, AlgHom.commutes, rev_algebraMap_conjTranspose]
  | ι x => rw [CliffordAlgebra.reverse_ι, cliffordToM2_ι, rev_dotσ_hermitian]
  | mul a b ha hb =>
    rw [CliffordAlgebra.reverse.map_mul, map_mul, map_mul, conjTranspose_mul, ha, hb]
  | add a b ha hb => rw [map_add, map_add, map_add, conjTranspose_add, ha, hb]

/-- In Cl(3,0), `Re tr φ(x rev x) ≥ 0`, with equality only when `φ x = 0`. -/
theorem cl30_reverse_positive (q : CliffordAlgebra Q3) :
    0 ≤ (cliffordToM2 (q * CliffordAlgebra.reverse q)).trace.re ∧
      ((cliffordToM2 (q * CliffordAlgebra.reverse q)).trace = 0 ↔ cliffordToM2 q = 0) := by
  rw [map_mul, cl30_reverse]
  refine ⟨?_, Matrix.trace_mul_conjTranspose_self_eq_zero_iff⟩
  exact (Complex.nonneg_iff.mp
    (Matrix.posSemidef_self_mul_conjTranspose (cliffordToM2 q)).trace_nonneg).1

/-! ## 4. Cl(1,2) on `σ₁, iσ₂, iσ₃` -/

/-- Signature `(1,2)`: `Q v = v₀² - v₁² - v₂²`. -/
def Q12 : QuadraticForm ℝ (Fin 3 → ℝ) :=
  QuadraticMap.weightedSumSquares ℝ ![(1 : ℝ), -1, -1]

/-- `v ↦ v₀ σ₁ + v₁ (iσ₂) + v₂ (iσ₃)`. -/
def gen12 (v : Fin 3 → ℝ) : M2 := (v 0 : ℂ) • σx + (v 1 : ℂ) • (I • σy) + (v 2 : ℂ) • (I • σz)

theorem gen12_eq (v : Fin 3 → ℝ) :
    gen12 v = !![(v 2 : ℂ) * I, (v 0 : ℂ) + v 1; (v 0 : ℂ) - v 1, -((v 2 : ℂ) * I)] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [gen12, σx, σy, σz] <;> ring_nf <;> simp [Complex.I_sq] <;> ring

def gen12Lin : (Fin 3 → ℝ) →ₗ[ℝ] M2 where
  toFun := gen12
  map_add' v w := by rw [gen12_eq, gen12_eq, gen12_eq]; ext i j; fin_cases i <;> fin_cases j <;>
    simp <;> ring
  map_smul' r v := by rw [gen12_eq, gen12_eq]; ext i j; fin_cases i <;> fin_cases j <;>
    simp [Complex.real_smul] <;> ring

theorem gen12_sq (v : Fin 3 → ℝ) : gen12Lin v * gen12Lin v = algebraMap ℝ M2 (Q12 v) := by
  show gen12 v * gen12 v = _
  rw [gen12_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Q12, QuadraticMap.weightedSumSquares_apply, Fin.sum_univ_three, Matrix.mul_apply,
      Fin.sum_univ_two, Matrix.algebraMap_matrix_apply] <;>
    ring_nf <;> simp [Complex.I_sq] <;> ring

/-- The real-algebra map `Cl(1,2) → M₂(ℂ)`. -/
def cl12ToM2 : CliffordAlgebra Q12 →ₐ[ℝ] M2 := CliffordAlgebra.lift Q12 ⟨gen12Lin, gen12_sq⟩

theorem cl12ToM2_ι (v : Fin 3 → ℝ) : cl12ToM2 (CliffordAlgebra.ι Q12 v) = gen12 v :=
  CliffordAlgebra.lift_ι_apply _ _ v

theorem σx_mul_σx : σx * σx = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σx, Matrix.mul_apply, Fin.sum_univ_two]

theorem conjTranspose_two (a b c d : ℂ) :
    (!![a, b; c, d] : M2)ᴴ = !![star a, star c; star b, star d] := by
  ext i j; fin_cases i <;> fin_cases j <;> rfl

theorem σx_conj_gen12 (v : Fin 3 → ℝ) : σx * (gen12 v)ᴴ * σx = gen12 v := by
  rw [gen12_eq, conjTranspose_two, show σx = !![0, 1; 1, 0] from rfl, Matrix.mul_fin_two,
    Matrix.mul_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Complex.conj_ofReal] <;> ring

theorem σx_conj_algebraMap (r : ℝ) : σx * (algebraMap ℝ M2 r)ᴴ * σx = algebraMap ℝ M2 r := by
  rw [rev_algebraMap_conjTranspose, ← Algebra.commutes, mul_assoc, σx_mul_σx, mul_one]

/-- In Cl(1,2), reversion is `X ↦ σ₁ X† σ₁`. -/
theorem cl12_reverse (q : CliffordAlgebra Q12) :
    cl12ToM2 (CliffordAlgebra.reverse q) = σx * (cl12ToM2 q)ᴴ * σx := by
  induction q using CliffordAlgebra.induction with
  | algebraMap r =>
    simp only [CliffordAlgebra.reverse.commutes, AlgHom.commutes, σx_conj_algebraMap]
  | ι x => rw [CliffordAlgebra.reverse_ι, cl12ToM2_ι, σx_conj_gen12]
  | mul a b ha hb =>
    rw [CliffordAlgebra.reverse.map_mul, map_mul, map_mul, conjTranspose_mul, ha, hb]
    calc σx * (cl12ToM2 b)ᴴ * σx * (σx * (cl12ToM2 a)ᴴ * σx)
        = σx * (cl12ToM2 b)ᴴ * (σx * σx) * (cl12ToM2 a)ᴴ * σx := by simp only [mul_assoc]
      _ = σx * ((cl12ToM2 b)ᴴ * (cl12ToM2 a)ᴴ) * σx := by
        rw [σx_mul_σx, mul_one]; simp only [mul_assoc]
  | add a b ha hb =>
    rw [map_add, map_add, map_add, conjTranspose_add, ha, hb, mul_add, add_mul]

/-- The generators `e₁, e₂, e₃` of Cl(1,2). -/
def e12 (i : Fin 3) : CliffordAlgebra Q12 := CliffordAlgebra.ι Q12 (Pi.single i 1)

theorem Q12_single : Q12 (Pi.single 0 1) = 1 ∧ Q12 (Pi.single 1 1) = -1 ∧
    Q12 (Pi.single 2 1) = -1 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Q12, QuadraticMap.weightedSumSquares_apply, Fin.sum_univ_three, Pi.single_apply]

/-- `e₂ · rev e₂ = -1`: reversion is not positive in Cl(1,2). -/
theorem cl12_e2_reverse : e12 1 * CliffordAlgebra.reverse (e12 1) = -1 := by
  rw [e12, ι_mul_reverse_ι, Q12_single.2.1, map_neg, map_one]

theorem cl12_e2_image : cl12ToM2 (e12 1) = I • σy := by
  rw [e12, cl12ToM2_ι, gen12_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp [σy]

/-- No real-algebra map `Cl(1,2) → Mₙ(ℂ)` turns reversion into conjugate transpose. -/
theorem cl12_no_dagger_rep {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]
    (φ : CliffordAlgebra Q12 →ₐ[ℝ] Matrix n n ℂ) :
    ¬ ∀ x, φ (CliffordAlgebra.reverse x) = (φ x)ᴴ := by
  intro hφ
  have := nonneg_of_reverse_eq_conjTranspose Q12 φ hφ (Pi.single 1 1)
  rw [Q12_single.2.1] at this
  norm_num at this

theorem Q12_polar_20 : QuadraticMap.polar Q12 (Pi.single 2 1) (Pi.single 0 1) = 0 := by
  simp [QuadraticMap.polar, Q12, QuadraticMap.weightedSumSquares_apply, Fin.sum_univ_three,
    Pi.single_apply]

theorem e12_anti : e12 0 * e12 2 = -(e12 2 * e12 0) := by
  have key := CliffordAlgebra.ι_mul_ι_add_swap (Q := Q12) (Pi.single 2 1) (Pi.single 0 1)
  rw [Q12_polar_20, map_zero] at key
  exact (eq_neg_of_add_eq_zero_right key)

/-- The bivector `b = e₃e₁` squares to `+1`. -/
theorem biv_sq : (e12 2 * e12 0) * (e12 2 * e12 0) = 1 := by
  have h2 : e12 2 * e12 2 = -1 := by
    rw [e12, CliffordAlgebra.ι_sq_scalar, Q12_single.2.2, map_neg, map_one]
  have h0 : e12 0 * e12 0 = 1 := by
    rw [e12, CliffordAlgebra.ι_sq_scalar, Q12_single.1, map_one]
  calc (e12 2 * e12 0) * (e12 2 * e12 0) = e12 2 * (e12 0 * e12 2) * e12 0 := by
        simp only [mul_assoc]
    _ = -(e12 2 * e12 2 * (e12 0 * e12 0)) := by rw [e12_anti]; noncomm_ring
    _ = 1 := by rw [h2, h0]; simp

theorem biv_reverse : CliffordAlgebra.reverse (e12 2 * e12 0) = -(e12 2 * e12 0) := by
  rw [CliffordAlgebra.reverse.map_mul, e12, e12, CliffordAlgebra.reverse_ι,
    CliffordAlgebra.reverse_ι]
  exact e12_anti

/-- `B_t = cosh t + sinh t · e₃e₁`. -/
def boost12 (t : ℝ) : CliffordAlgebra Q12 :=
  algebraMap ℝ _ (Real.cosh t) + Real.sinh t • (e12 2 * e12 0)

/-- `B_t · rev B_t = 1` for every real `t`. -/
theorem boost12_unitary (t : ℝ) : boost12 t * CliffordAlgebra.reverse (boost12 t) = 1 := by
  rw [boost12, map_add, CliffordAlgebra.reverse.commutes, map_smul, biv_reverse]
  have hb := biv_sq
  set b := e12 2 * e12 0
  set c := Real.cosh t
  set s := Real.sinh t
  rw [Algebra.algebraMap_eq_smul_one]
  have expand : (c • (1 : CliffordAlgebra Q12) + s • b) * (c • 1 + s • -b)
      = (c * c) • (1 : CliffordAlgebra Q12) - (s * s) • (b * b) := by
    simp only [mul_add, add_mul, smul_mul_smul_comm, one_mul, mul_one, smul_neg, mul_neg,
      neg_mul]
    rw [mul_comm s c]
    abel
  rw [expand, hb, ← sub_smul]
  have key : c * c - s * s = 1 := by
    have := Real.cosh_sq_sub_sinh_sq t
    simp only [sq] at this
    exact this
  rw [key, one_smul]

/-- The image of `B_t` has `(0,0)` entry `cosh t`, which is unbounded in `t`. -/
theorem boost12_entry (t : ℝ) : cl12ToM2 (boost12 t) 0 0 = (Real.cosh t : ℂ) := by
  rw [boost12, map_add, map_smul, map_mul, AlgHom.commutes, e12, e12, cl12ToM2_ι, cl12ToM2_ι,
    gen12_eq, gen12_eq]
  simp [Matrix.mul_apply, Fin.sum_univ_two, Matrix.algebraMap_matrix_apply, Pi.single_apply]

theorem boost12_unbounded (R : ℝ) : ∃ t : ℝ, R < ‖cl12ToM2 (boost12 t) 0 0‖ := by
  refine ⟨2 * |R| + 2, ?_⟩
  rw [boost12_entry, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (Real.cosh_pos _),
    Real.cosh_eq]
  have h1 := Real.add_one_le_exp (2 * |R| + 2)
  have h2 := Real.exp_pos (-(2 * |R| + 2))
  linarith [le_abs_self R, abs_nonneg R]

/-! ## 6. In PhysLean's Pauli matrices -/

theorem σx_physlib : σx = PauliMatrix.pauliMatrix (Sum.inr 0) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σx, PauliMatrix.pauliMatrix]
theorem σy_physlib : σy = PauliMatrix.pauliMatrix (Sum.inr 1) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σy, PauliMatrix.pauliMatrix]
theorem σz_physlib : σz = PauliMatrix.pauliMatrix (Sum.inr 2) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σz, PauliMatrix.pauliMatrix]

/-- The Cl(1,2) generators are `σ₁, iσ₂, iσ₃` in PhysLean's Pauli matrices. -/
theorem cl12_generators_physlib :
    cl12ToM2 (e12 0) = PauliMatrix.pauliMatrix (Sum.inr 0) ∧
    cl12ToM2 (e12 1) = I • PauliMatrix.pauliMatrix (Sum.inr 1) ∧
    cl12ToM2 (e12 2) = I • PauliMatrix.pauliMatrix (Sum.inr 2) := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · rw [e12, cl12ToM2_ι, gen12_eq]
    ext i j; fin_cases i <;> fin_cases j <;> simp [PauliMatrix.pauliMatrix, Pi.single_apply]

/-- Cl(1,2) reversion is `X ↦ σ₁ X† σ₁`, with PhysLean's `σ₁`. -/
theorem cl12_reverse_physlib (q : CliffordAlgebra Q12) :
    cl12ToM2 (CliffordAlgebra.reverse q)
      = PauliMatrix.pauliMatrix (Sum.inr 0) * (cl12ToM2 q)ᴴ * PauliMatrix.pauliMatrix (Sum.inr 0) := by
  rw [← σx_physlib]; exact cl12_reverse q

/-- PhysLean's Pauli matrices are fixed by conjugate transpose and square to `+1`. That is
exactly what part 2 asks of generators whose reversion is conjugate transpose. -/
theorem physlib_pauli_dagger_sq (i : Fin 3) :
    (PauliMatrix.pauliMatrix (Sum.inr i))ᴴ = PauliMatrix.pauliMatrix (Sum.inr i) ∧
    PauliMatrix.pauliMatrix (Sum.inr i) * PauliMatrix.pauliMatrix (Sum.inr i) = 1 :=
  ⟨PauliMatrix.pauliMatrix_selfAdjoint _, PauliMatrix.pauliMatrix_mul_self _⟩

end

end CalChecks
