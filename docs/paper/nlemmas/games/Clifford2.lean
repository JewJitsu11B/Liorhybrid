import Mathlib

/-!
# Proposition 7.3(b),(c): `Cl(3,0) ≅ M₂(ℂ) ≅ ℂ ⊗ ℍ` and the central pseudoscalar

Complements `Clifford.lean`, which treats the left-multiplication representation on `Λ(ℝ³)`.
Here everything is stated for the abstract algebra `CliffordAlgebra Q30`, where
`Q30 v = v₀² + v₁² + v₂²` (all generators square to `+1`, the paper's `Cl(3,0)`).

* `cl30Equiv : CliffordAlgebra Q30 ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ`, sending `e_k` to the Pauli
  matrix `σ_k`.
* `m2TensorEquiv : ℂ ⊗[ℝ] ℍ[ℝ] ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ`.
* `prop73c_pseudo_mem_center`, `prop73c_pseudo_sq`: `e₁e₂e₃` is central with square `−1`.
* `lmul30 : CliffordAlgebra Q30 →ₐ[ℝ] Matrix (Fin 8) (Fin 8) ℝ`, `e_k ↦ ê_k` (left multiplication
  on `Λ(ℝ³)`, matrices of `Clifford.lean`, copied in namespace `Cube`): injective, range = span of
  the 8 products `ê_S`, containing no `c_i`, `c_i†`.
* `CARn_*`: Prop 7.2(a) for every `n`, in Mathlib's exterior algebra.
-/

open Matrix
open scoped Quaternion TensorProduct

namespace CliffordCube2

/-! ## Pauli matrices -/

/-- The Pauli matrices `σ₁, σ₂, σ₃`. -/
def σ : Fin 3 → Matrix (Fin 2) (Fin 2) ℂ :=
  ![!![0, 1; 1, 0], !![0, -Complex.I; Complex.I, 0], !![1, 0; 0, -1]]

theorem σ_anticomm (k l : Fin 3) :
    σ k * σ l + σ l * σ k = (if k = l then 2 * (1 : ℝ) else 0) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  fin_cases k <;> fin_cases l <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [σ] <;> norm_num

/-- `σ₁σ₂σ₃ = i·1`. -/
theorem σ_triple : σ 0 * σ 1 * σ 2 = Complex.I • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σ, Matrix.mul_apply, Fin.sum_univ_two]

/-- Polarised Clifford identity for anticommuting generators indexed by a finite type. -/
theorem anticomm_sum {ι R A : Type*} [Fintype ι] [DecidableEq ι] [CommRing R] [Ring A]
    [Algebra R A] (g : ι → A) (μ : ι → R)
    (h : ∀ k l, g k * g l + g l * g k = (if k = l then 2 * μ k else 0) • 1) (x y : ι → R) :
    (∑ k, x k • g k) * (∑ l, y l • g l) + (∑ l, y l • g l) * (∑ k, x k • g k) =
      (2 * ∑ k, μ k * x k * y k) • (1 : A) := by
  have expand : ∀ a b : ι → R,
      (∑ k, a k • g k) * (∑ l, b l • g l) = ∑ k, ∑ l, (a k * b l) • (g k * g l) := by
    intro a b
    simp only [Finset.sum_mul, Finset.mul_sum, smul_mul_smul_comm]
    exact Finset.sum_comm
  have swap : (∑ l, y l • g l) * (∑ k, x k • g k) = ∑ k, ∑ l, (x k * y l) • (g l * g k) := by
    rw [expand y x, Finset.sum_comm]
    simp_rw [mul_comm (y _) (x _)]
  rw [expand x y, swap, ← Finset.sum_add_distrib]
  simp_rw [← Finset.sum_add_distrib, ← smul_add, h, smul_smul, mul_ite, mul_zero, ite_smul,
    zero_smul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, ← Finset.sum_smul, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun k _ => by ring

/-! ## `Cl(3,0) ≅ M₂(ℂ)` -/

/-- The positive-definite form `v₀² + v₁² + v₂²` on `ℝ³`. -/
noncomputable def Q30 : QuadraticForm ℝ (Fin 3 → ℝ) :=
  QuadraticMap.weightedSumSquares ℝ (fun _ : Fin 3 => (1 : ℝ))

/-- `v ↦ Σ v_k σ_k`. -/
noncomputable def pauliMap : (Fin 3 → ℝ) →ₗ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  ∑ k, (LinearMap.proj k).smulRight (σ k)

theorem pauliMap_apply (v : Fin 3 → ℝ) : pauliMap v = ∑ k, v k • σ k := by
  simp [pauliMap]

theorem pauliMap_sq (v : Fin 3 → ℝ) : pauliMap v * pauliMap v = algebraMap ℝ _ (Q30 v) := by
  have h := anticomm_sum σ (fun _ => (1 : ℝ)) σ_anticomm v v
  rw [← pauliMap_apply, ← two_mul] at h
  rw [Algebra.algebraMap_eq_smul_one, Q30, QuadraticMap.weightedSumSquares_apply]
  have h2 : (2 : ℝ) • (pauliMap v * pauliMap v) =
      (2 : ℝ) • ((∑ k, (1 : ℝ) • (v k * v k)) • (1 : Matrix (Fin 2) (Fin 2) ℂ)) := by
    rw [two_smul, ← two_mul, h, smul_smul]
    congr 1
    simp only [smul_eq_mul]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by ring
  exact smul_right_injective _ two_ne_zero h2

/-- The algebra map `Cl(3,0) → M₂(ℂ)`, `e_k ↦ σ_k`. -/
noncomputable def cl30Hom : CliffordAlgebra Q30 →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  CliffordAlgebra.lift Q30 ⟨pauliMap, pauliMap_sq⟩

/-- The generator `e_k = ι(δ_k)` of `Cl(3,0)`. -/
noncomputable def e (k : Fin 3) : CliffordAlgebra Q30 := CliffordAlgebra.ι Q30 (Pi.single k 1)

theorem cl30Hom_e (k : Fin 3) : cl30Hom (e k) = σ k := by
  rw [e, cl30Hom, CliffordAlgebra.lift_ι_apply]
  show pauliMap (Pi.single k 1) = _
  rw [pauliMap_apply, Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

/-- `e_k² = 1` in `Cl(3,0)`. -/
theorem e_sq (k : Fin 3) : e k * e k = 1 := by
  rw [e, CliffordAlgebra.ι_sq_scalar, Q30, QuadraticMap.weightedSumSquares_apply]
  rw [Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

theorem finrank_cl30 : Module.finrank ℝ (CliffordAlgebra Q30) = 8 := by
  simp [(CliffordAlgebra.equivExterior Q30).finrank_eq,
    Module.finrank_eq_card_basis (Pi.basisFun ℝ (Fin 3)).ExteriorAlgebra]

theorem finrank_m2 : Module.finrank ℝ (Matrix (Fin 2) (Fin 2) ℂ) = 8 := by
  rw [Module.finrank_matrix, Complex.finrank_real_complex]; simp

/-- The pseudoscalar `e₁e₂e₃` of `Cl(3,0)`. -/
noncomputable def pseudo : CliffordAlgebra Q30 := e 0 * e 1 * e 2

theorem cl30Hom_pseudo : cl30Hom pseudo = Complex.I • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  rw [pseudo, map_mul, map_mul, cl30Hom_e, cl30Hom_e, cl30Hom_e, σ_triple]

/-- Explicit preimage of a complex `2×2` matrix: `M = a₀ + a₁σ₁ + a₂σ₂ + a₃σ₃` with complex
`a_k`, and `i·1` is the image of the pseudoscalar. -/
noncomputable def pre (M : Matrix (Fin 2) (Fin 2) ℂ) : CliffordAlgebra Q30 :=
  let a0 := (M 0 0 + M 1 1) / 2
  let a1 := (M 0 1 + M 1 0) / 2
  let a2 := Complex.I * (M 0 1 - M 1 0) / 2
  let a3 := (M 0 0 - M 1 1) / 2
  a0.re • 1 + a0.im • pseudo + a1.re • e 0 + a1.im • (pseudo * e 0) +
    a2.re • e 1 + a2.im • (pseudo * e 1) + a3.re • e 2 + a3.im • (pseudo * e 2)

theorem cl30Hom_pre (M : Matrix (Fin 2) (Fin 2) ℂ) : cl30Hom (pre M) = M := by
  simp only [pre, map_add, map_smul, map_mul, map_one, cl30Hom_pseudo, cl30Hom_e]
  ext i j
  fin_cases i <;> fin_cases j <;>
    apply Complex.ext <;>
    simp [σ, Complex.real_smul] <;> ring

theorem cl30Hom_surjective : Function.Surjective cl30Hom := fun M => ⟨pre M, cl30Hom_pre M⟩

/-- Prop 7.3(b): `Cl(3,0) → M₂(ℂ)`, `e_k ↦ σ_k`, is bijective (surjective, and both sides have
real dimension 8). -/
theorem prop73b_cl30Hom_bijective : Function.Bijective cl30Hom := by
  refine ⟨?_, cl30Hom_surjective⟩
  have : FiniteDimensional ℝ (CliffordAlgebra Q30) :=
    Module.finite_of_finrank_eq_succ finrank_cl30
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (f := cl30Hom.toLinearMap) (by rw [finrank_cl30, finrank_m2])).mpr cl30Hom_surjective

/-- Prop 7.3(b): `Cl(3,0) ≅ M₂(ℂ)` as `ℝ`-algebras. -/
noncomputable def cl30Equiv : CliffordAlgebra Q30 ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  AlgEquiv.ofBijective cl30Hom prop73b_cl30Hom_bijective

theorem cl30Equiv_e (k : Fin 3) : cl30Equiv (e k) = σ k := cl30Hom_e k

/-! ## `M₂(ℂ) ≅ ℂ ⊗_ℝ ℍ` -/

/-- Quaternion units in `M₂(ℂ)`: `i ↦ −iσ₁`, `j ↦ −iσ₂`, `k ↦ −iσ₃`. -/
def qBasis : QuaternionAlgebra.Basis (Matrix (Fin 2) (Fin 2) ℂ) (-1 : ℝ) 0 (-1) where
  i := !![0, -Complex.I; -Complex.I, 0]
  j := !![0, -1; 1, 0]
  k := !![-Complex.I, 0; 0, Complex.I]
  i_mul_i := by
    ext a b; fin_cases a <;> fin_cases b <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  j_mul_j := by
    ext a b; fin_cases a <;> fin_cases b <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  i_mul_j := by
    ext a b; fin_cases a <;> fin_cases b <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  j_mul_i := by
    ext a b; fin_cases a <;> fin_cases b <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]

/-- `ℍ → M₂(ℂ)`. -/
noncomputable def quatHom : ℍ[ℝ] →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ := qBasis.liftHom

/-- `ℂ → M₂(ℂ)`, scalars. -/
noncomputable def cplxHom : ℂ →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  (Algebra.ofId ℂ (Matrix (Fin 2) (Fin 2) ℂ)).restrictScalars ℝ

/-- `ℂ ⊗_ℝ ℍ → M₂(ℂ)`, `z ⊗ q ↦ z · q`. -/
noncomputable def tensorHom : ℂ ⊗[ℝ] ℍ[ℝ] →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  Algebra.TensorProduct.lift cplxHom quatHom fun z q => by
    show Commute (algebraMap ℂ _ z) _
    exact Algebra.commutes z _

theorem tensorHom_tmul (z : ℂ) (q : ℍ[ℝ]) :
    tensorHom (z ⊗ₜ q) = z • quatHom q := by
  rw [tensorHom, Algebra.TensorProduct.lift_tmul]
  show algebraMap ℂ _ z * _ = _
  rw [Algebra.algebraMap_eq_smul_one, smul_one_mul]

/-- Explicit preimage: `M = a₀ + a₁σ₁ + a₂σ₂ + a₃σ₃ = a₀ ⊗ 1 + (i a₁) ⊗ i + (i a₂) ⊗ j + (i a₃) ⊗ k`. -/
noncomputable def preT (M : Matrix (Fin 2) (Fin 2) ℂ) : ℂ ⊗[ℝ] ℍ[ℝ] :=
  ((M 0 0 + M 1 1) / 2) ⊗ₜ (⟨1, 0, 0, 0⟩ : ℍ[ℝ]) +
    (Complex.I * ((M 0 1 + M 1 0) / 2)) ⊗ₜ (⟨0, 1, 0, 0⟩ : ℍ[ℝ]) +
    (Complex.I * (Complex.I * (M 0 1 - M 1 0) / 2)) ⊗ₜ (⟨0, 0, 1, 0⟩ : ℍ[ℝ]) +
    (Complex.I * ((M 0 0 - M 1 1) / 2)) ⊗ₜ (⟨0, 0, 0, 1⟩ : ℍ[ℝ])

theorem tensorHom_preT (M : Matrix (Fin 2) (Fin 2) ℂ) : tensorHom (preT M) = M := by
  simp only [preT, map_add, tensorHom_tmul, quatHom, QuaternionAlgebra.Basis.liftHom_apply,
    QuaternionAlgebra.Basis.lift, qBasis]
  ext i j
  fin_cases i <;> fin_cases j <;>
    apply Complex.ext <;>
    simp [Algebra.algebraMap_eq_smul_one] <;> ring

theorem finrank_cH : Module.finrank ℝ (ℂ ⊗[ℝ] ℍ[ℝ]) = 8 := by
  rw [Module.finrank_tensorProduct, Complex.finrank_real_complex, Quaternion.finrank_eq_four]

theorem tensorHom_bijective : Function.Bijective tensorHom := by
  have hs : Function.Surjective tensorHom := fun M => ⟨preT M, tensorHom_preT M⟩
  refine ⟨?_, hs⟩
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (f := tensorHom.toLinearMap) (by rw [finrank_cH, finrank_m2])).mpr hs

/-- Prop 7.3(b): `ℂ ⊗_ℝ ℍ ≅ M₂(ℂ)` as `ℝ`-algebras. -/
noncomputable def m2TensorEquiv : ℂ ⊗[ℝ] ℍ[ℝ] ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  AlgEquiv.ofBijective tensorHom tensorHom_bijective

/-- Prop 7.3(b): `Cl(3,0) ≅ M₂(ℂ) ≅ ℂ ⊗_ℝ ℍ`. -/
noncomputable def cl30TensorEquiv : CliffordAlgebra Q30 ≃ₐ[ℝ] ℂ ⊗[ℝ] ℍ[ℝ] :=
  cl30Equiv.trans m2TensorEquiv.symm

/-! ## Prop 7.3(c): the pseudoscalar is central in `Cl(3,0)` with square `−1` -/

/-- Prop 7.3(c): `I = e₁e₂e₃` lies in the center of `Cl(3,0)`. -/
theorem prop73c_pseudo_mem_center : pseudo ∈ Subalgebra.center ℝ (CliffordAlgebra Q30) := by
  rw [Subalgebra.mem_center_iff]
  intro x
  apply prop73b_cl30Hom_bijective.1
  rw [map_mul, map_mul, cl30Hom_pseudo, smul_one_mul, mul_smul_one]

/-- Prop 7.3(c): `I² = −1` in `Cl(3,0)`. -/
theorem prop73c_pseudo_sq : pseudo * pseudo = -1 := by
  apply prop73b_cl30Hom_bijective.1
  rw [map_mul, cl30Hom_pseudo, map_neg, map_one, smul_mul_smul_comm, one_mul,
    Complex.I_mul_I, neg_one_smul]


/-! ## Prop 7.3(b),(c) for the left-multiplication representation on `Λ(ℝ³)`

The following block is copied verbatim from `Clifford.lean` (namespace `CliffordCube`), so that
this file is self-contained; the matrices `cdag`, `c`, `ehat`, `eProd` are the same. -/

namespace Cube

def sub : Fin 8 → Finset (Fin 3) := ![∅, {0}, {1}, {2}, {0, 1}, {0, 2}, {1, 2}, {0, 1, 2}]

theorem sub_bijective : Function.Bijective sub := by
  refine (Fintype.bijective_iff_injective_and_card sub).2 ⟨by decide, by decide⟩

/-- The sign `ε = (-1)^{#{z ∈ Z : z < i}}`. -/
def eps (k : Fin 8) (i : Fin 3) : ℤ := (-1) ^ ((sub k).filter (· < i)).card

/-- Creation `c_i† = e_i ∧ ·`: `e_i ∧ e_Z = ε e_{Z ∪ {i}}` if `i ∉ Z`, else `0`. -/
def cdag (i : Fin 3) : Matrix (Fin 8) (Fin 8) ℤ :=
  Matrix.of fun r s => if i ∉ sub s ∧ sub r = insert i (sub s) then eps s i else 0

/-- Annihilation `c_i = e_i ⌋ ·`: `e_i ⌋ e_Z = ε e_{Z ∖ {i}}` if `i ∈ Z`, else `0`. -/
def c (i : Fin 3) : Matrix (Fin 8) (Fin 8) ℤ :=
  Matrix.of fun r s => if i ∈ sub s ∧ sub r = (sub s).erase i then eps s i else 0

def ehat (i : Fin 3) : Matrix (Fin 8) (Fin 8) ℤ := cdag i + c i
def f (i : Fin 3) : Matrix (Fin 8) (Fin 8) ℤ := cdag i - c i
def nu (i : Fin 3) : Matrix (Fin 8) (Fin 8) ℤ := cdag i * c i
abbrev SP := (Fin 8 → Fin 8) × (Fin 8 → ℤ)

def mat (d : SP) : Matrix (Fin 8) (Fin 8) ℤ := Matrix.of fun r s => if r = d.1 s then d.2 s else 0
def SP.mul (d e : SP) : SP := (d.1 ∘ e.1, fun s => d.2 (e.1 s) * e.2 s)
def SP.one : SP := (id, fun _ => 1)

theorem mat_mul (d e : SP) : mat d * mat e = mat (d.mul e) := by
  ext r s
  simp only [mat, mul_apply, of_apply, SP.mul, Function.comp]
  rw [Finset.sum_eq_single (e.1 s)]
  · split_ifs <;> simp_all
  · intro b _ hb; simp [hb]
  · simp

/-- Frobenius pairing of two signed permutation matrices. -/
def gramD (d e : SP) : ℤ := ∑ s, if d.1 s = e.1 s then d.2 s * e.2 s else 0

theorem frob_mat (d e : SP) : ∑ r, ∑ s, mat d r s * mat e r s = gramD d e := by
  rw [Finset.sum_comm]
  unfold gramD
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [mat, of_apply, ite_mul, zero_mul, mul_ite, mul_zero]
  rw [Finset.sum_ite_eq']
  simp only [Finset.mem_univ, ite_true]
  split_ifs <;> simp_all

def flip : Fin 3 → Fin 8 → Fin 8 :=
  ![![1, 0, 4, 5, 2, 3, 7, 6], ![2, 4, 0, 6, 1, 7, 3, 5], ![3, 5, 6, 0, 7, 1, 2, 4]]

theorem flip_spec : ∀ (i : Fin 3) (s : Fin 8), sub (flip i s) = symmDiff (sub s) {i} := by
  decide

def eD (i : Fin 3) : SP := (flip i, fun s => eps s i)
def fD (i : Fin 3) : SP := (flip i, fun s => if i ∈ sub s then -eps s i else eps s i)

theorem ehat_eq_mat : ∀ i, ehat i = mat (eD i) := by decide
theorem f_eq_mat : ∀ i, f i = mat (fD i) := by decide

/-- `ê_S` for `S = sub k`: ordered product of the `ê_i`, `i ∈ S` increasing. -/
def eProd : Fin 8 → Matrix (Fin 8) (Fin 8) ℤ :=
  ![1, ehat 0, ehat 1, ehat 2, ehat 0 * ehat 1, ehat 0 * ehat 2, ehat 1 * ehat 2,
    ehat 0 * ehat 1 * ehat 2]
theorem eProd_ordered : ∀ S : Fin 8,
    eProd S = (((List.finRange 3).filter fun i => decide (i ∈ sub S)).map ehat).prod := by
  decide +kernel
def eProdD : Fin 8 → SP := ![SP.one, eD 0, eD 1, eD 2, (eD 0).mul (eD 1), (eD 0).mul (eD 2),
  (eD 1).mul (eD 2), ((eD 0).mul (eD 1)).mul (eD 2)]
theorem eProd_eq_mat : ∀ S, eProd S = mat (eProdD S) := by decide +kernel

theorem gram_eProdD : ∀ a b : Fin 8, gramD (eProdD b) (eProdD a) = if a = b then 8 else 0 := by
  decide +kernel

theorem gram_eProd (a b : Fin 8) :
    ∑ r, ∑ s, eProd b r s * eProd a r s = if a = b then 8 else 0 := by
  rw [eProd_eq_mat, eProd_eq_mat, frob_mat, gram_eProdD]

section Field

variable {K : Type*} [Field K] [CharZero K]

/-- The integer matrices viewed over `K`. -/
def toK : Matrix (Fin 8) (Fin 8) ℤ →+* Matrix (Fin 8) (Fin 8) K := (Int.castRingHom K).mapMatrix

omit [CharZero K] in
@[simp] theorem toK_apply (M : Matrix (Fin 8) (Fin 8) ℤ) (r s : Fin 8) :
    (toK M : Matrix (Fin 8) (Fin 8) K) r s = (M r s : K) := rfl

/-- The linear functional `M ↦ Σ_{r,s} X_{rs} M_{rs}` (Frobenius pairing with `X`). -/
def frobK (X : Matrix (Fin 8) (Fin 8) ℤ) : Matrix (Fin 8) (Fin 8) K →ₗ[K] K where
  toFun M := ∑ r, ∑ s, (X r s : K) * M r s
  map_add' M N := by
    simp only [Matrix.add_apply, mul_add, Finset.sum_add_distrib]
  map_smul' a M := by
    simp only [Matrix.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

omit [CharZero K] in
theorem frobK_toK (X M : Matrix (Fin 8) (Fin 8) ℤ) :
    frobK X (toK M : Matrix (Fin 8) (Fin 8) K) = ((∑ r, ∑ s, X r s * M r s : ℤ) : K) := by
  simp [frobK]

/-- Orthogonal families of integer matrices (for the Frobenius pairing) are linearly
independent over any field of characteristic zero. -/
theorem linIndep_of_gram {ι : Type*} [Fintype ι] [DecidableEq ι] (v : ι → Matrix (Fin 8) (Fin 8) ℤ)
    (d : ℤ) (hd : d ≠ 0) (h : ∀ a b, ∑ r, ∑ s, v b r s * v a r s = if a = b then d else 0) :
    LinearIndependent K fun a => (toK (v a) : Matrix (Fin 8) (Fin 8) K) := by
  rw [Fintype.linearIndependent_iff]
  intro g hg b
  have := congrArg (frobK (K := K) (v b)) hg
  simp only [map_sum, map_smul, frobK_toK, h, map_zero, smul_eq_mul] at this
  rw [Finset.sum_eq_single b] at this
  · simp only [ite_true] at this
    rcases mul_eq_zero.mp this with h0 | h0
    · exact h0
    · exact absurd (by exact_mod_cast h0) hd
  · intro a _ hab; simp [hab]
  · simp

/-- Prop 7.3(b): the 8 products `ê_S` are linearly independent. -/
theorem prop73b_linIndep : LinearIndependent K fun S => (toK (eProd S) : Matrix (Fin 8) (Fin 8) K) :=
  linIndep_of_gram eProd 8 (by norm_num) gram_eProd

/-- Prop 7.3(b): left multiplication by `Cl(3,0)` spans an 8-dimensional subspace. -/
theorem prop73b_finrank :
    Module.finrank K (Submodule.span K
      (Set.range fun S => (toK (eProd S) : Matrix (Fin 8) (Fin 8) K))) = 8 := by
  rw [finrank_span_eq_card prop73b_linIndep]; simp

theorem frob_f_eProd : ∀ (i : Fin 3) (S : Fin 8), ∑ r, ∑ s, f i r s * eProd S r s = 0 := by
  decide +kernel

theorem frob_f_c : ∀ i : Fin 3, ∑ r, ∑ s, f i r s * c i r s = -4 := by decide
theorem frob_f_cdag : ∀ i : Fin 3, ∑ r, ∑ s, f i r s * cdag i r s = 4 := by decide

/-- Prop 7.3(b): the span of the `ê_S` contains no `c_i` and no `c_i†`; the witness is the
functional `frobK (f i)`, which vanishes on the span but not on `c_i`, `c_i†`. -/
theorem prop73b_not_mem (i : Fin 3) :
    (toK (c i) : Matrix (Fin 8) (Fin 8) K) ∉
        Submodule.span K (Set.range fun S => (toK (eProd S) : Matrix (Fin 8) (Fin 8) K)) ∧
      (toK (cdag i) : Matrix (Fin 8) (Fin 8) K) ∉
        Submodule.span K (Set.range fun S => (toK (eProd S) : Matrix (Fin 8) (Fin 8) K)) := by
  have hle : Submodule.span K (Set.range fun S => (toK (eProd S) : Matrix (Fin 8) (Fin 8) K)) ≤
      LinearMap.ker (frobK (f i)) := by
    rw [Submodule.span_le]
    rintro _ ⟨S, rfl⟩
    simp only [SetLike.mem_coe, LinearMap.mem_ker, frobK_toK, frob_f_eProd, Int.cast_zero]
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have := hle h
    rw [LinearMap.mem_ker, frobK_toK, frob_f_c] at this
    norm_num at this
  · have := hle h
    rw [LinearMap.mem_ker, frobK_toK, frob_f_cdag] at this
    norm_num at this

end Field

theorem ehat_anticomm : ∀ k l : Fin 3,
    ehat k * ehat l + ehat l * ehat k = if k = l then (2 : ℤ) • (1 : Matrix (Fin 8) (Fin 8) ℤ)
      else 0 := by decide

end Cube

open _root_.CliffordCube2.Cube in
theorem ehatR_anticomm (k l : Fin 3) :
    (toK (ehat k) : Matrix (Fin 8) (Fin 8) ℝ) * toK (ehat l) + toK (ehat l) * toK (ehat k) =
      (if k = l then 2 * (1 : ℝ) else 0) • (1 : Matrix (Fin 8) (Fin 8) ℝ) := by
  rw [← map_mul, ← map_mul, ← map_add, ehat_anticomm]
  split_ifs
  · rw [map_zsmul, map_one, ← Int.cast_smul_eq_zsmul ℝ]; norm_num
  · simp

/-- `v ↦ Σ v_k ê_k` on `Λ(ℝ³) ≅ ℝ⁸`. -/
noncomputable def lmulMap : (Fin 3 → ℝ) →ₗ[ℝ] Matrix (Fin 8) (Fin 8) ℝ :=
  ∑ k, (LinearMap.proj k).smulRight (Cube.toK (Cube.ehat k))

theorem lmulMap_apply (v : Fin 3 → ℝ) :
    lmulMap v = ∑ k, v k • (Cube.toK (Cube.ehat k) : Matrix (Fin 8) (Fin 8) ℝ) := by
  simp [lmulMap]

theorem lmulMap_sq (v : Fin 3 → ℝ) : lmulMap v * lmulMap v = algebraMap ℝ _ (Q30 v) := by
  have h := anticomm_sum (fun k => (Cube.toK (Cube.ehat k) : Matrix (Fin 8) (Fin 8) ℝ))
    (fun _ => (1 : ℝ)) ehatR_anticomm v v
  rw [← lmulMap_apply, ← two_mul] at h
  rw [Algebra.algebraMap_eq_smul_one, Q30, QuadraticMap.weightedSumSquares_apply]
  have h2 : (2 : ℝ) • (lmulMap v * lmulMap v) =
      (2 : ℝ) • ((∑ k, (1 : ℝ) • (v k * v k)) • (1 : Matrix (Fin 8) (Fin 8) ℝ)) := by
    rw [two_smul, ← two_mul, h, smul_smul]
    congr 1
    simp only [smul_eq_mul]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by ring
  exact smul_right_injective _ two_ne_zero h2

/-- Left multiplication by `Cl(3,0)` on `Λ(ℝ³)`: the algebra map `e_k ↦ ê_k`. -/
noncomputable def lmul30 : CliffordAlgebra Q30 →ₐ[ℝ] Matrix (Fin 8) (Fin 8) ℝ :=
  CliffordAlgebra.lift Q30 ⟨lmulMap, lmulMap_sq⟩

theorem lmul30_e (k : Fin 3) : lmul30 (e k) = Cube.toK (Cube.ehat k) := by
  rw [e, lmul30, CliffordAlgebra.lift_ι_apply]
  show lmulMap (Pi.single k 1) = _
  rw [lmulMap_apply, Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

/-- The ordered word `e_S = Π_{i ∈ S, increasing} e_i` in `Cl(3,0)`, `S = Cube.sub k`. -/
noncomputable def eWord (S : Fin 8) : CliffordAlgebra Q30 :=
  (((List.finRange 3).filter fun i => decide (i ∈ Cube.sub S)).map e).prod

theorem lmul30_eWord (S : Fin 8) : lmul30 (eWord S) = Cube.toK (Cube.eProd S) := by
  rw [eWord, map_list_prod, List.map_map, Cube.eProd_ordered S, map_list_prod, List.map_map]
  congr 1
  apply List.map_congr_left
  intro i _
  exact lmul30_e i

instance : Module.Finite ℝ (CliffordAlgebra Q30) := Module.finite_of_finrank_eq_succ finrank_cl30

/-- The span of the 8 products `ê_S`. -/
noncomputable abbrev spanE : Submodule ℝ (Matrix (Fin 8) (Fin 8) ℝ) :=
  Submodule.span ℝ (Set.range fun S => (Cube.toK (Cube.eProd S) : Matrix (Fin 8) (Fin 8) ℝ))

theorem spanE_le_range : spanE ≤ LinearMap.range lmul30.toLinearMap := by
  rw [Submodule.span_le]
  rintro _ ⟨S, rfl⟩
  exact ⟨eWord S, lmul30_eWord S⟩

/-- Prop 7.3(b): the range of `Cl(3,0)` acting by left multiplication on `Λ(ℝ³)` is exactly the
span of the 8 products `ê_S`. -/
theorem prop73b_range_eq_span : LinearMap.range lmul30.toLinearMap = spanE := by
  symm
  apply Submodule.eq_of_le_of_finrank_le spanE_le_range
  rw [Cube.prop73b_finrank]
  exact (LinearMap.finrank_range_le _).trans finrank_cl30.le

/-- Prop 7.3(b): the range has dimension 8. -/
theorem prop73b_range_finrank : Module.finrank ℝ (LinearMap.range lmul30.toLinearMap) = 8 := by
  rw [prop73b_range_eq_span, Cube.prop73b_finrank]

/-- Prop 7.3(b): left multiplication `Cl(3,0) → End(Λ(ℝ³))` is injective. -/
theorem prop73b_lmul30_injective : Function.Injective lmul30 := by
  have h := LinearMap.finrank_range_add_finrank_ker lmul30.toLinearMap
  rw [prop73b_range_finrank, finrank_cl30] at h
  have hk : LinearMap.ker lmul30.toLinearMap = ⊥ :=
    Submodule.finrank_eq_zero.mp (by omega)
  exact LinearMap.ker_eq_bot.mp hk

/-- Prop 7.3(b): no `c_i` and no `c_i†` lies in the image of `Cl(3,0)`. -/
theorem prop73b_c_not_mem_range (i : Fin 3) :
    (Cube.toK (Cube.c i) : Matrix (Fin 8) (Fin 8) ℝ) ∉ lmul30.range ∧
      (Cube.toK (Cube.cdag i) : Matrix (Fin 8) (Fin 8) ℝ) ∉ lmul30.range := by
  have hmem : ∀ y, y ∈ lmul30.range → y ∈ spanE := fun y hy => by
    rw [← prop73b_range_eq_span]
    obtain ⟨x, rfl⟩ := hy
    exact ⟨x, rfl⟩
  exact ⟨fun h => (Cube.prop73b_not_mem i).1 (hmem _ h),
    fun h => (Cube.prop73b_not_mem i).2 (hmem _ h)⟩

/-- Prop 7.3(c) in the representation: `lmul30 I` commutes with every element of the image of
`Cl(3,0)`. -/
theorem prop73c_central_image (y : Matrix (Fin 8) (Fin 8) ℝ) (hy : y ∈ lmul30.range) :
    lmul30 pseudo * y = y * lmul30 pseudo := by
  obtain ⟨x, rfl⟩ := hy
  show lmul30 pseudo * lmul30 x = lmul30 x * lmul30 pseudo
  rw [← map_mul, ← map_mul, Subalgebra.mem_center_iff.mp prop73c_pseudo_mem_center x]

/-- `lmul30 I = ê₁ê₂ê₃` and `(lmul30 I)² = −1`. -/
theorem lmul30_pseudo : lmul30 pseudo = Cube.toK (Cube.ehat 0 * Cube.ehat 1 * Cube.ehat 2) ∧
    lmul30 pseudo * lmul30 pseudo = -1 := by
  refine ⟨?_, ?_⟩
  · rw [pseudo, map_mul, map_mul, lmul30_e, lmul30_e, lmul30_e, map_mul, map_mul]
  · rw [← map_mul, prop73c_pseudo_sq, map_neg, map_one]

/-! ## Prop 7.2(a) for every finite `K = Fin n`, in Mathlib's exterior algebra

`ExteriorAlgebra R M` is `CliffordAlgebra (0 : QuadraticForm R M)`. Creation `c_i† = e_i ∧ ·` is
left multiplication by `ι e_i`; annihilation `c_i = e_i ⌋ ·` is `CliffordAlgebra.contractLeft`
against the coordinate functional `x ↦ x_i`. -/

section CARn

variable (R : Type*) [CommRing R] (n : ℕ)

/-- `c_i† = e_i ∧ ·` on `Λ(Rⁿ)`. -/
noncomputable def cre (i : Fin n) :
    Module.End R (CliffordAlgebra (0 : QuadraticForm R (Fin n → R))) :=
  LinearMap.mulLeft R (CliffordAlgebra.ι (0 : QuadraticForm R (Fin n → R)) (Pi.single i 1))

/-- `c_i = e_i ⌋ ·` on `Λ(Rⁿ)`. -/
noncomputable def ann (i : Fin n) :
    Module.End R (CliffordAlgebra (0 : QuadraticForm R (Fin n → R))) :=
  CliffordAlgebra.contractLeft (LinearMap.proj i)

/-- Prop 7.2(a), general `n`: `{c_i, c_j} = 0`. -/
theorem CARn_ann (i j : Fin n) : ann R n i * ann R n j + ann R n j * ann R n i = 0 := by
  refine LinearMap.ext fun x => ?_
  simp only [ann, LinearMap.add_apply, Module.End.mul_apply, LinearMap.zero_apply]
  rw [CliffordAlgebra.contractLeft_comm, neg_add_cancel]

/-- Prop 7.2(a), general `n`: `{c_i†, c_j†} = 0`. -/
theorem CARn_cre (i j : Fin n) : cre R n i * cre R n j + cre R n j * cre R n i = 0 := by
  refine LinearMap.ext fun x => ?_
  simp only [cre, LinearMap.add_apply, Module.End.mul_apply, LinearMap.mulLeft_apply,
    LinearMap.zero_apply, ← mul_assoc, ← add_mul, CliffordAlgebra.ι_mul_ι_add_swap]
  simp [QuadraticMap.polar]

/-- Prop 7.2(a), general `n`: `{c_i, c_j†} = [i = j]`. -/
theorem CARn_mixed (i j : Fin n) :
    ann R n i * cre R n j + cre R n j * ann R n i = if i = j then 1 else 0 := by
  refine LinearMap.ext fun x => ?_
  simp only [ann, cre, LinearMap.add_apply, Module.End.mul_apply, LinearMap.mulLeft_apply,
    CliffordAlgebra.contractLeft_ι_mul, LinearMap.proj_apply, sub_add_cancel]
  split_ifs with h
  · subst h; simp
  · simp [Ne.symm h]

end CARn

end CliffordCube2

#print axioms CliffordCube2.σ_anticomm
#print axioms CliffordCube2.e_sq
#print axioms CliffordCube2.cl30Hom_e
#print axioms CliffordCube2.finrank_cl30
#print axioms CliffordCube2.prop73b_cl30Hom_bijective
#print axioms CliffordCube2.cl30Equiv_e
#print axioms CliffordCube2.cl30Hom_pre
#print axioms CliffordCube2.tensorHom_preT
#print axioms CliffordCube2.finrank_cH
#print axioms CliffordCube2.tensorHom_bijective
#print axioms CliffordCube2.prop73c_pseudo_mem_center
#print axioms CliffordCube2.prop73c_pseudo_sq
#print axioms CliffordCube2.lmul30_e
#print axioms CliffordCube2.lmul30_eWord
#print axioms CliffordCube2.prop73b_range_eq_span
#print axioms CliffordCube2.prop73b_range_finrank
#print axioms CliffordCube2.prop73b_lmul30_injective
#print axioms CliffordCube2.prop73b_c_not_mem_range
#print axioms CliffordCube2.prop73c_central_image
#print axioms CliffordCube2.lmul30_pseudo
#print axioms CliffordCube2.CARn_ann
#print axioms CliffordCube2.CARn_cre
#print axioms CliffordCube2.CARn_mixed
