import Mathlib
import Physlib.Relativity.PauliMatrices.CliffordAlgebra

/-!
# Cross-check of Proposition 7.3(b) (`Cl(3,0) ≅ M₂(ℂ)` via Pauli matrices) against PhysLean

The paper's `Cl(3,0)` is `CliffordAlgebra Q30` with `Q30 v = v₀² + v₁² + v₂²` (all generators
square to `+1`) and `cl30Hom : e_k ↦ σ_k` (`games/Clifford2.lean`; restated verbatim below).
PhysLean (`Physlib.Relativity.PauliMatrices.CliffordAlgebra`) defines `PauliMatrix.form`
(the Euclidean norm on `Fin 3 → ℝ`) and `PauliMatrix.ofCliffordAlgebra`, an algebra map from
`CliffordAlgebra PauliMatrix.form` into `Algebra.adjoin ℝ {σ1, σ2, σ3}`.

We prove: the forms agree, the paper's Pauli matrices are PhysLean's, PhysLean's map is the
paper's map, and (from the paper's dimension count, restated here) PhysLean's map is injective
with image all of `M₂(ℂ)`. PhysLean's docstring calls `ofCliffordAlgebra` "the injection" but
the library does not prove injectivity; `physlean_ofCliffordAlgebra_injective` supplies it.
-/

open Matrix

namespace PhysleanBridge

noncomputable section

/-- The paper's Pauli matrices (`Clifford2.σ`). -/
def σp : Fin 3 → Matrix (Fin 2) (Fin 2) ℂ :=
  ![!![0, 1; 1, 0], !![0, -Complex.I; Complex.I, 0], !![1, 0; 0, -1]]

/-- The paper's form `Q30` (`Clifford2.Q30`). -/
def Q30 : QuadraticForm ℝ (Fin 3 → ℝ) :=
  QuadraticMap.weightedSumSquares ℝ (fun _ : Fin 3 => (1 : ℝ))

/-- The paper's Pauli matrices are PhysLean's `σ1, σ2, σ3`. -/
theorem σp_eq_physlean (k : Fin 3) : σp k = PauliMatrix.pauliMatrix (Sum.inr k) := by
  fin_cases k <;> rfl

/-- The paper's `Cl(3,0)` form is PhysLean's `PauliMatrix.form` (same sign convention:
generators square to `+1`). -/
theorem Q30_eq_physlean_form : Q30 = PauliMatrix.form := by
  ext v
  simp [Q30, QuadraticMap.weightedSumSquares_apply, Fin.sum_univ_three]
  ring

/-- The paper's `v ↦ Σ v_k σ_k`. -/
def pauliMap : (Fin 3 → ℝ) →ₗ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  ∑ k, (LinearMap.proj k).smulRight (σp k)

theorem pauliMap_sq (v : Fin 3 → ℝ) : pauliMap v * pauliMap v = algebraMap ℝ _ (Q30 v) := by
  have hv : pauliMap v = !![((v 2 : ℝ) : ℂ), (v 0 : ℂ) - Complex.I * (v 1 : ℂ);
      (v 0 : ℂ) + Complex.I * (v 1 : ℂ), -((v 2 : ℝ) : ℂ)] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [pauliMap, σp, Fin.sum_univ_three, Complex.ext_iff]
  rw [hv, Algebra.algebraMap_eq_smul_one]
  simp only [Q30, QuadraticMap.weightedSumSquares_apply, Fin.sum_univ_three, smul_eq_mul,
    one_mul]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;> ring_nf <;> exact ⟨trivial, trivial⟩

/-- The paper's `cl30Hom : Cl(3,0) → M₂(ℂ)`, `e_k ↦ σ_k`. -/
def cl30Hom : CliffordAlgebra Q30 →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  CliffordAlgebra.lift Q30 ⟨pauliMap, pauliMap_sq⟩

/-- The identity map is an isometry `Q30 → PauliMatrix.form`. -/
def isoQ : Q30 →qᵢ PauliMatrix.form where
  toLinearMap := LinearMap.id
  map_app' v := by rw [Q30_eq_physlean_form]; rfl

/-- The algebra isomorphism `Cl(Q30) ≃ Cl(PauliMatrix.form)` induced by the identity. -/
def clEquiv : CliffordAlgebra Q30 ≃ₐ[ℝ] CliffordAlgebra PauliMatrix.form :=
  CliffordAlgebra.equivOfIsometry
    { LinearEquiv.refl ℝ (Fin 3 → ℝ) with
      map_app' := fun v => by rw [Q30_eq_physlean_form]; rfl }

/-- **PhysLean's map is the paper's map:** `ofCliffordAlgebra ∘ (Cl(Q30) ≅ Cl(form)) = cl30Hom`
(as maps into `M₂(ℂ)`). -/
theorem physlean_ofCliffordAlgebra_eq_paper (q : CliffordAlgebra Q30) :
    ((PauliMatrix.ofCliffordAlgebra (clEquiv q) : Algebra.adjoin ℝ
        {PauliMatrix.pauliMatrix (Sum.inr 0), PauliMatrix.pauliMatrix (Sum.inr 1),
          PauliMatrix.pauliMatrix (Sum.inr 2)}) : Matrix (Fin 2) (Fin 2) ℂ) = cl30Hom q := by
  let f : CliffordAlgebra Q30 →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
    ((Algebra.adjoin ℝ {PauliMatrix.pauliMatrix (Sum.inr 0), PauliMatrix.pauliMatrix (Sum.inr 1),
        PauliMatrix.pauliMatrix (Sum.inr 2)}).val.comp PauliMatrix.ofCliffordAlgebra).comp
      clEquiv.toAlgHom
  change f q = cl30Hom q
  congr 1
  refine CliffordAlgebra.hom_ext (LinearMap.ext fun v => ?_)
  simp only [f, LinearMap.comp_apply, AlgHom.toLinearMap_apply, AlgHom.comp_apply,
    clEquiv, cl30Hom, CliffordAlgebra.lift_ι_apply,
    PauliMatrix.ofCliffordAlgebra, Subalgebra.coe_val]
  simp [pauliMap, Fin.sum_univ_three, σp_eq_physlean]
  rfl

/-! ### Injectivity (the paper's dimension count, restated) -/

theorem finrank_cl30 : Module.finrank ℝ (CliffordAlgebra Q30) = 8 := by
  simp [(CliffordAlgebra.equivExterior Q30).finrank_eq,
    Module.finrank_eq_card_basis (Pi.basisFun ℝ (Fin 3)).ExteriorAlgebra]

theorem finrank_m2 : Module.finrank ℝ (Matrix (Fin 2) (Fin 2) ℂ) = 8 := by
  rw [Module.finrank_matrix, Complex.finrank_real_complex]; simp

/-- The generator `e_k`. -/
def e (k : Fin 3) : CliffordAlgebra Q30 := CliffordAlgebra.ι Q30 (Pi.single k 1)

theorem cl30Hom_e (k : Fin 3) : cl30Hom (e k) = σp k := by
  rw [e, cl30Hom, CliffordAlgebra.lift_ι_apply]
  show pauliMap (Pi.single k 1) = _
  simp only [pauliMap, LinearMap.coe_sum, Finset.sum_apply, LinearMap.smulRight_apply,
    LinearMap.coe_proj, Function.eval]
  rw [Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

/-- The pseudoscalar `e₁e₂e₃ ↦ i·1`. -/
theorem cl30Hom_pseudo :
    cl30Hom (e 0 * e 1 * e 2) = Complex.I • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  rw [map_mul, map_mul, cl30Hom_e, cl30Hom_e, cl30Hom_e]
  ext i j; fin_cases i <;> fin_cases j <;> simp [σp, mul_apply, Fin.sum_univ_two]

/-- Explicit preimage (`Clifford2.pre`). -/
def pre (M : Matrix (Fin 2) (Fin 2) ℂ) : CliffordAlgebra Q30 :=
  let ps := e 0 * e 1 * e 2
  let a0 := (M 0 0 + M 1 1) / 2
  let a1 := (M 0 1 + M 1 0) / 2
  let a2 := Complex.I * (M 0 1 - M 1 0) / 2
  let a3 := (M 0 0 - M 1 1) / 2
  a0.re • 1 + a0.im • ps + a1.re • e 0 + a1.im • (ps * e 0) +
    a2.re • e 1 + a2.im • (ps * e 1) + a3.re • e 2 + a3.im • (ps * e 2)

theorem cl30Hom_surjective : Function.Surjective cl30Hom := fun M => by
  refine ⟨pre M, ?_⟩
  simp only [pre, map_add, map_smul, map_mul, map_one, cl30Hom_e]
  ext i j
  fin_cases i <;> fin_cases j <;>
    apply Complex.ext <;>
    simp [σp, Complex.real_smul] <;> ring

theorem cl30Hom_injective : Function.Injective cl30Hom := by
  have : FiniteDimensional ℝ (CliffordAlgebra Q30) :=
    Module.finite_of_finrank_eq_succ finrank_cl30
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (f := cl30Hom.toLinearMap) (by rw [finrank_cl30, finrank_m2])).mpr cl30Hom_surjective

/-- **PhysLean's `ofCliffordAlgebra` is injective** (its docstring's "injection"), and its image
is all of `M₂(ℂ)`: `Cl(3,0) ≅ M₂(ℂ)` holds for PhysLean's construction. -/
theorem physlean_ofCliffordAlgebra_injective :
    Function.Injective PauliMatrix.ofCliffordAlgebra ∧
      ∀ M : Matrix (Fin 2) (Fin 2) ℂ, ∃ q, ((PauliMatrix.ofCliffordAlgebra q : Algebra.adjoin ℝ
        {PauliMatrix.pauliMatrix (Sum.inr 0), PauliMatrix.pauliMatrix (Sum.inr 1),
          PauliMatrix.pauliMatrix (Sum.inr 2)}) : Matrix (Fin 2) (Fin 2) ℂ) = M := by
  refine ⟨fun x y h => ?_, fun M => ?_⟩
  · obtain ⟨x', rfl⟩ := clEquiv.surjective x
    obtain ⟨y', rfl⟩ := clEquiv.surjective y
    have h' := congrArg Subtype.val h
    rw [physlean_ofCliffordAlgebra_eq_paper, physlean_ofCliffordAlgebra_eq_paper] at h'
    rw [cl30Hom_injective h']
  · obtain ⟨q, hq⟩ := cl30Hom_surjective M
    exact ⟨clEquiv q, by rw [physlean_ofCliffordAlgebra_eq_paper, hq]⟩

end

end PhysleanBridge

#print axioms PhysleanBridge.σp_eq_physlean
#print axioms PhysleanBridge.Q30_eq_physlean_form
#print axioms PhysleanBridge.physlean_ofCliffordAlgebra_eq_paper
#print axioms PhysleanBridge.cl30Hom_surjective
#print axioms PhysleanBridge.cl30Hom_injective
#print axioms PhysleanBridge.physlean_ofCliffordAlgebra_injective
