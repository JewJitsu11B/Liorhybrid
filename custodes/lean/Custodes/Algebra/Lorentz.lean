import Custodes.Algebra.Pauli

/-! # Minkowski space, `SL(2,ℂ)`, `U(2)`, `SU(2)` and the spinor map to Lorentz matrices

Conventions follow `CalChecks/Basic.lean`: `herm(t,x,y,z) = t·1 + x σx + y σy + z σz`,
`det herm = t² − x² − y² − z²`, metric `η = diag(1, −1, −1, −1)`.

Certificates:
* `checkLorentz Λ` (over `ℚ`): `Λᵀ η Λ = η`, `Λ₀₀ > 0`, `det Λ = 1`; transported to `ℝ`.
* `checkSpin M Λ` (over `ℚ(i)`): `det M = 1` and `Λ_{μν} = ½ tr(σ_μ M σ_ν M†)` for every `μ ν`,
  plus `checkLorentz Λ`. Soundness: `M herm(x) M† = herm(Λ x)` for every `x`.
* `checkSL2`, `checkU2`, `checkSU2`, transported to the Mathlib groups over `ℂ`. -/

namespace Custodes.Lorentz

open Matrix Custodes.Cert Custodes.Pauli

noncomputable section

/-- `σ'₀ = 1, σ'₁ = σx, σ'₂ = σy, σ'₃ = σz`. -/
def σ' : Fin 4 → M2 := ![1, σx, σy, σz]

/-- Minkowski vector → Hermitian matrix. -/
def herm (x : Fin 4 → QI) : M2 := ∑ μ, x μ • σ' μ

theorem herm_eq (x : Fin 4 → QI) :
    herm x = !![x 0 + x 3, x 1 - QI.I * x 2; x 1 + QI.I * x 2, x 0 - x 3] := by
  refine Matrix.ext fun i j => ?_
  fin_cases i <;> fin_cases j <;>
    simp [herm, σ', σx, σy, σz, Fin.sum_univ_four] <;> ring

/-- `det herm(x) = x₀² − x₁² − x₂² − x₃²`. -/
theorem det_herm (x : Fin 4 → QI) :
    (herm x).det = x 0 ^ 2 - x 1 ^ 2 - x 2 ^ 2 - x 3 ^ 2 := by
  rw [herm_eq, det_fin_two_of]
  ring_nf
  simp only [QI.I_sq]
  ring

/-- Completeness of the Pauli basis: `X = ½ Σ_μ tr(σ'_μ X) σ'_μ`. -/
theorem pauli_expand (X : M2) : X = ∑ μ, ((2 : QI)⁻¹ * (σ' μ * X).trace) • σ' μ := by
  have h2 : (2 : QI) ≠ 0 := two_ne_zero
  refine Matrix.ext fun i j => ?_
  fin_cases i <;> fin_cases j <;>
    simp [σ', σx, σy, σz, Fin.sum_univ_four, trace_fin_two, Matrix.mul_apply,
      Fin.sum_univ_two] <;>
    field_simp <;> ring_nf <;> simp only [QI.I_sq] <;> ring

/-- `det(M X M†) = det M · conj(det M) · det X`. -/
theorem det_congr (M X : M2) : (M * X * Mᴴ).det = M.det * star M.det * X.det := by
  rw [det_mul, det_mul, det_conjTranspose]; ring

/-- `SL(2)` congruence preserves the Minkowski form. -/
theorem det_congr_SL {M : M2} (hM : M.det = 1) (x : Fin 4 → QI) :
    (M * herm x * Mᴴ).det = x 0 ^ 2 - x 1 ^ 2 - x 2 ^ 2 - x 3 ^ 2 := by
  rw [det_congr, hM, star_one, one_mul, one_mul, det_herm]

/-- The Lorentz matrix of `M`: `Λ_{μν} = ½ tr(σ'_μ M σ'_ν M†)`. -/
def lorentzOf (M : M2) : Matrix (Fin 4) (Fin 4) QI :=
  Matrix.of fun μ ν => (2 : QI)⁻¹ * (σ' μ * (M * σ' ν * Mᴴ)).trace

/-- `M herm(x) M† = herm(lorentzOf M · x)` for every `x`. -/
theorem congr_herm (M : M2) (x : Fin 4 → QI) :
    M * herm x * Mᴴ = herm (lorentzOf M *ᵥ x) := by
  have hν : ∀ ν, M * σ' ν * Mᴴ = ∑ μ, lorentzOf M μ ν • σ' μ := fun ν => by
    conv_lhs => rw [pauli_expand (M * σ' ν * Mᴴ)]
    rfl
  calc M * herm x * Mᴴ = ∑ ν, x ν • (M * σ' ν * Mᴴ) := by
        simp only [herm, Matrix.mul_sum, Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul]
    _ = ∑ ν, ∑ μ, (lorentzOf M μ ν * x ν) • σ' μ := by
        refine Finset.sum_congr rfl fun ν _ => ?_
        rw [hν, Finset.smul_sum]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [smul_smul, mul_comm]
    _ = ∑ μ, (∑ ν, lorentzOf M μ ν * x ν) • σ' μ := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.sum_smul]
    _ = herm (lorentzOf M *ᵥ x) := by
        simp only [herm, Matrix.mulVec, dotProduct]

/-! ### Lorentz matrices over `ℚ`, transported to `ℝ` -/

def η : Matrix (Fin 4) (Fin 4) ℚ := Matrix.diagonal ![1, -1, -1, -1]

def ηR : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![1, -1, -1, -1]

def checkLorentz (Λ : Matrix (Fin 4) (Fin 4) ℚ) : Bool :=
  decide (Λᵀ * η * Λ = η ∧ 0 < Λ 0 0 ∧ Λ.det = 1)

abbrev toR (Λ : Matrix (Fin 4) (Fin 4) ℚ) : Matrix (Fin 4) (Fin 4) ℝ := Λ.map (Rat.castHom ℝ)

theorem η_map : η.map (Rat.castHom ℝ) = ηR := by
  unfold η ηR
  rw [Matrix.diagonal_map (map_zero _)]
  congr 1
  funext i; fin_cases i <;> simp

/-- A `checkLorentz` certificate gives a proper orthochronous Lorentz matrix over `ℝ`:
`ΛᵀηΛ = η`, `Λ₀₀ > 0`, `det Λ = 1`. -/
theorem checkLorentz_sound {Λ : Matrix (Fin 4) (Fin 4) ℚ} (h : checkLorentz Λ = true) :
    (toR Λ)ᵀ * ηR * toR Λ = ηR ∧ 0 < toR Λ 0 0 ∧ (toR Λ).det = 1 := by
  obtain ⟨h1, h2, h3⟩ := of_decide_eq_true h
  refine ⟨?_, ?_, ?_⟩
  · have := congrArg (fun A => A.map (Rat.castHom ℝ)) h1
    simpa only [Matrix.map_mul, Matrix.transpose_map, η_map] using this
  · simpa using h2
  · rw [show (toR Λ).det = Rat.castHom ℝ Λ.det from (RingHom.map_det _ _).symm, h3, map_one]

/-- Minkowski form `⟨x, η x⟩` over `ℝ`. -/
def mink (x : Fin 4 → ℝ) : ℝ := x ⬝ᵥ (ηR *ᵥ x)

/-- Every certified Lorentz matrix preserves the Minkowski form. -/
theorem checkLorentz_preserves {Λ : Matrix (Fin 4) (Fin 4) ℚ} (h : checkLorentz Λ = true)
    (x : Fin 4 → ℝ) : mink (toR Λ *ᵥ x) = mink x := by
  have hη := (checkLorentz_sound h).1
  unfold mink
  rw [Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose,
    Matrix.vecMul_vecMul, ← Matrix.mul_assoc, hη, ← Matrix.dotProduct_mulVec]

/-! ### The spinor certificate -/

/-- Cast a rational matrix into `ℚ(i)`. -/
abbrev toQI (Λ : Matrix (Fin 4) (Fin 4) ℚ) : Matrix (Fin 4) (Fin 4) QI := Λ.map (fun q => (q : QI))

def checkSpin (M : M2) (Λ : Matrix (Fin 4) (Fin 4) ℚ) : Bool :=
  decide (M.det = 1 ∧ lorentzOf M = toQI Λ) && checkLorentz Λ

theorem checkSpin_sound {M : M2} {Λ : Matrix (Fin 4) (Fin 4) ℚ} (h : checkSpin M Λ = true) :
    M.det = 1 ∧ (∀ x, M * herm x * Mᴴ = herm (toQI Λ *ᵥ x)) ∧
      (toR Λ)ᵀ * ηR * toR Λ = ηR ∧ 0 < toR Λ 0 0 ∧ (toR Λ).det = 1 := by
  simp only [checkSpin, Bool.and_eq_true] at h
  obtain ⟨⟨hdet, hL⟩, hΛ⟩ := And.imp_left of_decide_eq_true h
  exact ⟨hdet, fun x => by rw [congr_herm, hL], checkLorentz_sound hΛ⟩

/-! ### `SL(2)`, `U(2)`, `SU(2)` transported to `ℂ` -/

def checkSL2 (M : M2) : Bool := decide (M.det = 1)

theorem checkSL2_sound {M : M2} (h : checkSL2 M = true) : (toCM M).det = 1 := by
  rw [toCM_det, of_decide_eq_true h, QI.toC_one]

/-- The certified element of `SL(2,ℂ)`. -/
def toSL2C (M : M2) (h : checkSL2 M = true) : Matrix.SpecialLinearGroup (Fin 2) ℂ :=
  ⟨toCM M, checkSL2_sound h⟩

def checkU2 (M : M2) : Bool := checkUnitary M

theorem checkU2_sound {M : M2} (h : checkU2 M = true) :
    toCM M ∈ Matrix.unitaryGroup (Fin 2) ℂ := unitary_C h

def checkSU2 (M : M2) : Bool := checkUnitary M && decide (M.det = 1)

theorem checkSU2_sound {M : M2} (h : checkSU2 M = true) :
    toCM M ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ := by
  simp only [checkSU2, Bool.and_eq_true] at h
  rw [Matrix.mem_specialUnitaryGroup_iff]
  exact ⟨unitary_C h.1, checkSL2_sound h.2⟩

/-! ### Worked certificates -/

/-- Boost along `z`: `M = diag(2, ½)`, rapidity `log 4`. -/
def boostM : M2 := !![2, 0; 0, (2 : QI)⁻¹]
def boostΛ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![17/8, 0, 0, 15/8; 0, 1, 0, 0; 0, 0, 1, 0; 15/8, 0, 0, 17/8]

theorem boost_cert : checkSpin boostM boostΛ = true := by decide +kernel

/-- Rotation by `π` about `z`: `M = diag(i, −i)`. -/
def rotZM : M2 := !![QI.I, 0; 0, -QI.I]
def rotZΛ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![1, 0, 0, 0; 0, -1, 0, 0; 0, 0, -1, 0; 0, 0, 0, 1]

theorem rotZ_cert : checkSpin rotZM rotZΛ = true := by decide +kernel
theorem rotZ_SU2 : checkSU2 rotZM = true := by decide +kernel

/-- Rotation about `y` with `cos(θ/2) = 3/5`, `sin(θ/2) = 4/5`. -/
def rotYM : M2 := !![3/5, -4/5; 4/5, 3/5]
def rotYΛ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![1, 0, 0, 0; 0, -7/25, 0, 24/25; 0, 0, 1, 0; 0, -24/25, 0, -7/25]

theorem rotY_cert : checkSpin rotYM rotYΛ = true := by decide +kernel
theorem rotY_SU2 : checkSU2 rotYM = true := by decide +kernel

/-- A wrong Lorentz matrix is rejected. -/
theorem boost_wrong : checkSpin boostM rotZΛ = false := by decide +kernel

end

end Custodes.Lorentz

