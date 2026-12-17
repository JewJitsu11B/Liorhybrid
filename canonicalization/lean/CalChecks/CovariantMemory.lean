/-
Covariant memory closure: matrix-state, transport and coupling identities cited in
docs/paper/covariant_memory_closure/covariant_memory_closure.tex (Appendix A maps each declaration
to the statement it is cited for).
-/
import Mathlib

namespace CalChecks.CovMem

open Matrix Complex
open scoped ComplexOrder

/-- 2 × 2 complex matrices. -/
abbrev M2 := Matrix (Fin 2) (Fin 2) ℂ

/-- The matrix q⁰ I + qⁱ σᵢ, written out in the standard Pauli basis. -/
def pauliCombo (q0 q1 q2 q3 : ℂ) : M2 :=
  !![q0 + q3, q1 - I * q2; q1 + I * q2, q0 - q3]

/-- det (J J†) = |det J|². -/
theorem det_Q_eq_normSq (J : M2) : (J * Jᴴ).det = (normSq J.det : ℂ) := by
  rw [det_mul, det_conjTranspose]
  exact mul_conj J.det

/-- On unit-determinant amplitudes the image Q = J J† has unit determinant. -/
theorem det_Q_of_det_one (J : M2) (hJ : J.det = 1) : (J * Jᴴ).det = 1 := by
  rw [det_Q_eq_normSq, hJ]; simp

/-- Equation (1): det (q⁰ I + qⁱ σᵢ) = (q⁰)² − Σ (qⁱ)². -/
theorem det_pauliCombo (q0 q1 q2 q3 : ℂ) :
    (pauliCombo q0 q1 q2 q3).det = q0 ^ 2 - q1 ^ 2 - q2 ^ 2 - q3 ^ 2 := by
  simp only [pauliCombo, det_fin_two_of]
  ring_nf
  rw [I_sq]
  ring

/-- SL(2, ℂ) congruence preserves the determinant. -/
theorem det_congr_of_det_one (A Q : M2) (hA : A.det = 1) : (A * Q * Aᴴ).det = Q.det := by
  rw [det_mul, det_mul, det_conjTranspose, hA]; simp

/-- The normalised congruence has unit trace wherever it is defined. -/
theorem trace_normalised_congr (A ρ : M2) (h : (A * ρ * Aᴴ).trace ≠ 0) :
    (((A * ρ * Aᴴ).trace)⁻¹ • (A * ρ * Aᴴ)).trace = 1 := by
  rw [trace_smul, smul_eq_mul, inv_mul_cancel₀ h]

/-- 1 + iωτ never vanishes for real ω, τ. -/
theorem one_add_I_mul_ne_zero (ω τ : ℝ) : (1 + I * ω * τ : ℂ) ≠ 0 := by
  intro h
  have := congrArg Complex.re h
  simp at this

/-- Equation (4): with Ṁ = iω M, the amplitude 1/(1 + iωτ) solves τ Ṁ + M = J. -/
theorem harmonic_residual (ω τ : ℝ) :
    (τ : ℂ) * (I * ω) * (1 / (1 + I * ω * τ)) + 1 / (1 + I * ω * τ) = 1 := by
  have h := one_add_I_mul_ne_zero ω τ
  have e : (τ : ℂ) * (I * ω) * (1 / (1 + I * ω * τ)) + 1 / (1 + I * ω * τ)
      = (1 + I * ω * τ) * (1 / (1 + I * ω * τ)) := by ring
  rw [e, mul_one_div_cancel h]

/-- Every commutator is traceless. -/
theorem trace_commutator (X Y : M2) : (X * Y - Y * X).trace = 0 := by
  rw [trace_sub, trace_mul_comm, sub_self]

/-- Commutators of commutators are traceless. -/
theorem trace_nested_commutator (X Y : M2) :
    (X * (X * Y - Y * X) - (X * Y - Y * X) * X).trace = 0 :=
  trace_commutator X (X * Y - Y * X)

/-- Transport closure for commuting segment connections: e^X e^Y = e^(X+Y). -/
theorem exp_closure_of_commute (X Y : M2) (h : Commute X Y) :
    NormedSpace.exp (X + Y) = NormedSpace.exp X * NormedSpace.exp Y :=
  Matrix.exp_add_of_commute X Y h

/-- Gauge covariance of the commutator curvature under conjugation by an invertible g. -/
theorem curvature_covariant (g gi X Y : M2) (hg : gi * g = 1) :
    (g * X * gi) * (g * Y * gi) - (g * Y * gi) * (g * X * gi) = g * (X * Y - Y * X) * gi := by
  have e1 : (g * X * gi) * (g * Y * gi) = g * X * (gi * g) * Y * gi := by
    simp only [Matrix.mul_assoc]
  have e2 : (g * Y * gi) * (g * X * gi) = g * Y * (gi * g) * X * gi := by
    simp only [Matrix.mul_assoc]
  rw [e1, e2, hg]
  simp only [Matrix.mul_one, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]

/-- The cubic expansion used in the linearisation of λφ³ about a constant background v. -/
theorem cubic_expansion (v η : ℝ) :
    (v + η) ^ 3 = v ^ 3 + 3 * v ^ 2 * η + 3 * v * η ^ 2 + η ^ 3 := by ring

/-- For λ > 0 the potential m²φ²/2 + λφ⁴/4 is bounded below by −m⁴/(4λ). -/
theorem quartic_bounded_below (m2 l φ : ℝ) (hl : 0 < l) :
    -(m2 ^ 2) / (4 * l) ≤ m2 * φ ^ 2 / 2 + l * φ ^ 4 / 4 := by
  have key : m2 * φ ^ 2 / 2 + l * φ ^ 4 / 4 + m2 ^ 2 / (4 * l) = (l * φ ^ 2 + m2) ^ 2 / (4 * l) := by
    field_simp
    ring
  have hnn : 0 ≤ (l * φ ^ 2 + m2) ^ 2 / (4 * l) := by positivity
  have : -(m2 ^ 2) / (4 * l) = -(m2 ^ 2 / (4 * l)) := by ring
  linarith

/-- The transpose preserves trace. -/
theorem trace_transpose_eq (ρ : M2) : ρᵀ.trace = ρ.trace := trace_transpose ρ

/-- The transpose preserves positive semidefiniteness. -/
theorem posSemidef_transpose (ρ : M2) (h : ρ.PosSemidef) : ρᵀ.PosSemidef := h.transpose

/-- Bloch eigenvalues: det (ρ − μ I) for ρ = (I + r·σ)/2. -/
theorem bloch_charpoly (r1 r2 r3 μ : ℝ) :
    (pauliCombo ((1 / 2 : ℂ) - μ) (r1 / 2) (r2 / 2) (r3 / 2)).det
      = ((1 - 2 * μ) ^ 2 - (r1 ^ 2 + r2 ^ 2 + r3 ^ 2)) / 4 := by
  rw [det_pauliCombo]
  ring

/-- The effective generator H = [[1, 1], [0, 1]]. -/
def Heff : M2 := !![1, 1; 0, 1]

/-- The spectrum of H is real: det (H − μ I) = (1 − μ)². -/
theorem Heff_charpoly (μ : ℂ) : (Heff - μ • (1 : M2)).det = (1 - μ) ^ 2 := by
  simp only [Heff, det_fin_two]
  simp [Matrix.sub_apply]
  ring

/-- Matching the reference coupling: with ξ = g⁻² − 4π², (4π² + ξ)⁻¹ = g². -/
theorem coupling_match (g : ℝ) :
    (4 * Real.pi ^ 2 + (g⁻¹ ^ 2 - 4 * Real.pi ^ 2))⁻¹ = g ^ 2 := by
  have : 4 * Real.pi ^ 2 + (g⁻¹ ^ 2 - 4 * Real.pi ^ 2) = g⁻¹ ^ 2 := by ring
  rw [this, inv_pow, inv_inv]

#print axioms det_Q_eq_normSq
#print axioms det_Q_of_det_one
#print axioms det_pauliCombo
#print axioms det_congr_of_det_one
#print axioms trace_normalised_congr
#print axioms one_add_I_mul_ne_zero
#print axioms harmonic_residual
#print axioms trace_commutator
#print axioms trace_nested_commutator
#print axioms exp_closure_of_commute
#print axioms curvature_covariant
#print axioms cubic_expansion
#print axioms quartic_bounded_below
#print axioms trace_transpose_eq
#print axioms posSemidef_transpose
#print axioms bloch_charpoly
#print axioms Heff_charpoly
#print axioms coupling_match

end CalChecks.CovMem
