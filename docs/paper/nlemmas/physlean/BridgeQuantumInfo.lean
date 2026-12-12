import QuantumInfo.States.Mixed.MState
import PhyslibAlpha.ClassicalFieldTheory.GaugeTheory.LocalGaugeData.SU.GellMann

/-!
# Cross-check of Propositions 3.8 and 3.9 (states, Born weights) against PhysLean's QuantumInfo

The paper's state of a carrier is `ω = G / tr G` with `G = ΨΨ†`, its Born weights are `diag ω`
(Prop 3.8), the `SU(3)`-fixed state is `I/3` (Prop 3.8(d)), and Prop 3.9 says
`I/3 − (1/√3)λ₈ = diag(0, 0, 1)` is a pure state while `I/3 + (1/√3)λ₈` is not a state.
QuantumInfo's `MState d` is a positive semidefinite Hermitian matrix of trace one; `MState.pure ψ`
is `|ψ⟩⟨ψ|` for a unit `Ket`, `Ket.normalize` normalises a nonzero vector, `MState.uniform` is
the maximally mixed state. We prove that these are the paper's objects.
-/

open Matrix ComplexConjugate
open scoped ComplexOrder

namespace PhysleanBridge

noncomputable section

/-- **Prop 3.8(b), cross-checked.** For a carrier `ψ ∈ ℂ³ ∖ {0}`, QuantumInfo's pure state of the
normalised ket is the paper's state `ω = ψψ† / tr(ψψ†)`, `tr(ψψ†) = Σ|ψ_x|²`; in particular its
diagonal (the Born weights) is `|ψ_i|² / ‖ψ‖²`, the moment map `μ(ψ/‖ψ‖)`. -/
theorem pure_normalize_eq_closure_state (ψ : Fin 3 → ℂ) (h : ∃ x, ψ x ≠ 0) (i j : Fin 3) :
    (MState.pure (Ket.normalize ψ h)).m i j =
      (vecMulVec ψ (star ψ)) i j / ((vecMulVec ψ (star ψ)).trace) ∧
    (vecMulVec ψ (star ψ)).trace = ((∑ x, ‖ψ x‖ ^ 2 : ℝ) : ℂ) ∧
    (MState.pure (Ket.normalize ψ h)).m i i = ((‖ψ i‖ ^ 2 / ∑ x, ‖ψ x‖ ^ 2 : ℝ) : ℂ) := by
  set S : ℝ := ∑ x, ‖ψ x‖ ^ 2 with hS
  have hS0 : 0 ≤ S := by positivity
  have htr : (vecMulVec ψ (star ψ)).trace = (S : ℂ) := by
    simp only [trace, diag, vecMulVec_apply, Pi.star_apply, RCLike.star_def, hS]
    push_cast
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]; push_cast; ring
  have hsq : ((Real.sqrt S : ℝ) : ℂ) * ((Real.sqrt S : ℝ) : ℂ) = (S : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt hS0]
  have hent : ∀ a b, (MState.pure (Ket.normalize ψ h)).m a b = ψ a * conj (ψ b) / (S : ℂ) := by
    intro a b
    rw [MState.pure_apply]
    change (ψ a / ((Real.sqrt S : ℝ) : ℂ)) * conj (ψ b / ((Real.sqrt S : ℝ) : ℂ)) = _
    rw [map_div₀, Complex.conj_ofReal, div_mul_div_comm, hsq]
  refine ⟨?_, htr, ?_⟩
  · rw [hent, htr, vecMulVec_apply]; rfl
  · rw [hent, Complex.mul_conj, Complex.normSq_eq_norm_sq]; push_cast; ring

/-- **Prop 3.8(d), cross-checked.** QuantumInfo's maximally mixed qutrit state is `I/3`. -/
theorem uniform_eq_third : (MState.uniform : MState (Fin 3)).m = (3 : ℂ)⁻¹ • (1 : Matrix _ _ ℂ) := by
  ext i j
  change (MState.ofClassical (d := Fin 3) ProbDistribution.uniform).M.mat i j = _
  rw [MState.coe_ofClassical, HermitianMat.diagonal_mat]
  by_cases hij : i = j
  · subst hij
    simp [ProbDistribution.uniform_def]
  · simp [hij]

/-- PhysLean's `λ₈ = (1/√3) diag(1, 1, −2)`. -/
lemma lambda8_eq : GellMann.matrix (N := 3) (.inr (.inr 1)) =
    ((Real.sqrt 3 : ℂ))⁻¹ • diagonal ![1, 1, -2] := by
  have hn : (GellMann.diagNorm (N := 3) 1 : ℂ) = ((Real.sqrt 3 : ℂ))⁻¹ := by
    rw [GellMann.diagNorm, ← Complex.ofReal_inv, ← Real.sqrt_inv]; norm_num
  ext m n; fin_cases m <;> fin_cases n <;> simp [GellMann.matrix, hn, GellMann.diagProfile]

/-- **Prop 3.9, cross-checked with both libraries.** With PhysLean's `λ₈`:
`I/3 = MState.uniform`, `I/3 − (1/√3)λ₈` is QuantumInfo's pure state `|e₃⟩⟨e₃|`
(`Ket.basis 2`), and no `MState` equals `I/3 + (1/√3)λ₈`. -/
theorem prop39_states :
    let l8 := GellMann.matrix (N := 3) (.inr (.inr 1))
    (MState.uniform : MState (Fin 3)).m = (3 : ℂ)⁻¹ • (1 : Matrix _ _ ℂ) ∧
    (3 : ℂ)⁻¹ • (1 : Matrix (Fin 3) (Fin 3) ℂ) - ((Real.sqrt 3 : ℂ))⁻¹ • l8 =
        (MState.pure (Ket.basis (2 : Fin 3))).m ∧
    ∀ ρ : MState (Fin 3), ρ.m ≠ (3 : ℂ)⁻¹ • (1 : Matrix (Fin 3) (Fin 3) ℂ) +
        ((Real.sqrt 3 : ℂ))⁻¹ • l8 := by
  intro l8
  have h3 : ((Real.sqrt 3 : ℂ))⁻¹ * ((Real.sqrt 3 : ℂ))⁻¹ = (3 : ℂ)⁻¹ := by
    rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
  have hl : l8 = _ := lambda8_eq
  refine ⟨uniform_eq_third, ?_, fun ρ hρ => ?_⟩
  · rw [hl]
    have hb : ∀ k : Fin 3, (Ket.basis (2 : Fin 3)) k = if 2 = k then 1 else 0 :=
      fun _ => by rw [Ket.apply, Ket.basis]; dsimp only; congr 1
    ext m n
    rw [MState.pure_apply, hb, hb]
    fin_cases m <;> fin_cases n <;> simp [smul_smul, h3]
    norm_num
  · have h22 : ρ.m 2 2 = (3 : ℂ)⁻¹ - 2 * (3 : ℂ)⁻¹ := by
      rw [hρ, hl]; simp [smul_smul, h3]; ring
    have := ρ.psd.diag_nonneg (i := 2)
    rw [h22] at this
    norm_num [Complex.le_def] at this

end

end PhysleanBridge

#print axioms PhysleanBridge.pure_normalize_eq_closure_state
#print axioms PhysleanBridge.uniform_eq_third
#print axioms PhysleanBridge.lambda8_eq
#print axioms PhysleanBridge.prop39_states
