import Custodes.Algebra.Pauli

/-! # Kronecker products `ℂ² ⊗ ℂ²` and partial traces

Conventions follow `CalChecks/Entanglement.lean`: the carrier `J` is vectorised as
`|J⟩⟩ = Σ J_{ij} |i⟩|j⟩` (index pair `(i, j)`), and the partial trace over the second factor of
`|J⟩⟩⟨⟨J|` is the closure `J J†`.

Certificates: `checkKron` (`A ⊗ₖ B = C`), `checkPtrace` (`Tr₂ ρ = R`); both transported to `ℂ`. -/

namespace Custodes.Kron

open Matrix Custodes.Cert
open scoped Kronecker

set_option linter.unusedSectionVars false

noncomputable section

variable {K : Type*} [Field K] [StarRing K]
variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Partial trace over the second tensor factor. -/
def ptrace2 (ρ : Matrix (m × n) (m × n) K) : Matrix m m K :=
  Matrix.of fun i k => ∑ j, ρ (i, j) (k, j)

/-- Partial trace over the first tensor factor. -/
def ptrace1 (ρ : Matrix (m × n) (m × n) K) : Matrix n n K :=
  Matrix.of fun j l => ∑ i, ρ (i, j) (i, l)

theorem ptrace2_kronecker (A : Matrix m m K) (B : Matrix n n K) :
    ptrace2 (A ⊗ₖ B) = B.trace • A := by
  refine Matrix.ext fun i k => ?_
  simp [ptrace2, trace, ← Finset.mul_sum, mul_comm]

theorem ptrace1_kronecker (A : Matrix m m K) (B : Matrix n n K) :
    ptrace1 (A ⊗ₖ B) = A.trace • B := by
  refine Matrix.ext fun j l => ?_
  simp [ptrace1, trace, ← Finset.sum_mul]

theorem trace_ptrace2 (ρ : Matrix (m × n) (m × n) K) : (ptrace2 ρ).trace = ρ.trace := by
  simp [ptrace2, trace, Fintype.sum_prod_type]

/-- Vectorisation `|J⟩⟩`. -/
def vecJ (J : Matrix m n K) : m × n → K := fun p => J p.1 p.2

/-- `Tr₂ |J⟩⟩⟨⟨J| = J J†`. -/
theorem ptrace2_vecJ (J : Matrix m n K) :
    ptrace2 (vecMulVec (vecJ J) (star (vecJ J))) = J * Jᴴ := by
  refine Matrix.ext fun i k => ?_
  simp [ptrace2, vecJ, vecMulVec_apply, Matrix.mul_apply, conjTranspose_apply]

/-- `Tr₁ |J⟩⟩⟨⟨J| = (J† J)ᵀ`. -/
theorem ptrace1_vecJ (J : Matrix m n K) :
    ptrace1 (vecMulVec (vecJ J) (star (vecJ J))) = (Jᴴ * J)ᵀ := by
  refine Matrix.ext fun j l => ?_
  simp [ptrace1, vecJ, vecMulVec_apply, Matrix.mul_apply, conjTranspose_apply, mul_comm]

/-- `(A ⊗ B) |J⟩⟩ = |A J Bᵀ⟩⟩`. -/
theorem kronecker_mulVec_vecJ (A : Matrix m m K) (B : Matrix n n K) (J : Matrix m n K) :
    (A ⊗ₖ B) *ᵥ vecJ J = vecJ (A * J * Bᵀ) := by
  funext p
  simp only [mulVec, dotProduct, vecJ, Matrix.mul_apply, transpose_apply,
    Fintype.sum_prod_type, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by
    rw [kroneckerMap_apply]; ring

/-- Closure of a product carrier: `(A⊗B)(A⊗B)† = AA† ⊗ BB†`. -/
theorem closure_kronecker (A : Matrix m m K) (B : Matrix n n K) :
    (A ⊗ₖ B) * (A ⊗ₖ B)ᴴ = (A * Aᴴ) ⊗ₖ (B * Bᴴ) := by
  rw [conjTranspose_kronecker, ← mul_kronecker_mul]

/-! ### Certificates over `ℚ(i)` with transport to `ℂ` -/

variable {p q : ℕ}

def checkKron (A : Matrix (Fin p) (Fin p) QI) (B : Matrix (Fin q) (Fin q) QI)
    (C : Matrix (Fin p × Fin q) (Fin p × Fin q) QI) : Bool :=
  decide (A ⊗ₖ B = C)

def checkPtrace (ρ : Matrix (Fin p × Fin q) (Fin p × Fin q) QI) (R : Matrix (Fin p) (Fin p) QI) :
    Bool := decide (ptrace2 ρ = R)

lemma toCM_kronecker (A : Matrix (Fin p) (Fin p) QI) (B : Matrix (Fin q) (Fin q) QI) :
    toCM (A ⊗ₖ B) = toCM A ⊗ₖ toCM B := by
  refine Matrix.ext fun i j => ?_
  simp [kronecker_apply, QI.toC_mul]

lemma toCM_ptrace2 (ρ : Matrix (Fin p × Fin q) (Fin p × Fin q) QI) :
    toCM (ptrace2 ρ) = ptrace2 (toCM ρ) := by
  refine Matrix.ext fun i k => ?_
  simp only [ptrace2, Matrix.map_apply, Matrix.of_apply]
  exact map_sum QI.toCHom (fun j => ρ (i, j) (k, j)) Finset.univ

theorem checkKron_sound {A : Matrix (Fin p) (Fin p) QI} {B : Matrix (Fin q) (Fin q) QI}
    {C : Matrix (Fin p × Fin q) (Fin p × Fin q) QI} (h : checkKron A B C = true) :
    toCM A ⊗ₖ toCM B = toCM C := by
  rw [← toCM_kronecker, of_decide_eq_true h]

theorem checkPtrace_sound {ρ : Matrix (Fin p × Fin q) (Fin p × Fin q) QI}
    {R : Matrix (Fin p) (Fin p) QI} (h : checkPtrace ρ R = true) :
    ptrace2 (toCM ρ) = toCM R := by
  rw [← toCM_ptrace2, of_decide_eq_true h]

/-! ### Worked certificates on `ℂ² ⊗ ℂ²` -/

open Custodes.Pauli in
/-- `σx ⊗ σz` and its partial traces: `Tr₂ = tr σz · σx = 0`. -/
theorem σx_σz_ptrace : checkPtrace (σx ⊗ₖ σz) 0 = true := by decide +kernel

/-- Bell state `|Φ⁺⟩⟨Φ⁺|` (unnormalised, `J = 1`): reduced state is `1`. -/
def bellJ : Matrix (Fin 2) (Fin 2) QI := 1

theorem bell_ptrace :
    checkPtrace (vecMulVec (vecJ bellJ) (star (vecJ bellJ))) 1 = true := by decide +kernel

/-- Product state `J = |0⟩⟨0|`: reduced state is the pure projector. -/
def prodJ : Matrix (Fin 2) (Fin 2) QI := !![1, 0; 0, 0]

theorem prod_ptrace :
    checkPtrace (vecMulVec (vecJ prodJ) (star (vecJ prodJ))) !![1, 0; 0, 0] = true := by
  decide +kernel

end

end Custodes.Kron
