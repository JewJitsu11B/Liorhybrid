import Custodes.Matrix.Rank

/-! # Hodge Laplacians and certified Betti numbers

For a chain complex `C₂ →∂₂ C₁ →∂₁ C₀` over `ℚ`, `checkChain ∂₁ ∂₂` certifies `∂₁ ∂₂ = 0`, and the
Hodge 1-Laplacian `L₁ = ∂₁ᵀ ∂₁ + ∂₂ ∂₂ᵀ` has `dim ker L₁ = b₁`; a `checkNullity` certificate on `L₁`
certifies `b₁`. Worked example: the triangle of `docs/paper/nlemmas/Hodge.lean`
(same orientation). -/

namespace Custodes.Hodge

open Matrix Custodes.Cert

variable {n0 n1 n2 : ℕ}

def checkChain (d1 : Matrix (Fin n0) (Fin n1) ℚ) (d2 : Matrix (Fin n1) (Fin n2) ℚ) : Bool :=
  decide (d1 * d2 = 0)

theorem checkChain_sound {d1 : Matrix (Fin n0) (Fin n1) ℚ} {d2 : Matrix (Fin n1) (Fin n2) ℚ}
    (h : checkChain d1 d2 = true) : d1 * d2 = 0 := of_decide_eq_true h

def L1 (d1 : Matrix (Fin n0) (Fin n1) ℚ) (d2 : Matrix (Fin n1) (Fin n2) ℚ) :
    Matrix (Fin n1) (Fin n1) ℚ := d1ᵀ * d1 + d2 * d2ᵀ

/-! ### Triangle: hollow (`b₁ = 1`) and filled (`b₁ = 0`) -/

def d1 : Matrix (Fin 3) (Fin 3) ℚ := !![-1, -1, 0; 1, 0, -1; 0, 1, 1]
def d2 : Matrix (Fin 3) (Fin 1) ℚ := !![1; -1; 1]
def d2zero : Matrix (Fin 3) (Fin 0) ℚ := 0

theorem triangle_chain : checkChain d1 d2 = true := by decide +kernel

/-- Hollow triangle: kernel spanned by the circulation `(1, −1, 1)`; the range is witnessed by
`L₁ e₀, L₁ e₁` and the inverse of their top `2×2` block `[[2,1],[1,2]]`. -/
def hN : Matrix (Fin 3) (Fin 1) ℚ := !![1; -1; 1]
def hP : Matrix (Fin 1) (Fin 3) ℚ := !![1, 0, 0]
def hQ : Matrix (Fin 3) (Fin 2) ℚ := !![1, 0; 0, 1; 0, 0]
def hR : Matrix (Fin 2) (Fin 3) ℚ := !![2/3, -1/3, 0; -1/3, 2/3, 0]

theorem hollow_b1 : checkNullity (L1 d1 d2zero) hN hP hQ hR = true := by decide +kernel

theorem hollow_betti1 : Module.finrank ℚ (LinearMap.ker (toLin' (L1 d1 d2zero))) = 1 :=
  (checkNullity_sound hollow_b1).1

/-- A wrong range witness is rejected. -/
theorem hollow_bad_R :
    checkNullity (L1 d1 d2zero) hN hP hQ (!![1/3, 0, 0; 0, 1/3, 0] : Matrix (Fin 2) (Fin 3) ℚ)
      = false := by decide +kernel

/-- Filled triangle: `L₁ = 3·1`, kernel `0`. -/
def fN : Matrix (Fin 3) (Fin 0) ℚ := 0
def fP : Matrix (Fin 0) (Fin 3) ℚ := 0
def fQ : Matrix (Fin 3) (Fin 3) ℚ := 1
def fR : Matrix (Fin 3) (Fin 3) ℚ := !![1/3, 0, 0; 0, 1/3, 0; 0, 0, 1/3]

theorem filled_b1 : checkNullity (L1 d1 d2) fN fP fQ fR = true := by decide +kernel

theorem filled_betti1 : Module.finrank ℚ (LinearMap.ker (toLin' (L1 d1 d2))) = 0 :=
  (checkNullity_sound filled_b1).1

end Custodes.Hodge
