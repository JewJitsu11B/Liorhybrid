import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Quotient.Basic
import Mathlib.LinearAlgebra.Pi
import Mathlib.LinearAlgebra.Prod
import Challenge.Custodes_Matrix_Rank
-- Challenge definitions mirroring Custodes.Matrix.Smith, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Smith normal form certificates over `ℤ`: integer (co)homology with torsion

`checkSmith A U Uinv V Vinv d` certifies, for an integer `m × n` matrix `A`,
* `U * Uinv = 1`, `Uinv * U = 1`, `V * Vinv = 1`, `Vinv * V = 1` (two-sided integer inverses, so `U`,
  `V` are unimodular without any determinant computation);
* `U * A * V = smithDiag m n d`, the `m × n` matrix with `d₀, …, d_{r-1}` on the diagonal and zeros
  elsewhere, where `r = d.length ≤ min m n`;
* every `dᵢ > 0` and `dᵢ ∣ dᵢ₊₁`.

Soundness (`checkSmith_sound`): the cokernel `ℤ^m ⧸ range A` is `ℤ`-linearly (hence additively)
isomorphic to `(Π i < r, ℤ/dᵢ) × ℤ^(m-r)`. Also: `range A = Uinv (range D)` (`checkSmith_range`) and
`ker A = {x | (Vinv x)ⱼ = 0 for j < r}` (`checkSmith_ker`).

Worked example: `ℝP²` with the two-triangle Δ-complex (not simplicial; see `RP2Simplicial.lean` for
the 6-vertex simplicial model), `H²(ℝP²; ℤ) ≃ ℤ/2` (`rp2_H2_torsion`) and
`H¹(ℝP²; ℤ) = 0` (`rp2_H1_zero`). -/

namespace Custodes.Cert

open Matrix

/-- The `m × n` integer matrix with `d` on the diagonal and zeros elsewhere. -/
def smithDiag (m n : ℕ) (d : List ℤ) : Matrix (Fin m) (Fin n) ℤ :=
  Matrix.of fun i j => if (i : ℕ) = j then d.getD i 0 else 0

/-- `dᵢ ∣ dᵢ₊₁` for consecutive entries. -/
def divChain : List ℤ → Bool
  | a :: b :: t => (b % a == 0) && divChain (b :: t)
  | _ => true

lemma divChain_sound : ∀ {d : List ℤ}, divChain d = true → List.IsChain (· ∣ ·) d := sorry
variable {m n : ℕ}

def checkSmith (A : Matrix (Fin m) (Fin n) ℤ) (U Uinv : Matrix (Fin m) (Fin m) ℤ)
    (V Vinv : Matrix (Fin n) (Fin n) ℤ) (d : List ℤ) : Bool :=
  decide (U * Uinv = 1) && decide (Uinv * U = 1) && decide (V * Vinv = 1) && decide (Vinv * V = 1) &&
    decide (U * A * V = smithDiag m n d) && decide (d.length ≤ m) && decide (d.length ≤ n) &&
    d.all (fun x => decide (0 < x)) && divChain d

/-- The data a passing `checkSmith` gives, as propositions. -/
structure SmithFacts (A : Matrix (Fin m) (Fin n) ℤ) (U Uinv : Matrix (Fin m) (Fin m) ℤ)
    (V Vinv : Matrix (Fin n) (Fin n) ℤ) (d : List ℤ) : Prop where
  hU : U * Uinv = 1
  hU' : Uinv * U = 1
  hV : V * Vinv = 1
  hV' : Vinv * V = 1
  hD : U * A * V = smithDiag m n d
  hm : d.length ≤ m
  hn : d.length ≤ n
  pos : ∀ i : ℕ, i < d.length → 0 < d.getD i 0
  dvd : List.IsChain (· ∣ ·) d

lemma checkSmith_facts {A : Matrix (Fin m) (Fin n) ℤ} {U Uinv : Matrix (Fin m) (Fin m) ℤ}
    {V Vinv : Matrix (Fin n) (Fin n) ℤ} {d : List ℤ} (h : checkSmith A U Uinv V Vinv d = true) :
    SmithFacts A U Uinv V Vinv d := sorry
lemma getD_ge {l : List ℤ} {i : ℕ} (h : l.length ≤ i) : l.getD i 0 = 0 := sorry
lemma smithDiag_mulVec {d : List ℤ} (hn : d.length ≤ n) (y : Fin n → ℤ) (i : Fin m) :
    (smithDiag m n d *ᵥ y) i =
      if h : (i : ℕ) < d.length then d.getD i 0 * y ⟨i, by omega⟩ else 0 := sorry
/-- The linear automorphism of `ℤ^k` given by a matrix with a two-sided integer inverse. -/
def matEquiv {k : ℕ} (P Pinv : Matrix (Fin k) (Fin k) ℤ) (h : P * Pinv = 1) (h' : Pinv * P = 1) :
    (Fin k → ℤ) ≃ₗ[ℤ] (Fin k → ℤ) :=
  LinearEquiv.ofLinearMap (toLin' P) (toLin' Pinv)
    (by rw [← toLin'_mul, h, toLin'_one]) (by rw [← toLin'_mul, h', toLin'_one])

/-- The target of the cokernel isomorphism: `(Π i < r, ℤ/dᵢ) × ℤ^(m-r)`. -/
abbrev SmithCoker (m : ℕ) (d : List ℤ) : Type :=
  ((i : Fin d.length) → ZMod (d.getD i 0).toNat) × (Fin (m - d.length) → ℤ)

/-- Coordinatewise reduction `ℤ^m → (Π i < r, ℤ/dᵢ) × ℤ^(m-r)`. -/
def smithProj (d : List ℤ) (hm : d.length ≤ m) : (Fin m → ℤ) →ₗ[ℤ] SmithCoker m d :=
  LinearMap.prod
    (LinearMap.pi fun i => (Int.castAddHom (ZMod (d.getD i 0).toNat)).toIntLinearMap ∘ₗ
      LinearMap.proj (Fin.castLE hm i))
    (LinearMap.pi fun j => LinearMap.proj ⟨d.length + j, by omega⟩)

@[simp] lemma smithProj_fst {d : List ℤ} (hm : d.length ≤ m) (x : Fin m → ℤ) (i : Fin d.length) :
    (smithProj d hm x).1 i = ((x (Fin.castLE hm i) : ℤ) : ZMod (d.getD i 0).toNat) := sorry
@[simp] lemma smithProj_snd {d : List ℤ} (hm : d.length ≤ m) (x : Fin m → ℤ)
    (j : Fin (m - d.length)) : (smithProj d hm x).2 j = x ⟨d.length + j, by omega⟩ := sorry
lemma smithProj_surjective (d : List ℤ) (hm : d.length ≤ m) :
    Function.Surjective (smithProj d hm) := sorry
lemma smithProj_ker {d : List ℤ} (hm : d.length ≤ m) (hn : d.length ≤ n)
    (pos : ∀ i : ℕ, i < d.length → 0 < d.getD i 0) :
    LinearMap.ker (smithProj d hm) = LinearMap.range (toLin' (smithDiag m n d)) := sorry
variable {A : Matrix (Fin m) (Fin n) ℤ} {U Uinv : Matrix (Fin m) (Fin m) ℤ}
  {V Vinv : Matrix (Fin n) (Fin n) ℤ} {d : List ℤ}

/-- `U` carries `range A` onto `range D`. -/
lemma SmithFacts.map_range (hf : SmithFacts A U Uinv V Vinv d) :
    (LinearMap.range (toLin' A)).map (toLin' U) = LinearMap.range (toLin' (smithDiag m n d)) := sorry
/-- (a) `range A = Uinv (range D)`. -/
lemma checkSmith_range (h : checkSmith A U Uinv V Vinv d = true) :
    LinearMap.range (toLin' A) = (LinearMap.range (toLin' (smithDiag m n d))).map (toLin' Uinv) := sorry
/-- **Soundness.** A passing Smith certificate gives `ℤ^m ⧸ range A ≃ₗ[ℤ] (Π i < r, ℤ/dᵢ) × ℤ^(m-r)`. -/
noncomputable def checkSmith_equiv (h : checkSmith A U Uinv V Vinv d = true) :
    ((Fin m → ℤ) ⧸ LinearMap.range (toLin' A)) ≃ₗ[ℤ] SmithCoker m d :=
  have hf := checkSmith_facts h
  (Submodule.Quotient.equiv _ _ (matEquiv U Uinv hf.hU hf.hU') hf.map_range).trans
    ((Submodule.quotEquivOfEq _ _ (smithProj_ker hf.hm hf.hn hf.pos).symm).trans
      ((smithProj d hf.hm).quotKerEquivOfSurjective (smithProj_surjective d hf.hm)))

lemma checkSmith_sound_challenge_stmt (h : checkSmith A U Uinv V Vinv d = true) :
    Nonempty (((Fin m → ℤ) ⧸ LinearMap.range (toLin' A)) ≃ₗ[ℤ]
      ((i : Fin d.length) → ZMod (d.getD i 0).toNat) × (Fin (m - d.length) → ℤ)) ∧
    (∀ i : ℕ, i < d.length → 0 < d.getD i 0) ∧ List.IsChain (· ∣ ·) d := sorry
/-- Kernel: `A x = 0 ↔ (Vinv x)ⱼ = 0` for every `j < r`. -/
lemma checkSmith_ker (h : checkSmith A U Uinv V Vinv d = true) (x : Fin n → ℤ) :
    x ∈ LinearMap.ker (toLin' A) ↔ ∀ j : Fin n, (j : ℕ) < d.length → (Vinv *ᵥ x) j = 0 := sorry
/-! ### Worked example: `ℝP²`

Δ-complex structure (Hatcher, §2.1): the square `P₀P₁P₂P₃` (counterclockwise from the lower left)
with bottom `P₀→P₁` glued to top `P₂→P₃` (edge `a`) and right `P₂→P₁` glued to left `P₀→P₃`
(edge `b`), cut by the diagonal `P₀→P₂` (edge `c`).
* 0-cells: `v = [P₀] = [P₂]`, `w = [P₁] = [P₃]`.
* 1-cells: `a = [v,w]`, `b = [v,w]`, `c = [v,v]`; `∂a = ∂b = w - v`, `∂c = 0`.
* 2-cells: `U = [P₀,P₂,P₁]`, `L = [P₀,P₂,P₃]` (vertex orders compatible with every edge);
  `∂U = [P₂P₁] - [P₀P₁] + [P₀P₂] = -a + b + c`, `∂L = [P₂P₃] - [P₀P₃] + [P₀P₂] = a - b + c`.

Cochains are dual bases, so `δ⁰ = ∂₁ᵀ` (rows `a,b,c`; columns `v,w`) and `δ¹ = ∂₂ᵀ` (rows `U,L`;
columns `a,b,c`). There are no 3-cells, so `H² = ℤ² ⧸ range δ¹` and `H¹ = ker δ¹ ⧸ range δ⁰`. -/

def rp2δ0 : Matrix (Fin 3) (Fin 2) ℤ := !![-1, 1; -1, 1; 0, 0]
def rp2δ1 : Matrix (Fin 2) (Fin 3) ℤ := !![-1, 1, 1; 1, -1, 1]

def rp2U : Matrix (Fin 2) (Fin 2) ℤ := !![-1, 0; 1, 1]
def rp2Uinv : Matrix (Fin 2) (Fin 2) ℤ := !![-1, 0; 1, 1]
def rp2V : Matrix (Fin 3) (Fin 3) ℤ := !![1, 1, 1; 0, 0, 1; 0, 1, 0]
def rp2Vinv : Matrix (Fin 3) (Fin 3) ℤ := !![1, -1, -1; 0, 0, 1; 0, 1, 0]
def rp2d : List ℤ := [1, 2]

lemma rp2_cochain : rp2δ1 * rp2δ0 = 0 := sorry
lemma rp2_smith : checkSmith rp2δ1 rp2U rp2Uinv rp2V rp2Vinv rp2d = true := sorry
/-- A wrong invariant-factor list is rejected. -/
lemma rp2_smith_bad : checkSmith rp2δ1 rp2U rp2Uinv rp2V rp2Vinv [1, 1] = false := sorry
/-- `H²(ℝP²; ℤ) = ℤ² ⧸ range δ¹ ≃ ℤ/2`. -/
lemma rp2_H2_torsion_challenge_stmt :
    Nonempty (((Fin 2 → ℤ) ⧸ LinearMap.range (toLin' rp2δ1)) ≃ₗ[ℤ] ZMod 2) := sorry
/-- Additive form of `rp2_H2_torsion`. -/
lemma rp2_H2_torsion_add :
    Nonempty (((Fin 2 → ℤ) ⧸ LinearMap.range (toLin' rp2δ1)) ≃+ ZMod 2) := sorry
/-- `H¹(ℝP²; ℤ) = 0`: every integer 1-cocycle is a coboundary. -/
lemma rp2_H1_zero_challenge_stmt : LinearMap.ker (toLin' rp2δ1) = LinearMap.range (toLin' rp2δ0) := sorry
end Custodes.Cert

