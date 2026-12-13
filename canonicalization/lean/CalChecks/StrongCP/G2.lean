/-
Strong CP paper, module S2: the colour algebra at the G2 rung (Lemma 3, checks A1-A5).

Conventions.  Imaginary octonions are modelled as `ℝ⁷ = Fin 7 → ℝ`; the paper's units
`e1, …, e7` are the indices `0, …, 6`.  The associative three-form is fixed by the
multiplication triples (`eᵢ eⱼ = e_k`, cyclically)

  123, 145, 176, 246, 257, 347, 365      (1-based),

i.e. `φ = e¹²³ + e¹⁴⁵ - e¹⁶⁷ + e²⁴⁶ + e²⁵⁷ + e³⁴⁷ - e³⁵⁶`.  The cross product is
`(x × y)_k = ∑ᵢⱼ φᵢⱼₖ xᵢ yⱼ`; with this sign choice it satisfies
`|x × y|² = |x|²|y|² - (x·y)²` (checked below, `crossV_norm_identity`), so it is a genuine
octonionic (G2) cross product.  `Λ²ℝ⁷` is modelled as antisymmetric real `7 × 7` matrices.
-/
import Mathlib

namespace CalChecks.StrongCP

open Matrix Module

noncomputable section

/-- The associative three-form `φᵢⱼₖ` (totally antisymmetric, values in `{0, ±1}`), for the
Fano triples `123, 145, 176, 246, 257, 347, 365` (1-based). -/
def phi : Fin 7 → Fin 7 → Fin 7 → ℝ :=
  ![![![0, 0, 0, 0, 0, 0, 0], ![0, 0, 1, 0, 0, 0, 0], ![0, -1, 0, 0, 0, 0, 0], ![0, 0, 0, 0, 1, 0, 0], ![0, 0, 0, -1, 0, 0, 0], ![0, 0, 0, 0, 0, 0, -1], ![0, 0, 0, 0, 0, 1, 0]],
  ![![0, 0, -1, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 0, 0], ![1, 0, 0, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 1, 0], ![0, 0, 0, 0, 0, 0, 1], ![0, 0, 0, -1, 0, 0, 0], ![0, 0, 0, 0, -1, 0, 0]],
  ![![0, 1, 0, 0, 0, 0, 0], ![-1, 0, 0, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 0, 1], ![0, 0, 0, 0, 0, -1, 0], ![0, 0, 0, 0, 1, 0, 0], ![0, 0, 0, -1, 0, 0, 0]],
  ![![0, 0, 0, 0, -1, 0, 0], ![0, 0, 0, 0, 0, -1, 0], ![0, 0, 0, 0, 0, 0, -1], ![0, 0, 0, 0, 0, 0, 0], ![1, 0, 0, 0, 0, 0, 0], ![0, 1, 0, 0, 0, 0, 0], ![0, 0, 1, 0, 0, 0, 0]],
  ![![0, 0, 0, 1, 0, 0, 0], ![0, 0, 0, 0, 0, 0, -1], ![0, 0, 0, 0, 0, 1, 0], ![-1, 0, 0, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 0, 0], ![0, 0, -1, 0, 0, 0, 0], ![0, 1, 0, 0, 0, 0, 0]],
  ![![0, 0, 0, 0, 0, 0, 1], ![0, 0, 0, 1, 0, 0, 0], ![0, 0, 0, 0, -1, 0, 0], ![0, -1, 0, 0, 0, 0, 0], ![0, 0, 1, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 0, 0], ![-1, 0, 0, 0, 0, 0, 0]],
  ![![0, 0, 0, 0, 0, -1, 0], ![0, 0, 0, 0, 1, 0, 0], ![0, 0, 0, 1, 0, 0, 0], ![0, 0, -1, 0, 0, 0, 0], ![0, -1, 0, 0, 0, 0, 0], ![1, 0, 0, 0, 0, 0, 0], ![0, 0, 0, 0, 0, 0, 0]]]

/-- Lemma 3 (check A1): `φ` is a genuine three-form, i.e. totally antisymmetric:
`φᵢⱼₖ = -φⱼᵢₖ` and `φᵢⱼₖ = φⱼₖᵢ` for all `i j k`. -/
theorem phi_antisymm (i j k : Fin 7) : phi i j k = -phi j i k ∧ phi i j k = phi j k i := by
  fin_cases i <;> fin_cases j <;> fin_cases k <;> simp [phi]

/-- Lemma 3 (check A1): the seven Fano triples `123, 145, 176, 246, 257, 347, 365` (1-based)
all carry `φ = +1`. -/
theorem phi_triples : phi 0 1 2 = 1 ∧ phi 0 3 4 = 1 ∧ phi 0 6 5 = 1 ∧ phi 1 3 5 = 1 ∧
    phi 1 4 6 = 1 ∧ phi 2 3 6 = 1 ∧ phi 2 5 4 = 1 := by
  simp [phi]

/-- The seven-dimensional cross product induced by `φ`: `(x × y)_k = ∑ᵢⱼ φᵢⱼₖ xᵢ yⱼ`. -/
def crossV (x y : Fin 7 → ℝ) : Fin 7 → ℝ := fun k => ∑ i, ∑ j, phi i j k * x i * y j

/-- Lemma 3 (check A1): Explicit components of the cross product. -/
theorem crossV_eq (x y : Fin 7 → ℝ) : crossV x y =
    ![(x 1 * y 2 - x 2 * y 1) + (x 3 * y 4 - x 4 * y 3) - (x 5 * y 6 - x 6 * y 5),
    -(x 0 * y 2 - x 2 * y 0) + (x 3 * y 5 - x 5 * y 3) + (x 4 * y 6 - x 6 * y 4),
    (x 0 * y 1 - x 1 * y 0) + (x 3 * y 6 - x 6 * y 3) - (x 4 * y 5 - x 5 * y 4),
    -(x 0 * y 4 - x 4 * y 0) - (x 1 * y 5 - x 5 * y 1) - (x 2 * y 6 - x 6 * y 2),
    (x 0 * y 3 - x 3 * y 0) - (x 1 * y 6 - x 6 * y 1) + (x 2 * y 5 - x 5 * y 2),
    (x 0 * y 6 - x 6 * y 0) + (x 1 * y 3 - x 3 * y 1) - (x 2 * y 4 - x 4 * y 2),
    -(x 0 * y 5 - x 5 * y 0) + (x 1 * y 4 - x 4 * y 1) + (x 2 * y 3 - x 3 * y 2)] := by
  funext k; fin_cases k <;> simp [crossV, phi, Fin.sum_univ_seven] <;> ring

/-- Lemma 3 (check A1): Sanity check of the sign convention: `|x × y|² = |x|²|y|² - (x·y)²` for all `x y`,
so `φ` is a genuine associative (octonionic) three-form. -/
theorem crossV_norm_identity (x y : Fin 7 → ℝ) :
    crossV x y ⬝ᵥ crossV x y = (x ⬝ᵥ x) * (y ⬝ᵥ y) - (x ⬝ᵥ y) ^ 2 := by
  rw [crossV_eq]; simp [dotProduct, Fin.sum_univ_seven]; ring

/-- The contraction with `φ` on all `7 × 7` matrices: `c(A)_k = ∑ᵢⱼ φᵢⱼₖ Aᵢⱼ`. -/
def cMat : Matrix (Fin 7) (Fin 7) ℝ →ₗ[ℝ] (Fin 7 → ℝ) where
  toFun A k := ∑ i, ∑ j, phi i j k * A i j
  map_add' A B := by funext k; simp [mul_add, Finset.sum_add_distrib]
  map_smul' r A := by funext k; simp [Finset.mul_sum]; congr 1; funext i; congr 1; funext j; ring

/-- Lemma 3 (check A1): Explicit components of the contraction. -/
theorem cMat_eq (A : Matrix (Fin 7) (Fin 7) ℝ) : cMat A =
    ![(A 1 2 - A 2 1) + (A 3 4 - A 4 3) - (A 5 6 - A 6 5),
    -(A 0 2 - A 2 0) + (A 3 5 - A 5 3) + (A 4 6 - A 6 4),
    (A 0 1 - A 1 0) + (A 3 6 - A 6 3) - (A 4 5 - A 5 4),
    -(A 0 4 - A 4 0) - (A 1 5 - A 5 1) - (A 2 6 - A 6 2),
    (A 0 3 - A 3 0) - (A 1 6 - A 6 1) + (A 2 5 - A 5 2),
    (A 0 6 - A 6 0) + (A 1 3 - A 3 1) - (A 2 4 - A 4 2),
    -(A 0 5 - A 5 0) + (A 1 4 - A 4 1) + (A 2 3 - A 3 2)] := by
  funext k; fin_cases k <;> simp [cMat, phi, Fin.sum_univ_seven] <;> ring

/-- `so(7) = Λ²ℝ⁷`: antisymmetric real `7 × 7` matrices. -/
def so7 : Submodule ℝ (Matrix (Fin 7) (Fin 7) ℝ) where
  carrier := {A | Aᵀ = -A}
  add_mem' {A B} hA hB := by simp only [Set.mem_ofPred_eq] at *; rw [transpose_add, hA, hB, neg_add]
  zero_mem' := by simp
  smul_mem' r A hA := by simp only [Set.mem_ofPred_eq] at *; rw [transpose_smul, hA, smul_neg]

/-- Lemma 3 (check A1), S2.1 helper: `mem_so7_iff`. -/
theorem mem_so7_iff (A : Matrix (Fin 7) (Fin 7) ℝ) : A ∈ so7 ↔ Aᵀ = -A := Iff.rfl

/-- Lemma 3 (check A1), S2.1 helper: `so7_entry`. -/
theorem so7_entry {A : Matrix (Fin 7) (Fin 7) ℝ} (h : A ∈ so7) (i j : Fin 7) :
    A j i = -A i j := by
  have := congrFun (congrFun h i) j; simpa using this

/-- Coordinates on `so(7)`: the 21 entries above the diagonal. -/
def Pso7 : (Fin 21 → ℝ) →ₗ[ℝ] Matrix (Fin 7) (Fin 7) ℝ where
  toFun t := !![0, t 0, t 1, t 2, t 3, t 4, t 5;
      -t 0, 0, t 6, t 7, t 8, t 9, t 10;
      -t 1, -t 6, 0, t 11, t 12, t 13, t 14;
      -t 2, -t 7, -t 11, 0, t 15, t 16, t 17;
      -t 3, -t 8, -t 12, -t 15, 0, t 18, t 19;
      -t 4, -t 9, -t 13, -t 16, -t 18, 0, t 20;
      -t 5, -t 10, -t 14, -t 17, -t 19, -t 20, 0]
  map_add' s t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
  map_smul' r t := by ext i j; fin_cases i <;> fin_cases j <;> simp

def so7Coords (A : Matrix (Fin 7) (Fin 7) ℝ) : Fin 21 → ℝ := ![A 0 1, A 0 2, A 0 3, A 0 4, A 0 5, A 0 6, A 1 2, A 1 3, A 1 4, A 1 5, A 1 6, A 2 3, A 2 4, A 2 5, A 2 6, A 3 4, A 3 5, A 3 6, A 4 5, A 4 6, A 5 6]

/-- Lemma 3 (check A1), S2.1 helper: `so7Coords_Pso7`. -/
theorem so7Coords_Pso7 (t : Fin 21 → ℝ) : so7Coords (Pso7 t) = t := by
  funext l; fin_cases l <;> simp [so7Coords, Pso7]

/-- Lemma 3 (check A1), S2.1 helper: `Pso7_injective`. -/
theorem Pso7_injective : Function.Injective Pso7 :=
  Function.LeftInverse.injective so7Coords_Pso7

/-- Lemma 3 (check A1), S2.1 helper: `Pso7_mem`. -/
theorem Pso7_mem (t : Fin 21 → ℝ) : Pso7 t ∈ so7 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Pso7]

/-- Lemma 3 (check A1), S2.1 helper: `eq_Pso7_of_mem`. -/
theorem eq_Pso7_of_mem {A : Matrix (Fin 7) (Fin 7) ℝ} (h : A ∈ so7) : A = Pso7 (so7Coords A) := by
  have ha := so7_entry h
  ext i j; fin_cases i <;> fin_cases j <;> simp [Pso7, so7Coords] <;> linarith [ha 0 0, ha 0 1, ha 0 2, ha 0 3, ha 0 4, ha 0 5, ha 0 6, ha 1 1, ha 1 2, ha 1 3, ha 1 4, ha 1 5, ha 1 6, ha 2 2, ha 2 3, ha 2 4, ha 2 5, ha 2 6, ha 3 3, ha 3 4, ha 3 5, ha 3 6, ha 4 4, ha 4 5, ha 4 6, ha 5 5, ha 5 6, ha 6 6]

/-- Lemma 3 (check A1), S2.1 helper: `range_Pso7`. -/
theorem range_Pso7 : LinearMap.range Pso7 = so7 := by
  ext A; constructor
  · rintro ⟨t, rfl⟩; exact Pso7_mem t
  · intro h; exact ⟨_, (eq_Pso7_of_mem h).symm⟩

/-- Lemma 3 (check A1): `dim so(7) = dim Λ²ℝ⁷ = 21`. -/
theorem finrank_so7 : finrank ℝ so7 = 21 := by
  rw [← range_Pso7, LinearMap.finrank_range_of_inj Pso7_injective, Module.finrank_fin_fun]

/-- S2.1 The contraction `c : Λ²ℝ⁷ → ℝ⁷`, `ω ↦ (∑ᵢⱼ φᵢⱼₖ ωᵢⱼ)ₖ`, on `so(7)`. -/
def c : so7 →ₗ[ℝ] (Fin 7 → ℝ) := cMat.domRestrict so7

/-- Lemma 3 (check A1), S2.1: the contraction `c : Λ²(Im 𝕆) → Im 𝕆` is surjective. -/
theorem c_surjective : Function.Surjective c := by
  intro v
  refine ⟨⟨Pso7 ![(1/2 : ℝ) * v 2, (-1/2 : ℝ) * v 1, (1/2 : ℝ) * v 4, (-1/2 : ℝ) * v 3, (-1/2 : ℝ) * v 6, (1/2 : ℝ) * v 5, (1/2 : ℝ) * v 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Pso7_mem _⟩, ?_⟩
  show cMat _ = v
  rw [cMat_eq]; funext k; fin_cases k <;> simp [Pso7] <;> ring

/-- Lemma 3 (check A1), S2.1: `c` has rank 7. -/
theorem finrank_range_c : finrank ℝ (LinearMap.range c) = 7 := by
  rw [LinearMap.range_eq_top.mpr c_surjective, finrank_top, Module.finrank_fin_fun]

/-- Lemma 3 (check A1), S2.1: `ker c` has dimension 14 (rank-nullity, `21 = 7 + 14`). -/
theorem finrank_ker_c : finrank ℝ (LinearMap.ker c) = 14 := by
  have h := LinearMap.finrank_range_add_finrank_ker c
  rw [finrank_range_c, finrank_so7] at h
  omega

/-! ## S2.1 continued: `g2 := ker c` as a subspace of matrices, with explicit coordinates -/

/-- `𝔤₂ = ker c ⊆ so(7)`, viewed as a subspace of `7 × 7` real matrices. -/
def g2 : Submodule ℝ (Matrix (Fin 7) (Fin 7) ℝ) := so7 ⊓ LinearMap.ker cMat

/-- Lemma 3 (check A1), S2.1 helper: `mem_g2_iff`. -/
theorem mem_g2_iff (A : Matrix (Fin 7) (Fin 7) ℝ) : A ∈ g2 ↔ Aᵀ = -A ∧ cMat A = 0 := Iff.rfl

/-- Lemma 3 (check A1): S2.1: membership in `ker c` (inside `so(7)`) is membership in `g2`. -/
theorem mem_ker_c_iff (A : so7) : A ∈ LinearMap.ker c ↔ (A : Matrix (Fin 7) (Fin 7) ℝ) ∈ g2 :=
  ⟨fun h => ⟨A.2, h⟩, fun h => h.2⟩

/-- Explicit parametrisation of `g2` by 14 free coordinates (two per Fano line). -/
def Pg2 : (Fin 14 → ℝ) →ₗ[ℝ] Matrix (Fin 7) (Fin 7) ℝ where
  toFun t := !![0, -t 4 + t 5, t 2 + t 3, t 8 - t 9, -t 6 - t 7, t 12 + t 13, -t 10 + t 11;
      t 4 - t 5, 0, -t 0 + t 1, t 10, t 12, t 6, t 8;
      -t 2 - t 3, t 0 - t 1, 0, t 13, t 11, t 9, t 7;
      -t 8 + t 9, -t 10, -t 13, 0, t 0, t 2, t 4;
      t 6 + t 7, -t 12, -t 11, -t 0, 0, t 5, t 3;
      -t 12 - t 13, -t 6, -t 9, -t 2, -t 5, 0, t 1;
      t 10 - t 11, -t 8, -t 7, -t 4, -t 3, -t 1, 0]
  map_add' s t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
  map_smul' r t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

def g2Coords (A : Matrix (Fin 7) (Fin 7) ℝ) : Fin 14 → ℝ := ![A 3 4, A 5 6, A 3 5, A 4 6, A 3 6, A 4 5, A 1 5, A 2 6, A 1 6, A 2 5, A 1 3, A 2 4, A 1 4, A 2 3]

/-- Lemma 3 (check A1), S2.1 helper: `g2Coords_Pg2`. -/
theorem g2Coords_Pg2 (t : Fin 14 → ℝ) : g2Coords (Pg2 t) = t := by
  funext l; fin_cases l <;> simp [g2Coords, Pg2]

/-- Lemma 3 (check A1), S2.1 helper: `Pg2_injective`. -/
theorem Pg2_injective : Function.Injective Pg2 :=
  Function.LeftInverse.injective g2Coords_Pg2

/-- Lemma 3 (check A1), S2.1 helper: `Pg2_mem`. -/
theorem Pg2_mem (t : Fin 14 → ℝ) : Pg2 t ∈ g2 := by
  refine ⟨?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [Pg2] <;> ring
  · show cMat _ = 0
    rw [cMat_eq]; funext k; fin_cases k <;> simp [Pg2] <;> ring

/-- Lemma 3 (check A1), S2.1 helper: `cMat_components`. -/
theorem cMat_components {A : Matrix (Fin 7) (Fin 7) ℝ} (h : cMat A = 0) (k : Fin 7) :
    (![(A 1 2 - A 2 1) + (A 3 4 - A 4 3) - (A 5 6 - A 6 5),
    -(A 0 2 - A 2 0) + (A 3 5 - A 5 3) + (A 4 6 - A 6 4),
    (A 0 1 - A 1 0) + (A 3 6 - A 6 3) - (A 4 5 - A 5 4),
    -(A 0 4 - A 4 0) - (A 1 5 - A 5 1) - (A 2 6 - A 6 2),
    (A 0 3 - A 3 0) - (A 1 6 - A 6 1) + (A 2 5 - A 5 2),
    (A 0 6 - A 6 0) + (A 1 3 - A 3 1) - (A 2 4 - A 4 2),
    -(A 0 5 - A 5 0) + (A 1 4 - A 4 1) + (A 2 3 - A 3 2)] : Fin 7 → ℝ) k = 0 := by
  rw [← cMat_eq, h]; rfl

/-- Lemma 3 (check A1), S2.1 helper: `eq_Pg2_of_mem`. -/
theorem eq_Pg2_of_mem {A : Matrix (Fin 7) (Fin 7) ℝ} (h : A ∈ g2) : A = Pg2 (g2Coords A) := by
  have ha := so7_entry h.1
  have hc : cMat A = 0 := h.2
  have c0 := cMat_components hc 0
  have c1 := cMat_components hc 1
  have c2 := cMat_components hc 2
  have c3 := cMat_components hc 3
  have c4 := cMat_components hc 4
  have c5 := cMat_components hc 5
  have c6 := cMat_components hc 6
  simp at c0 c1 c2 c3 c4 c5 c6
  ext i j; fin_cases i <;> fin_cases j <;> simp [Pg2, g2Coords] <;>
    linarith [ha 0 0, ha 0 1, ha 0 2, ha 0 3, ha 0 4, ha 0 5, ha 0 6, ha 1 1, ha 1 2, ha 1 3, ha 1 4, ha 1 5, ha 1 6, ha 2 2, ha 2 3, ha 2 4, ha 2 5, ha 2 6, ha 3 3, ha 3 4, ha 3 5, ha 3 6, ha 4 4, ha 4 5, ha 4 6, ha 5 5, ha 5 6, ha 6 6]

/-- Lemma 3 (check A1), S2.1 helper: `range_Pg2`. -/
theorem range_Pg2 : LinearMap.range Pg2 = g2 := by
  ext A; constructor
  · rintro ⟨t, rfl⟩; exact Pg2_mem t
  · intro h; exact ⟨_, (eq_Pg2_of_mem h).symm⟩

/-- Lemma 3 (check A1), S2.1: `dim 𝔤₂ = 14`, computed directly from the explicit basis. -/
theorem finrank_g2 : finrank ℝ g2 = 14 := by
  rw [← range_Pg2, LinearMap.finrank_range_of_inj Pg2_injective, Module.finrank_fin_fun]

/-! ## S2.3 `ker c = Der(Im 𝕆, ×)` -/

/-- `D` is a derivation of the cross product: `D(x × y) = Dx × y + x × Dy` for all `x y`. -/
def IsDer (D : Matrix (Fin 7) (Fin 7) ℝ) : Prop :=
  ∀ x y : Fin 7 → ℝ, D *ᵥ crossV x y = crossV (D *ᵥ x) y + crossV x (D *ᵥ y)

/-- Lemma 3 (check A3), S2.3 helper: `crossV_single_single`. -/
theorem crossV_single_single (i j : Fin 7) :
    crossV (Pi.single i 1) (Pi.single j 1) = fun k => phi i j k := by
  funext k; simp [crossV, Pi.single_apply]

/-- Lemma 3 (check A3), S2.3 helper: `crossV_single_right`. -/
theorem crossV_single_right (x : Fin 7 → ℝ) (j k : Fin 7) :
    crossV x (Pi.single j 1) k = ∑ l, phi l j k * x l := by
  simp [crossV, Pi.single_apply]

/-- Lemma 3 (check A3), S2.3 helper: `crossV_single_left`. -/
theorem crossV_single_left (y : Fin 7 → ℝ) (i k : Fin 7) :
    crossV (Pi.single i 1) y k = ∑ l, phi i l k * y l := by
  simp [crossV, Pi.single_apply]

/-- Lemma 3 (check A3): The derivation identity on basis vectors. -/
theorem der_basis {D : Matrix (Fin 7) (Fin 7) ℝ} (hD : IsDer D) (i j k : Fin 7) :
    ∑ l, D k l * phi i j l = ∑ l, phi l j k * D l i + ∑ l, phi i l k * D l j := by
  have h := congrFun (hD (Pi.single i 1) (Pi.single j 1)) k
  rw [crossV_single_single, Pi.add_apply, crossV_single_right, crossV_single_left,
    mulVec_single_one, mulVec_single_one] at h
  simpa [mulVec, dotProduct] using h

/-- Lemma 3 (check A3), S2.3, inclusion `ker c ⊆ Der`: every element of `𝔤₂` is a derivation
of the cross product. -/
theorem isDer_of_mem_g2 {D : Matrix (Fin 7) (Fin 7) ℝ} (h : D ∈ g2) : IsDer D := by
  rw [eq_Pg2_of_mem h]
  generalize g2Coords D = t
  intro x y
  rw [crossV_eq, crossV_eq, crossV_eq]
  funext k; fin_cases k <;> simp [Pg2, mulVec, dotProduct, Fin.sum_univ_seven] <;> ring

set_option maxHeartbeats 2000000 in
/-- Lemma 3 (check A3), S2.3, inclusion `Der ⊆ ker c`: every derivation of the cross product
(no antisymmetry assumed) is antisymmetric and killed by `c`. -/
theorem mem_g2_of_isDer {D : Matrix (Fin 7) (Fin 7) ℝ} (hD : IsDer D) : D ∈ g2 := by
  have e0 := der_basis hD 0 1 0
  have e1 := der_basis hD 0 1 1
  have e2 := der_basis hD 0 2 0
  have e3 := der_basis hD 0 3 0
  have e4 := der_basis hD 0 3 3
  have e5 := der_basis hD 0 4 0
  have e6 := der_basis hD 0 5 0
  have e7 := der_basis hD 0 5 5
  have e8 := der_basis hD 0 6 0
  have e9 := der_basis hD 1 3 1
  have e10 := der_basis hD 1 3 3
  have e11 := der_basis hD 1 4 1
  have e12 := der_basis hD 1 4 4
  have e13 := der_basis hD 1 5 1
  have e14 := der_basis hD 1 6 1
  have e15 := der_basis hD 2 3 2
  have e16 := der_basis hD 2 3 3
  have e17 := der_basis hD 2 4 2
  have e18 := der_basis hD 2 4 4
  have e19 := der_basis hD 2 5 2
  have e20 := der_basis hD 2 6 2
  have e21 := der_basis hD 0 1 2
  have e22 := der_basis hD 0 1 3
  have e23 := der_basis hD 0 1 4
  have e24 := der_basis hD 0 1 5
  have e25 := der_basis hD 0 1 6
  have e26 := der_basis hD 0 2 1
  have e27 := der_basis hD 0 3 4
  have e28 := der_basis hD 0 3 5
  have e29 := der_basis hD 0 3 6
  have e30 := der_basis hD 0 5 6
  have e31 := der_basis hD 1 2 0
  have e32 := der_basis hD 1 3 5
  have e33 := der_basis hD 1 3 6
  have e34 := der_basis hD 3 4 0
  simp [Fin.sum_univ_seven, phi] at e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14 e15 e16 e17 e18 e19 e20 e21 e22 e23 e24 e25 e26 e27 e28 e29 e30 e31 e32 e33 e34
  have hD' : D = Pg2 (g2Coords D) := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [Pg2, g2Coords] <;>
      linarith [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23, e24, e25, e26, e27, e28, e29, e30, e31, e32, e33, e34]
  rw [hD']; exact Pg2_mem _

/-- Lemma 3 (check A3), S2.3: `𝔤₂ := ker c = Der(Im 𝕆, ×)`: a real `7 × 7` matrix is a
derivation of the octonionic cross product iff it is antisymmetric and `c D = 0`. -/
theorem isDer_iff_mem_g2 (D : Matrix (Fin 7) (Fin 7) ℝ) : IsDer D ↔ D ∈ g2 :=
  ⟨mem_g2_of_isDer, isDer_of_mem_g2⟩

/-- Lemma 3 (check A2), "the kernel annihilates the three-form": for `D ∈ ker c`,
`D · φ = 0`, i.e. `∑ₗ (Dₗᵢ φₗⱼₖ + Dₗⱼ φᵢₗₖ + Dₗₖ φᵢⱼₗ) = 0` for all `i j k`. -/
theorem g2_annihilates_phi {D : Matrix (Fin 7) (Fin 7) ℝ} (h : D ∈ g2) (i j k : Fin 7) :
    ∑ l, (D l i * phi l j k + D l j * phi i l k + D l k * phi i j l) = 0 := by
  have e := der_basis (isDer_of_mem_g2 h) i j k
  have ha := so7_entry h.1
  simp only [Finset.sum_add_distrib]
  have : ∑ l, D l k * phi i j l = -∑ l, D k l * phi i j l := by
    rw [← Finset.sum_neg_distrib]; congr 1; funext l; rw [ha k l]; ring
  rw [this, e]
  have h1 : ∑ l, D l i * phi l j k = ∑ l, phi l j k * D l i := by congr 1; funext l; ring
  have h2 : ∑ l, D l j * phi i l k = ∑ l, phi i l k * D l j := by congr 1; funext l; ring
  rw [h1, h2]; ring

/-! ## S2.2 `ker c` is closed under the commutator -/

/-- Lemma 3 (check A2), S2.2 helper: `crossV_sub_left`. -/
theorem crossV_sub_left (u v y : Fin 7 → ℝ) : crossV (u - v) y = crossV u y - crossV v y := by
  funext k; simp [crossV, mul_sub, sub_mul, Finset.sum_sub_distrib]

/-- Lemma 3 (check A2), S2.2 helper: `crossV_sub_right`. -/
theorem crossV_sub_right (x u v : Fin 7 → ℝ) : crossV x (u - v) = crossV x u - crossV x v := by
  funext k; simp [crossV, mul_sub, Finset.sum_sub_distrib]

/-- Lemma 3 (check A2): The commutator of two derivations of the cross product is a derivation. -/
theorem isDer_commutator {A B : Matrix (Fin 7) (Fin 7) ℝ} (hA : IsDer A) (hB : IsDer B) :
    IsDer (A * B - B * A) := by
  intro x y
  have h1 : A *ᵥ (B *ᵥ crossV x y) = crossV (A *ᵥ (B *ᵥ x)) y + crossV (B *ᵥ x) (A *ᵥ y) +
      (crossV (A *ᵥ x) (B *ᵥ y) + crossV x (A *ᵥ (B *ᵥ y))) := by
    rw [hB, mulVec_add, hA, hA]
  have h2 : B *ᵥ (A *ᵥ crossV x y) = crossV (B *ᵥ (A *ᵥ x)) y + crossV (A *ᵥ x) (B *ᵥ y) +
      (crossV (B *ᵥ x) (A *ᵥ y) + crossV x (B *ᵥ (A *ᵥ y))) := by
    rw [hA, mulVec_add, hB, hB]
  simp only [sub_mulVec, ← mulVec_mulVec]
  rw [h1, h2, crossV_sub_left, crossV_sub_right]
  abel

/-- Lemma 3 (check A2), S2.2: `ker c` is closed under the matrix commutator. -/
theorem g2_lie_mem {A B : Matrix (Fin 7) (Fin 7) ℝ} (hA : A ∈ g2) (hB : B ∈ g2) :
    A * B - B * A ∈ g2 :=
  (isDer_iff_mem_g2 _).1 (isDer_commutator ((isDer_iff_mem_g2 _).2 hA) ((isDer_iff_mem_g2 _).2 hB))

attribute [local instance 100] LieRing.ofAssociativeRing
attribute [local instance 100] LieAlgebra.ofAssociativeAlgebra

/-- Lemma 3 (check A2), S2.2: `𝔤₂ = ker c` as a Lie subalgebra of `𝔤𝔩(7, ℝ)`
(bracket = matrix commutator). -/
def g2Lie : LieSubalgebra ℝ (Matrix (Fin 7) (Fin 7) ℝ) :=
  { g2 with
    lie_mem' := fun {A B} hA hB => by
      rw [LieRing.of_associative_ring_bracket]; exact g2_lie_mem hA hB }

/-- Lemma 3 (check A2), S2.2 helper: `g2Lie_toSubmodule`. -/
theorem g2Lie_toSubmodule : g2Lie.toSubmodule = g2 := rfl

/-- Lemma 3 (check A2), S2.2 helper: `g2_le_so7`. -/
theorem g2_le_so7 : g2 ≤ so7 := inf_le_left

/-! ## S2.4 The stabiliser of `e1`: `14 = 8 + 6` -/

/-- The first imaginary unit `e1` (index 0). -/
def e1 : Fin 7 → ℝ := Pi.single 0 1

/-- Evaluation `D ↦ D e1`. -/
def evE1 : Matrix (Fin 7) (Fin 7) ℝ →ₗ[ℝ] (Fin 7 → ℝ) where
  toFun D := D *ᵥ e1
  map_add' A B := add_mulVec A B e1
  map_smul' r A := smul_mulVec r A e1

/-- The stabiliser of `e1` in `𝔤₂`. -/
def stab : Submodule ℝ (Matrix (Fin 7) (Fin 7) ℝ) := g2 ⊓ LinearMap.ker evE1

/-- Lemma 3 (check A4-A5), S2.4 helper: `evE1_apply`. -/
theorem evE1_apply (D : Matrix (Fin 7) (Fin 7) ℝ) : evE1 D = fun i => D i 0 := by
  funext i; simp [evE1, e1]

def Pstab : (Fin 8 → ℝ) →ₗ[ℝ] Matrix (Fin 7) (Fin 7) ℝ where
  toFun t := !![0, 0, 0, 0, 0, 0, 0;
      0, 0, -t 0 + t 1, -t 6, t 7, -t 4, t 5;
      0, t 0 - t 1, 0, -t 7, -t 6, t 5, t 4;
      0, t 6, t 7, 0, t 0, t 2, -t 3;
      0, -t 7, t 6, -t 0, 0, -t 3, -t 2;
      0, t 4, -t 5, -t 2, t 3, 0, t 1;
      0, -t 5, -t 4, t 3, t 2, -t 1, 0]
  map_add' s t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
  map_smul' r t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

def stabCoords (A : Matrix (Fin 7) (Fin 7) ℝ) : Fin 8 → ℝ := ![A 3 4, A 5 6, A 3 5, -A 3 6, -A 1 5, A 1 6, -A 1 3, A 1 4]

/-- Lemma 3 (check A4-A5), S2.4 helper: `stabCoords_Pstab`. -/
theorem stabCoords_Pstab (t : Fin 8 → ℝ) : stabCoords (Pstab t) = t := by
  funext l; fin_cases l <;> simp [stabCoords, Pstab]

/-- Lemma 3 (check A4-A5), S2.4 helper: `Pstab_injective`. -/
theorem Pstab_injective : Function.Injective Pstab :=
  Function.LeftInverse.injective stabCoords_Pstab

/-- Lemma 3 (check A4-A5), S2.4 helper: `Pstab_mem`. -/
theorem Pstab_mem (t : Fin 8 → ℝ) : Pstab t ∈ stab := by
  refine ⟨?_, ?_⟩
  · have : Pstab t = Pg2 ![(t 0), (t 1), (t 2), (-t 2), (-t 3), (-t 3), (-t 4), (t 4), (t 5), (t 5), (-t 6), (-t 6), (t 7), (-t 7)] := by
      ext i j; fin_cases i <;> fin_cases j <;> simp [Pstab, Pg2]
    rw [this]; exact Pg2_mem _
  · show evE1 _ = 0
    rw [evE1_apply]; funext i; fin_cases i <;> simp [Pstab]

/-- Lemma 3 (check A4-A5), S2.4 helper: `eq_Pstab_of_mem`. -/
theorem eq_Pstab_of_mem {A : Matrix (Fin 7) (Fin 7) ℝ} (h : A ∈ stab) :
    A = Pstab (stabCoords A) := by
  have hg := eq_Pg2_of_mem h.1
  have he : evE1 A = 0 := h.2
  rw [evE1_apply] at he
  have z := fun i => congrFun he i
  have h2 := congrArg (fun M : Matrix (Fin 7) (Fin 7) ℝ => M) hg
  ext i j
  have hij := congrFun (congrFun hg i) j
  have z1 := z 1; have z2 := z 2; have z3 := z 3; have z4 := z 4; have z5 := z 5; have z6 := z 6
  rw [hg] at z1 z2 z3 z4 z5 z6
  simp [Pg2, g2Coords] at z1 z2 z3 z4 z5 z6
  rw [hij]
  fin_cases i <;> fin_cases j <;> simp [Pg2, Pstab, g2Coords, stabCoords] <;> linarith

/-- Lemma 3 (check A4-A5), S2.4 helper: `range_Pstab`. -/
theorem range_Pstab : LinearMap.range Pstab = stab := by
  ext A; constructor
  · rintro ⟨t, rfl⟩; exact Pstab_mem t
  · intro h; exact ⟨_, (eq_Pstab_of_mem h).symm⟩

/-- Lemma 3 (check A4), S2.4: the stabiliser of the imaginary unit `e1` in `𝔤₂` has
dimension 8. -/
theorem finrank_stab : finrank ℝ stab = 8 := by
  rw [← range_Pstab, LinearMap.finrank_range_of_inj Pstab_injective, Module.finrank_fin_fun]

/-- Lemma 3 (check A4), S2.4: the stabiliser is closed under the commutator. -/
theorem stab_lie_mem {A B : Matrix (Fin 7) (Fin 7) ℝ} (hA : A ∈ stab) (hB : B ∈ stab) :
    A * B - B * A ∈ stab := by
  refine ⟨g2_lie_mem hA.1 hB.1, ?_⟩
  have ha : A *ᵥ e1 = 0 := hA.2
  have hb : B *ᵥ e1 = 0 := hB.2
  show (A * B - B * A) *ᵥ e1 = 0
  rw [sub_mulVec, ← mulVec_mulVec, ← mulVec_mulVec, ha, hb]; simp

/-- The stabiliser of `e1` as a Lie subalgebra of `𝔤₂` (both inside `𝔤𝔩(7, ℝ)`). -/
def stabLie : LieSubalgebra ℝ (Matrix (Fin 7) (Fin 7) ℝ) :=
  { stab with
    lie_mem' := fun {A B} hA hB => by
      rw [LieRing.of_associative_ring_bracket]; exact stab_lie_mem hA hB }

/-- Lemma 3 (check A4-A5), S2.4 helper: `stabLie_le_g2Lie`. -/
theorem stabLie_le_g2Lie : stabLie ≤ g2Lie := fun _ h => h.1

/-- The 6-dimensional complement `𝔪` (the trace-form orthogonal complement of the stabiliser). -/
def Pm : (Fin 6 → ℝ) →ₗ[ℝ] Matrix (Fin 7) (Fin 7) ℝ where
  toFun t := !![0, 2 * t 1, -2 * t 0, 2 * t 3, -2 * t 2, -2 * t 5, 2 * t 4;
      -2 * t 1, 0, 0, -t 4, -t 5, t 2, t 3;
      2 * t 0, 0, 0, -t 5, t 4, -t 3, t 2;
      -2 * t 3, t 4, t 5, 0, 0, -t 0, -t 1;
      2 * t 2, t 5, -t 4, 0, 0, t 1, -t 0;
      2 * t 5, -t 2, t 3, t 0, -t 1, 0, 0;
      -2 * t 4, -t 3, -t 2, t 1, t 0, 0, 0]
  map_add' s t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
  map_smul' r t := by ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

def mCoords (A : Matrix (Fin 7) (Fin 7) ℝ) : Fin 6 → ℝ := ![-(1/2) * A 0 2, (1/2) * A 0 1, -(1/2) * A 0 4, (1/2) * A 0 3, (1/2) * A 0 6, -(1/2) * A 0 5]

/-- Lemma 3 (check A4-A5), S2.4 helper: `mCoords_Pm`. -/
theorem mCoords_Pm (t : Fin 6 → ℝ) : mCoords (Pm t) = t := by
  funext l; fin_cases l <;> simp [mCoords, Pm]

/-- Lemma 3 (check A4-A5), S2.4 helper: `Pm_injective`. -/
theorem Pm_injective : Function.Injective Pm :=
  Function.LeftInverse.injective mCoords_Pm

/-- The complement `𝔪 ⊆ 𝔤₂`. -/
def mSub : Submodule ℝ (Matrix (Fin 7) (Fin 7) ℝ) := LinearMap.range Pm

/-- Lemma 3 (check A4-A5), S2.4 helper: `finrank_mSub`. -/
theorem finrank_mSub : finrank ℝ mSub = 6 := by
  rw [mSub, LinearMap.finrank_range_of_inj Pm_injective, Module.finrank_fin_fun]

/-- Lemma 3 (check A4-A5), S2.4 helper: `mSub_le_g2`. -/
theorem mSub_le_g2 : mSub ≤ g2 := by
  rintro _ ⟨t, rfl⟩
  have : Pm t = Pg2 ![(0), (0), (-t 0), (-t 0), (-t 1), (t 1), (t 2), (t 2), (t 3), (-t 3), (-t 4), (t 4), (-t 5), (-t 5)] := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [Pm, Pg2] <;> ring
  rw [this]; exact Pg2_mem _

/-- Lemma 3 (check A4-A5), S2.4 helper: `Pg2_decomp`. -/
theorem Pg2_decomp (t : Fin 14 → ℝ) : Pg2 t = Pstab ![t 0, t 1, ((1/2) * t 2 - (1/2) * t 3), (-(1/2) * t 4 - (1/2) * t 5), (-(1/2) * t 6 + (1/2) * t 7), ((1/2) * t 8 + (1/2) * t 9), (-(1/2) * t 10 - (1/2) * t 11), ((1/2) * t 12 - (1/2) * t 13)] + Pm ![(-(1/2) * t 2 - (1/2) * t 3), (-(1/2) * t 4 + (1/2) * t 5), ((1/2) * t 6 + (1/2) * t 7), ((1/2) * t 8 - (1/2) * t 9), (-(1/2) * t 10 + (1/2) * t 11), (-(1/2) * t 12 - (1/2) * t 13)] := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Pm, Pg2, Pstab] <;> ring

/-- Lemma 3 (check A4-A5), S2.4 helper: `stab_inf_mSub`. -/
theorem stab_inf_mSub : stab ⊓ mSub = ⊥ := by
  rw [Submodule.eq_bot_iff]
  rintro A ⟨hs, ⟨t, rfl⟩⟩
  have he : evE1 (Pm t) = 0 := hs.2
  rw [evE1_apply] at he
  have h1 := congrFun he 1; have h2 := congrFun he 2; have h3 := congrFun he 3
  have h4 := congrFun he 4; have h5 := congrFun he 5; have h6 := congrFun he 6
  simp [Pm] at h1 h2 h3 h4 h5 h6
  have : t = 0 := by
    funext l; fin_cases l <;> simp <;> assumption
  rw [this, map_zero]

/-- Lemma 3 (check A4-A5), S2.4 helper: `stab_sup_mSub`. -/
theorem stab_sup_mSub : stab ⊔ mSub = g2 := by
  apply le_antisymm (sup_le inf_le_left mSub_le_g2)
  intro A hA
  rw [eq_Pg2_of_mem hA, Pg2_decomp]
  exact Submodule.add_mem_sup (Pstab_mem _) ⟨_, rfl⟩

/-- Lemma 3 (check A4), S2.4: `𝔪` is a complement of the stabiliser in `𝔤₂`, of dimension 6. -/
theorem isCompl_stab_mSub : stab ⊓ mSub = ⊥ ∧ stab ⊔ mSub = g2 ∧ finrank ℝ mSub = 6 :=
  ⟨stab_inf_mSub, stab_sup_mSub, finrank_mSub⟩

/-- Lemma 3 (check A4), S2.4: `14 = 8 + 6`. -/
theorem finrank_g2_eq_stab_add_m :
    finrank ℝ g2 = finrank ℝ stab + finrank ℝ mSub ∧ finrank ℝ g2 = 14 ∧
      finrank ℝ stab = 8 ∧ finrank ℝ mSub = 6 := by
  have h := Submodule.finrank_sup_add_finrank_inf_eq stab mSub
  rw [stab_sup_mSub, stab_inf_mSub, finrank_bot] at h
  exact ⟨by omega, finrank_g2, finrank_stab, finrank_mSub⟩

/-- Lemma 3 (check A4-A5), S2.4 helper: `trace_Pstab_mul_Pm`. -/
theorem trace_Pstab_mul_Pm (a : Fin 8 → ℝ) (b : Fin 6 → ℝ) : (Pstab a * Pm b).trace = 0 := by
  simp [Matrix.trace, Fin.sum_univ_seven, Pstab, Pm]; ring

/-- Lemma 3 (check A4-A5), S2.4 helper: `trace_mul_self_so7`. -/
theorem trace_mul_self_so7 {S : Matrix (Fin 7) (Fin 7) ℝ} (h : S ∈ so7) :
    (S * S).trace = -∑ i, ∑ j, S i j ^ 2 := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [so7_entry h i j]; ring

/-- Lemma 3 (check A4-A5), S2.4 helper: `eq_zero_of_trace_mul_self`. -/
theorem eq_zero_of_trace_mul_self {S : Matrix (Fin 7) (Fin 7) ℝ} (h : S ∈ so7)
    (h0 : (S * S).trace = 0) : S = 0 := by
  rw [trace_mul_self_so7 h, neg_eq_zero] at h0
  have h1 := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
    Finset.sum_nonneg (fun j _ => sq_nonneg (S i j)))).1 h0
  ext i j
  have h2 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (S i j))).1
    (h1 i (Finset.mem_univ _)) j (Finset.mem_univ _)
  simpa using h2

/-- Lemma 3 (check A4-A5), S2.4 helper: `perp_aux`. -/
theorem perp_aux (f : Fin 8 → ℝ) (g : Fin 6 → ℝ)
    (hperp : ∀ S ∈ stab, (S * (Pstab f + Pm g)).trace = 0) : Pstab f + Pm g ∈ mSub := by
  have h := hperp (Pstab f) (Pstab_mem f)
  rw [mul_add, Matrix.trace_add, trace_Pstab_mul_Pm, add_zero] at h
  rw [eq_zero_of_trace_mul_self (Pstab_mem f).1.1 h, zero_add]
  exact ⟨_, rfl⟩

/-- Lemma 3 (check A4-A5): S2.4: `𝔪` is exactly the trace-form orthogonal complement of the stabiliser in `𝔤₂`. -/
theorem mem_mSub_iff (M : Matrix (Fin 7) (Fin 7) ℝ) :
    M ∈ mSub ↔ M ∈ g2 ∧ ∀ S ∈ stab, (S * M).trace = 0 := by
  constructor
  · intro hM
    refine ⟨mSub_le_g2 hM, fun S hS => ?_⟩
    obtain ⟨b, rfl⟩ := hM
    rw [eq_Pstab_of_mem hS]; exact trace_Pstab_mul_Pm _ _
  · rintro ⟨hg, hperp⟩
    rw [eq_Pg2_of_mem hg, Pg2_decomp] at hperp ⊢
    exact perp_aux _ _ hperp

/-- Lemma 3 (check A5), S2.4: the complement is invariant under the stabiliser,
`[𝔰𝔱𝔞𝔟, 𝔪] ⊆ 𝔪` (reductive decomposition `𝔤₂ = 𝔰𝔱𝔞𝔟 ⊕ 𝔪`). -/
theorem stab_bracket_mSub {S M : Matrix (Fin 7) (Fin 7) ℝ} (hS : S ∈ stab) (hM : M ∈ mSub) :
    S * M - M * S ∈ mSub := by
  rw [mem_mSub_iff] at hM ⊢
  refine ⟨g2_lie_mem hS.1 hM.1, fun S' hS' => ?_⟩
  have key : (S' * (S * M - M * S)).trace = ((S' * S - S * S') * M).trace := by
    rw [mul_sub, sub_mul, Matrix.trace_sub, Matrix.trace_sub, ← mul_assoc, ← mul_assoc,
      Matrix.trace_mul_cycle S' M S]
  rw [key]
  exact hM.2 _ (stab_lie_mem hS' hS)

/-! ## S2.4 stretch: the `3 ⊕ 3̄` structure and `stab ≅ 𝔰𝔲(3)` -/

/-- `J = e1 × (·)` as a matrix: `J x = e1 × x`. -/
def Jmat : Matrix (Fin 7) (Fin 7) ℝ :=
  !![0, 0, 0, 0, 0, 0, 0;
      0, 0, -1, 0, 0, 0, 0;
      0, 1, 0, 0, 0, 0, 0;
      0, 0, 0, 0, -1, 0, 0;
      0, 0, 0, 1, 0, 0, 0;
      0, 0, 0, 0, 0, 0, 1;
      0, 0, 0, 0, 0, -1, 0]

/-- Lemma 3 (check A4-A5), S2.4 helper: `Jmat_mulVec`. -/
theorem Jmat_mulVec (x : Fin 7 → ℝ) : Jmat *ᵥ x = crossV e1 x := by
  rw [crossV_eq]; funext k
  fin_cases k <;> simp [Jmat, e1, mulVec, dotProduct, Fin.sum_univ_seven]

/-- Lemma 3 (check A4-A5), S2.4 helper: `crossV_zero_left`. -/
theorem crossV_zero_left (x : Fin 7 → ℝ) : crossV 0 x = 0 := by
  funext k; simp [crossV]

/-- Lemma 3 (check A5): S2.4 (`3 ⊕ 3̄`): `J = e1 × ·` kills `e1`, preserves `e1^⊥`, and is a complex structure
there: `J² = -1` on `e1^⊥`. So `e1^⊥ ≅ ℂ³`. -/
theorem Jmat_complex_structure :
    Jmat *ᵥ e1 = 0 ∧ ∀ x : Fin 7 → ℝ, x 0 = 0 → (Jmat *ᵥ x) 0 = 0 ∧ Jmat *ᵥ (Jmat *ᵥ x) = -x := by
  refine ⟨?_, fun x hx => ⟨?_, ?_⟩⟩
  · funext k; fin_cases k <;> simp [Jmat, e1, mulVec, dotProduct, Fin.sum_univ_seven]
  · simp [Jmat, mulVec, dotProduct, Fin.sum_univ_seven]
  · funext k; fin_cases k <;> simp [Jmat, mulVec, dotProduct, Fin.sum_univ_seven, hx]

/-- Lemma 3 (check A5): S2.4 (`3 ⊕ 3̄`): every element of the stabiliser commutes with `J = e1 × ·`, i.e. acts
complex-linearly on `e1^⊥ ≅ ℂ³`. -/
theorem stab_comm_Jmat {S : Matrix (Fin 7) (Fin 7) ℝ} (hS : S ∈ stab) : S * Jmat = Jmat * S := by
  have hD := isDer_of_mem_g2 hS.1
  have he : S *ᵥ e1 = 0 := hS.2
  rw [Matrix.ext_iff_mulVec]
  intro v
  rw [← mulVec_mulVec, ← mulVec_mulVec, Jmat_mulVec, Jmat_mulVec, hD, he, crossV_zero_left,
    zero_add]

/-- Lemma 3 (check A5): S2.4 (`3 ⊕ 3̄`): `D ↦ D e1` is a stabiliser-equivariant map `𝔪 → e1^⊥`:
`[S, M] e1 = S (M e1)` for `S` in the stabiliser. -/
theorem evE1_equivariant {S M : Matrix (Fin 7) (Fin 7) ℝ} (hS : S ∈ stab) :
    evE1 (S * M - M * S) = S *ᵥ evE1 M := by
  have he : S *ᵥ e1 = 0 := hS.2
  show (S * M - M * S) *ᵥ e1 = S *ᵥ (M *ᵥ e1)
  rw [sub_mulVec, ← mulVec_mulVec, ← mulVec_mulVec, he, mulVec_zero, sub_zero]

/-- Lemma 3 (check A5): S2.4 (`3 ⊕ 3̄`): `D ↦ D e1` is injective on `𝔪`. -/
theorem evE1_mSub_injective {M : Matrix (Fin 7) (Fin 7) ℝ} (hM : M ∈ mSub) (h : evE1 M = 0) :
    M = 0 := by
  have : M ∈ stab ⊓ mSub := ⟨⟨mSub_le_g2 hM, h⟩, hM⟩
  rw [stab_inf_mSub] at this; exact this

/-- Lemma 3 (check A5): S2.4 (`3 ⊕ 3̄`): `D ↦ D e1` maps `𝔪` onto `e1^⊥ = {v | v₀ = 0}`. -/
theorem evE1_mSub_image (v : Fin 7 → ℝ) : v 0 = 0 ↔ ∃ M ∈ mSub, evE1 M = v := by
  constructor
  · intro hv
    refine ⟨Pm ![v 2 / 2, -v 1 / 2, v 4 / 2, -v 3 / 2, -v 6 / 2, v 5 / 2], ⟨_, rfl⟩, ?_⟩
    rw [evE1_apply]; funext i; fin_cases i <;> simp [Pm, hv] <;> ring
  · rintro ⟨M, ⟨b, rfl⟩, rfl⟩
    rw [evE1_apply]; simp [Pm]

/-- `𝔰𝔲(3)`: traceless skew-Hermitian complex `3 × 3` matrices, as a real Lie algebra. -/
def su3 : LieSubalgebra ℝ (Matrix (Fin 3) (Fin 3) ℂ) where
  carrier := {X | Xᴴ = -X ∧ X.trace = 0}
  add_mem' {X Y} hX hY :=
    ⟨by rw [conjTranspose_add, hX.1, hY.1, neg_add], by rw [trace_add, hX.2, hY.2, add_zero]⟩
  zero_mem' := ⟨by simp, by simp⟩
  smul_mem' r X hX := ⟨by rw [conjTranspose_smul, hX.1]; simp, by rw [trace_smul, hX.2, smul_zero]⟩
  lie_mem' {X Y} hX hY := by
    rw [LieRing.of_associative_ring_bracket]
    refine ⟨?_, ?_⟩
    · rw [conjTranspose_sub, conjTranspose_mul, conjTranspose_mul, hX.1, hY.1]; noncomm_ring
    · rw [trace_sub, trace_mul_comm, sub_self]

/-- Complex coordinates on `e1^⊥ ≅ ℂ³` from `J`: complex basis `f = (e2, e4, e7)` with
`J f = (e3, e5, e6)` (1-based).  A real matrix commuting with `J` gives the complex matrix
`Φ(S)_{ab} = ⟨f_a, S f_b⟩ + i ⟨J f_a, S f_b⟩`. -/
def Phi : Matrix (Fin 7) (Fin 7) ℝ →ₗ[ℝ] Matrix (Fin 3) (Fin 3) ℂ where
  toFun S := Matrix.of fun a b =>
    ((S (![1, 3, 6] a) (![1, 3, 6] b) : ℝ) : ℂ) + ((S (![2, 4, 5] a) (![1, 3, 6] b) : ℝ) : ℂ) * Complex.I
  map_add' S T := by ext a b; simp; ring
  map_smul' r S := by ext a b; simp [Complex.real_smul]; ring

/-- The explicit image of the stabiliser in `M₃(ℂ)`. -/
def Mc (a : Fin 8 → ℝ) : Matrix (Fin 3) (Fin 3) ℂ :=
  !![⟨0, a 0 - a 1⟩, ⟨-a 6, -a 7⟩, ⟨a 5, a 4⟩;
     ⟨a 6, -a 7⟩, ⟨0, -a 0⟩, ⟨-a 3, -a 2⟩;
     ⟨-a 5, a 4⟩, ⟨a 3, -a 2⟩, ⟨0, a 1⟩]

def McCoords (X : Matrix (Fin 3) (Fin 3) ℂ) : Fin 8 → ℝ :=
  ![-(X 1 1).im, (X 2 2).im, -(X 1 2).im, -(X 1 2).re, (X 0 2).im, (X 0 2).re, -(X 0 1).re,
    -(X 0 1).im]

/-- Lemma 3 (check A4-A5), S2.4 helper: `McCoords_Mc`. -/
theorem McCoords_Mc (a : Fin 8 → ℝ) : McCoords (Mc a) = a := by
  funext l; fin_cases l <;> simp [McCoords, Mc]

/-- Lemma 3 (check A4-A5), S2.4 helper: `Phi_Pstab`. -/
theorem Phi_Pstab (a : Fin 8 → ℝ) : Phi (Pstab a) = Mc a := by
  ext p q; fin_cases p <;> fin_cases q <;> apply Complex.ext <;> simp [Phi, Pstab, Mc]

/-- Lemma 3 (check A4-A5), S2.4 helper: `Mc_mem_su3`. -/
theorem Mc_mem_su3 (a : Fin 8 → ℝ) : Mc a ∈ su3 := by
  refine ⟨?_, ?_⟩
  · ext p q; fin_cases p <;> fin_cases q <;> apply Complex.ext <;> simp [Mc]
  · rw [trace_fin_three]; apply Complex.ext <;> simp [Mc]; ring

/-- Lemma 3 (check A4-A5), S2.4 helper: `Mc_McCoords`. -/
theorem Mc_McCoords {X : Matrix (Fin 3) (Fin 3) ℂ} (hX : X ∈ su3) : Mc (McCoords X) = X := by
  have hre : ∀ p q, (X q p).re = -(X p q).re := fun p q => by
    have := congrArg Complex.re (congrFun (congrFun hX.1 p) q); simpa using this
  have him : ∀ p q, (X q p).im = (X p q).im := fun p q => by
    have := congrArg Complex.im (congrFun (congrFun hX.1 p) q); simpa using this
  have htr := congrArg Complex.im hX.2
  rw [trace_fin_three] at htr; simp at htr
  have d0 := hre 0 0; have d1 := hre 1 1; have d2 := hre 2 2
  ext p q; fin_cases p <;> fin_cases q <;> apply Complex.ext <;> simp [Mc, McCoords] <;>
    linarith [hre 0 1, hre 0 2, hre 1 2, him 0 1, him 0 2, him 1 2]

set_option maxHeartbeats 2000000 in
/-- Lemma 3 (check A4-A5), S2.4 helper: `Phi_commutator`. -/
theorem Phi_commutator (a b : Fin 8 → ℝ) :
    Phi (Pstab a * Pstab b - Pstab b * Pstab a) = Mc a * Mc b - Mc b * Mc a := by
  ext p q; fin_cases p <;> fin_cases q <;> apply Complex.ext <;>
    simp [Phi, Pstab, Mc] <;> ring

/-- `Φ` restricted to the stabiliser, as a Lie algebra homomorphism into `𝔰𝔲(3)`. -/
def PhiHom : stabLie →ₗ⁅ℝ⁆ su3 where
  toFun S := ⟨Phi S, by
    have h : (S : Matrix (Fin 7) (Fin 7) ℝ) = Pstab (stabCoords S) := eq_Pstab_of_mem S.2
    rw [h, Phi_Pstab]; exact Mc_mem_su3 _⟩
  map_add' S T := by apply Subtype.ext; simp
  map_smul' r S := by apply Subtype.ext; simp
  map_lie' {S T} := by
    apply Subtype.ext
    simp only [LieSubalgebra.coe_bracket, LieRing.of_associative_ring_bracket]
    have hS : (S : Matrix (Fin 7) (Fin 7) ℝ) = Pstab (stabCoords S) := eq_Pstab_of_mem S.2
    have hT : (T : Matrix (Fin 7) (Fin 7) ℝ) = Pstab (stabCoords T) := eq_Pstab_of_mem T.2
    rw [hS, hT, Phi_commutator, Phi_Pstab, Phi_Pstab]

/-- Lemma 3 (check A4-A5), S2.4 helper: `PhiHom_bijective`. -/
theorem PhiHom_bijective : Function.Bijective PhiHom := by
  constructor
  · intro S T h
    have h' : Phi S = Phi T := congrArg Subtype.val h
    have hS : (S : Matrix (Fin 7) (Fin 7) ℝ) = Pstab (stabCoords S) := eq_Pstab_of_mem S.2
    have hT : (T : Matrix (Fin 7) (Fin 7) ℝ) = Pstab (stabCoords T) := eq_Pstab_of_mem T.2
    rw [hS, hT, Phi_Pstab, Phi_Pstab] at h'
    have := congrArg McCoords h'
    rw [McCoords_Mc, McCoords_Mc] at this
    apply Subtype.ext; rw [hS, hT, this]
  · intro X
    refine ⟨⟨Pstab (McCoords X), Pstab_mem _⟩, ?_⟩
    apply Subtype.ext
    show Phi (Pstab (McCoords X)) = X
    rw [Phi_Pstab, Mc_McCoords X.2]

/-- Lemma 3 (check A4), S2.4 stretch: the stabiliser of the imaginary unit `e1` in `𝔤₂` is
isomorphic, as a real Lie algebra, to `𝔰𝔲(3)` (colour `SU(3)_c`). -/
def stabEquivSu3 : stabLie ≃ₗ⁅ℝ⁆ su3 := LieEquiv.ofBijective PhiHom PhiHom_bijective

/-- Lemma 3 (check A4), S2.4 stretch, as a proposition. -/
theorem stab_iso_su3 : Nonempty (stabLie ≃ₗ⁅ℝ⁆ su3) := ⟨stabEquivSu3⟩

end

end CalChecks.StrongCP

#print axioms CalChecks.StrongCP.crossV_norm_identity
#print axioms CalChecks.StrongCP.c_surjective
#print axioms CalChecks.StrongCP.finrank_range_c
#print axioms CalChecks.StrongCP.finrank_ker_c
#print axioms CalChecks.StrongCP.finrank_so7
#print axioms CalChecks.StrongCP.finrank_g2
#print axioms CalChecks.StrongCP.g2_lie_mem
#print axioms CalChecks.StrongCP.g2Lie
#print axioms CalChecks.StrongCP.isDer_iff_mem_g2
#print axioms CalChecks.StrongCP.g2_annihilates_phi
#print axioms CalChecks.StrongCP.finrank_stab
#print axioms CalChecks.StrongCP.stab_lie_mem
#print axioms CalChecks.StrongCP.isCompl_stab_mSub
#print axioms CalChecks.StrongCP.finrank_g2_eq_stab_add_m
#print axioms CalChecks.StrongCP.stab_bracket_mSub
#print axioms CalChecks.StrongCP.Jmat_complex_structure
#print axioms CalChecks.StrongCP.stab_comm_Jmat
#print axioms CalChecks.StrongCP.evE1_equivariant
#print axioms CalChecks.StrongCP.evE1_mSub_image
#print axioms CalChecks.StrongCP.stab_iso_su3
#print axioms CalChecks.StrongCP.phi_antisymm
#print axioms CalChecks.StrongCP.isDer_of_mem_g2
#print axioms CalChecks.StrongCP.mem_g2_of_isDer
#print axioms CalChecks.StrongCP.mem_mSub_iff
#print axioms CalChecks.StrongCP.stabEquivSu3

-- Axiom audit for the remaining theorems of this file.
#print axioms CalChecks.StrongCP.phi_triples
#print axioms CalChecks.StrongCP.crossV_eq
#print axioms CalChecks.StrongCP.cMat_eq
#print axioms CalChecks.StrongCP.mem_so7_iff
#print axioms CalChecks.StrongCP.so7_entry
#print axioms CalChecks.StrongCP.so7Coords_Pso7
#print axioms CalChecks.StrongCP.Pso7_injective
#print axioms CalChecks.StrongCP.Pso7_mem
#print axioms CalChecks.StrongCP.eq_Pso7_of_mem
#print axioms CalChecks.StrongCP.range_Pso7
#print axioms CalChecks.StrongCP.mem_g2_iff
#print axioms CalChecks.StrongCP.mem_ker_c_iff
#print axioms CalChecks.StrongCP.g2Coords_Pg2
#print axioms CalChecks.StrongCP.Pg2_injective
#print axioms CalChecks.StrongCP.Pg2_mem
#print axioms CalChecks.StrongCP.cMat_components
#print axioms CalChecks.StrongCP.eq_Pg2_of_mem
#print axioms CalChecks.StrongCP.range_Pg2
#print axioms CalChecks.StrongCP.crossV_single_single
#print axioms CalChecks.StrongCP.crossV_single_right
#print axioms CalChecks.StrongCP.crossV_single_left
#print axioms CalChecks.StrongCP.der_basis
#print axioms CalChecks.StrongCP.crossV_sub_left
#print axioms CalChecks.StrongCP.crossV_sub_right
#print axioms CalChecks.StrongCP.isDer_commutator
#print axioms CalChecks.StrongCP.g2Lie_toSubmodule
#print axioms CalChecks.StrongCP.g2_le_so7
#print axioms CalChecks.StrongCP.evE1_apply
#print axioms CalChecks.StrongCP.stabCoords_Pstab
#print axioms CalChecks.StrongCP.Pstab_injective
#print axioms CalChecks.StrongCP.Pstab_mem
#print axioms CalChecks.StrongCP.eq_Pstab_of_mem
#print axioms CalChecks.StrongCP.range_Pstab
#print axioms CalChecks.StrongCP.stabLie_le_g2Lie
#print axioms CalChecks.StrongCP.mCoords_Pm
#print axioms CalChecks.StrongCP.Pm_injective
#print axioms CalChecks.StrongCP.finrank_mSub
#print axioms CalChecks.StrongCP.mSub_le_g2
#print axioms CalChecks.StrongCP.Pg2_decomp
#print axioms CalChecks.StrongCP.stab_inf_mSub
#print axioms CalChecks.StrongCP.stab_sup_mSub
#print axioms CalChecks.StrongCP.trace_Pstab_mul_Pm
#print axioms CalChecks.StrongCP.trace_mul_self_so7
#print axioms CalChecks.StrongCP.eq_zero_of_trace_mul_self
#print axioms CalChecks.StrongCP.perp_aux
#print axioms CalChecks.StrongCP.Jmat_mulVec
#print axioms CalChecks.StrongCP.crossV_zero_left
#print axioms CalChecks.StrongCP.evE1_mSub_injective
#print axioms CalChecks.StrongCP.McCoords_Mc
#print axioms CalChecks.StrongCP.Phi_Pstab
#print axioms CalChecks.StrongCP.Mc_mem_su3
#print axioms CalChecks.StrongCP.Mc_McCoords
#print axioms CalChecks.StrongCP.Phi_commutator
#print axioms CalChecks.StrongCP.PhiHom_bijective
