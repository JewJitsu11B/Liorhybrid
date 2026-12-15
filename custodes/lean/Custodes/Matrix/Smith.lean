import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Quotient.Basic
import Mathlib.LinearAlgebra.Pi
import Mathlib.LinearAlgebra.Prod
import Custodes.Matrix.Rank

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

theorem divChain_sound : ∀ {d : List ℤ}, divChain d = true → List.IsChain (· ∣ ·) d
  | [], _ => .nil
  | [_], _ => .singleton _
  | a :: b :: t, h => by
    simp only [divChain, Bool.and_eq_true, beq_iff_eq] at h
    exact List.IsChain.cons_cons (Int.dvd_of_emod_eq_zero h.1) (divChain_sound h.2)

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

theorem checkSmith_facts {A : Matrix (Fin m) (Fin n) ℤ} {U Uinv : Matrix (Fin m) (Fin m) ℤ}
    {V Vinv : Matrix (Fin n) (Fin n) ℤ} {d : List ℤ} (h : checkSmith A U Uinv V Vinv d = true) :
    SmithFacts A U Uinv V Vinv d := by
  simp only [checkSmith, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hU, hU'⟩, hV⟩, hV'⟩, hD⟩, hm⟩, hn⟩, hpos⟩, hdiv⟩ := h
  refine ⟨hU, hU', hV, hV', hD, hm, hn, fun i hi => ?_, divChain_sound hdiv⟩
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
  exact hpos _ (List.getElem_mem hi)

lemma getD_ge {l : List ℤ} {i : ℕ} (h : l.length ≤ i) : l.getD i 0 = 0 := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none h]; rfl

lemma smithDiag_mulVec {d : List ℤ} (hn : d.length ≤ n) (y : Fin n → ℤ) (i : Fin m) :
    (smithDiag m n d *ᵥ y) i =
      if h : (i : ℕ) < d.length then d.getD i 0 * y ⟨i, by omega⟩ else 0 := by
  simp only [mulVec, dotProduct, smithDiag, of_apply, ite_mul, zero_mul]
  split_ifs with h
  · rw [Finset.sum_eq_single ⟨i, by omega⟩]
    · simp
    · intro b _ hb
      exact ite_eq_right_iff.mpr fun e => absurd (Fin.ext e.symm) hb
    · simp
  · refine Finset.sum_eq_zero fun j _ => ?_
    split_ifs
    · rw [getD_ge (by omega), zero_mul]
    · rfl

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
    (smithProj d hm x).1 i = ((x (Fin.castLE hm i) : ℤ) : ZMod (d.getD i 0).toNat) := rfl

@[simp] lemma smithProj_snd {d : List ℤ} (hm : d.length ≤ m) (x : Fin m → ℤ)
    (j : Fin (m - d.length)) : (smithProj d hm x).2 j = x ⟨d.length + j, by omega⟩ := rfl

lemma smithProj_surjective (d : List ℤ) (hm : d.length ≤ m) :
    Function.Surjective (smithProj d hm) := by
  rintro ⟨a, b⟩
  refine ⟨fun k => if h : (k : ℕ) < d.length then ((a ⟨k, h⟩).cast : ℤ)
    else b ⟨k - d.length, by omega⟩, ?_⟩
  refine Prod.ext (funext fun i => ?_) (funext fun j => ?_)
  · simp
  · simp

lemma smithProj_ker {d : List ℤ} (hm : d.length ≤ m) (hn : d.length ≤ n)
    (pos : ∀ i : ℕ, i < d.length → 0 < d.getD i 0) :
    LinearMap.ker (smithProj d hm) = LinearMap.range (toLin' (smithDiag m n d)) := by
  ext x
  simp only [LinearMap.mem_ker, LinearMap.mem_range, toLin'_apply]
  constructor
  · intro hx
    have h1 := congrArg Prod.fst hx
    have h2 := congrArg Prod.snd hx
    have hdvd : ∀ i : Fin d.length, d.getD i 0 ∣ x (Fin.castLE hm i) := by
      intro i
      have e := congrFun h1 i
      rw [smithProj_fst, Prod.fst_zero, Pi.zero_apply] at e
      rw [ZMod.intCast_zmod_eq_zero_iff_dvd, Int.toNat_of_nonneg (pos i i.isLt).le] at e
      exact e
    have hzero : ∀ j : Fin (m - d.length), x ⟨d.length + j, by omega⟩ = 0 := by
      intro j
      simpa using congrFun h2 j
    refine ⟨fun j => if h : (j : ℕ) < d.length then x ⟨j, by omega⟩ / d.getD j 0 else 0, ?_⟩
    funext i
    rw [smithDiag_mulVec hn]
    split_ifs with h
    · exact Int.mul_ediv_cancel' (hdvd ⟨i, h⟩)
    · have := hzero ⟨i - d.length, by omega⟩
      rw [← this]
      congr 1
      ext
      simp
      omega
  · rintro ⟨y, rfl⟩
    refine Prod.ext (funext fun i => ?_) (funext fun j => ?_)
    · rw [smithProj_fst, Prod.fst_zero, Pi.zero_apply, smithDiag_mulVec hn,
        dite_eq_left_of_eq_true (eq_true (by simp)), ZMod.intCast_zmod_eq_zero_iff_dvd, Int.toNat_of_nonneg (pos i i.isLt).le]
      exact Dvd.intro _ rfl
    · rw [smithProj_snd, Prod.snd_zero, Pi.zero_apply, smithDiag_mulVec hn,
        dite_eq_right_of_eq_false (eq_false (by simp))]

variable {A : Matrix (Fin m) (Fin n) ℤ} {U Uinv : Matrix (Fin m) (Fin m) ℤ}
  {V Vinv : Matrix (Fin n) (Fin n) ℤ} {d : List ℤ}

/-- `U` carries `range A` onto `range D`. -/
lemma SmithFacts.map_range (hf : SmithFacts A U Uinv V Vinv d) :
    (LinearMap.range (toLin' A)).map (toLin' U) = LinearMap.range (toLin' (smithDiag m n d)) := by
  have hVs : LinearMap.range (toLin' V) = ⊤ :=
    LinearMap.range_eq_top.mpr (matEquiv V Vinv hf.hV hf.hV').surjective
  rw [← hf.hD, toLin'_mul, toLin'_mul, LinearMap.range_comp, hVs, Submodule.map_top,
    LinearMap.range_comp]

/-- (a) `range A = Uinv (range D)`. -/
theorem checkSmith_range (h : checkSmith A U Uinv V Vinv d = true) :
    LinearMap.range (toLin' A) = (LinearMap.range (toLin' (smithDiag m n d))).map (toLin' Uinv) := by
  have hf := checkSmith_facts h
  rw [← hf.map_range, ← Submodule.map_comp, ← toLin'_mul, hf.hU', toLin'_one, Submodule.map_id]

/-- **Soundness.** A passing Smith certificate gives `ℤ^m ⧸ range A ≃ₗ[ℤ] (Π i < r, ℤ/dᵢ) × ℤ^(m-r)`. -/
noncomputable def checkSmith_equiv (h : checkSmith A U Uinv V Vinv d = true) :
    ((Fin m → ℤ) ⧸ LinearMap.range (toLin' A)) ≃ₗ[ℤ] SmithCoker m d :=
  have hf := checkSmith_facts h
  (Submodule.Quotient.equiv _ _ (matEquiv U Uinv hf.hU hf.hU') hf.map_range).trans
    ((Submodule.quotEquivOfEq _ _ (smithProj_ker hf.hm hf.hn hf.pos).symm).trans
      ((smithProj d hf.hm).quotKerEquivOfSurjective (smithProj_surjective d hf.hm)))

theorem checkSmith_sound (h : checkSmith A U Uinv V Vinv d = true) :
    Nonempty (((Fin m → ℤ) ⧸ LinearMap.range (toLin' A)) ≃ₗ[ℤ]
      ((i : Fin d.length) → ZMod (d.getD i 0).toNat) × (Fin (m - d.length) → ℤ)) ∧
    (∀ i : ℕ, i < d.length → 0 < d.getD i 0) ∧ List.IsChain (· ∣ ·) d :=
  ⟨⟨checkSmith_equiv h⟩, (checkSmith_facts h).pos, (checkSmith_facts h).dvd⟩

/-- Kernel: `A x = 0 ↔ (Vinv x)ⱼ = 0` for every `j < r`. -/
theorem checkSmith_ker (h : checkSmith A U Uinv V Vinv d = true) (x : Fin n → ℤ) :
    x ∈ LinearMap.ker (toLin' A) ↔ ∀ j : Fin n, (j : ℕ) < d.length → (Vinv *ᵥ x) j = 0 := by
  have hf := checkSmith_facts h
  have key : A *ᵥ x = 0 ↔ smithDiag m n d *ᵥ (Vinv *ᵥ x) = 0 := by
    rw [← hf.hD, mulVec_mulVec, Matrix.mul_assoc (U * A), hf.hV, Matrix.mul_one,
      ← mulVec_mulVec]
    constructor
    · intro e; rw [e, mulVec_zero]
    · intro e
      have := congrArg (Uinv *ᵥ ·) e
      simpa [mulVec_mulVec, ← Matrix.mul_assoc, hf.hU'] using this
  rw [LinearMap.mem_ker, toLin'_apply, key]
  constructor
  · intro e j hj
    have := congrFun e ⟨j, by have := hf.hm; omega⟩
    rw [smithDiag_mulVec hf.hn, dite_eq_left_of_eq_true (eq_true hj)] at this
    exact (mul_eq_zero.mp this).resolve_left (hf.pos j hj).ne'
  · intro hz
    funext i
    rw [smithDiag_mulVec hf.hn]
    split_ifs with hi
    · rw [hz _ hi, mul_zero]; rfl
    · rfl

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

theorem rp2_cochain : rp2δ1 * rp2δ0 = 0 := by decide +kernel

theorem rp2_smith : checkSmith rp2δ1 rp2U rp2Uinv rp2V rp2Vinv rp2d = true := by decide +kernel

/-- A wrong invariant-factor list is rejected. -/
theorem rp2_smith_bad : checkSmith rp2δ1 rp2U rp2Uinv rp2V rp2Vinv [1, 1] = false := by
  decide +kernel

/-- `H²(ℝP²; ℤ) = ℤ² ⧸ range δ¹ ≃ ℤ/2`. -/
theorem rp2_H2_torsion :
    Nonempty (((Fin 2 → ℤ) ⧸ LinearMap.range (toLin' rp2δ1)) ≃ₗ[ℤ] ZMod 2) := by
  have e := checkSmith_equiv rp2_smith
  have : IsEmpty (Fin (2 - rp2d.length)) := ⟨fun i => by have := i.isLt; simp [rp2d] at this⟩
  have e1 : SmithCoker 2 rp2d ≃ₗ[ℤ] ZMod 1 × ZMod 2 :=
    (LinearEquiv.prodUnique (R := ℤ)).trans (LinearEquiv.piFinTwo ℤ _)
  exact ⟨(e.trans e1).trans (LinearEquiv.uniqueProd (R := ℤ))⟩

/-- Additive form of `rp2_H2_torsion`. -/
theorem rp2_H2_torsion_add :
    Nonempty (((Fin 2 → ℤ) ⧸ LinearMap.range (toLin' rp2δ1)) ≃+ ZMod 2) :=
  rp2_H2_torsion.map LinearEquiv.toAddEquiv

/-- `H¹(ℝP²; ℤ) = 0`: every integer 1-cocycle is a coboundary. -/
theorem rp2_H1_zero : LinearMap.ker (toLin' rp2δ1) = LinearMap.range (toLin' rp2δ0) := by
  apply le_antisymm
  · intro x hx
    have hk := (checkSmith_ker rp2_smith x).mp hx
    have h0 := hk 0 (by decide)
    have h1 := hk 1 (by decide)
    refine ⟨![0, x 1], ?_⟩
    simp only [rp2Vinv, mulVec, dotProduct, Fin.sum_univ_three] at h0 h1
    simp at h0 h1
    rw [toLin'_apply]
    funext i
    fin_cases i <;> simp [rp2δ0, mulVec, dotProduct, Fin.sum_univ_two] <;> omega
  · rintro _ ⟨y, rfl⟩
    rw [LinearMap.mem_ker, toLin'_apply, toLin'_apply, mulVec_mulVec, rp2_cochain, zero_mulVec]

end Custodes.Cert

