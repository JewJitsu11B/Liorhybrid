import Mathlib

/-!
# Exterior and Clifford structure on the cube (Section 7)

Formalisation of Definition 7.1, Proposition 7.2, Proposition 7.3 and Proposition 7.5.

Conventions (identical to `clifford_fermion.py`):
* `K = {S < D < H}` is `Fin 3 = {0 < 1 < 2}`.
* The blade basis `e_Z`, `Z ⊆ K`, is indexed by `Fin 8` in the script's grade order
  `∅, {0}, {1}, {2}, {0,1}, {0,2}, {1,2}, {0,1,2}` (the table `sub`).
* `ε(Z,i) = (-1)^{#{z ∈ Z : z < i}}`.
* `c† i = e_i ∧ ·` (`wedge` in the script), `c i = e_i ⌋ ·` (`contr` in the script),
  `ê i = c† i + c i`, `f i = c† i - c i`, `ν i = c† i * c i`.
* Matrices act on column vectors: entry `(r, s)` is the coefficient of `e_{sub r}` in the image
  of `e_{sub s}` (the script's `M[idx[C], idx[B]]`).

All concrete identities are integer-matrix identities checked by the kernel (`decide`,
`decide +kernel`); the linear-algebra statements over a field are derived from them.
-/

open Matrix

namespace CliffordCube

/-! ## Definition 7.1 -/

/-- The blade basis in the script's grade order. -/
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

/-- Left Clifford multiplication by `e_i` in `Cl(3,0)` on blades, as in the script's `L(i)`
(`blade_mul`): `e_i e_Z = ε e_{Z △ {i}}` (sort `[i] ++ Z` with sign, cancel `e_i e_i = +1`). -/
def Lmul (i : Fin 3) : Matrix (Fin 8) (Fin 8) ℤ :=
  Matrix.of fun r s => if sub r = symmDiff (sub s) {i} then eps s i else 0

/-! ## Proposition 7.2 -/

/-- Prop 7.2(a): `{c_i, c_j} = 0`. -/
theorem prop72a_anticomm_c : ∀ i j : Fin 3, c i * c j + c j * c i = 0 := by decide

/-- Prop 7.2(a): `{c_i†, c_j†} = 0`. -/
theorem prop72a_anticomm_cdag : ∀ i j : Fin 3, cdag i * cdag j + cdag j * cdag i = 0 := by
  decide

/-- Prop 7.2(a): `{c_i, c_j†} = [i = j]`. -/
theorem prop72a_CAR :
    ∀ i j : Fin 3, c i * cdag j + cdag j * c i = if i = j then 1 else 0 := by decide

/-- Prop 7.2(a): `c_i†` is the transpose of `c_i` in the blade basis. -/
theorem prop72a_transpose : ∀ i : Fin 3, cdag i = (c i)ᵀ := by decide

/-- Prop 7.2(b): `ê_i` is left Clifford multiplication by `e_i` (the script's `L(i)`). -/
theorem prop72b_ehat_eq_Lmul : ∀ i : Fin 3, ehat i = Lmul i := by decide

/-- Prop 7.2(b): `ê_i² = 1`. -/
theorem prop72b_ehat_sq : ∀ i : Fin 3, ehat i * ehat i = 1 := by decide

/-- Prop 7.2(b): the support of `ê_i` is the bit flip `Z ↦ Z △ {i}`, with entries `±1`. -/
theorem prop72b_ehat_support_aux : ∀ (i : Fin 3) (p : Fin 8 × Fin 8),
    (ehat i p.1 p.2 ≠ 0 ↔ sub p.1 = symmDiff (sub p.2) {i}) ∧
      (ehat i p.1 p.2 = 0 ∨ ehat i p.1 p.2 = 1 ∨ ehat i p.1 p.2 = -1) := by decide

/-- Prop 7.2(b): the support of `ê_i` is the bit flip `Z ↦ Z △ {i}`, with entries `±1`. -/
theorem prop72b_ehat_support (i : Fin 3) (r s : Fin 8) :
    (ehat i r s ≠ 0 ↔ sub r = symmDiff (sub s) {i}) ∧
      (ehat i r s = 0 ∨ ehat i r s = 1 ∨ ehat i r s = -1) := prop72b_ehat_support_aux i (r, s)

/-- Prop 7.2(c): the support of `c_i†` is the partial map `Z ↦ Z ∪ {i}` (defined iff `i ∉ Z`). -/
theorem prop72c_cdag_support_aux : ∀ (i : Fin 3) (p : Fin 8 × Fin 8),
    cdag i p.1 p.2 ≠ 0 ↔ (i ∉ sub p.2 ∧ sub p.1 = sub p.2 ∪ {i}) := by decide

/-- Prop 7.2(c): the support of `c_i†` is the partial map `Z ↦ Z ∪ {i}` (defined iff `i ∉ Z`). -/
theorem prop72c_cdag_support (i : Fin 3) (r s : Fin 8) :
    cdag i r s ≠ 0 ↔ (i ∉ sub s ∧ sub r = sub s ∪ {i}) := prop72c_cdag_support_aux i (r, s)

/-- Prop 7.2(c): the support of `c_i` is the partial map `Z ↦ Z ∖ {i}` (defined iff `i ∈ Z`). -/
theorem prop72c_c_support_aux : ∀ (i : Fin 3) (p : Fin 8 × Fin 8),
    c i p.1 p.2 ≠ 0 ↔ (i ∈ sub p.2 ∧ sub p.1 = sub p.2 \ {i}) := by decide

/-- Prop 7.2(c): the support of `c_i` is the partial map `Z ↦ Z ∖ {i}` (defined iff `i ∈ Z`). -/
theorem prop72c_c_support (i : Fin 3) (r s : Fin 8) :
    c i r s ≠ 0 ↔ (i ∈ sub s ∧ sub r = sub s \ {i}) := prop72c_c_support_aux i (r, s)

/-- Prop 7.2(c): domains — `c_i†` is defined exactly on `{Z : i ∉ Z}`, `c_i` exactly on
`{Z : i ∈ Z}`; these are complementary. -/
theorem prop72c_domains : ∀ (i : Fin 3) (s : Fin 8),
    ((∃ r, cdag i r s ≠ 0) ↔ i ∉ sub s) ∧ ((∃ r, c i r s ≠ 0) ↔ i ∈ sub s) ∧
      ((∃ r, cdag i r s ≠ 0) ↔ ¬ ∃ r, c i r s ≠ 0) := by decide

/-- Prop 7.2(c): images — `im c_i† = {W : i ∈ W}`, `im c_i = {W : i ∉ W}`; complementary. -/
theorem prop72c_images_aux : ∀ (q : Fin 3 × Fin 8),
    ((∃ s, cdag q.1 q.2 s ≠ 0) ↔ q.1 ∈ sub q.2) ∧ ((∃ s, c q.1 q.2 s ≠ 0) ↔ q.1 ∉ sub q.2) ∧
      ((∃ s, cdag q.1 q.2 s ≠ 0) ↔ ¬ ∃ s, c q.1 q.2 s ≠ 0) := by decide

/-- Prop 7.2(c): images — `im c_i† = {W : i ∈ W}`, `im c_i = {W : i ∉ W}`; complementary. -/
theorem prop72c_images (i : Fin 3) (r : Fin 8) :
    ((∃ s, cdag i r s ≠ 0) ↔ i ∈ sub r) ∧ ((∃ s, c i r s ≠ 0) ↔ i ∉ sub r) ∧
      ((∃ s, cdag i r s ≠ 0) ↔ ¬ ∃ s, c i r s ≠ 0) := prop72c_images_aux (i, r)

/-- Remark after Prop 7.2: the support of the flip `ê_i` is the disjoint union (join) of the
supports of `c_i†` and `c_i`. -/
theorem prop72bc_flip_is_join_aux : ∀ (i : Fin 3) (p : Fin 8 × Fin 8),
    (ehat i p.1 p.2 ≠ 0 ↔ (cdag i p.1 p.2 ≠ 0 ∨ c i p.1 p.2 ≠ 0)) ∧
      ¬ (cdag i p.1 p.2 ≠ 0 ∧ c i p.1 p.2 ≠ 0) := by
  decide

/-- Remark after Prop 7.2: the support of the flip `ê_i` is the disjoint union (join) of the
supports of `c_i†` and `c_i`. -/
theorem prop72bc_flip_is_join (i : Fin 3) (r s : Fin 8) :
    (ehat i r s ≠ 0 ↔ (cdag i r s ≠ 0 ∨ c i r s ≠ 0)) ∧ ¬ (cdag i r s ≠ 0 ∧ c i r s ≠ 0) :=
  prop72bc_flip_is_join_aux i (r, s)

/-- Prop 7.2(d): `ν_i` is idempotent. -/
theorem prop72d_nu_idem : ∀ i : Fin 3, nu i * nu i = nu i := by decide

/-- Prop 7.2(d): `Σ_i ν_i` acts on `e_Z` as `|Z| = N`. -/
theorem prop72d_N : ∑ i, nu i = diagonal fun k => ((sub k).card : ℤ) := by decide

/-- Unsigned coordinate permutation on the subset basis: `e_Z ↦ e_{σ Z}`. -/
def permOp (σ : Equiv.Perm (Fin 3)) : Matrix (Fin 8) (Fin 8) ℤ :=
  Matrix.of fun r s => if sub r = (sub s).map σ.toEmbedding then 1 else 0

/-- Prop 7.2(d): every coordinate permutation (on the subset basis) commutes with `Σ ν_i`. -/
theorem prop72d_perm_commute (σ : Equiv.Perm (Fin 3)) :
    permOp σ * ∑ i, nu i = (∑ i, nu i) * permOp σ := by
  rw [prop72d_N]
  ext r s
  rw [mul_diagonal, diagonal_mul]
  simp only [permOp, of_apply]
  split_ifs with h
  · rw [h, Finset.card_map]; ring
  · simp

/-! ## Signed permutation matrices (bookkeeping for the spanning computations) -/

/-- A signed permutation datum: `e_s ↦ σ(s) e_{p(s)}`. -/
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

/-! ## Ordered products `ê_S`, `f_T` -/

/-- `ê_S` for `S = sub k`: ordered product of the `ê_i`, `i ∈ S` increasing. -/
def eProd : Fin 8 → Matrix (Fin 8) (Fin 8) ℤ :=
  ![1, ehat 0, ehat 1, ehat 2, ehat 0 * ehat 1, ehat 0 * ehat 2, ehat 1 * ehat 2,
    ehat 0 * ehat 1 * ehat 2]

/-- `f_T` for `T = sub k`. -/
def fProd : Fin 8 → Matrix (Fin 8) (Fin 8) ℤ :=
  ![1, f 0, f 1, f 2, f 0 * f 1, f 0 * f 2, f 1 * f 2, f 0 * f 1 * f 2]

theorem eProd_ordered : ∀ S : Fin 8,
    eProd S = (((List.finRange 3).filter fun i => decide (i ∈ sub S)).map ehat).prod := by
  decide +kernel

theorem fProd_ordered : ∀ T : Fin 8,
    fProd T = (((List.finRange 3).filter fun i => decide (i ∈ sub T)).map f).prod := by
  decide +kernel

def eProdD : Fin 8 → SP := ![SP.one, eD 0, eD 1, eD 2, (eD 0).mul (eD 1), (eD 0).mul (eD 2),
  (eD 1).mul (eD 2), ((eD 0).mul (eD 1)).mul (eD 2)]
def fProdD : Fin 8 → SP := ![SP.one, fD 0, fD 1, fD 2, (fD 0).mul (fD 1), (fD 0).mul (fD 2),
  (fD 1).mul (fD 2), ((fD 0).mul (fD 1)).mul (fD 2)]

theorem eProd_eq_mat : ∀ S, eProd S = mat (eProdD S) := by decide +kernel
theorem fProd_eq_mat : ∀ T, fProd T = mat (fProdD T) := by decide +kernel

/-- The 64 products `ê_S f_T`. -/
def P (a : Fin 8 × Fin 8) : Matrix (Fin 8) (Fin 8) ℤ := eProd a.1 * fProd a.2

def PD (a : Fin 8 × Fin 8) : SP := (eProdD a.1).mul (fProdD a.2)

theorem P_eq_mat (a : Fin 8 × Fin 8) : P a = mat (PD a) := by
  rw [P, eProd_eq_mat, fProd_eq_mat, mat_mul]; rfl

theorem gram_PD : ∀ a b : Fin 8 × Fin 8, gramD (PD b) (PD a) = if a = b then 8 else 0 := by
  decide +kernel

theorem gram_P (a b : Fin 8 × Fin 8) :
    ∑ r, ∑ s, P b r s * P a r s = if a = b then 8 else 0 := by
  simp only [P_eq_mat]; rw [frob_mat, gram_PD]

theorem gram_eProd (a b : Fin 8) :
    ∑ r, ∑ s, eProd b r s * eProd a r s = if a = b then 8 else 0 := by
  have := gram_P (a, 0) (b, 0)
  simp only [P, Prod.mk.injEq, and_true] at this
  simpa [fProd] using this

/-! ## Passing to a field -/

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

/-- Prop 7.3(a): the 64 products `ê_S f_T` are linearly independent. -/
theorem prop73a_linIndep : LinearIndependent K fun a => (toK (P a) : Matrix (Fin 8) (Fin 8) K) :=
  linIndep_of_gram P 8 (by norm_num) gram_P

/-- Prop 7.3(a): the 64 products `ê_S f_T` span `M₈(K)`. -/
theorem prop73a_span_eq_top :
    Submodule.span K (Set.range fun a => (toK (P a) : Matrix (Fin 8) (Fin 8) K)) = ⊤ :=
  prop73a_linIndep.span_eq_top_of_card_eq_finrank (by simp [Module.finrank_matrix])

/-- Prop 7.3(a): the span of the 64 products has dimension 64. -/
theorem prop73a_finrank :
    Module.finrank K (Submodule.span K
      (Set.range fun a => (toK (P a) : Matrix (Fin 8) (Fin 8) K))) = 64 := by
  rw [finrank_span_eq_card prop73a_linIndep]; simp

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

/-- Prop 7.3(b): `c_i = (ê_i − f_i)/2` (integer form `2 c_i = ê_i − f_i`, `2 c_i† = ê_i + f_i`). -/
theorem prop73b_c_decomp (i : Fin 3) :
    (2 : ℤ) • c i = ehat i - f i ∧ (2 : ℤ) • cdag i = ehat i + f i := by
  constructor <;> · simp only [ehat, f, two_smul]; abel

/-! ### Prop 7.3(c): the pseudoscalar -/

def pseudo : Matrix (Fin 8) (Fin 8) ℤ := ehat 0 * ehat 1 * ehat 2

theorem prop73c_commute : ∀ i : Fin 3, pseudo * ehat i = ehat i * pseudo := by decide
theorem prop73c_sq : pseudo * pseudo = -1 := by decide
theorem prop73c_support_aux : ∀ p : Fin 8 × Fin 8,
    (pseudo p.1 p.2 ≠ 0 ↔ sub p.1 = (sub p.2)ᶜ) ∧
      (pseudo p.1 p.2 = 0 ∨ pseudo p.1 p.2 = 1 ∨ pseudo p.1 p.2 = -1) := by
  decide

/-- Prop 7.3(c): the support of `I` is the complement `Z ↦ K ∖ Z`, entries `±1`. -/
theorem prop73c_support (r s : Fin 8) :
    (pseudo r s ≠ 0 ↔ sub r = (sub s)ᶜ) ∧ (pseudo r s = 0 ∨ pseudo r s = 1 ∨ pseudo r s = -1) :=
  prop73c_support_aux (r, s)

omit [CharZero K] in
/-- Prop 7.3(c): `I` is central in the algebra generated by the `ê_i`. -/
theorem prop73c_central (x : Matrix (Fin 8) (Fin 8) K)
    (hx : x ∈ Algebra.adjoin K (Set.range fun i => (toK (ehat i) : Matrix (Fin 8) (Fin 8) K))) :
    toK pseudo * x = x * toK pseudo := by
  have hle : Algebra.adjoin K (Set.range fun i => (toK (ehat i) : Matrix (Fin 8) (Fin 8) K)) ≤
      Subalgebra.centralizer K {toK pseudo} := by
    rw [Algebra.adjoin_le_iff]
    rintro _ ⟨i, rfl⟩
    rw [SetLike.mem_coe, Subalgebra.mem_centralizer_iff]
    rintro g rfl
    rw [← map_mul, ← map_mul, prop73c_commute]
  have := hle hx
  rw [Subalgebra.mem_centralizer_iff] at this
  exact this _ rfl

end Field

/-! ## The six generators and the split form -/

/-- Signature weights `(1,1,1,-1,-1,-1)`. -/
def wZ : Fin 6 → ℤ := ![1, 1, 1, -1, -1, -1]
def w : Fin 6 → ℝ := ![1, 1, 1, -1, -1, -1]

/-- The generators `ê_1, ê_2, ê_3, f_1, f_2, f_3`. -/
def gen : Fin 6 → Matrix (Fin 8) (Fin 8) ℤ := ![ehat 0, ehat 1, ehat 2, f 0, f 1, f 2]

/-- Prop 7.3(a): `{ê_i, ê_j} = 2[i=j]`, `{f_i, f_j} = −2[i=j]`, `{ê_i, f_j} = 0`. -/
theorem prop73a_relations :
    (∀ i j : Fin 3, ehat i * ehat j + ehat j * ehat i = if i = j then 2 else 0) ∧
      (∀ i j : Fin 3, f i * f j + f j * f i = if i = j then -2 else 0) ∧
      (∀ i j : Fin 3, ehat i * f j + f j * ehat i = 0) := by
  refine ⟨by decide, by decide, by decide⟩

theorem gen_anticomm : ∀ k l : Fin 6,
    gen k * gen l + gen l * gen k = if k = l then (2 * wZ k) • (1 : Matrix (Fin 8) (Fin 8) ℤ)
      else 0 := by decide +kernel

theorem genR_anticomm (k l : Fin 6) :
    (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ) * toK (gen l) + toK (gen l) * toK (gen k) =
      (if k = l then 2 * w k else 0) • (1 : Matrix (Fin 8) (Fin 8) ℝ) := by
  rw [← map_mul, ← map_mul, ← map_add, gen_anticomm]
  split_ifs with hkl
  · subst hkl
    rw [map_zsmul, map_one, ← Int.cast_smul_eq_zsmul ℝ]
    congr 1
    fin_cases k <;> simp [w, wZ]
  · simp

/-- Polarised Clifford identity: for anticommuting generators `{g_k, g_l} = 2 μ_k [k=l]`,
`{Σ x_k g_k, Σ y_l g_l} = 2 (Σ μ_k x_k y_k)`. -/
theorem anticomm_sum {R A : Type*} [CommRing R] [Ring A] [Algebra R A] (g : Fin 6 → A)
    (μ : Fin 6 → R) (h : ∀ k l, g k * g l + g l * g k = (if k = l then 2 * μ k else 0) • 1)
    (x y : Fin 6 → R) :
    (∑ k, x k • g k) * (∑ l, y l • g l) + (∑ l, y l • g l) * (∑ k, x k • g k) =
      (2 * ∑ k, μ k * x k * y k) • (1 : A) := by
  have expand : ∀ a b : Fin 6 → R,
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

/-! ### Prop 7.3(a): `Cl(3,3) ≅ M₈(ℝ)` -/

/-- The quadratic form of signature `(3,3)` on `ℝ⁶`. -/
noncomputable def Q33 : QuadraticForm ℝ (Fin 6 → ℝ) := QuadraticMap.weightedSumSquares ℝ w

/-- `v ↦ Σ v_k g_k`. -/
noncomputable def genMap : (Fin 6 → ℝ) →ₗ[ℝ] Matrix (Fin 8) (Fin 8) ℝ :=
  ∑ k, (LinearMap.proj k).smulRight (toK (gen k))

theorem genMap_apply (v : Fin 6 → ℝ) : genMap v = ∑ k, v k • (toK (gen k) : Matrix _ _ ℝ) := by
  simp [genMap]

theorem genMap_sq (v : Fin 6 → ℝ) : genMap v * genMap v = algebraMap ℝ _ (Q33 v) := by
  have h := anticomm_sum (fun k => (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ)) w genR_anticomm v v
  rw [← genMap_apply, ← two_mul] at h
  rw [Algebra.algebraMap_eq_smul_one, Q33, QuadraticMap.weightedSumSquares_apply]
  have h2 : (2 : ℝ) • (genMap v * genMap v) =
      (2 : ℝ) • ((∑ k, w k • (v k * v k)) • (1 : Matrix (Fin 8) (Fin 8) ℝ)) := by
    rw [two_smul, ← two_mul, h, smul_smul]
    congr 1
    simp only [smul_eq_mul]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by ring
  exact smul_right_injective _ (two_ne_zero) h2

/-- The algebra map `Cl(3,3) → M₈(ℝ)` defined by `ê, f`. -/
noncomputable def cliffordHom : CliffordAlgebra Q33 →ₐ[ℝ] Matrix (Fin 8) (Fin 8) ℝ :=
  CliffordAlgebra.lift Q33 ⟨genMap, genMap_sq⟩

theorem cliffordHom_ι_single (k : Fin 6) :
    cliffordHom (CliffordAlgebra.ι Q33 (Pi.single k 1)) = toK (gen k) := by
  rw [cliffordHom, CliffordAlgebra.lift_ι_apply]
  show genMap (Pi.single k 1) = _
  rw [genMap_apply, Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

theorem finrank_cl33 : Module.finrank ℝ (CliffordAlgebra Q33) = 64 := by
  simp [(CliffordAlgebra.equivExterior Q33).finrank_eq,
    Module.finrank_eq_card_basis (Pi.basisFun ℝ (Fin 6)).ExteriorAlgebra]

theorem cliffordHom_surjective : Function.Surjective cliffordHom := by
  rw [← AlgHom.range_eq_top]
  have hg : ∀ k, (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ) ∈ cliffordHom.range :=
    fun k => ⟨_, cliffordHom_ι_single k⟩
  have hE : ∀ S, (toK (eProd S) : Matrix (Fin 8) (Fin 8) ℝ) ∈ cliffordHom.range := by
    intro S
    rw [eProd_ordered S, map_list_prod, List.map_map]
    apply Subalgebra.list_prod_mem
    intro x hx
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp hx
    fin_cases i
    · exact hg 0
    · exact hg 1
    · exact hg 2
  have hF : ∀ T, (toK (fProd T) : Matrix (Fin 8) (Fin 8) ℝ) ∈ cliffordHom.range := by
    intro T
    rw [fProd_ordered T, map_list_prod, List.map_map]
    apply Subalgebra.list_prod_mem
    intro x hx
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp hx
    fin_cases i
    · exact hg 3
    · exact hg 4
    · exact hg 5
  rw [eq_top_iff]
  have : Submodule.span ℝ (Set.range fun a => (toK (P a) : Matrix (Fin 8) (Fin 8) ℝ)) ≤
      Subalgebra.toSubmodule cliffordHom.range := by
    rw [Submodule.span_le]
    rintro _ ⟨a, rfl⟩
    show toK (eProd a.1 * fProd a.2) ∈ Subalgebra.toSubmodule cliffordHom.range
    rw [Subalgebra.mem_toSubmodule, map_mul]
    exact Subalgebra.mul_mem _ (hE a.1) (hF a.2)
  rw [prop73a_span_eq_top] at this
  intro x _
  exact this (Submodule.mem_top (x := x))

/-- Prop 7.3(a): `ê, f` define an isomorphism `Cl(3,3) ≅ M₈(ℝ)` (surjective by the 64 products,
injective since both sides have dimension 64). -/
theorem prop73a_cliffordHom_bijective : Function.Bijective cliffordHom := by
  refine ⟨?_, cliffordHom_surjective⟩
  have : FiniteDimensional ℝ (CliffordAlgebra Q33) :=
    Module.finite_of_finrank_eq_succ finrank_cl33
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (f := cliffordHom.toLinearMap) (by rw [finrank_cl33, Module.finrank_matrix]; simp)).mpr
    cliffordHom_surjective

noncomputable def cl33Equiv : CliffordAlgebra Q33 ≃ₐ[ℝ] Matrix (Fin 8) (Fin 8) ℝ :=
  AlgEquiv.ofBijective cliffordHom prop73a_cliffordHom_bijective

/-! ## Proposition 7.5: the split form on `span{c_i, c_i†}` -/

/-- The form `B(a,b) = ½ tr(ab + ba) / 8`. -/
noncomputable def Bf (a b : Matrix (Fin 8) (Fin 8) ℝ) : ℝ := (1 / 2) * trace (a * b + b * a) / 8

/-- The six operators `c_1, c_2, c_3, c_1†, c_2†, c_3†`. -/
def six : Fin 6 → Matrix (Fin 8) (Fin 8) ℤ := ![c 0, c 1, c 2, cdag 0, cdag 1, cdag 2]

theorem gram_six : ∀ a b : Fin 6, ∑ r, ∑ s, six b r s * six a r s = if a = b then 4 else 0 := by
  decide +kernel

theorem gram_gen : ∀ a b : Fin 6, ∑ r, ∑ s, gen b r s * gen a r s = if a = b then 8 else 0 := by
  decide +kernel

/-- Proposition 7.5: the six operators `c_i, c_i†` are linearly independent. -/
theorem rem75_six_linIndep : LinearIndependent ℝ fun k => (toK (six k) : Matrix (Fin 8) (Fin 8) ℝ) :=
  linIndep_of_gram six 4 (by norm_num) gram_six

theorem gen_linIndep : LinearIndependent ℝ fun k => (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ) :=
  linIndep_of_gram gen 8 (by norm_num) gram_gen

/-- The real span of the `c_i, c_i†`. -/
noncomputable abbrev V : Submodule ℝ (Matrix (Fin 8) (Fin 8) ℝ) :=
  Submodule.span ℝ (Set.range fun k => (toK (six k) : Matrix (Fin 8) (Fin 8) ℝ))

theorem rem75_finrank_V : Module.finrank ℝ V = 6 := by
  rw [finrank_span_eq_card rem75_six_linIndep]; simp

/-- Proposition 7.5: `span{c_i, c_i†} = span{ê_i, f_i}`. -/
theorem rem75_span_eq :
    V = Submodule.span ℝ (Set.range fun k => (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ)) := by
  have hs : ∀ k, (toK (six k) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V := fun k =>
    Submodule.subset_span ⟨k, rfl⟩
  have hg : ∀ k, (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ) ∈
      Submodule.span ℝ (Set.range fun k => (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ)) := fun k =>
    Submodule.subset_span ⟨k, rfl⟩
  apply le_antisymm
  · rw [Submodule.span_le]
    rintro _ ⟨k, rfl⟩
    have key : ∀ i : Fin 3, (toK (c i) : Matrix (Fin 8) (Fin 8) ℝ) =
          (1 / 2 : ℝ) • (toK (ehat i) - toK (f i)) ∧
        (toK (cdag i) : Matrix (Fin 8) (Fin 8) ℝ) = (1 / 2 : ℝ) • (toK (ehat i) + toK (f i)) := by
      intro i
      obtain ⟨h1, h2⟩ := prop73b_c_decomp i
      rw [← map_sub, ← h1, ← map_add, ← h2, map_zsmul, map_zsmul, ← Int.cast_smul_eq_zsmul ℝ,
        ← Int.cast_smul_eq_zsmul ℝ, smul_smul, smul_smul]
      norm_num
    simp only [SetLike.mem_coe]
    fin_cases k
    · change toK (c 0) ∈ _
      rw [(key 0).1]
      exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (hg 0) (hg 3))
    · change toK (c 1) ∈ _
      rw [(key 1).1]
      exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (hg 1) (hg 4))
    · change toK (c 2) ∈ _
      rw [(key 2).1]
      exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (hg 2) (hg 5))
    · change toK (cdag 0) ∈ _
      rw [(key 0).2]
      exact Submodule.smul_mem _ _ (Submodule.add_mem _ (hg 0) (hg 3))
    · change toK (cdag 1) ∈ _
      rw [(key 1).2]
      exact Submodule.smul_mem _ _ (Submodule.add_mem _ (hg 1) (hg 4))
    · change toK (cdag 2) ∈ _
      rw [(key 2).2]
      exact Submodule.smul_mem _ _ (Submodule.add_mem _ (hg 2) (hg 5))
  · rw [Submodule.span_le]
    rintro _ ⟨k, rfl⟩
    simp only [SetLike.mem_coe]
    have he : ∀ i : Fin 3, (toK (cdag i) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V →
        (toK (c i) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V → (toK (ehat i) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V :=
      fun i h1 h2 => by rw [ehat, map_add]; exact Submodule.add_mem _ h1 h2
    have hf : ∀ i : Fin 3, (toK (cdag i) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V →
        (toK (c i) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V → (toK (f i) : Matrix (Fin 8) (Fin 8) ℝ) ∈ V :=
      fun i h1 h2 => by rw [f, map_sub]; exact Submodule.sub_mem _ h1 h2
    fin_cases k
    · exact he 0 (hs 3) (hs 0)
    · exact he 1 (hs 4) (hs 1)
    · exact he 2 (hs 5) (hs 2)
    · exact hf 0 (hs 3) (hs 0)
    · exact hf 1 (hs 4) (hs 1)
    · exact hf 2 (hs 5) (hs 2)

/-- Proposition 7.5: Gram matrix of `B` on `ê, f`: `diag(1,1,1,−1,−1,−1)`. -/
theorem rem75_gram_gen (k l : Fin 6) :
    Bf (toK (gen k)) (toK (gen l)) = if k = l then w k else 0 := by
  rw [Bf, genR_anticomm, trace_smul, trace_one, Fintype.card_fin, smul_eq_mul]
  split_ifs <;> ring

/-- Proposition 7.5: `B(c_i, c_j†) = ½[i=j]`, `B(c_i, c_j) = B(c_i†, c_j†) = 0`. -/
theorem rem75_gram_c (i j : Fin 3) :
    Bf (toK (c i)) (toK (cdag j)) = (if i = j then 1 / 2 else 0) ∧
      Bf (toK (c i)) (toK (c j)) = 0 ∧ Bf (toK (cdag i)) (toK (cdag j)) = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Bf, ← map_mul, ← map_mul, ← map_add, prop72a_CAR]
    split_ifs <;> simp
  · rw [Bf, ← map_mul, ← map_mul, ← map_add, prop72a_anticomm_c]; simp
  · rw [Bf, ← map_mul, ← map_mul, ← map_add, prop72a_anticomm_cdag]; simp

/-- Proposition 7.5: on `span{ê, f}` (= `V`), `½{a,b}` is the scalar `B(a,b) = Σ w_k x_k y_k`. -/
theorem rem75_scalar (x y : Fin 6 → ℝ) :
    let a := ∑ k, x k • (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ)
    let b := ∑ k, y k • (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ)
    (1 / 2 : ℝ) • (a * b + b * a) = (∑ k, w k * x k * y k) • 1 ∧
      Bf a b = ∑ k, w k * x k * y k := by
  intro a b
  have h := anticomm_sum (fun k => (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ)) w genR_anticomm x y
  refine ⟨?_, ?_⟩
  · rw [h, smul_smul]; congr 1; ring
  · rw [Bf, h, trace_smul, trace_one, Fintype.card_fin, smul_eq_mul]; ring

/-- The form `B` as a bilinear map on `V`. -/
noncomputable def BV : LinearMap.BilinForm ℝ V :=
  LinearMap.mk₂ ℝ (fun a b => Bf a b)
    (fun a a' b => by simp only [Bf, Submodule.coe_add, add_mul, mul_add, trace_add]; ring)
    (fun r a b => by
      simp only [Bf, Submodule.coe_smul, smul_mul_assoc, mul_smul_comm, trace_add, trace_smul,
        smul_eq_mul]; ring)
    (fun a b b' => by simp only [Bf, Submodule.coe_add, add_mul, mul_add, trace_add]; ring)
    (fun r a b => by
      simp only [Bf, Submodule.coe_smul, smul_mul_assoc, mul_smul_comm, trace_add, trace_smul,
        smul_eq_mul]; ring)

/-- The quadratic form `a ↦ B(a,a)` on `V`. -/
noncomputable def QV : QuadraticForm ℝ V := BV.toQuadraticMap

/-- The basis `ê_1, ê_2, ê_3, f_1, f_2, f_3` of `V`. -/
noncomputable def basisV : Module.Basis (Fin 6) ℝ V :=
  (Module.Basis.span gen_linIndep).map (LinearEquiv.ofEq _ _ rem75_span_eq.symm)

theorem basisV_apply (k : Fin 6) : (basisV k : Matrix (Fin 8) (Fin 8) ℝ) = toK (gen k) := by
  simp [basisV, Module.Basis.span_apply]

/-- Proposition 7.5: in the basis `ê, f`, `B` is the weighted sum of squares with weights
`(1,1,1,−1,−1,−1)`. -/
noncomputable def isoV : Q33.IsometryEquiv QV where
  toLinearEquiv := basisV.equivFun.symm
  map_app' x := by
    show BV (basisV.equivFun.symm x) (basisV.equivFun.symm x) = Q33 x
    have hx : ((basisV.equivFun.symm x : V) : Matrix (Fin 8) (Fin 8) ℝ) =
        ∑ k, x k • (toK (gen k) : Matrix (Fin 8) (Fin 8) ℝ) := by
      rw [Module.Basis.equivFun_symm_apply, Submodule.coe_sum]
      simp only [Submodule.coe_smul, basisV_apply]
    rw [BV, LinearMap.mk₂_apply, hx, (rem75_scalar x x).2, Q33,
      QuadraticMap.weightedSumSquares_apply]
    exact Finset.sum_congr rfl fun k _ => by simp only [smul_eq_mul]; ring

theorem rem75_equivalent : QV.Equivalent Q33 := ⟨isoV.symm⟩

/-- Proposition 7.5 (with Sylvester's law of inertia, Mathlib's `sigPos`/`sigNeg`): the form `B`
on `span{c_i, c_i†}` has signature `(3,3)`: the maximal positive-definite and negative-definite
subspaces both have dimension 3 (so every orthogonal basis has three vectors of each sign). -/
theorem rem75_signature : sigPos QV = 3 ∧ sigNeg QV = 3 := by
  have hp : {i : Fin 6 | 0 < w i} = ↑({0, 1, 2} : Finset (Fin 6)) := by
    ext i; fin_cases i <;> simp [w]
  have hn : {i : Fin 6 | w i < 0} = ↑({3, 4, 5} : Finset (Fin 6)) := by
    ext i; fin_cases i <;> simp [w]
  refine ⟨?_, ?_⟩
  · rw [QuadraticForm.sigPos_of_equiv_weightedSumSquares rem75_equivalent, hp,
      Set.ncard_coe_finset]; rfl
  · rw [QuadraticForm.sigNeg_of_equiv_weightedSumSquares rem75_equivalent, hn,
      Set.ncard_coe_finset]; rfl

/-- Proposition 7.5: the form is nondegenerate (trivial radical). -/
theorem rem75_nondegenerate : Module.finrank ℝ QV.radical = 0 := by
  have h := QuadraticForm.sigPos_add_sigNeg_add_radical (Q := QV)
  rw [rem75_signature.1, rem75_signature.2, rem75_finrank_V] at h
  omega

end CliffordCube

#print axioms CliffordCube.sub_bijective
#print axioms CliffordCube.prop72a_anticomm_c
#print axioms CliffordCube.prop72a_anticomm_cdag
#print axioms CliffordCube.prop72a_CAR
#print axioms CliffordCube.prop72a_transpose
#print axioms CliffordCube.prop72b_ehat_eq_Lmul
#print axioms CliffordCube.prop72b_ehat_sq
#print axioms CliffordCube.prop72b_ehat_support
#print axioms CliffordCube.prop72c_cdag_support
#print axioms CliffordCube.prop72c_c_support
#print axioms CliffordCube.prop72c_domains
#print axioms CliffordCube.prop72c_images
#print axioms CliffordCube.prop72bc_flip_is_join
#print axioms CliffordCube.prop72d_nu_idem
#print axioms CliffordCube.prop72d_N
#print axioms CliffordCube.prop72d_perm_commute
#print axioms CliffordCube.eProd_ordered
#print axioms CliffordCube.fProd_ordered
#print axioms CliffordCube.prop73a_relations
#print axioms CliffordCube.prop73a_linIndep
#print axioms CliffordCube.prop73a_span_eq_top
#print axioms CliffordCube.prop73a_finrank
#print axioms CliffordCube.prop73a_cliffordHom_bijective
#print axioms CliffordCube.prop73b_linIndep
#print axioms CliffordCube.prop73b_finrank
#print axioms CliffordCube.prop73b_not_mem
#print axioms CliffordCube.prop73b_c_decomp
#print axioms CliffordCube.prop73c_commute
#print axioms CliffordCube.prop73c_sq
#print axioms CliffordCube.prop73c_support
#print axioms CliffordCube.prop73c_central
#print axioms CliffordCube.rem75_six_linIndep
#print axioms CliffordCube.rem75_finrank_V
#print axioms CliffordCube.rem75_span_eq
#print axioms CliffordCube.rem75_gram_gen
#print axioms CliffordCube.rem75_gram_c
#print axioms CliffordCube.rem75_scalar
#print axioms CliffordCube.rem75_equivalent
#print axioms CliffordCube.rem75_signature
#print axioms CliffordCube.rem75_nondegenerate
