import Mathlib
import CalChecks.ClosureMn

/-!
# Natural spectral invariants on the category of matrix algebras (test T3.5)

Category `𝐅`: objects `Mₙ(ℂ)`, morphisms the (not necessarily unital) `*`-homomorphisms.
A family `f n : Pos(n) → S` is *natural* if `f m (φ X) = f n X` for every morphism `φ` and PSD `X`.
The paper proof is in `canonicalization/natural_invariants.md`. Formalized here:

* `IsStarHom` and the generators: `kron_one_isStarHom` (`X ↦ X ⊗ 1ₖ`), `directSum_isStarHom`
  (`X ↦ X ⊕ 0`, reusing `ClosureMn.embed_star_hom`), `conj_isStarHom` (`X ↦ U X Uᴴ`, `U` unitary),
  `reindex_isStarHom`, `IsStarHom.comp`, `zero_isStarHom`; injectivity of the first three
  (`kron_one_injective`, `directSum_injective`, `conj_injective`); every `*`-hom maps PSD to PSD
  (`IsStarHom.posSemidef`).
* Zero-morphism collapse: `natural_all_const` (every invariant natural along all `*`-homs is
  constant), `nonzero_not_natural_all` / `nonzero_natural_injective` (`X ≠ 0`, a function of the
  set of nonzero eigenvalues, is natural along injective `*`-homs but not along all of them).
* Multiplicities: `mult X c` = multiplicity of `c` as a root of `charpoly X`. `mult_kron_one`
  (`× card k`), `mult_directSum` (unchanged for `c ≠ 0`), `mult_conj`, `mult_reindex`,
  `mult_standard` (`X ↦ U (X ⊗ 1ₖ ⊕ 0) Uᴴ` multiplies every nonzero multiplicity by `card k`).
* Counterexample to the conjecture (a): `X₁ = diag(1,1,2)`, `Y₁ = diag(1,2,2)` have the same set
  `{1,2}` of nonzero eigenvalues (`X1_support`, `Y1_support`) but are separated by the invariant
  `Q X := (mult X 1 = 2 * mult X 2)` (`Q_X1`, `Q_Y1`), which is invariant under every standard
  morphism with `k ≥ 1` (`Q_standard`).
* Zigzag lemma: `diag_kron_one`, `diag_directSum`, `zigzag_example`.
* Non-naturality witnesses at explicit sizes: `trace_witness`, `det_witness_directSum`,
  `det_witness_kron`, `e2_witness`, `rank_witness`, `purity_witness`; and the positive facts
  `trace_directSum`, `trace_sq_directSum` (purity is natural along `⊕0`, not a witness).

Not formalized: the structure theorem for `*`-homomorphisms `Mₙ → Mₘ`, and the identification of
`charpoly` root multiplicities with eigenvalue multiplicities for Hermitian matrices (standard).
-/

open Matrix Polynomial
open scoped Kronecker ComplexOrder MatrixOrder

namespace NaturalInvariants

set_option linter.unusedSectionVars false

variable {n m k : Type*} [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m]
  [Fintype k] [DecidableEq k]

/-! ## Morphisms -/

/-- A (not necessarily unital) `*`-homomorphism of matrix algebras. -/
structure IsStarHom {p q : Type*} [Fintype p] [Fintype q] (φ : Matrix p p ℂ → Matrix q q ℂ) :
    Prop where
  map_add : ∀ A B, φ (A + B) = φ A + φ B
  map_smul : ∀ (c : ℂ) A, φ (c • A) = c • φ A
  map_mul : ∀ A B, φ (A * B) = φ A * φ B
  map_star : ∀ A, φ Aᴴ = (φ A)ᴴ

theorem IsStarHom.map_zero {φ : Matrix n n ℂ → Matrix m m ℂ} (h : IsStarHom φ) : φ 0 = 0 := by
  have := h.map_smul 0 0
  simpa using this

theorem IsStarHom.comp {o : Type*} [Fintype o] {φ : Matrix n n ℂ → Matrix m m ℂ}
    {ψ : Matrix m m ℂ → Matrix o o ℂ} (hφ : IsStarHom φ) (hψ : IsStarHom ψ) :
    IsStarHom (ψ ∘ φ) where
  map_add A B := by simp [hφ.map_add, hψ.map_add]
  map_smul c A := by simp [hφ.map_smul, hψ.map_smul]
  map_mul A B := by simp [hφ.map_mul, hψ.map_mul]
  map_star A := by simp [hφ.map_star, hψ.map_star]

/-- Every `*`-homomorphism maps `Pos(n)` into `Pos(m)`. -/
theorem IsStarHom.posSemidef {φ : Matrix n n ℂ → Matrix m m ℂ} (h : IsStarHom φ)
    {X : Matrix n n ℂ} (hX : X.PosSemidef) : (φ X).PosSemidef := by
  obtain ⟨B, rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hX.nonneg
  rw [star_eq_conjTranspose, h.map_mul, h.map_star]
  exact posSemidef_conjTranspose_mul_self _

/-- The zero map is a `*`-homomorphism. -/
theorem zero_isStarHom : IsStarHom (fun _ : Matrix n n ℂ => (0 : Matrix m m ℂ)) where
  map_add _ _ := by simp
  map_smul _ _ := by simp
  map_mul _ _ := by simp
  map_star _ := by simp

/-- `X ↦ X ⊗ 1ₖ` is a `*`-homomorphism (unital). -/
theorem kron_one_isStarHom :
    IsStarHom (fun X : Matrix n n ℂ => X ⊗ₖ (1 : Matrix k k ℂ)) where
  map_add A B := add_kronecker A B 1
  map_smul c A := smul_kronecker c A 1
  map_mul A B := by
    show (A * B) ⊗ₖ (1 : Matrix k k ℂ) = (A ⊗ₖ 1) * (B ⊗ₖ 1)
    rw [← mul_kronecker_mul, Matrix.one_mul]
  map_star A := by simp [conjTranspose_kronecker]

/-- `X ↦ X ⊕ 0` is a `*`-homomorphism (reuses `ClosureMn.embed_star_hom`). -/
theorem directSum_isStarHom :
    IsStarHom (fun X : Matrix n n ℂ => fromBlocks X 0 0 (0 : Matrix m m ℂ)) where
  map_add A B := (ClosureMn.embed_star_hom (m := m) A B 0).2.1
  map_smul c A := (ClosureMn.embed_star_hom (m := m) A A c).2.2.1
  map_mul A B := (ClosureMn.embed_star_hom (m := m) A B 0).1
  map_star A := (ClosureMn.embed_star_hom (m := m) A A 0).2.2.2

/-- Unitary conjugation is a `*`-homomorphism. -/
theorem conj_isStarHom (U : Matrix m m ℂ) (hU : U ∈ unitaryGroup m ℂ) :
    IsStarHom (fun X : Matrix m m ℂ => U * X * Uᴴ) where
  map_add A B := by simp [Matrix.mul_add, Matrix.add_mul]
  map_smul c A := by simp
  map_mul A B := by
    have h : Uᴴ * U = 1 := by
      have := (mem_unitaryGroup_iff').1 hU; rwa [star_eq_conjTranspose] at this
    calc U * (A * B) * Uᴴ = U * A * (Uᴴ * U) * B * Uᴴ := by
          rw [h, Matrix.mul_one]; simp [Matrix.mul_assoc]
      _ = U * A * Uᴴ * (U * B * Uᴴ) := by simp [Matrix.mul_assoc]
  map_star A := by simp [conjTranspose_mul, Matrix.mul_assoc]

/-- Relabelling the basis (a permutation conjugation) is a `*`-homomorphism. -/
theorem reindex_isStarHom (e : n ≃ m) : IsStarHom (fun X : Matrix n n ℂ => reindex e e X) where
  map_add A B := by ext; simp
  map_smul c A := by ext; simp
  map_mul A B := by simp [reindex_apply, submatrix_mul_equiv]
  map_star A := by simp [reindex_apply, conjTranspose_submatrix]

theorem kron_one_injective [Nonempty k] :
    Function.Injective (fun X : Matrix n n ℂ => X ⊗ₖ (1 : Matrix k k ℂ)) := by
  intro A B h
  obtain ⟨a⟩ := ‹Nonempty k›
  ext i j
  have := congrFun (congrFun h (i, a)) (j, a)
  simpa [kroneckerMap_apply] using this

theorem directSum_injective :
    Function.Injective (fun X : Matrix n n ℂ => fromBlocks X 0 0 (0 : Matrix m m ℂ)) := by
  intro A B h
  ext i j
  have := congrFun (congrFun h (Sum.inl i)) (Sum.inl j)
  simpa using this

theorem conj_injective (U : Matrix m m ℂ) (hU : U ∈ unitaryGroup m ℂ) :
    Function.Injective (fun X : Matrix m m ℂ => U * X * Uᴴ) := by
  intro A B h
  have h1 : Uᴴ * U = 1 := by
    have := (mem_unitaryGroup_iff').1 hU; rwa [star_eq_conjTranspose] at this
  have h2 : Uᴴ * (U * A * Uᴴ) * U = Uᴴ * (U * B * Uᴴ) * U := by simp only at h; rw [h]
  have e : ∀ C : Matrix m m ℂ, Uᴴ * (U * C * Uᴴ) * U = C := by
    intro C
    calc Uᴴ * (U * C * Uᴴ) * U = (Uᴴ * U) * C * (Uᴴ * U) := by simp only [Matrix.mul_assoc]
      _ = C := by rw [h1, Matrix.one_mul, Matrix.mul_one]
  rwa [e, e] at h2

/-! ## Naturality and the zero-morphism collapse -/

/-- Naturality of a family `f n : Mₙ → S` (evaluated on PSD inputs) along a class `P` of maps. -/
def Natural {S : Type*} (f : ∀ n : ℕ, Matrix (Fin n) (Fin n) ℂ → S)
    (P : ∀ a b : ℕ, (Matrix (Fin a) (Fin a) ℂ → Matrix (Fin b) (Fin b) ℂ) → Prop) : Prop :=
  ∀ (a b : ℕ) (φ : Matrix (Fin a) (Fin a) ℂ → Matrix (Fin b) (Fin b) ℂ), P a b φ →
    ∀ X : Matrix (Fin a) (Fin a) ℂ, X.PosSemidef → f b (φ X) = f a X

/-- All `*`-homomorphisms, the zero map included. -/
def AllStarHom (a b : ℕ) (φ : Matrix (Fin a) (Fin a) ℂ → Matrix (Fin b) (Fin b) ℂ) : Prop :=
  IsStarHom φ

/-- Injective (equivalently, nonzero) `*`-homomorphisms. -/
def InjStarHom (a b : ℕ) (φ : Matrix (Fin a) (Fin a) ℂ → Matrix (Fin b) (Fin b) ℂ) : Prop :=
  IsStarHom φ ∧ Function.Injective φ

/-- **Collapse.** If zero morphisms are allowed, every natural invariant is constant:
`f n X = f 1 0` for every `n` and every PSD `X`. -/
theorem natural_all_const {S : Type*} (f : ∀ n : ℕ, Matrix (Fin n) (Fin n) ℂ → S)
    (hf : Natural f AllStarHom) (a : ℕ) (X : Matrix (Fin a) (Fin a) ℂ) (hX : X.PosSemidef) :
    f a X = f 1 0 :=
  (hf a 1 (fun _ => 0) zero_isStarHom X hX).symm

/-- `X ≠ 0` (i.e. "the set of nonzero eigenvalues is nonempty") is not natural on `𝐅`. -/
theorem nonzero_not_natural_all : ¬ Natural (fun _ X => X ≠ 0) AllStarHom := by
  intro h
  have h1 := natural_all_const (fun _ X => X ≠ 0) h 1 1 PosSemidef.one
  have : (1 : Matrix (Fin 1) (Fin 1) ℂ) ≠ 0 := one_ne_zero
  rw [h1] at this
  exact this rfl

/-- ... but it is natural along injective `*`-homomorphisms. -/
theorem nonzero_natural_injective : Natural (fun _ X => X ≠ 0) InjStarHom := by
  intro a b φ ⟨hφ, hinj⟩ X _
  simp only
  rw [← hφ.map_zero]
  exact propext ⟨fun h h' => h (congrArg φ h'), fun h h' => h (hinj h')⟩

/-! ## Multiplicities of eigenvalues (roots of the characteristic polynomial) -/

/-- Multiplicity of `c` as a root of `charpoly X` (for Hermitian `X`: the eigenvalue
multiplicity). -/
noncomputable def mult (X : Matrix n n ℂ) (c : ℂ) : ℕ := (charpoly X).roots.count c

theorem charmatrix_kron_one (M : Matrix n n ℂ) :
    charmatrix (M ⊗ₖ (1 : Matrix k k ℂ)) = charmatrix M ⊗ₖ (1 : Matrix k k ℂ[X]) := by
  ext ⟨i, a⟩ ⟨j, b⟩
  simp only [charmatrix_apply, kroneckerMap_apply, diagonal_apply, one_apply]
  by_cases hij : i = j <;> by_cases hab : a = b <;> simp [hij, hab]

theorem charpoly_kron_one (M : Matrix n n ℂ) :
    charpoly (M ⊗ₖ (1 : Matrix k k ℂ)) = (charpoly M) ^ Fintype.card k := by
  rw [charpoly, charmatrix_kron_one, det_kronecker, det_one, one_pow, mul_one, charpoly]

/-- `⊗ 1ₖ` multiplies every multiplicity by `card k`. -/
theorem mult_kron_one (M : Matrix n n ℂ) (c : ℂ) :
    mult (M ⊗ₖ (1 : Matrix k k ℂ)) c = Fintype.card k * mult M c := by
  rw [mult, charpoly_kron_one, roots_pow, Multiset.count_nsmul, mult]

/-- `⊕ 0` keeps every nonzero multiplicity. -/
theorem mult_directSum (M : Matrix n n ℂ) {c : ℂ} (hc : c ≠ 0) :
    mult (fromBlocks M 0 0 (0 : Matrix m m ℂ)) c = mult M c := by
  have hne : charpoly M * (Polynomial.X : ℂ[X]) ^ Fintype.card m ≠ 0 :=
    ((charpoly_monic M).mul ((monic_X).pow _)).ne_zero
  rw [mult, charpoly_fromBlocks_zero₁₂, charpoly_zero, roots_mul hne, roots_X_pow,
    Multiset.count_add, Multiset.count_nsmul, mult]
  simp [hc]

theorem mult_conj (U : Matrix m m ℂ) (hU : U ∈ unitaryGroup m ℂ) (M : Matrix m m ℂ) (c : ℂ) :
    mult (U * M * Uᴴ) c = mult M c := by
  have h : Uᴴ * U = 1 := by
    have := (mem_unitaryGroup_iff').1 hU; rwa [star_eq_conjTranspose] at this
  rw [mult, charpoly_mul_comm, ← Matrix.mul_assoc, h, Matrix.one_mul, mult]

theorem mult_reindex (e : n ≃ m) (M : Matrix n n ℂ) (c : ℂ) :
    mult (reindex e e M) c = mult M c := by
  rw [mult, charpoly_reindex, mult]

/-- The standard morphism `X ↦ U (X ⊗ 1ₖ ⊕ 0) Uᴴ` is a `*`-homomorphism, injective when `k` is
nonempty. -/
theorem standard_isStarHom (U : Matrix (n × k ⊕ m) (n × k ⊕ m) ℂ)
    (hU : U ∈ unitaryGroup (n × k ⊕ m) ℂ) :
    IsStarHom (fun X : Matrix n n ℂ =>
      U * fromBlocks (X ⊗ₖ (1 : Matrix k k ℂ)) 0 0 (0 : Matrix m m ℂ) * Uᴴ) :=
  (kron_one_isStarHom.comp directSum_isStarHom).comp (conj_isStarHom U hU)

theorem standard_injective [Nonempty k] (U : Matrix (n × k ⊕ m) (n × k ⊕ m) ℂ)
    (hU : U ∈ unitaryGroup (n × k ⊕ m) ℂ) :
    Function.Injective (fun X : Matrix n n ℂ =>
      U * fromBlocks (X ⊗ₖ (1 : Matrix k k ℂ)) 0 0 (0 : Matrix m m ℂ) * Uᴴ) :=
  (conj_injective U hU).comp (directSum_injective.comp kron_one_injective)

/-- **Direction (⇐), generator level.** The standard morphism multiplies every nonzero
multiplicity by `card k`. -/
theorem mult_standard (U : Matrix (n × k ⊕ m) (n × k ⊕ m) ℂ) (hU : U ∈ unitaryGroup (n × k ⊕ m) ℂ)
    (X : Matrix n n ℂ) {c : ℂ} (hc : c ≠ 0) :
    mult (U * fromBlocks (X ⊗ₖ (1 : Matrix k k ℂ)) 0 0 (0 : Matrix m m ℂ) * Uᴴ) c =
      Fintype.card k * mult X c := by
  rw [mult_conj U hU, mult_directSum _ hc, mult_kron_one]

/-- Consequently the *set* of nonzero eigenvalues is preserved by every injective standard
morphism. -/
theorem support_standard [Nonempty k] (U : Matrix (n × k ⊕ m) (n × k ⊕ m) ℂ)
    (hU : U ∈ unitaryGroup (n × k ⊕ m) ℂ) (X : Matrix n n ℂ) {c : ℂ} (hc : c ≠ 0) :
    0 < mult (U * fromBlocks (X ⊗ₖ (1 : Matrix k k ℂ)) 0 0 (0 : Matrix m m ℂ) * Uᴴ) c ↔
      0 < mult X c := by
  rw [mult_standard U hU X hc]
  have : 0 < Fintype.card k := Fintype.card_pos
  constructor
  · intro h; exact Nat.pos_of_mul_pos_left h
  · intro h; exact Nat.mul_pos this h

/-! ## Counterexample to conjecture (a): `{1,1,2}` versus `{1,2,2}` -/

theorem mult_diagonal (d : n → ℂ) (c : ℂ) :
    mult (diagonal d) c = (Finset.univ.val.map d).count c := by
  rw [mult, charpoly_diagonal]
  have : (∏ i, (Polynomial.X - C (d i)) : ℂ[X]) =
      ((Finset.univ.val.map d).map fun a => Polynomial.X - C a).prod := by
    rw [Multiset.map_map]; rfl
  rw [this, roots_multiset_prod_X_sub_C]

theorem map_fin3 (d : Fin 3 → ℂ) : (Finset.univ.val.map d) = ({d 0, d 1, d 2} : Multiset ℂ) := by
  rw [Fin.univ_val_map]; rfl

/-- `X₁ = diag(1,1,2)`. -/
noncomputable def X1 : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![1, 1, 2]
/-- `Y₁ = diag(1,2,2)`. -/
noncomputable def Y1 : Matrix (Fin 3) (Fin 3) ℂ := diagonal ![1, 2, 2]

theorem X1_psd : X1.PosSemidef := by
  rw [X1, posSemidef_diagonal_iff]; intro i; fin_cases i <;> simp
theorem Y1_psd : Y1.PosSemidef := by
  rw [Y1, posSemidef_diagonal_iff]; intro i; fin_cases i <;> simp

theorem mult_X1 : mult X1 1 = 2 ∧ mult X1 2 = 1 ∧ ∀ c : ℂ, c ≠ 1 → c ≠ 2 → mult X1 c = 0 := by
  simp only [X1, mult_diagonal, map_fin3]
  refine ⟨by simp, by simp, fun c h1 h2 => by simp [h1, h2]⟩

theorem mult_Y1 : mult Y1 1 = 1 ∧ mult Y1 2 = 2 ∧ ∀ c : ℂ, c ≠ 1 → c ≠ 2 → mult Y1 c = 0 := by
  simp only [Y1, mult_diagonal, map_fin3]
  refine ⟨by simp, by simp, fun c h1 h2 => by simp [h1, h2]⟩

/-- Same set of nonzero eigenvalues, `{1, 2}`. -/
theorem X1_support (c : ℂ) : 0 < mult X1 c ↔ c = 1 ∨ c = 2 := by
  obtain ⟨h1, h2, h0⟩ := mult_X1
  by_cases e1 : c = 1
  · subst e1; simp [h1]
  by_cases e2 : c = 2
  · subst e2; simp [h2]
  simp [h0 c e1 e2, e1, e2]

theorem Y1_support (c : ℂ) : 0 < mult Y1 c ↔ c = 1 ∨ c = 2 := by
  obtain ⟨h1, h2, h0⟩ := mult_Y1
  by_cases e1 : c = 1
  · subst e1; simp [h1]
  by_cases e2 : c = 2
  · subst e2; simp [h2]
  simp [h0 c e1 e2, e1, e2]

/-- The invariant `Q X : mult X 1 = 2 · mult X 2` (multiplicity ratio). -/
def Q (X : Matrix n n ℂ) : Prop := mult X 1 = 2 * mult X 2

/-- `Q` is invariant under every injective standard morphism. -/
theorem Q_standard [Nonempty k] (U : Matrix (n × k ⊕ m) (n × k ⊕ m) ℂ)
    (hU : U ∈ unitaryGroup (n × k ⊕ m) ℂ) (X : Matrix n n ℂ) :
    Q (U * fromBlocks (X ⊗ₖ (1 : Matrix k k ℂ)) 0 0 (0 : Matrix m m ℂ) * Uᴴ) ↔ Q X := by
  unfold Q
  rw [mult_standard U hU X one_ne_zero, mult_standard U hU X two_ne_zero]
  have hk : 0 < Fintype.card k := Fintype.card_pos
  constructor
  · intro h
    have : Fintype.card k * mult X 1 = Fintype.card k * (2 * mult X 2) := by rw [h]; ring
    exact Nat.eq_of_mul_eq_mul_left hk this
  · intro h; rw [h]; ring

/-- `Q` separates `X₁` and `Y₁`. -/
theorem Q_X1 : Q X1 := by unfold Q; rw [mult_X1.1, mult_X1.2.1]
theorem Q_Y1 : ¬ Q Y1 := by unfold Q; rw [mult_Y1.1, mult_Y1.2.1]; norm_num

/-! ## The zigzag lemma (diagonal form) -/

/-- `diag(d) ⊗ 1ₖ = diag(d repeated k times blockwise)`: index `(i, a)` carries `d i`. -/
theorem diag_kron_one (d : n → ℂ) :
    diagonal d ⊗ₖ (1 : Matrix k k ℂ) = diagonal (fun p : n × k => d p.1) := by
  rw [← diagonal_one, diagonal_kronecker_diagonal]; simp

/-- `diag(d) ⊕ 0 = diag(d, 0, …, 0)`. -/
theorem diag_directSum (d : n → ℂ) :
    fromBlocks (diagonal d) 0 0 (0 : Matrix m m ℂ) = diagonal (Sum.elim d 0) := by
  rw [← diagonal_zero, fromBlocks_diagonal]; rfl

/-- Explicit span for `{1,1,2,2}`: `diag(1,2) ⊗ 1₂ = diag(1,1,2,2)` (index order `(i,a)`), so
`diag(1,2) ∈ Pos(2)` maps onto `diag(1,1,2,2) ∈ Pos(4)`. -/
theorem zigzag_example :
    diagonal ![(1 : ℂ), 2] ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ) =
      diagonal (fun p : Fin 2 × Fin 2 => ![(1 : ℂ), 2] p.1) :=
  diag_kron_one _

/-! ## Non-naturality witnesses (all along injective `*`-homomorphisms) -/

/-- `X₀ = diag(1,2) ∈ Pos(2)`. -/
noncomputable def X0 : Matrix (Fin 2) (Fin 2) ℂ := diagonal ![1, 2]

theorem X0_psd : X0.PosSemidef := by
  rw [X0, posSemidef_diagonal_iff]; intro i; fin_cases i <;> simp

/-- Trace: `tr X₀ = 3`, `tr (X₀ ⊗ 1₂) = 6`. -/
theorem trace_witness :
    trace X0 = 3 ∧ trace (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) = 6 := by
  refine ⟨?_, ?_⟩
  · simp [X0, trace_diagonal, Fin.sum_univ_two]; norm_num
  · rw [trace_kronecker, trace_one]; simp [X0, trace_diagonal, Fin.sum_univ_two]; norm_num

/-- Determinant along `⊕ 0`: `det X₀ = 2`, `det (X₀ ⊕ 0₁) = 0`. -/
theorem det_witness_directSum :
    det X0 = 2 ∧ det (fromBlocks X0 0 0 (0 : Matrix (Fin 1) (Fin 1) ℂ)) = 0 := by
  refine ⟨by simp [X0, det_diagonal, Fin.prod_univ_two], ?_⟩
  rw [det_fromBlocks_zero₂₁]; simp

/-- Determinant along `⊗ 1₂`: `det (X₀ ⊗ 1₂) = 4`. -/
theorem det_witness_kron : det (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) = 4 := by
  rw [det_kronecker]; simp [X0, det_diagonal, Fin.prod_univ_two]; norm_num

/-- `e₂` along `⊗ 1₂`: `e₂(X₀) = 2`, `e₂(X₀ ⊗ 1₂) = 13`. -/
theorem e2_witness :
    ClosureMn.e2 X0 = 2 ∧ ClosureMn.e2 (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) = 13 := by
  refine ⟨?_, ?_⟩
  · simp [ClosureMn.e2, X0, trace_diagonal, Fin.sum_univ_two, diagonal_mul_diagonal]; norm_num
  · rw [ClosureMn.e2, ← mul_kronecker_mul, Matrix.one_mul, trace_kronecker, trace_kronecker,
      trace_one]
    simp [X0, trace_diagonal, Fin.sum_univ_two, diagonal_mul_diagonal]; norm_num

/-- Rank along `⊗ 1₂`: `rank X₀ = 2`, `rank (X₀ ⊗ 1₂) = 4`. -/
theorem rank_witness :
    X0.rank = 2 ∧ (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)).rank = 4 := by
  have hdet : det X0 = 2 := det_witness_directSum.1
  have hu : IsUnit X0 := (isUnit_iff_isUnit_det _).2 (by rw [hdet]; norm_num)
  have hu2 : IsUnit (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) :=
    (isUnit_iff_isUnit_det _).2 (by rw [det_witness_kron]; norm_num)
  refine ⟨by rw [rank_of_isUnit _ hu]; simp, by rw [rank_of_isUnit _ hu2]; simp⟩

/-- Purity `tr X² / (tr X)²` along `⊗ 1₂`: `5/9` becomes `5/18`. -/
theorem purity_witness :
    trace (X0 * X0) / (trace X0) ^ 2 = 5 / 9 ∧
    trace ((X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) * (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ))) /
      (trace (X0 ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ))) ^ 2 = 5 / 18 := by
  refine ⟨?_, ?_⟩
  · simp [X0, trace_diagonal, Fin.sum_univ_two, diagonal_mul_diagonal]; norm_num
  · rw [← mul_kronecker_mul, Matrix.one_mul, trace_kronecker, trace_kronecker, trace_one]
    simp [X0, trace_diagonal, Fin.sum_univ_two, diagonal_mul_diagonal]; norm_num

/-- `⊕ 0` keeps the trace ... -/
theorem trace_directSum (X : Matrix n n ℂ) :
    trace (fromBlocks X 0 0 (0 : Matrix m m ℂ)) = trace X := by
  simp [trace, Fintype.sum_sum_type]

/-- ... and `tr X²`; hence purity is *natural* along `⊕ 0` (it is not a witness there). -/
theorem trace_sq_directSum (X : Matrix n n ℂ) :
    trace (fromBlocks X 0 0 (0 : Matrix m m ℂ) * fromBlocks X 0 0 (0 : Matrix m m ℂ)) =
      trace (X * X) := by
  rw [← (directSum_isStarHom (m := m)).map_mul, trace_directSum]

end NaturalInvariants

#print axioms NaturalInvariants.IsStarHom.map_zero
#print axioms NaturalInvariants.IsStarHom.comp
#print axioms NaturalInvariants.IsStarHom.posSemidef
#print axioms NaturalInvariants.zero_isStarHom
#print axioms NaturalInvariants.kron_one_isStarHom
#print axioms NaturalInvariants.directSum_isStarHom
#print axioms NaturalInvariants.conj_isStarHom
#print axioms NaturalInvariants.reindex_isStarHom
#print axioms NaturalInvariants.kron_one_injective
#print axioms NaturalInvariants.directSum_injective
#print axioms NaturalInvariants.conj_injective
#print axioms NaturalInvariants.natural_all_const
#print axioms NaturalInvariants.nonzero_not_natural_all
#print axioms NaturalInvariants.nonzero_natural_injective
#print axioms NaturalInvariants.charmatrix_kron_one
#print axioms NaturalInvariants.charpoly_kron_one
#print axioms NaturalInvariants.mult_kron_one
#print axioms NaturalInvariants.mult_directSum
#print axioms NaturalInvariants.mult_conj
#print axioms NaturalInvariants.mult_reindex
#print axioms NaturalInvariants.standard_isStarHom
#print axioms NaturalInvariants.standard_injective
#print axioms NaturalInvariants.mult_standard
#print axioms NaturalInvariants.support_standard
#print axioms NaturalInvariants.mult_diagonal
#print axioms NaturalInvariants.map_fin3
#print axioms NaturalInvariants.X1_psd
#print axioms NaturalInvariants.Y1_psd
#print axioms NaturalInvariants.mult_X1
#print axioms NaturalInvariants.mult_Y1
#print axioms NaturalInvariants.X1_support
#print axioms NaturalInvariants.Y1_support
#print axioms NaturalInvariants.Q_standard
#print axioms NaturalInvariants.Q_X1
#print axioms NaturalInvariants.Q_Y1
#print axioms NaturalInvariants.diag_kron_one
#print axioms NaturalInvariants.diag_directSum
#print axioms NaturalInvariants.zigzag_example
#print axioms NaturalInvariants.X0_psd
#print axioms NaturalInvariants.trace_witness
#print axioms NaturalInvariants.det_witness_directSum
#print axioms NaturalInvariants.det_witness_kron
#print axioms NaturalInvariants.e2_witness
#print axioms NaturalInvariants.rank_witness
#print axioms NaturalInvariants.purity_witness
#print axioms NaturalInvariants.trace_directSum
#print axioms NaturalInvariants.trace_sq_directSum
