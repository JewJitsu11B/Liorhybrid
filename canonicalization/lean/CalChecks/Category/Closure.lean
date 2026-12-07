/-
Category edition, module M1: the carrier and the closure `c(J) = J J†`, universal property.

Claims C1.1 -- C1.8 of `category/CLAIMS.md`.

* C1.1 `cat_hom_V_herm_zero`            : `Hom_{Rep(K)}(V, Herm) = 0`.
* C1.2 `cat_sym2_hom_herm`, `cat_sym2_closure_equivariant` : `Hom_{Rep(K)}(Sym² V, Herm) = ℝ·c`.
* C1.3 `cat_closure_fibre`              : `J J† = K K† ↔ ∃ U ∈ U(2), K = J U`, all ranks.
* C1.4 `cat_closure_range`              : range of `c` = PSD matrices.
* C1.5 `cat_closure_universal`, `cat_closure_isCoequalizer`, `cat_closure_isCoequalizer_top` :
  `c` is the coequalizer (in `Type` and in `TopCat`) of
  `act, pr : U(2) × M₂ ⇉ M₂`.
* C1.6 `cat_right_action_free`          : free right action over the open cone.
* C1.7 `cat_closure_natural` (re-export of `closure_smul`), `catClosureNat` (= `closureNat`).
* C1.8 `cat_closure_continuous`, `cat_orbit_isHomeomorph`, `cat_orbit_homeomorph` :
  `M₂(ℂ) ⧸ U(2) ≃ₜ Herm⁺` (via properness of `c`).
-/
import Mathlib
import CalChecks.Naturality
import CalChecks.AharonovBohm

open Matrix Complex CategoryTheory

namespace CalChecks.Category

open CalChecks
open scoped ComplexOrder

/-! ## Small helpers -/

/-- Helper: `U U† = 1` for `U ∈ U(2)`. -/
private theorem unitary_mul_star {U : U2} : (U : M2) * (U : M2)ᴴ = 1 :=
  Matrix.mem_unitaryGroup_iff.mp U.2

/-- Helper: `U† U = 1` for `U ∈ U(2)`. -/
private theorem unitary_star_mul {U : U2} : (U : M2)ᴴ * (U : M2) = 1 :=
  Matrix.mem_unitaryGroup_iff'.mp U.2

/-! ## C1.1 -/

/-- C1.1 `Hom_{Rep(K)}(V, Herm) = 0`: every ℝ-linear `f : M₂(ℂ) → M₂(ℂ)` with
`f (G J U†) = G (f J) G†` for all `G ∈ SL(2,ℂ)`, `U ∈ U(2)` is zero.
(The Hermitian-values hypothesis of the printed claim is not even needed: the central
element `U = -1` acts by `-1` on `V` and trivially on the target.) -/
theorem cat_hom_V_herm_zero (f : M2 →ₗ[ℝ] M2)
    (hf : ∀ (G : SL2) (U : U2) (J : M2),
      f ((G : M2) * J * (U : M2)ᴴ) = (G : M2) * f J * (G : M2)ᴴ) : f = 0 := by
  ext1 J
  have h := hf 1 (-1) J
  have e1 : ((1 : SL2) : M2) = 1 := rfl
  have hneg : ((-1 : U2) : M2) = -1 := rfl
  simp only [e1, hneg, conjTranspose_neg, conjTranspose_one, Matrix.mul_neg, Matrix.mul_one,
    Matrix.one_mul, map_neg] at h
  have h2 : (2 : ℝ) • f J = 0 := by
    rw [two_smul]; nth_rewrite 1 [← h]; exact neg_add_cancel _
  simpa using (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-! ## C1.6 -/

/-- C1.6 Over the open cone the right `U(2)` action is free: `J` invertible, `J U = J` ⇒ `U = 1`. -/
theorem cat_right_action_free (J U : M2) (hJ : J.det ≠ 0) (h : J * U = J) : U = 1 := by
  have hu : IsUnit J := (Matrix.isUnit_iff_isUnit_det J).mpr (isUnit_iff_ne_zero.mpr hJ)
  have := congrArg (fun X => J⁻¹ * X) h
  rwa [← Matrix.mul_assoc, Matrix.nonsing_inv_mul J ((Matrix.isUnit_iff_isUnit_det J).mp hu),
    Matrix.one_mul] at this

/-- C1.6 (group form) The stabiliser of an invertible `J` in `U(2)` is trivial. -/
theorem cat_right_action_free_U2 (J : M2) (hJ : J.det ≠ 0) (U : U2) (h : J * (U : M2) = J) :
    U = 1 := Subtype.ext (cat_right_action_free J U hJ h)

/-! ## C1.7 -/

/-- C1.7 Naturality square `c(G J) = G c(J) G†` for all `G ∈ GL(2,ℂ)`.
Re-export of `CalChecks.closure_smul` (Naturality.lean); the natural transformation itself
is `CalChecks.closureNat`. -/
theorem cat_closure_natural (g : GL2) (J : CarrierL) : closure (g • J) = g • closure J :=
  closure_smul g J

/-- C1.7 The closure as a natural transformation (re-export of `CalChecks.closureNat`). -/
def catClosureNat : actionAsFunctor GL2 CarrierL ⟶ actionAsFunctor GL2 Herm2 := closureNat

/-- C1.7 matrix form: re-export of `CalChecks.born_left_congruence` (Basic.lean). -/
theorem cat_closure_natural_matrix (G J : M2) : (G * J) * (G * J)ᴴ = G * (J * Jᴴ) * Gᴴ :=
  born_left_congruence G J

/-! ## C1.4 -/

open scoped MatrixOrder ComplexOrder in
/-- C1.4 The range of `c J = J J†` is exactly the positive semidefinite (Hermitian) matrices.
(`⊆` is `CalChecks.born_posSemidef`; `⊇` by the CFC square root.) -/
theorem cat_closure_range : Set.range (fun J : M2 => J * Jᴴ) = {P : M2 | P.PosSemidef} := by
  ext P
  constructor
  · rintro ⟨J, rfl⟩; exact born_posSemidef J
  · intro hP
    have h0 : (0 : M2) ≤ P := hP.nonneg
    refine ⟨CFC.sqrt P, ?_⟩
    have hsa : IsSelfAdjoint (CFC.sqrt P) := (CFC.sqrt_nonneg P).isSelfAdjoint
    simp only
    have : (CFC.sqrt P)ᴴ = CFC.sqrt P := hsa
    rw [this]
    exact CFC.sqrt_mul_sqrt_self P h0

/-! ## C1.3: polar decomposition for 2×2, all ranks -/

/-- A row `(p, q)` is rotated by a unitary to `(‖(p,q)‖, 0)`. -/
private theorem row_reduce (p q : ℂ) : ∃ U : M2, U * Uᴴ = 1 ∧
    p * U 0 0 + q * U 1 0 = ((Real.sqrt (normSq p + normSq q) : ℝ) : ℂ) ∧
    p * U 0 1 + q * U 1 1 = 0 := by
  set n := Real.sqrt (normSq p + normSq q) with hn
  have hs : 0 ≤ normSq p + normSq q := add_nonneg (normSq_nonneg _) (normSq_nonneg _)
  by_cases h0 : normSq p + normSq q = 0
  · have hp : p = 0 := normSq_eq_zero.mp (by linarith [normSq_nonneg p, normSq_nonneg q])
    have hq : q = 0 := normSq_eq_zero.mp (by linarith [normSq_nonneg p, normSq_nonneg q])
    refine ⟨1, by simp, ?_, ?_⟩
    · simp [hp, hq, hn]
    · simp [hp, hq]
  · have hpos : 0 < n := Real.sqrt_pos.mpr (lt_of_le_of_ne hs (Ne.symm h0))
    have hnn : (n : ℂ) * n = (normSq p : ℂ) + normSq q := by
      rw [← ofReal_mul, Real.mul_self_sqrt hs]; push_cast; ring
    have hn0 : (n : ℂ) ≠ 0 := by exact_mod_cast hpos.ne'
    have hpp : p * (starRingEnd ℂ) p = (normSq p : ℂ) := mul_conj p
    have hqq : q * (starRingEnd ℂ) q = (normSq q : ℂ) := mul_conj q
    refine ⟨((n : ℂ)⁻¹) • !![(starRingEnd ℂ) p, -q; (starRingEnd ℂ) q, p], ?_, ?_, ?_⟩
    · ext i j; fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;>
        field_simp <;> first
          | linear_combination (hnn - hpp - hqq)
          | linear_combination (hpp + hqq - hnn)
          | ring
    · simp; field_simp; linear_combination (hpp + hqq - hnn)
    · simp; ring

/-- Normal form: lower triangular, nonnegative real diagonal, and if the first diagonal
entry vanishes then so does the second and the remaining entry is real nonnegative. -/
private def NF (T : M2) : Prop := ∃ n m : ℝ, ∃ β : ℂ, 0 ≤ n ∧ 0 ≤ m ∧
  T = !![(n : ℂ), 0; β, (m : ℂ)] ∧ (n = 0 → m = 0 ∧ β.im = 0 ∧ 0 ≤ β.re)

/-- Helper for C1.3: the normal form is determined by `T T†`. -/
private theorem NF_unique {T T' : M2} (h : NF T) (h' : NF T') (hg : T * Tᴴ = T' * T'ᴴ) : T = T' := by
  obtain ⟨n, m, β, hn, hm, rfl, hz⟩ := h
  obtain ⟨n', m', β', hn', hm', rfl, hz'⟩ := h'
  have e00 := congrFun (congrFun hg 0) 0
  have e10 := congrFun (congrFun hg 1) 0
  have e11 := congrFun (congrFun hg 1) 1
  simp [Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply] at e00 e10 e11
  have hnn : n * n = n' * n' := by exact_mod_cast e00
  have hne : n = n' := by nlinarith
  subst hne
  by_cases h0 : n = 0
  · obtain ⟨hm0, hbi, hbr⟩ := hz h0
    obtain ⟨hm0', hbi', hbr'⟩ := hz' h0
    subst hm0; subst hm0'
    have := congrArg Complex.re e11
    simp [Complex.mul_re, hbi, hbi'] at this
    have hb : β.re = β'.re := by nlinarith
    have : β = β' := Complex.ext hb (by rw [hbi, hbi'])
    subst this; rfl
  · have hb : β = β' := by
      have hn0 : (n : ℂ) ≠ 0 := by exact_mod_cast h0
      exact mul_right_cancel₀ hn0 e10
    subst hb
    have := congrArg Complex.re e11
    simp [Complex.mul_re] at this
    have hmm : m = m' := by nlinarith
    subst hmm; rfl

/-- Helper for C1.3: every `J` has a unitary `U` with `J U` in normal form. -/
private theorem exists_NF (J : M2) : ∃ U : M2, U * Uᴴ = 1 ∧ NF (J * U) := by
  obtain ⟨U1, hU1, h0, h1⟩ := row_reduce (J 0 0) (J 0 1)
  set n := Real.sqrt (normSq (J 0 0) + normSq (J 0 1)) with hn
  by_cases hn0 : n = 0
  · have hs := (Real.sqrt_eq_zero (add_nonneg (normSq_nonneg _) (normSq_nonneg _))).mp hn0
    have ha : J 0 0 = 0 := normSq_eq_zero.mp
      (by linarith [normSq_nonneg (J 0 0), normSq_nonneg (J 0 1)])
    have hb : J 0 1 = 0 := normSq_eq_zero.mp
      (by linarith [normSq_nonneg (J 0 0), normSq_nonneg (J 0 1)])
    obtain ⟨U2, hU2, h0', h1'⟩ := row_reduce (J 1 0) (J 1 1)
    refine ⟨U2, hU2, 0, 0, ((Real.sqrt (normSq (J 1 0) + normSq (J 1 1)) : ℝ) : ℂ),
      le_refl _, le_refl _, ?_, fun _ => ⟨rfl, ofReal_im _,
      by rw [ofReal_re]; exact Real.sqrt_nonneg _⟩⟩
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two, ha, hb, h0', h1']
  · have hT00 : (J * U1) 0 0 = n := by simp [Matrix.mul_apply, Fin.sum_univ_two, h0]
    have hT01 : (J * U1) 0 1 = 0 := by simp [Matrix.mul_apply, Fin.sum_univ_two, h1]
    obtain ⟨T, hT⟩ : ∃ T, J * U1 = T := ⟨_, rfl⟩
    rw [hT] at hT00 hT01
    by_cases hb : T 1 1 = 0
    · refine ⟨U1, hU1, n, 0, T 1 0, Real.sqrt_nonneg _, le_refl _, ?_,
        fun h => absurd h hn0⟩
      rw [hT]
      ext i j; fin_cases i <;> fin_cases j <;> simp [hT00, hT01, hb]
    · obtain ⟨β, hβdef⟩ : ∃ β, T 1 1 = β := ⟨_, rfl⟩
      rw [hβdef] at hb
      have hβ : (‖β‖ : ℂ) ≠ 0 := by exact_mod_cast (norm_ne_zero_iff.mpr hb)
      set w : ℂ := (starRingEnd ℂ) β / ‖β‖ with hw
      have hww : w * (starRingEnd ℂ) w = 1 := by
        rw [hw, map_div₀, Complex.conj_conj, Complex.conj_ofReal]
        field_simp
        rw [mul_comm, mul_conj, Complex.normSq_eq_norm_sq]; push_cast; ring
      have hβw : β * w = (‖β‖ : ℂ) := by
        rw [hw, mul_div_assoc', mul_conj, Complex.normSq_eq_norm_sq]; field_simp; push_cast; ring
      refine ⟨U1 * !![1, 0; 0, w], ?_, n, ‖β‖, T 1 0, Real.sqrt_nonneg _, norm_nonneg _, ?_,
        fun h => absurd h hn0⟩
      · rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc !![1, 0; 0, w]]
        have : !![(1 : ℂ), 0; 0, w] * !![(1 : ℂ), 0; 0, w]ᴴ = 1 := by
          ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, hww]
        rw [this, Matrix.one_mul, hU1]
      · rw [← Matrix.mul_assoc, hT]
        ext i j; fin_cases i <;> fin_cases j <;>
          simp [Matrix.mul_apply, Fin.sum_univ_two, hT00, hT01, hβdef, hβw]

/-- C1.3 Polar decomposition / essential uniqueness of purification, for ALL `J K : M₂(ℂ)`
(rank one and zero included): `J J† = K K† ↔ ∃ U ∈ U(2), K = J U`. -/
theorem cat_closure_fibre (J K : M2) : J * Jᴴ = K * Kᴴ ↔ ∃ U : U2, K = J * (U : M2) := by
  constructor
  · intro h
    obtain ⟨U, hU, hT⟩ := exists_NF J
    obtain ⟨V, hV, hT'⟩ := exists_NF K
    have hg : (J * U) * (J * U)ᴴ = (K * V) * (K * V)ᴴ := by
      rw [born_right_unitary J U hU, born_right_unitary K V hV, h]
    have he := NF_unique hT hT' hg
    have hV' : Vᴴ * V = 1 := mul_eq_one_comm.mp hV
    have hU' : Uᴴ * U = 1 := mul_eq_one_comm.mp hU
    refine ⟨⟨U * Vᴴ, Matrix.mem_unitaryGroup_iff.mpr ?_⟩, ?_⟩
    · show U * Vᴴ * (U * Vᴴ)ᴴ = 1
      rw [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc,
        ← Matrix.mul_assoc Vᴴ, hV', Matrix.one_mul, hU]
    · show K = J * (U * Vᴴ)
      rw [← Matrix.mul_assoc, he, Matrix.mul_assoc, hV, Matrix.mul_one]
  · rintro ⟨U, rfl⟩
    exact (born_right_unitary J U unitary_mul_star).symm

/-! ## C1.5: the coequalizer -/

/-- The positive cone `Herm⁺`, the target of the closure. -/
abbrev PosCone := {P : M2 // P.PosSemidef}

/-- The closure corestricted to its range `Herm⁺`. -/
def closurePos (J : M2) : PosCone := ⟨J * Jᴴ, born_posSemidef J⟩

/-- C1.4/C1.5: `c : M₂ → Herm⁺` is surjective. -/
theorem closurePos_surjective : Function.Surjective closurePos := by
  intro P
  have : P.1 ∈ Set.range (fun J : M2 => J * Jᴴ) := by
    rw [cat_closure_range]; exact P.2
  obtain ⟨J, hJ⟩ := this
  exact ⟨J, Subtype.ext hJ⟩

/-- C1.3/C1.5: the fibres of `c` are exactly the right `U(2)` orbits. -/
theorem closurePos_eq_iff (J K : M2) : closurePos J = closurePos K ↔ ∃ U : U2, K = J * (U : M2) := by
  rw [← cat_closure_fibre]; exact Subtype.ext_iff

/-- C1.5 (coequalizing) `c` coequalizes the action and the projection: `c (J U) = c J`. -/
theorem cat_closure_coequalizes (J : M2) (U : U2) : closurePos (J * (U : M2)) = closurePos J :=
  ((closurePos_eq_iff J _).mpr ⟨U, rfl⟩).symm

/-- Helper for C1.5: a `U(2)`-invariant map is constant on the fibres of `c`. -/
private theorem invariant_factor {T : Sort*} (f : M2 → T) (hf : ∀ (J : M2) (U : U2), f (J * U) = f J)
    {J K : M2} (h : closurePos J = closurePos K) : f J = f K := by
  obtain ⟨U, rfl⟩ := (closurePos_eq_iff _ _).mp h
  exact (hf J U).symm

/-- C1.5 Universal property: every `U(2)`-invariant map `f : M₂(ℂ) → T` factors uniquely
through `c : M₂(ℂ) → Herm⁺`. -/
theorem cat_closure_universal {T : Sort*} (f : M2 → T) (hf : ∀ (J : M2) (U : U2), f (J * U) = f J) :
    ∃! g : PosCone → T, ∀ J, f J = g (closurePos J) := by
  refine ⟨fun P => f (Classical.choose (closurePos_surjective P)), ?_, ?_⟩
  · intro J
    exact invariant_factor f hf (Classical.choose_spec (closurePos_surjective (closurePos J))).symm
  · intro g hg
    funext P
    obtain ⟨J, rfl⟩ := closurePos_surjective P
    rw [← hg J]
    exact invariant_factor f hf (Classical.choose_spec (closurePos_surjective (closurePos J))).symm

/-- The right action `act : U(2) × M₂ → M₂`, `(U, J) ↦ J U`, as a morphism of `Type`. -/
def closureAct : (U2 × M2 : Type) ⟶ M2 := ↾(fun x => x.2 * (x.1 : M2))
/-- The projection `pr : U(2) × M₂ → M₂`. -/
def closurePr : (U2 × M2 : Type) ⟶ M2 := ↾(fun x => x.2)

/-- The closure as a cofork of `act, pr : U(2) × M₂ ⇉ M₂` in `Type`. -/
def closureCofork : Limits.Cofork closureAct closurePr :=
  Limits.Cofork.ofπ (↾closurePos) (by apply TypeCat.homEquiv.injective; funext x; exact cat_closure_coequalizes x.2 x.1)

/-- Helper for C1.5: the leg of any cofork of `act, pr` is `U(2)`-invariant. -/
private theorem cofork_invariant (s : Limits.Cofork closureAct closurePr) (J : M2) (U : U2) :
    s.π (J * (U : M2)) = s.π J :=
  ConcreteCategory.congr_hom (C := Type) s.condition ((U, J) : U2 × M2)

/-- C1.5 `c : M₂ → Herm⁺` is the coequalizer in `Type` of `act, pr : U(2) × M₂ ⇉ M₂`
(Mathlib `IsColimit` of the cofork). -/
noncomputable def cat_closure_isCoequalizer : Limits.IsColimit closureCofork :=
  Limits.Cofork.IsColimit.mk _
    (fun s => ↾(fun P => s.π (Classical.choose (closurePos_surjective P))))
    (by
      intro s
      ext J
      exact invariant_factor (fun J => s.π J) (cofork_invariant s)
        (Classical.choose_spec (closurePos_surjective (closurePos J))))
    (by
      intro s m hm
      ext P
      obtain ⟨J, rfl⟩ := closurePos_surjective P
      have h1 := ConcreteCategory.congr_hom hm J
      refine h1.trans ?_
      exact invariant_factor (fun J => s.π J) (cofork_invariant s)
        (Classical.choose_spec (closurePos_surjective (closurePos J))).symm)

/-! ## C1.2: `Hom_{Rep(K)}(Sym² V, Herm) = ℝ · c` -/

/-- Helper for C1.2: real scalars act on `M₂(ℂ)` as their complex casts. -/
private theorem rsmul_eq (t : ℝ) (M : M2) : t • M = (t : ℂ) • M := by
  ext i j; simp [Complex.real_smul]

/-- `diag(i, -i) ∈ SU(2)`. -/
private def W1 : M2 := !![I, 0; 0, -I]
/-- `[[0,1],[-1,0]] ∈ SU(2)`. -/
private def W2 : M2 := !![0, 1; -1, 0]

/-- Helper for C1.2. -/
private theorem W1_unitary : W1 * W1ᴴ = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [W1, Matrix.mul_apply, conjTranspose_apply]
/-- Helper for C1.2. -/
private theorem W2_unitary : W2 * W2ᴴ = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [W2, Matrix.mul_apply, conjTranspose_apply]

/-- Helper for C1.2. -/
private def W1S : SL2 := ⟨W1, by simp [W1, det_fin_two]⟩
/-- Helper for C1.2. -/
private def W2S : SL2 := ⟨W2, by simp [W2, det_fin_two]⟩
/-- Helper for C1.2. -/
private def W1U : U2 := ⟨W1, Matrix.mem_unitaryGroup_iff.mpr W1_unitary⟩
/-- Helper for C1.2. -/
private def W2U : U2 := ⟨W2, Matrix.mem_unitaryGroup_iff.mpr W2_unitary⟩

/-- A Hermitian matrix commuting (by conjugation) with `W1`, `W2` is a real scalar. -/
private theorem scalar_of_W (X : M2) (hX : Xᴴ = X) (h1 : W1 * X * W1ᴴ = X) (h2 : W2 * X * W2ᴴ = X) :
    X = (((X 0 0).re : ℝ) : ℂ) • 1 := by
  have a01 := congrFun (congrFun h1 0) 1
  have a10 := congrFun (congrFun h1 1) 0
  have b00 := congrFun (congrFun h2 0) 0
  have c00 := congrFun (congrFun hX 0) 0
  simp [W1, W2, Matrix.mul_apply, conjTranspose_apply, Matrix.vecMul, dotProduct,
    Fin.sum_univ_two] at a01 a10 b00 c00
  have hre : ((X 0 0).re : ℂ) = X 0 0 := by
    apply Complex.ext <;> simp
    have := congrArg Complex.im c00; simp at this; linarith
  ext i j; fin_cases i <;> fin_cases j <;> simp [hre]
  · linear_combination (-1/2 : ℂ) * a01 + (X 0 1 / 2) * Complex.I_mul_I
  · linear_combination (-1/2 : ℂ) * a10 + (X 1 0 / 2) * Complex.I_mul_I
  · exact b00

section Sym2

variable (B : M2 →ₗ[ℝ] M2 →ₗ[ℝ] M2)
  (hherm : ∀ J K, (B J K)ᴴ = B J K)
  (hequiv : ∀ (G : SL2) (U : U2) (J K : M2),
    B ((G : M2) * J * (U : M2)ᴴ) ((G : M2) * K * (U : M2)ᴴ) = (G : M2) * B J K * (G : M2)ᴴ)

include hherm hequiv in
/-- Helper for C1.2: `B 1 1` is a real scalar matrix (Schur for `SU(2)`). -/
private theorem B11_scalar : B 1 1 = ((((B 1 1) 0 0).re : ℝ) : ℂ) • 1 := by
  apply scalar_of_W _ (hherm 1 1)
  · have := hequiv W1S W1U 1 1
    simp only [Matrix.mul_one] at this
    change B (W1 * W1ᴴ) (W1 * W1ᴴ) = W1 * B 1 1 * W1ᴴ at this
    rw [W1_unitary] at this; exact this.symm
  · have := hequiv W2S W2U 1 1
    simp only [Matrix.mul_one] at this
    change B (W2 * W2ᴴ) (W2 * W2ᴴ) = W2 * B 1 1 * W2ᴴ at this
    rw [W2_unitary] at this; exact this.symm

include hherm hequiv in
/-- Helper for C1.2: `B J J = λ J J†` for invertible `J`. -/
private theorem B_invertible (J : M2) (hJ : J.det ≠ 0) :
    B J J = ((((B 1 1) 0 0).re : ℝ) : ℂ) • (J * Jᴴ) := by
  set l : ℝ := ((B 1 1) 0 0).re
  have h11 := B11_scalar B hherm hequiv
  obtain ⟨s, hs⟩ := IsAlgClosed.exists_pow_nat_eq J.det (by norm_num : 0 < 2)
  have hs0 : s ≠ 0 := by rintro rfl; simp at hs; exact hJ hs.symm
  have hr0 : (‖s‖ : ℂ) ≠ 0 := by exact_mod_cast norm_ne_zero_iff.mpr hs0
  set u : ℂ := s / ‖s‖ with hu
  have huu : (starRingEnd ℂ) u * u = 1 := by
    rw [hu, map_div₀, Complex.conj_ofReal, div_mul_div_comm, mul_comm ((starRingEnd ℂ) s),
      mul_conj, Complex.normSq_eq_norm_sq]
    field_simp; push_cast; ring
  let G : SL2 := ⟨s⁻¹ • J, by
    rw [det_smul]; simp only [Fintype.card_fin]; rw [← hs]; field_simp⟩
  let U : U2 := ⟨(starRingEnd ℂ u) • 1, by
    rw [Matrix.mem_unitaryGroup_iff, star_eq_conjTranspose, conjTranspose_smul,
      conjTranspose_one, smul_mul_smul_comm, Matrix.one_mul]
    simp [huu]⟩
  have hUH : (U : M2)ᴴ = u • 1 := by
    show ((starRingEnd ℂ u) • (1 : M2))ᴴ = u • 1
    rw [conjTranspose_smul, conjTranspose_one]; simp
  have key : (G : M2) * ((‖s‖ : ℂ) • 1) * (U : M2)ᴴ = J := by
    rw [hUH]
    show s⁻¹ • J * ((‖s‖ : ℂ) • 1) * (u • 1) = J
    simp only [Matrix.mul_smul, Matrix.mul_one, smul_smul]
    rw [hu]; field_simp; simp
  have e := hequiv G U ((‖s‖ : ℂ) • 1) ((‖s‖ : ℂ) • 1)
  rw [key] at e
  have hB : B ((‖s‖ : ℂ) • 1) ((‖s‖ : ℂ) • 1) = (((‖s‖ * ‖s‖ * l : ℝ)) : ℂ) • 1 := by
    rw [← rsmul_eq, LinearMap.map_smul₂, map_smul, h11, smul_smul, rsmul_eq,
      smul_smul]
    push_cast; ring_nf; rfl
  rw [e, hB]
  show s⁻¹ • J * ((((‖s‖ * ‖s‖ * l : ℝ)) : ℂ) • 1) * (s⁻¹ • J)ᴴ = (l : ℂ) • (J * Jᴴ)
  rw [conjTranspose_smul]
  simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, smul_smul]
  congr 1
  have : (‖s‖ : ℂ) * ‖s‖ = s * (starRingEnd ℂ) s := by
    rw [mul_conj, Complex.normSq_eq_norm_sq]; push_cast; ring
  have hc : (starRingEnd ℂ) s ≠ 0 := by simpa using hs0
  rw [star_inv₀, Complex.star_def]
  push_cast
  field_simp
  linear_combination (l : ℂ) * this

/-- Helper for C1.2: `det (J + t) = det J + t tr J + t²`. -/
private theorem det_shift (J : M2) (t : ℝ) :
    (J + (t : ℂ) • 1).det = J.det + t * J.trace + (t : ℂ) ^ 2 := by
  simp [det_fin_two, trace_fin_two]; ring

/-- Helper for C1.2: `J + t` is invertible for large real `t`. -/
private theorem det_shift_ne (J : M2) (t : ℝ) (ht : 1 + ‖J.trace‖ + ‖J.det‖ ≤ t) :
    (J + (t : ℂ) • 1).det ≠ 0 := by
  rw [det_shift]
  intro h
  have h2 : (t : ℂ) ^ 2 = -(J.det + t * J.trace) := by linear_combination h
  have hn := congrArg norm h2
  rw [norm_neg, norm_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs] at hn
  have hle : ‖J.det + t * J.trace‖ ≤ ‖J.det‖ + t * ‖J.trace‖ := by
    have ht0 : 0 ≤ t := by linarith [norm_nonneg J.trace, norm_nonneg J.det]
    calc ‖J.det + t * J.trace‖ ≤ ‖J.det‖ + ‖(t : ℂ) * J.trace‖ := norm_add_le _ _
      _ = ‖J.det‖ + t * ‖J.trace‖ := by
        rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg ht0]
  nlinarith [norm_nonneg J.trace, norm_nonneg J.det]

include hherm hequiv in
/-- Helper for C1.2: `B J J = λ J J†` for all `J`. -/
private theorem B_diag (J : M2) :
    B J J = ((((B 1 1) 0 0).re : ℝ) : ℂ) • (J * Jᴴ) := by
  set L : ℂ := ((((B 1 1) 0 0).re : ℝ) : ℂ) with hL
  have h11 : B 1 1 = L • 1 := B11_scalar B hherm hequiv
  have eq : ∀ t : ℝ, 1 + ‖J.trace‖ + ‖J.det‖ ≤ t →
      (B J J - L • (J * Jᴴ)) + (t : ℂ) • (B J 1 + B 1 J - L • (J + Jᴴ)) = 0 := by
    intro t ht
    have h1 := B_invertible B hherm hequiv _ (det_shift_ne J t ht)
    rw [← hL] at h1
    have hexp : B (J + (t : ℂ) • 1) (J + (t : ℂ) • 1)
        = B J J + (t : ℂ) • (B J 1 + B 1 J) + ((t : ℂ) * t) • B 1 1 := by
      rw [← rsmul_eq t (1 : M2)]
      simp only [map_add, LinearMap.add_apply, map_smul, LinearMap.smul_apply]
      simp only [rsmul_eq]
      module
    have hc : (J + (t : ℂ) • 1) * (J + (t : ℂ) • 1)ᴴ
        = J * Jᴴ + (t : ℂ) • (J + Jᴴ) + ((t : ℂ) * t) • 1 := by
      simp only [conjTranspose_add, conjTranspose_smul, conjTranspose_one, Complex.star_def,
        Complex.conj_ofReal, add_mul, mul_add, Matrix.smul_mul, Matrix.mul_smul,
        Matrix.one_mul, Matrix.mul_one]
      module
    rw [hexp, hc, h11] at h1
    linear_combination (norm := module) h1
  set t₁ : ℝ := 1 + ‖J.trace‖ + ‖J.det‖
  have e1 := eq t₁ le_rfl
  have e2 := eq (t₁ + 1) (by linarith)
  push_cast at e2
  have hE : B J 1 + B 1 J - L • (J + Jᴴ) = 0 := by
    linear_combination (norm := module) e2 - e1
  rw [hE, smul_zero, add_zero] at e1
  exact sub_eq_zero.mp e1

end Sym2

/-- The closure form `c(J, K) = ½ (J K† + K J†)`, an ℝ-bilinear map. -/
noncomputable def closureBil : M2 →ₗ[ℝ] M2 →ₗ[ℝ] M2 :=
  LinearMap.mk₂ ℝ (fun J K => (1 / 2 : ℂ) • (J * Kᴴ + K * Jᴴ))
    (by intros; simp only [conjTranspose_add, add_mul, mul_add]; module)
    (by intros; simp only [rsmul_eq, conjTranspose_smul, Complex.star_def, Complex.conj_ofReal,
          Matrix.smul_mul, Matrix.mul_smul]; module)
    (by intros; simp only [conjTranspose_add, add_mul, mul_add]; module)
    (by intros; simp only [rsmul_eq, conjTranspose_smul, Complex.star_def, Complex.conj_ofReal,
          Matrix.smul_mul, Matrix.mul_smul]; module)

/-- C1.2: unfolding of the closure form. -/
theorem closureBil_apply (J K : M2) : closureBil J K = (1 / 2 : ℂ) • (J * Kᴴ + K * Jᴴ) := rfl

/-- C1.2 `Hom_{Rep(K)}(Sym² V, Herm) = ℝ · c`: every symmetric ℝ-bilinear
`B : M₂ × M₂ → M₂` with Hermitian values and `B (G J U†) (G K U†) = G (B J K) G†` for all
`G ∈ SL(2,ℂ)`, `U ∈ U(2)` is `λ • ½ (J K† + K J†)` for a real `λ`. -/
theorem cat_sym2_hom_herm (B : M2 →ₗ[ℝ] M2 →ₗ[ℝ] M2) (hsym : ∀ J K, B J K = B K J)
    (hherm : ∀ J K, (B J K)ᴴ = B J K)
    (hequiv : ∀ (G : SL2) (U : U2) (J K : M2),
      B ((G : M2) * J * (U : M2)ᴴ) ((G : M2) * K * (U : M2)ᴴ) = (G : M2) * B J K * (G : M2)ᴴ) :
    ∃ l : ℝ, ∀ J K, B J K = (l : ℂ) • ((1 / 2 : ℂ) • (J * Kᴴ + K * Jᴴ)) := by
  refine ⟨((B 1 1) 0 0).re, fun J K => ?_⟩
  have hJ := B_diag B hherm hequiv J
  have hK := B_diag B hherm hequiv K
  have hJK := B_diag B hherm hequiv (J + K)
  have hs := hsym K J
  simp only [map_add, LinearMap.add_apply, conjTranspose_add, add_mul, mul_add] at hJK
  linear_combination (norm := module)
    (1 / 2 : ℂ) • hJK - (1 / 2 : ℂ) • hJ - (1 / 2 : ℂ) • hK - (1 / 2 : ℂ) • hs

/-- C1.2 (converse) Every real multiple of `c(J,K) = ½(J K† + K J†)` is symmetric,
Hermitian-valued and `SL(2,ℂ) × U(2)`-equivariant, so the space of such `B` is exactly `ℝ · c`. -/
theorem cat_sym2_closure_equivariant (l : ℝ) :
    (∀ J K, (l • closureBil) J K = (l • closureBil) K J) ∧
    (∀ J K, ((l • closureBil) J K)ᴴ = (l • closureBil) J K) ∧
    (∀ (G : SL2) (U : U2) (J K : M2),
      (l • closureBil) ((G : M2) * J * (U : M2)ᴴ) ((G : M2) * K * (U : M2)ᴴ)
        = (G : M2) * (l • closureBil) J K * (G : M2)ᴴ) := by
  simp only [LinearMap.smul_apply, closureBil_apply, rsmul_eq]
  refine ⟨fun J K => by rw [add_comm], fun J K => ?_, fun G U J K => ?_⟩
  · simp only [conjTranspose_smul, conjTranspose_add, conjTranspose_mul,
      conjTranspose_conjTranspose, Complex.star_def, Complex.conj_ofReal]
    rw [add_comm]; congr 2; simp only [one_div, map_inv₀, map_ofNat]
  · have hU := (unitary_star_mul (U := U))
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_add, Matrix.add_mul]
    congr 2
    have e : ∀ X Y : M2, (G : M2) * X * (U : M2)ᴴ * ((U : M2) * (Yᴴ * (G : M2)ᴴ))
        = (G : M2) * (X * Yᴴ) * (G : M2)ᴴ := by
      intro X Y
      simp only [Matrix.mul_assoc]
      rw [← Matrix.mul_assoc (U : M2)ᴴ, hU, Matrix.one_mul]
    rw [e, e]

/-! ## C1.8: topology -/

section Topology

open Topology

local instance : LocallyCompactSpace M2 :=
  inferInstanceAs (LocallyCompactSpace (Fin 2 → Fin 2 → ℂ))
local instance : FirstCountableTopology M2 :=
  inferInstanceAs (FirstCountableTopology (Fin 2 → Fin 2 → ℂ))

/-- C1.8 The closure `c J = J J†` is continuous. -/
theorem cat_closure_continuous : Continuous (fun J : M2 => J * Jᴴ) :=
  continuous_id.matrix_mul continuous_id.matrix_conjTranspose

/-- C1.8: `c : M₂ → Herm⁺` is continuous. -/
theorem closurePos_continuous : Continuous closurePos :=
  cat_closure_continuous.subtype_mk _

/-- Helper for C1.8: `Re tr (J J†) = Σ |J_ij|²`. -/
private theorem trace_closure_re (J : M2) : (J * Jᴴ).trace.re
    = normSq (J 0 0) + normSq (J 0 1) + normSq (J 1 0) + normSq (J 1 1) := by
  simp [trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply,
    Complex.normSq_apply]
  ring

/-- `c : M₂ → Herm⁺` is a proper map (preimages of compacts are compact). -/
theorem closurePos_isProperMap : IsProperMap closurePos := by
  refine isProperMap_iff_isCompact_preimage.mpr ⟨closurePos_continuous, fun K hK => ?_⟩
  obtain ⟨C, hC⟩ := hK.exists_bound_of_continuousOn
    (f := fun P : PosCone => P.1.trace) (continuous_subtype_val.matrix_trace).continuousOn
  have hS : IsCompact (Set.univ.pi fun _ : Fin 2 =>
      Set.univ.pi fun _ : Fin 2 => Metric.closedBall (0 : ℂ) (C + 1)) :=
    isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_closedBall _ _
  refine IsCompact.of_isClosed_subset (s := (Set.univ.pi fun _ : Fin 2 =>
      Set.univ.pi fun _ : Fin 2 => Metric.closedBall (0 : ℂ) (C + 1) : Set M2)) hS
    (hK.isClosed.preimage closurePos_continuous) ?_
  rintro (J : M2) hJ
  have hb := hC _ hJ
  have hre : (J * Jᴴ).trace.re ≤ C :=
    (Complex.re_le_norm _).trans hb
  rw [trace_closure_re] at hre
  have key : ∀ x : ℂ, normSq x ≤ C → ‖x‖ ≤ C + 1 := by
    intro x hx
    rw [Complex.normSq_eq_norm_sq] at hx
    nlinarith [norm_nonneg x]
  have n00 := normSq_nonneg (J 0 0); have n01 := normSq_nonneg (J 0 1)
  have n10 := normSq_nonneg (J 1 0); have n11 := normSq_nonneg (J 1 1)
  refine Set.mem_univ_pi.mpr fun i => Set.mem_univ_pi.mpr fun j => ?_
  rw [Metric.mem_closedBall, dist_zero_right]
  fin_cases i <;> fin_cases j <;> apply key <;> simp <;> linarith

/-- `c : M₂ → Herm⁺` is a quotient map. -/
theorem closurePos_isQuotientMap : IsQuotientMap closurePos :=
  closurePos_isProperMap.isClosedMap.isQuotientMap closurePos_continuous closurePos_surjective

/-- The closure `c : M₂ → Herm⁺` as a bundled continuous map. -/
noncomputable def closurePosC : C(M2, PosCone) := ⟨closurePos, closurePos_continuous⟩

/-- Helper: `closurePosC` is a quotient map. -/
private theorem closurePosC_isQuotientMap : IsQuotientMap closurePosC :=
  closurePos_isQuotientMap

/-- The right action `act : U(2) × M₂ → M₂` as a morphism of `TopCat`. -/
noncomputable def closureActTop : TopCat.of (U2 × M2) ⟶ TopCat.of M2 :=
  TopCat.ofHom ⟨fun x => x.2 * (x.1 : M2),
    continuous_snd.matrix_mul (continuous_subtype_val.comp continuous_fst)⟩

/-- The projection `pr : U(2) × M₂ → M₂` as a morphism of `TopCat`. -/
noncomputable def closurePrTop : TopCat.of (U2 × M2) ⟶ TopCat.of M2 :=
  TopCat.ofHom ⟨fun x => x.2, continuous_snd⟩

/-- Helper: the closure coequalizes `act` and `pr` in `TopCat`. -/
private theorem closureTop_condition :
    closureActTop ≫ TopCat.ofHom closurePosC = closurePrTop ≫ TopCat.ofHom closurePosC := by
  apply TopCat.hom_ext
  apply ContinuousMap.ext
  intro x
  exact cat_closure_coequalizes x.2 x.1

/-- The closure `c : M₂ → Herm⁺` as a cofork of `act, pr` in `TopCat`. -/
noncomputable def closureCoforkTop : Limits.Cofork closureActTop closurePrTop :=
  Limits.Cofork.ofπ (P := TopCat.of PosCone) (TopCat.ofHom closurePosC) closureTop_condition

/-- Helper for C1.5 (Top): the leg of a `TopCat` cofork of `act, pr` is `U(2)`-invariant. -/
private theorem coforkTop_invariant (s : Limits.Cofork closureActTop closurePrTop) (J : M2)
    (U : U2) : s.π (J * (U : M2)) = s.π J :=
  ConcreteCategory.congr_hom s.condition ((U, J) : U2 × M2)

/-- Helper for C1.5 (Top): a `TopCat` cofork leg factors through the fibres of `c`. -/
private theorem coforkTop_factors (s : Limits.Cofork closureActTop closurePrTop) :
    Function.FactorsThrough s.π.hom closurePosC := fun _ _ h =>
  invariant_factor (fun J => s.π J) (coforkTop_invariant s) h

/-- C1.5 / C1.8 As printed (`[BS, Top]`): `c : M₂ → Herm⁺` is the coequalizer of
`act, pr : U(2) × M₂ ⇉ M₂` in `TopCat` (Mathlib `IsColimit`), i.e. every continuous
`U(2)`-invariant map out of `M₂` factors uniquely through `c` by a continuous map. -/
noncomputable def cat_closure_isCoequalizer_top : Limits.IsColimit closureCoforkTop :=
  Limits.Cofork.IsColimit.mk _
    (fun s => TopCat.ofHom (closurePosC_isQuotientMap.lift s.π.hom (coforkTop_factors s)))
    (fun s => TopCat.hom_ext
      (closurePosC_isQuotientMap.lift_comp s.π.hom (coforkTop_factors s)))
    (by
      intro s m hm
      apply TopCat.hom_ext
      apply ContinuousMap.ext
      intro P
      obtain ⟨J, rfl⟩ := closurePos_surjective P
      have h1 := ConcreteCategory.congr_hom hm J
      have h2 := congrArg (fun g : C(M2, s.pt) => g J)
        (closurePosC_isQuotientMap.lift_comp s.π.hom (coforkTop_factors s))
      exact h1.trans h2.symm)

/-- The orbit relation of the right `U(2)` action. -/
def closureOrbitSetoid : Setoid M2 where
  r J K := ∃ U : U2, K = J * (U : M2)
  iseqv := by
    have h : ∀ J K, (∃ U : U2, K = J * (U : M2)) ↔ closurePos J = closurePos K :=
      fun J K => (closurePos_eq_iff J K).symm
    refine ⟨fun J => (h J J).mpr rfl, fun {J K} hJK => (h K J).mpr ((h J K).mp hJK).symm,
      fun {J K L} h1 h2 => (h J L).mpr (((h J K).mp h1).trans ((h K L).mp h2))⟩

/-- The orbit space `M₂(ℂ) ⧸ U(2)` with the quotient topology. -/
abbrev ClosureOrbitSpace := Quotient closureOrbitSetoid

/-- The map induced by `c` on the orbit space. -/
def closureOrbitMap : ClosureOrbitSpace → PosCone :=
  Quotient.lift closurePos (fun J K h => (closurePos_eq_iff J K).mpr h)

/-- C1.8: the induced map on the orbit space is injective. -/
theorem closureOrbitMap_injective : Function.Injective closureOrbitMap := by
  intro a b
  induction a using Quotient.inductionOn
  induction b using Quotient.inductionOn
  intro h
  exact Quotient.sound ((closurePos_eq_iff _ _).mp h)

/-- C1.8 The induced map `M₂(ℂ) ⧸ U(2) → Herm⁺` is a homeomorphism. -/
theorem cat_orbit_isHomeomorph : IsHomeomorph closureOrbitMap :=
  isHomeomorph_iff_isQuotientMap_injective.mpr
    ⟨IsQuotientMap.of_comp_isQuotientMap isQuotientMap_quotient_mk'
      (by exact closurePos_isQuotientMap), closureOrbitMap_injective⟩

/-- C1.8 The homeomorphism `M₂(ℂ) ⧸ U(2) ≃ₜ Herm⁺` induced by the closure. -/
noncomputable def cat_orbit_homeomorph : ClosureOrbitSpace ≃ₜ PosCone :=
  IsHomeomorph.homeomorph closureOrbitMap cat_orbit_isHomeomorph

end Topology

end CalChecks.Category

#print axioms CalChecks.Category.cat_hom_V_herm_zero
#print axioms CalChecks.Category.cat_sym2_hom_herm
#print axioms CalChecks.Category.cat_sym2_closure_equivariant
#print axioms CalChecks.Category.cat_closure_fibre
#print axioms CalChecks.Category.cat_closure_range
#print axioms CalChecks.Category.cat_closure_coequalizes
#print axioms CalChecks.Category.cat_closure_universal
#print axioms CalChecks.Category.cat_closure_isCoequalizer
#print axioms CalChecks.Category.cat_closure_isCoequalizer_top
#print axioms CalChecks.Category.cat_right_action_free
#print axioms CalChecks.Category.cat_right_action_free_U2
#print axioms CalChecks.Category.cat_closure_natural
#print axioms CalChecks.Category.catClosureNat
#print axioms CalChecks.Category.cat_closure_natural_matrix
#print axioms CalChecks.Category.cat_closure_continuous
#print axioms CalChecks.Category.closurePos_isProperMap
#print axioms CalChecks.Category.cat_orbit_isHomeomorph
#print axioms CalChecks.Category.cat_orbit_homeomorph
