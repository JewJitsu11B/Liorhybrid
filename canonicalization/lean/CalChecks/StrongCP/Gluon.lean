/-
# Strong CP, Section 4: gluon contractions and the θ-term

Lean checks for "Strong CP as a Property of the Algebraic Medium", Section 4
(Lemma 1, Lemma 2, Remark 3) and the standard field-theory facts that the θ-density
drops out of the field equations and is (in the abelian case) a total derivative.

Conventions (stated once, used throughout):
* Pauli matrices `σx σy σz` are reused from `CalChecks.Basic`.
* Metric `η = diag(1,-1,-1,-1)`, signature `(+,-,-,-)`.
* Field strength (lower indices): `F₀ⱼ = Eⱼ`, `Fⱼ₀ = -Eⱼ`, `Fⱼₖ = -εⱼₖₗ Bₗ`.
* The 4D Levi-Civita *symbol* `levi f` is `sign` of the permutation `f` when `f` is
  bijective and `0` otherwise (`Equiv.Perm.sign`).  When it is used with upper indices,
  `ε^{0123} = +1`; then `ε^{μνρσ} F_{μν} F_{ρσ} = -8 E·B` (the paper's constant).
  With the opposite convention `ε_{0123} = +1` (symbol on lower indices) one gets
  `ε_{μνρσ} F^{μν} F^{ρσ} = +8 E·B`; both are proved below.
-/
import Mathlib
import CalChecks.Basic

open Finset Matrix Complex

namespace CalChecks.StrongCP

/-! ## The 4D Levi-Civita symbol -/

/-- The Levi-Civita symbol on `Fin 4`: sign of `f` as a permutation, `0` if `f` is not
bijective (i.e. has a repeated index). -/
noncomputable def levi (f : Fin 4 → Fin 4) : ℝ :=
  if h : Function.Bijective f then ((Equiv.Perm.sign (Equiv.ofBijective f h) : ℤ) : ℝ) else 0

/-- Four-index form `ε μ ν ρ σ` of the symbol. -/
noncomputable def eps (μ ν ρ σ : Fin 4) : ℝ := levi ![μ, ν, ρ, σ]

/-- Auxiliary three-valued comparison, used only to *evaluate* `levi` on numerals. -/
def cmp3 (a b : Fin 4) : ℤ := if a < b then 1 else if a = b then 0 else -1

/-- Auxiliary product formula for the symbol (evaluation device). -/
def epsS (f : Fin 4 → Fin 4) : ℤ :=
  cmp3 (f 0) (f 1) * cmp3 (f 0) (f 2) * cmp3 (f 0) (f 3) *
  cmp3 (f 1) (f 2) * cmp3 (f 1) (f 3) * cmp3 (f 2) (f 3)

/-- Helper (evaluation of `levi`, Lemma 1/2): `Iio 1 = {0}` in `Fin 4`. -/
private lemma Iio1 : Finset.Iio (1 : Fin 4) = {0} := by decide
/-- Helper (evaluation of `levi`, Lemma 1/2): `Iio 2 = {0,1}` in `Fin 4`. -/
private lemma Iio2 : Finset.Iio (2 : Fin 4) = {0, 1} := by decide
/-- Helper (evaluation of `levi`, Lemma 1/2): `Iio 3 = {0,1,2}` in `Fin 4`. -/
private lemma Iio3 : Finset.Iio (3 : Fin 4) = {0, 1, 2} := by decide

/-- Helper (evaluation of `levi`, Lemma 1/2): `Iio 0 = ∅` in `Fin 4`. -/
private lemma Iio0 : Finset.Iio (0 : Fin 4) = ∅ := by decide

/-- Helper (evaluation of `levi`, Lemma 1/2): `cmp3` on distinct arguments. -/
private lemma cmp3_of_ne {a b : Fin 4} (h : a ≠ b) :
    cmp3 a b = ((if a < b then 1 else -1 : ℤˣ) : ℤ) := by
  unfold cmp3; split_ifs <;> simp_all

/-- Lemmas 1-2 (checks B1-B6, evaluation device): the `Equiv.Perm.sign` definition of the
Levi-Civita symbol agrees with the explicit product formula `epsS`. -/
theorem levi_eq_epsS (f : Fin 4 → Fin 4) : levi f = (epsS f : ℝ) := by
  unfold levi
  split_ifs with h
  · have hi := h.1
    have ne : ∀ i j : Fin 4, i ≠ j → f i ≠ f j := fun i j hij e => hij (hi e)
    have h01 := ne 0 1 (by decide); have h02 := ne 0 2 (by decide)
    have h03 := ne 0 3 (by decide); have h12 := ne 1 2 (by decide)
    have h13 := ne 1 3 (by decide); have h23 := ne 2 3 (by decide)
    rw [Equiv.Perm.sign_eq_prod_prod_Iio, Fin.prod_univ_four, Iio0, Iio1, Iio2, Iio3,
      Finset.prod_empty, Finset.prod_singleton, Finset.prod_pair (by decide),
      Finset.prod_insert (by decide), Finset.prod_pair (by decide)]
    simp only [Equiv.ofBijective_apply]
    rw [epsS, cmp3_of_ne h01, cmp3_of_ne h02, cmp3_of_ne h03, cmp3_of_ne h12,
      cmp3_of_ne h13, cmp3_of_ne h23]
    simp only [Units.val_mul, Int.cast_mul, one_mul]
    ring
  · have : ¬ Function.Injective f := fun hi => h (Finite.injective_iff_bijective.mp hi)
    simp only [Function.Injective, not_forall] at this
    obtain ⟨i, j, hij, hne⟩ := this
    fin_cases i <;> fin_cases j <;> simp_all [epsS, cmp3]

/-- Lemma 2 (checks B4-B5): antisymmetry of the symbol under exchange of any two slots. -/
theorem levi_comp_swap (f : Fin 4 → Fin 4) {i j : Fin 4} (hij : i ≠ j) :
    levi (f ∘ Equiv.swap i j) = - levi f := by
  unfold levi
  by_cases h : Function.Bijective f
  · have h' : Function.Bijective (f ∘ Equiv.swap i j) := h.comp (Equiv.bijective _)
    rw [dite_eq_left h, dite_eq_left h']
    have : Equiv.ofBijective (f ∘ Equiv.swap i j) h' =
        Equiv.ofBijective f h * Equiv.swap i j := by ext; rfl
    rw [this, Equiv.Perm.sign_mul, Equiv.Perm.sign_swap hij]
    push_cast; ring
  · have h' : ¬ Function.Bijective (f ∘ Equiv.swap i j) := fun hb => h (by
      have := hb.comp (Equiv.swap i j).bijective
      simpa [Function.comp_assoc] using this)
    rw [dite_eq_right h, dite_eq_right h']; simp

/-- Lemma 2 (normalisation of the volume form): `ε_{0123} = levi id = 1`. -/
theorem levi_id : levi id = 1 := by
  rw [levi_eq_epsS]; simp [epsS, cmp3]

/-- Lemma 1/2 (convention): the four-index symbol is normalised by `eps 0 1 2 3 = +1`;
whenever `eps` is placed on upper indices this is the convention `ε^{0123} = +1`. -/
theorem eps_0123 : eps 0 1 2 3 = 1 := by
  rw [eps, levi_eq_epsS]; simp [epsS, cmp3]

/-! ## Lemma 2 (checks B4-B6) -/

/-- Lemma 2 (check B4), part (a): the alternating 4-linear forms on `ℝ⁴` form a
one-dimensional space: every one is a scalar multiple of the (nonzero) standard
determinant, with a uniquely determined scalar. -/
theorem alternating_four_forms_one_dim (f : (Fin 4 → ℝ) [⋀^Fin 4]→ₗ[ℝ] ℝ) :
    f = f (Pi.basisFun ℝ (Fin 4)) • (Pi.basisFun ℝ (Fin 4)).det ∧
    (Pi.basisFun ℝ (Fin 4)).det ≠ 0 ∧
    ∀ c : ℝ, f = c • (Pi.basisFun ℝ (Fin 4)).det → c = f (Pi.basisFun ℝ (Fin 4)) := by
  refine ⟨AlternatingMap.eq_smul_basis_det _ f, Module.Basis.det_ne_zero _, fun c hc => ?_⟩
  rw [hc, _root_.smul_apply, Module.Basis.det_self, smul_eq_mul, mul_one]

/-- Lemma 2 (check B4): the Levi-Civita symbol is the standard determinant evaluated on
standard basis vectors, `ε(f) = det(e_{f 0}, …, e_{f 3})`; so `ε` *is* the volume form. -/
theorem levi_eq_det (f : Fin 4 → Fin 4) :
    levi f = (Pi.basisFun ℝ (Fin 4)).det (fun i => Pi.basisFun ℝ (Fin 4) (f i)) := by
  unfold levi
  split_ifs with h
  · have : (fun i => Pi.basisFun ℝ (Fin 4) (f i)) =
        (⇑(Pi.basisFun ℝ (Fin 4))) ∘ ⇑(Equiv.ofBijective f h) := rfl
    rw [this, AlternatingMap.map_perm, Module.Basis.det_self]
    simp [Units.smul_def]
  · have : ¬ Function.Injective f := fun hi => h (Finite.injective_iff_bijective.mp hi)
    simp only [Function.Injective, not_forall] at this
    obtain ⟨i, j, hij, hne⟩ := this
    exact (AlternatingMap.map_eq_zero_of_eq _ _ (i := i) (j := j) (by simp [hij]) hne).symm

/-- Lemma 2 (check B5), part (b): every totally antisymmetric function of four indices in
`Fin 4` is a multiple of the Levi-Civita symbol: `T(f) = T(0,1,2,3) · ε(f)`. Total
antisymmetry means `T (f ∘ swap i j) = - T f` for every exchange of two slots. -/
theorem totally_antisymmetric_eq_smul_levi (T : (Fin 4 → Fin 4) → ℝ)
    (hT : ∀ f : Fin 4 → Fin 4, ∀ i j : Fin 4, i ≠ j → T (f ∘ Equiv.swap i j) = - T f)
    (f : Fin 4 → Fin 4) : T f = T id * levi f := by
  by_cases h : Function.Bijective f
  · have key : ∀ σ : Equiv.Perm (Fin 4),
        T σ = T id * ((Equiv.Perm.sign σ : ℤ) : ℝ) := by
      intro σ
      induction σ using Equiv.Perm.swap_induction_on' with
      | one => simp
      | mul_swap s x y hxy ih =>
        rw [Equiv.Perm.coe_mul, hT _ _ _ hxy, ih, Equiv.Perm.sign_mul,
          Equiv.Perm.sign_swap hxy]
        push_cast; ring
    have := key (Equiv.ofBijective f h)
    simp only [Equiv.coe_ofBijective] at this
    rw [this, levi, dite_eq_left h]
  · have : ¬ Function.Injective f := fun hi => h (Finite.injective_iff_bijective.mp hi)
    simp only [Function.Injective, not_forall] at this
    obtain ⟨i, j, hij, hne⟩ := this
    have hfix : f ∘ Equiv.swap i j = f := by
      funext k
      simp only [Function.comp_apply, Equiv.swap_apply_def]
      split_ifs with h1 h2 <;> simp_all
    have h0 : T f = 0 := by
      have := hT f i j hne
      rw [hfix] at this; linarith
    rw [h0, levi, dite_eq_right h]; simp

/-- Lemma 2 (check B5), four-index form: a totally antisymmetric `T μ ν ρ σ` equals
`T 0 1 2 3 · ε_{μνρσ}`. -/
theorem totally_antisymmetric_eq_smul_eps (T : Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ)
    (hT : ∀ f : Fin 4 → Fin 4, ∀ i j : Fin 4, i ≠ j →
      T (f (Equiv.swap i j 0)) (f (Equiv.swap i j 1)) (f (Equiv.swap i j 2))
        (f (Equiv.swap i j 3)) = - T (f 0) (f 1) (f 2) (f 3))
    (μ ν ρ σ : Fin 4) : T μ ν ρ σ = T 0 1 2 3 * eps μ ν ρ σ := by
  have := totally_antisymmetric_eq_smul_levi (fun f => T (f 0) (f 1) (f 2) (f 3))
    (fun f i j hij => hT f i j hij) ![μ, ν, ρ, σ]
  simpa [eps] using this

/-- Lemma 2 (check B6), part (c): contracting an antisymmetric pair of indices with a
symmetric tensor (e.g. the metric) gives zero. -/
theorem contract_antisymm_symm {n : ℕ} (A S : Fin n → Fin n → ℝ)
    (hA : ∀ i j, A j i = - A i j) (hS : ∀ i j, S j i = S i j) :
    ∑ i, ∑ j, A i j * S i j = 0 := by
  have h : ∑ i, ∑ j, A i j * S i j = ∑ i, ∑ j, A j i * S j i := Finset.sum_comm
  have h2 : ∑ i, ∑ j, A j i * S j i = - ∑ i, ∑ j, A i j * S i j := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hA i j, hS i j]; ring
  linarith

/-- Lemma 2 (check B6): every metric contraction of a totally antisymmetric 4-index
object vanishes: contracting slots `i ≠ j` (others fixed by `f`) with any symmetric `g`
(in particular `η = diag(1,-1,-1,-1)`) gives `0`. -/
theorem metric_contraction_totally_antisymmetric (T : (Fin 4 → Fin 4) → ℝ)
    (hT : ∀ f : Fin 4 → Fin 4, ∀ i j : Fin 4, i ≠ j → T (f ∘ Equiv.swap i j) = - T f)
    (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ a b, g b a = g a b)
    (f : Fin 4 → Fin 4) {i j : Fin 4} (hij : i ≠ j) :
    ∑ a, ∑ b, T (Function.update (Function.update f i a) j b) * g a b = 0 := by
  apply contract_antisymm_symm _ _ _ hg
  intro a b
  rw [← hT _ i j hij]
  congr 1
  funext k
  simp only [Function.comp_apply, Function.update_apply, Equiv.swap_apply_def]
  by_cases hk : k = i
  · subst hk; simp [hij]
  · by_cases hk' : k = j
    · subst hk'; simp [hk, Ne.symm hk]
    · simp [hk, hk']

/-- Lemma 2 / Remark 3 (check B6): the Levi-Civita symbol contracted with a symmetric
tensor on any two of its slots vanishes (here slots `μ, ν`; the others are analogous via
`metric_contraction_totally_antisymmetric`). -/
theorem eps_contract_symm_01 (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ a b, g b a = g a b)
    (ρ σ : Fin 4) : ∑ μ, ∑ ν, eps μ ν ρ σ * g μ ν = 0 := by
  apply contract_antisymm_symm _ _ _ hg
  intro a b
  have := levi_comp_swap ![a, b, ρ, σ] (i := 0) (j := 1) (by decide)
  have e : (![a, b, ρ, σ] ∘ Equiv.swap (0 : Fin 4) 1) = ![b, a, ρ, σ] := by
    funext k; fin_cases k <;> rfl
  rw [e] at this
  simp only [eps]; exact this

/-! ## S1.4: the θ-density drops out of the field equations (algebraic core) -/

/-- Remark 3 / S1.4 helper (θ drops out of the field equations): antisymmetry of `ε` in
slots `0` and `2`. -/
theorem eps_swap02 (μ ν ρ σ : Fin 4) : eps ρ ν μ σ = - eps μ ν ρ σ := by
  have := levi_comp_swap ![μ, ν, ρ, σ] (i := 0) (j := 2) (by decide)
  have e : (![μ, ν, ρ, σ] ∘ Equiv.swap (0 : Fin 4) 2) = ![ρ, ν, μ, σ] := by
    funext k; fin_cases k <;> rfl
  rw [e] at this
  simp only [eps]; exact this

/-- θ-term Euler–Lagrange contribution (algebraic core): for every `ν, σ` and every
symmetric `H` (e.g. second partials `∂_μ∂_ρ A_σ`), `Σ_{μ,ρ} ε^{μνρσ} H_{μρ} = 0`. -/
theorem eps_contract_symmetric (H : Fin 4 → Fin 4 → ℝ) (hH : ∀ a b, H b a = H a b)
    (ν σ : Fin 4) : ∑ μ, ∑ ρ, eps μ ν ρ σ * H μ ρ = 0 :=
  contract_antisymm_symm (fun μ ρ => eps μ ν ρ σ) H (fun a b => eps_swap02 a ν b σ) hH

/-- Abelian θ-term is a total derivative (algebraic core): with first derivatives
`D μ ν = ∂_μ A_ν` and second derivatives `H μ ρ σ = ∂_μ ∂_ρ A_σ` symmetric in `μ ρ`,
the product-rule expansion of `∂_μ(ε^{μνρσ} A_ν ∂_ρ A_σ)` equals
`ε^{μνρσ} (∂_μ A_ν)(∂_ρ A_σ)`. -/
theorem theta_total_derivative_algebraic (a : Fin 4 → ℝ) (D : Fin 4 → Fin 4 → ℝ)
    (H : Fin 4 → Fin 4 → Fin 4 → ℝ) (hH : ∀ μ ρ σ, H ρ μ σ = H μ ρ σ) :
    ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (D μ ν * D ρ σ + a ν * H μ ρ σ) =
      ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * D μ ν * D ρ σ := by
  have hzero : ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (a ν * H μ ρ σ) = 0 := by
    have hνσ : ∀ ν σ, ∑ μ, ∑ ρ, eps μ ν ρ σ * (a ν * H μ ρ σ) = 0 := by
      intro ν σ
      have h0 := eps_contract_symmetric (fun μ ρ => H μ ρ σ) (fun x y => hH x y σ) ν σ
      have : ∑ μ, ∑ ρ, eps μ ν ρ σ * (a ν * H μ ρ σ) =
          a ν * ∑ μ, ∑ ρ, eps μ ν ρ σ * H μ ρ σ := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ρ _ => ?_
        ring
      rw [this, h0, mul_zero]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun ν _ => ?_
    rw [Finset.sum_congr rfl (fun μ _ => Finset.sum_comm), Finset.sum_comm]
    exact Finset.sum_eq_zero fun σ _ => hνσ ν σ
  simp only [mul_add, Finset.sum_add_distrib, hzero, add_zero, mul_assoc]

/-! ## Lemma 1, matrix form (checks B1-B3) -/

/-- Euclidean dot product on `ℝ³`. -/
def dot (u v : Fin 3 → ℝ) : ℝ := ∑ i, u i * v i

/-- `E·σ + i B·σ ∈ M₂(ℂ)`, one colour component of the gluon field. -/
def Fmat (E B : Fin 3 → ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  ((E 0 : ℂ) + I * B 0) • σx + ((E 1 : ℂ) + I * B 1) • σy + ((E 2 : ℂ) + I * B 2) • σz

/-- Lemma 1 (checks B1-B3), matrix form: for all real `E, B`,
`F² = (E² - B² + 2i E·B) · 1` in `M₂(ℂ)`. -/
theorem Fmat_sq (E B : Fin 3 → ℝ) :
    Fmat E B * Fmat E B =
      (((dot E E - dot B B : ℝ) : ℂ) + 2 * I * (dot E B : ℝ)) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Fmat, σx, σy, σz, dot, Fin.sum_univ_three, Matrix.mul_apply, Fin.sum_univ_two] <;>
    ring_nf <;> simp [Complex.I_sq] <;> ring

/-- Lemma 1 (checks B1-B3): `½ tr F² = (E² - B²) + 2i E·B`; its real part is the metric
(ordinary gluon) contraction `E² - B²`, its imaginary part is the θ-density `2 E·B`. -/
theorem half_trace_Fmat_sq (E B : Fin 3 → ℝ) :
    (1 / 2 : ℂ) * (Fmat E B * Fmat E B).trace
        = ((dot E E - dot B B : ℝ) : ℂ) + 2 * I * (dot E B : ℝ) ∧
    ((1 / 2 : ℂ) * (Fmat E B * Fmat E B).trace).re = dot E E - dot B B ∧
    ((1 / 2 : ℂ) * (Fmat E B * Fmat E B).trace).im = 2 * dot E B := by
  have h : (1 / 2 : ℂ) * (Fmat E B * Fmat E B).trace
      = ((dot E E - dot B B : ℝ) : ℂ) + 2 * I * (dot E B : ℝ) := by
    rw [Fmat_sq, Matrix.trace_smul, Matrix.trace_one]
    simp; ring
  refine ⟨h, ?_, ?_⟩ <;> rw [h] <;> simp

/-! ## Lemma 1, index form -/

/-- Minkowski metric `η = diag(1,-1,-1,-1)` (diagonal entries). -/
def eta (μ : Fin 4) : ℝ := if μ = 0 then 1 else -1

/-- The 3D Levi-Civita symbol (product formula; `ε₀₁₂ = 1`). -/
def eps3 (a b c : Fin 3) : ℝ :=
  (if a < b then 1 else if a = b then 0 else -1) *
  (if a < c then 1 else if a = c then 0 else -1) *
  (if b < c then 1 else if b = c then 0 else -1)

/-- Field-strength tensor with lower indices: `F₀ⱼ = Eⱼ`, `Fⱼ₀ = -Eⱼ`,
`Fⱼₖ = -εⱼₖₗ Bₗ` (written out; see `fieldTensor_spatial`). -/
def fieldTensor (E B : Fin 3 → ℝ) : Fin 4 → Fin 4 → ℝ :=
  !![0, E 0, E 1, E 2;
     -E 0, 0, -B 2, B 1;
     -E 1, B 2, 0, -B 0;
     -E 2, -B 1, B 0, 0]

/-- Lemma 1 (index form): `eps3` is the standard 3D Levi-Civita symbol: normalised by
`ε₀₁₂ = 1` and antisymmetric under exchange of the first two and of the last two slots
(hence totally antisymmetric, and zero on repeated indices). -/
theorem eps3_spec :
    eps3 0 1 2 = 1 ∧ (∀ a b c, eps3 b a c = - eps3 a b c) ∧
      (∀ a b c, eps3 a c b = - eps3 a b c) := by
  refine ⟨by simp [eps3], ?_, ?_⟩ <;> intro a b c <;>
    fin_cases a <;> fin_cases b <;> fin_cases c <;> simp [eps3]

/-- Lemma 1 (index form, proof of Lemma 1): the defining relations of `fieldTensor` in the
paper's form `F₀ⱼ = Eⱼ`, `Fⱼ₀ = -Eⱼ`, `Fⱼₖ = -εⱼₖₗ Bₗ`. -/
theorem fieldTensor_spec (E B : Fin 3 → ℝ) (j k : Fin 3) :
    fieldTensor E B 0 j.succ = E j ∧ fieldTensor E B j.succ 0 = - E j ∧
    fieldTensor E B j.succ k.succ = - ∑ l, eps3 j k l * B l := by
  fin_cases j <;> fin_cases k <;>
    simp [fieldTensor, eps3, Fin.sum_univ_three]

/-- Lemma 1 (index form, metric contraction): `F_{μν} F^{μν} = -2 (E² - B²)` with
`F^{μν} = η^{μμ} η^{νν} F_{μν}`. -/
theorem metric_contraction (E B : Fin 3 → ℝ) :
    ∑ μ, ∑ ν, fieldTensor E B μ ν * (eta μ * eta ν * fieldTensor E B μ ν)
      = -2 * (dot E E - dot B B) := by
  simp [Fin.sum_univ_four, fieldTensor, eta, dot, Fin.sum_univ_three]
  ring

/-- Lemma 1 (index form, dual contraction), convention `ε^{0123} = +1` (the symbol `eps`
carries the upper indices): `ε^{μνρσ} F_{μν} F_{ρσ} = -8 E·B`, the paper's constant. -/
theorem dual_contraction (E B : Fin 3 → ℝ) :
    ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * fieldTensor E B μ ν * fieldTensor E B ρ σ
      = -8 * dot E B := by
  simp only [eps, levi_eq_epsS, Fin.sum_univ_four]
  simp [epsS, cmp3, fieldTensor, dot, Fin.sum_univ_three]
  ring

/-- Lemma 1 (index form, dual contraction), opposite convention `ε_{0123} = +1` (the
symbol carries lower indices, both `F` raised with `η`): `ε_{μνρσ} F^{μν} F^{ρσ} = +8 E·B`.
The sign of the constant is convention dependent; its magnitude 8 and the factor `E·B`
are not. -/
theorem dual_contraction_lower (E B : Fin 3 → ℝ) :
    ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (eta μ * eta ν * fieldTensor E B μ ν) *
        (eta ρ * eta σ * fieldTensor E B ρ σ) = 8 * dot E B := by
  simp only [eps, levi_eq_epsS, Fin.sum_univ_four]
  simp [epsS, cmp3, fieldTensor, eta, dot, Fin.sum_univ_three]
  ring

/-- The totally antisymmetric part of `G_{μν}G_{ρσ}` for an antisymmetric `G`
(this is the full antisymmetrisation `(1/24) Σ_π sign π · (G⊗G)∘π`, written with the
three independent pairings). -/
noncomputable def altPart (G : Fin 4 → Fin 4 → ℝ) (μ ν ρ σ : Fin 4) : ℝ :=
  (1 / 3) * (G μ ν * G ρ σ - G μ ρ * G ν σ + G μ σ * G ν ρ)

/-- Lemma 2 (check B5) helper: `altPart` of an antisymmetrised tensor `G = H - Hᵀ` is
totally antisymmetric. -/
theorem altPart_antisymm (H : Fin 4 → Fin 4 → ℝ) (f : Fin 4 → Fin 4) (i j : Fin 4)
    (hij : i ≠ j) :
    (fun f : Fin 4 → Fin 4 => altPart (fun a b => H a b - H b a) (f 0) (f 1) (f 2) (f 3))
        (f ∘ Equiv.swap i j) =
      - altPart (fun a b => H a b - H b a) (f 0) (f 1) (f 2) (f 3) := by
  fin_cases i <;> fin_cases j <;> simp at hij <;>
    simp [altPart, Equiv.swap_apply_def] <;> ring

/-- Lemma 1/2 (check B5) helper: `F` is antisymmetric, written as `F = H - Hᵀ` with `H = F/2`. -/
theorem fieldTensor_antisymm (E B : Fin 3 → ℝ) :
    fieldTensor E B = fun a b => (fun x y => fieldTensor E B x y / 2) a b -
      (fun x y => fieldTensor E B x y / 2) b a := by
  funext a b
  fin_cases a <;> fin_cases b <;> simp [fieldTensor] <;> ring

/-- The totally antisymmetric part of `F_{μν}F_{ρσ}`. -/
noncomputable def altFF (E B : Fin 3 → ℝ) : Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ :=
  altPart (fieldTensor E B)

/-- Lemma 2 (check B5): the totally antisymmetric part of `F_{μν}F_{ρσ}` has one
independent component, proportional to `E·B`: it equals `-(E·B)/3 · ε_{μνρσ}`. -/
theorem altFF_eq (E B : Fin 3 → ℝ) (μ ν ρ σ : Fin 4) :
    altFF E B μ ν ρ σ = -(dot E B) / 3 * eps μ ν ρ σ := by
  have h := totally_antisymmetric_eq_smul_eps (altFF E B) (fun f i j hij => by
    have := altPart_antisymm (fun x y => fieldTensor E B x y / 2) f i j hij
    simp only [altFF]
    rw [fieldTensor_antisymm E B]
    exact this) μ ν ρ σ
  rw [h]
  congr 1
  simp [altFF, altPart, fieldTensor, dot, Fin.sum_univ_three]
  ring

/-- Lemma 2 (check B6): the contraction of the antisymmetric part of `F_{μν}F_{ρσ}` with
the metric `η = diag(1,-1,-1,-1)` on slots `μ,ν` vanishes (for every other pair use
`metric_contraction_totally_antisymmetric`). -/
theorem altFF_metric_contraction (E B : Fin 3 → ℝ) (ρ σ : Fin 4) :
    ∑ μ, ∑ ν, altFF E B μ ν ρ σ * (if μ = ν then eta μ else 0) = 0 := by
  simp_rw [altFF_eq, mul_assoc]
  simp_rw [← Finset.mul_sum]
  rw [eps_contract_symm_01 (fun μ ν => if μ = ν then eta μ else 0)
    (fun a b => by by_cases h : a = b <;> simp [h, eq_comm]) ρ σ, mul_zero]

/-- Lemma 2 (check B6): contraction of the antisymmetric part with the volume form is
the nonzero scalar `-8 E·B` (convention `ε^{0123} = +1`). -/
theorem altFF_dual_contraction (E B : Fin 3 → ℝ) :
    ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * altFF E B μ ν ρ σ = -8 * dot E B := by
  simp only [altFF_eq]
  simp only [eps, levi_eq_epsS, Fin.sum_univ_four]
  simp [epsS, cmp3, dot, Fin.sum_univ_three]
  ring

/-- Lemma 2 (check B6), every contraction: for *every* pair of slots `i ≠ j` (the other two
slots fixed by `f`) and *every* symmetric `g` (in particular the metric `η`), contracting
the totally antisymmetric part of `F_{μν}F_{ρσ}` on those two slots gives `0`. -/
theorem altFF_every_metric_contraction (E B : Fin 3 → ℝ) (g : Fin 4 → Fin 4 → ℝ)
    (hg : ∀ a b, g b a = g a b) (f : Fin 4 → Fin 4) {i j : Fin 4} (hij : i ≠ j) :
    ∑ a, ∑ b, (fun h : Fin 4 → Fin 4 => altFF E B (h 0) (h 1) (h 2) (h 3))
      (Function.update (Function.update f i a) j b) * g a b = 0 := by
  have e : ∀ h : Fin 4 → Fin 4, altFF E B (h 0) (h 1) (h 2) (h 3) = -(dot E B) / 3 * levi h := by
    intro h
    rw [altFF_eq, eps]
    congr 2
    funext m; fin_cases m <;> rfl
  refine metric_contraction_totally_antisymmetric
    (fun h : Fin 4 → Fin 4 => altFF E B (h 0) (h 1) (h 2) (h 3)) ?_ g hg f hij
  intro h k l hkl
  simp only [e, levi_comp_swap h hkl]
  ring

/-- Lemma 1 (checks B1-B3), link between the two forms: the real part of `½ tr F²` is
`-½ F_{μν}F^{μν}` (the metric contraction) and the imaginary part is `-¼ ε^{μνρσ}F_{μν}F_{ρσ}`
(the dual contraction, convention `ε^{0123} = +1`). -/
theorem lemma1_link (E B : Fin 3 → ℝ) :
    ((1 / 2 : ℂ) * (Fmat E B * Fmat E B).trace).re =
        -(1 / 2) * ∑ μ, ∑ ν, fieldTensor E B μ ν * (eta μ * eta ν * fieldTensor E B μ ν) ∧
    ((1 / 2 : ℂ) * (Fmat E B * Fmat E B).trace).im =
        -(1 / 4) * ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * fieldTensor E B μ ν * fieldTensor E B ρ σ := by
  obtain ⟨-, hre, him⟩ := half_trace_Fmat_sq E B
  rw [hre, him, metric_contraction, dual_contraction]
  constructor <;> ring

/-! ## S1.4 / S1.5, calculus versions -/

/-- Coordinate partial derivative `∂_μ g (x)` on `ℝ⁴`. -/
noncomputable def pd (μ : Fin 4) (g : (Fin 4 → ℝ) → ℝ) (x : Fin 4 → ℝ) : ℝ :=
  fderiv ℝ g x (Pi.single μ 1)

/-- Remark 3 / S1.4 helper: `∂_ρ A_σ` is the `σ`-component of `DA(e_ρ)`. -/
lemma pd_component (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (y : Fin 4 → ℝ)
    (hd : DifferentiableAt ℝ A y) (ρ σ : Fin 4) :
    pd ρ (fun z => A z σ) y = fderiv ℝ A y (Pi.single ρ 1) σ := by
  have h := ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) σ).hasFDerivAt.comp
    y hd.hasFDerivAt)
  unfold pd
  rw [show (fun z => A z σ) = (⇑(ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) σ)
    ∘ A) from rfl, h.fderiv]
  rfl

/-- Remark 3 / S1.5 helper: `∂_μ` of a finite sum of differentiable functions. -/
lemma pd_sum (μ : Fin 4) (g : Fin 4 → (Fin 4 → ℝ) → ℝ) (x : Fin 4 → ℝ)
    (hg : ∀ i, DifferentiableAt ℝ (g i) x) :
    pd μ (fun y => ∑ i, g i y) x = ∑ i, pd μ (g i) x := by
  unfold pd
  rw [fderiv_fun_sum (fun i _ => hg i), _root_.sum_apply]

/-- Remark 3 / S1.4 helper: the evaluation functional `T ↦ T e_ρ σ` on `L(ℝ⁴, ℝ⁴)`. -/
noncomputable def evalCLM (ρ σ : Fin 4) : ((Fin 4 → ℝ) →L[ℝ] (Fin 4 → ℝ)) →L[ℝ] ℝ :=
  (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) σ).comp
    (ContinuousLinearMap.apply ℝ (Fin 4 → ℝ) (Pi.single ρ 1))

/-- Remark 3 / S1.4-S1.5 helper: for `C²` `A`, each `∂_ρ A_σ` is differentiable. -/
lemma differentiable_pd_component (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (hA : ContDiff ℝ 2 A)
    (ρ σ : Fin 4) : Differentiable ℝ (pd ρ (fun z => A z σ)) := by
  have hd1 : Differentiable ℝ (fderiv ℝ A) :=
    (hA.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  have : pd ρ (fun z => A z σ) = (evalCLM ρ σ) ∘ fderiv ℝ A := by
    funext y
    rw [pd_component A y (hA.differentiable (by norm_num) y)]
    rfl
  rw [this]
  exact (evalCLM ρ σ).differentiable.comp hd1

/-- Remark 3 / S1.4 helper: mixed second partials `∂_μ ∂_ρ A_σ` are entries of the second
Fréchet derivative. -/
lemma pd_pd_component (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (hA : ContDiff ℝ 2 A)
    (x : Fin 4 → ℝ) (μ ρ σ : Fin 4) :
    pd μ (pd ρ (fun z => A z σ)) x =
      fderiv ℝ (fderiv ℝ A) x (Pi.single μ 1) (Pi.single ρ 1) σ := by
  have hd1 : Differentiable ℝ (fderiv ℝ A) :=
    (hA.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  have : pd ρ (fun z => A z σ) = (evalCLM ρ σ) ∘ fderiv ℝ A := by
    funext y
    rw [pd_component A y (hA.differentiable (by norm_num) y)]
    rfl
  rw [this]
  unfold pd
  rw [((evalCLM ρ σ).hasFDerivAt.comp x (hd1 x).hasFDerivAt).fderiv]
  rfl

/-- Remark 3 / S1.4 helper: mixed partials commute for `C²` fields (Schwarz/Clairaut, via
Mathlib's `ContDiffAt.isSymmSndFDerivAt`). -/
theorem pd_pd_comm (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (hA : ContDiff ℝ 2 A)
    (x : Fin 4 → ℝ) (μ ρ σ : Fin 4) :
    pd μ (pd ρ (fun z => A z σ)) x = pd ρ (pd μ (fun z => A z σ)) x := by
  rw [pd_pd_component A hA, pd_pd_component A hA]
  have hs := (hA.contDiffAt (x := x)).isSymmSndFDerivAt (by simp)
  rw [hs (Pi.single μ 1) (Pi.single ρ 1)]

/-- S1.4 (θ drops out of the field equations): for every `C²` potential `A : ℝ⁴ → ℝ⁴`,
every point `x` and every free index `ν`, the Euler–Lagrange contribution of the
θ-density, `Σ_{μ,ρ,σ} ε^{μνρσ} ∂_μ ∂_ρ A_σ (x)`, vanishes. -/
theorem theta_EL_vanishes (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (hA : ContDiff ℝ 2 A)
    (x : Fin 4 → ℝ) (ν : Fin 4) :
    ∑ σ, ∑ μ, ∑ ρ, eps μ ν ρ σ * pd μ (pd ρ (fun z => A z σ)) x = 0 := by
  refine Finset.sum_eq_zero fun σ _ => ?_
  exact eps_contract_symmetric (fun μ ρ => pd μ (pd ρ (fun z => A z σ)) x)
    (fun a b => pd_pd_comm A hA x b a σ) ν σ

/-- Remark 3 / S1.5: the Chern–Simons-type current `K^μ = ε^{μνρσ} A_ν ∂_ρ A_σ`. -/
noncomputable def csCurrent (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (μ : Fin 4)
    (y : Fin 4 → ℝ) : ℝ :=
  ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (A y ν * pd ρ (fun z => A z σ) y)

/-- S1.5 (abelian θ-density is a total derivative): for every `C²` potential `A`,
`ε^{μνρσ} (∂_μ A_ν)(∂_ρ A_σ) = ∂_μ (ε^{μνρσ} A_ν ∂_ρ A_σ)` pointwise. -/
theorem theta_total_derivative (A : (Fin 4 → ℝ) → (Fin 4 → ℝ)) (hA : ContDiff ℝ 2 A)
    (x : Fin 4 → ℝ) :
    ∑ μ, pd μ (csCurrent A μ) x =
      ∑ μ, ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * pd μ (fun z => A z ν) x *
        pd ρ (fun z => A z σ) x := by
  have hAd : Differentiable ℝ A := hA.differentiable (by norm_num)
  have hcomp : ∀ ν, Differentiable ℝ (fun z => A z ν) := fun ν =>
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) ν).differentiable.comp hAd
  have hpd := differentiable_pd_component A hA
  have hterm : ∀ μ ν ρ σ,
      pd μ (fun y => eps μ ν ρ σ * (A y ν * pd ρ (fun z => A z σ) y)) x =
        eps μ ν ρ σ * (pd μ (fun z => A z ν) x * pd ρ (fun z => A z σ) x +
          A x ν * pd μ (pd ρ (fun z => A z σ)) x) := by
    intro μ ν ρ σ
    show fderiv ℝ (fun y => eps μ ν ρ σ * (A y ν * pd ρ (fun z => A z σ) y)) x
      (Pi.single μ 1) = _
    rw [fderiv_const_mul (a := fun y => A y ν * pd ρ (fun z => A z σ) y)
      ((hcomp ν x).mul (hpd ρ σ x)),
      fderiv_fun_mul (hcomp ν x) (hpd ρ σ x)]
    unfold pd
    simp only [_root_.smul_apply, _root_.add_apply, smul_eq_mul]
    ring
  have hTd : ∀ μ ν ρ σ,
      Differentiable ℝ (fun y => eps μ ν ρ σ * (A y ν * pd ρ (fun z => A z σ) y)) :=
    fun μ ν ρ σ => ((hcomp ν).mul (hpd ρ σ)).const_mul _
  have hcs : ∀ μ, pd μ (csCurrent A μ) x =
      ∑ ν, ∑ ρ, ∑ σ, pd μ (fun y => eps μ ν ρ σ * (A y ν * pd ρ (fun z => A z σ) y)) x := by
    intro μ
    unfold csCurrent
    rw [pd_sum _ _ _ (fun ν => (Differentiable.fun_sum fun ρ _ =>
      Differentiable.fun_sum fun σ _ => hTd μ ν ρ σ) x)]
    refine Finset.sum_congr rfl fun ν _ => ?_
    rw [pd_sum _ _ _ (fun ρ => (Differentiable.fun_sum fun σ _ => hTd μ ν ρ σ) x)]
    refine Finset.sum_congr rfl fun ρ _ => ?_
    rw [pd_sum _ _ _ (fun σ => hTd μ ν ρ σ x)]
  rw [Finset.sum_congr rfl fun μ _ => hcs μ]
  simp_rw [hterm]
  exact theta_total_derivative_algebraic (fun ν => A x ν)
    (fun μ ν => pd μ (fun z => A z ν) x) (fun μ ρ σ => pd μ (pd ρ (fun z => A z σ)) x)
    (fun μ ρ σ => pd_pd_comm A hA x ρ μ σ)

#print axioms levi_eq_epsS
#print axioms Fmat_sq
#print axioms half_trace_Fmat_sq
#print axioms fieldTensor_spec
#print axioms metric_contraction
#print axioms dual_contraction
#print axioms dual_contraction_lower
#print axioms alternating_four_forms_one_dim
#print axioms levi_eq_det
#print axioms totally_antisymmetric_eq_smul_eps
#print axioms contract_antisymm_symm
#print axioms metric_contraction_totally_antisymmetric
#print axioms altFF_eq
#print axioms altFF_metric_contraction
#print axioms altFF_dual_contraction
#print axioms eps_contract_symmetric
#print axioms theta_total_derivative_algebraic
#print axioms pd_pd_comm
#print axioms theta_EL_vanishes
#print axioms theta_total_derivative
#print axioms eps_0123
#print axioms eps3_spec
#print axioms altFF_every_metric_contraction
#print axioms lemma1_link

end CalChecks.StrongCP

-- Axiom audit for the remaining theorems of this file.
#print axioms CalChecks.StrongCP.levi_comp_swap
#print axioms CalChecks.StrongCP.levi_id
#print axioms CalChecks.StrongCP.totally_antisymmetric_eq_smul_levi
#print axioms CalChecks.StrongCP.eps_contract_symm_01
#print axioms CalChecks.StrongCP.eps_swap02
#print axioms CalChecks.StrongCP.altPart_antisymm
#print axioms CalChecks.StrongCP.fieldTensor_antisymm
#print axioms CalChecks.StrongCP.pd_component
#print axioms CalChecks.StrongCP.pd_sum
#print axioms CalChecks.StrongCP.differentiable_pd_component
#print axioms CalChecks.StrongCP.pd_pd_component
