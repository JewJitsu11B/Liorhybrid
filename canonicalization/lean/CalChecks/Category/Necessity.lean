/-
Category edition, module M8: necessity chain, causal order, kernel.

* C8.1  `cat_frac_integral_exp` (EXISTING `frac_integral_exp`), `cat_fracInt_char`,
        `cat_fracInt_line`, `cat_fracInt_semigroup_char`, `charHom`, `charHomC`,
        `cat_charHomC_apply`, `fracFunctor`, `fracArrow`, `cat_fracArrow_apply`,
        `cat_fracFunctor_map_char`, `cat_fracFunctor_zero`, `cat_fracFunctor_add`;
        and the functor whose arrows are the genuine Liouville operators on the character
        line: `liouv`, `charLine`, `cat_liouv_charLine`, `liouvHom`, `liouvFunctor`,
        `cat_liouvFunctor_map`
* C8.2  `FutureCausal`, `cat_futureCausal_iff_posSemidef`, `cat_futureCausal_herm`,
        `cat_futureCone_add`, `cat_futureCone_smul`, `cat_futureCone_salient`,
        `cat_futureCausal_congr`, `Event`, (`PartialOrder Event`), `cat_causal_le_iff`,
        `cat_causal_le_coords`, `cat_causal_le_refl`,
        `cat_causal_le_trans`, `cat_causal_le_antisymm`, `cat_causal_translate`,
        `cat_causal_lorentz_iff`, `cat_causal_dilation_iff`, `causalPastEquivOver`,
        `cat_over_thin`, `cat_causal_not_total`
* C8.3  `cat_spinor_kernel` (EXISTING `spinor_kernel`), `cat_spinor_kernel_converse`
        (EXISTING), `cat_spinor_kernel_ker`, `cat_lorentz_surjective`
        (EXISTING in Physlib: `Lorentz.SL2C.toRestrictedLorentzGroup_surjective`),
        `cat_lorentz_kernel_physlib` (EXISTING in Physlib), `cat_physlib_map_is_congruence`
        (Physlib's map is the congruence `X ↦ G X G†`), `cat_ker_eq_restricted_ker`,
        `spinorQuotientEquiv : S ⧸ {±1} ≃* SO⁺(1,3)` (the factorisation, onto now proved)
* C8.4  Zeeman's theorem (`Aut(M, ≤) = Poincaré ⋊ dilations`): CITED. The easy inclusion
        is proved: `translateIso`, `lorentzIso`, `dilationIso` are order automorphisms
        of `(Event, ≤)`, and `cat_time_reversal_not_monotone` shows the order is not
        symmetric under time reversal. The weighted-colimit reading of the memory
        integral is a reading only (not a mathematical claim).
-/
import Mathlib
import CalChecks.RepTheory
import CalChecks.Naturality
import CalChecks.Final
import Physlib.Relativity.SL2C.Cover

open Matrix Complex CategoryTheory
open scoped ComplexOrder

namespace CalChecks.Category

open CalChecks

/-! ## C8.1 The fractional integral on characters, and `α ↦ I^α` as a functor -/

/-- C8.1 (EXISTING `CalChecks.frac_integral_exp`, RepTheory.lean):
`I^α e^{sτ} = s^{-α} e^{sτ}` for the Liouville integral, `α, s > 0`. -/
theorem cat_frac_integral_exp (α s τ : ℝ) (hα : 0 < α) (hs : 0 < s) :
    (1 / Real.Gamma α) * ∫ u in Set.Ioi (0 : ℝ), u ^ (α - 1) * Real.exp (s * (τ - u))
      = s ^ (-α) * Real.exp (s * τ) :=
  frac_integral_exp α s τ hα hs

/-- The Liouville fractional integral `I^α f (τ) = Γ(α)⁻¹ ∫_0^∞ u^{α-1} f(τ - u) du`. -/
noncomputable def fracInt (α : ℝ) (f : ℝ → ℝ) (τ : ℝ) : ℝ :=
  (1 / Real.Gamma α) * ∫ u in Set.Ioi (0 : ℝ), u ^ (α - 1) * f (τ - u)

/-- The character `τ ↦ e^{sτ}` of `(ℝ, +)`. -/
noncomputable def expChar (s : ℝ) : ℝ → ℝ := fun τ => Real.exp (s * τ)

/-- C8.1: `I^α` acts on the character `e^{sτ}` by the scalar `s^{-α}`. -/
theorem cat_fracInt_char (α s : ℝ) (hα : 0 < α) (hs : 0 < s) :
    fracInt α (expChar s) = s ^ (-α) • expChar s := by
  funext τ
  simp only [fracInt, expChar, Pi.smul_apply, smul_eq_mul]
  exact frac_integral_exp α s τ hα hs

/-- C8.1: on the whole character line `ℝ · e^{sτ}`, `I^α` is the scalar `s^{-α}`. -/
theorem cat_fracInt_line (α s c : ℝ) (hα : 0 < α) (hs : 0 < s) :
    fracInt α (c • expChar s) = s ^ (-α) • (c • expChar s) := by
  have h := cat_fracInt_char α s hα hs
  funext τ
  have hτ := congrFun h τ
  simp only [fracInt, Pi.smul_apply, smul_eq_mul] at hτ ⊢
  have hfun : (fun u : ℝ => u ^ (α - 1) * (c * expChar s (τ - u)))
      = fun u => c * (u ^ (α - 1) * expChar s (τ - u)) := by
    funext u; ring
  rw [hfun, MeasureTheory.integral_const_mul]
  calc 1 / Real.Gamma α * (c * ∫ u in Set.Ioi (0 : ℝ), u ^ (α - 1) * expChar s (τ - u))
      = c * (1 / Real.Gamma α * ∫ u in Set.Ioi (0 : ℝ), u ^ (α - 1) * expChar s (τ - u)) := by
        ring
    _ = s ^ (-α) * (c * expChar s τ) := by rw [hτ]; ring

/-- C8.1: the semigroup law `I^α I^β = I^{α+β}` on characters. -/
theorem cat_fracInt_semigroup_char (α β s : ℝ) (hα : 0 < α) (hβ : 0 < β) (hs : 0 < s) :
    fracInt α (fracInt β (expChar s)) = fracInt (α + β) (expChar s) := by
  rw [cat_fracInt_char β s hβ hs, cat_fracInt_line α s _ hα hs,
    cat_fracInt_char (α + β) s (by linarith) hs, smul_smul, ← Real.rpow_add hs]
  congr 2; ring

/-- C8.1: `α ↦ s^{-α}` as a monoid hom `(ℝ≥0, +) → (ℝ, ·)` (for `s > 0`). -/
noncomputable def charHom (s : ℝ) (hs : 0 < s) : Multiplicative NNReal →* ℝ where
  toFun a := s ^ (-((Multiplicative.toAdd a : NNReal) : ℝ))
  map_one' := by simp
  map_mul' a b := by
    simp only [toAdd_mul, NNReal.coe_add, neg_add]
    exact Real.rpow_add hs _ _

/-- C8.1: the same hom with values in `(ℂ, ·)`. -/
noncomputable def charHomC (s : ℝ) (hs : 0 < s) : Multiplicative NNReal →* ℂ :=
  (Complex.ofRealHom : ℝ →* ℂ).comp (charHom s hs)

/-- C8.1: `charHomC` is `α ↦ s^{-α}`. -/
theorem cat_charHomC_apply (s : ℝ) (hs : 0 < s) (a : NNReal) :
    charHomC s hs (Multiplicative.ofAdd a) = ((s ^ (-(a : ℝ)) : ℝ) : ℂ) := rfl

/-- C8.1: the monoid hom `(ℝ≥0, +) → End(ℝ → ℝ)`, `α ↦ s^{-α} • id`. -/
noncomputable def fracEndHom (s : ℝ) (hs : 0 < s) :
    Multiplicative NNReal →* Module.End ℝ (ℝ → ℝ) :=
  (algebraMap ℝ (Module.End ℝ (ℝ → ℝ))).toMonoidHom.comp (charHom s hs)

/-- C8.1: the functor `B(ℝ≥0, +) ⥤ B End(ℝ → ℝ)`, `α ↦ I^α` on the character `e^{sτ}`. -/
noncomputable def fracFunctor (s : ℝ) (hs : 0 < s) :
    SingleObj (Multiplicative NNReal) ⥤ SingleObj (Module.End ℝ (ℝ → ℝ)) :=
  SingleObj.mapHom _ _ (fracEndHom s hs)

/-- The arrow of `fracFunctor` at `α ∈ ℝ≥0`, as an element of `End(ℝ → ℝ)`. -/
noncomputable def fracArrow (s : ℝ) (hs : 0 < s) (a : NNReal) : Module.End ℝ (ℝ → ℝ) :=
  (fracFunctor s hs).map (X := SingleObj.star _) (Y := SingleObj.star _) (Multiplicative.ofAdd a)

/-- C8.1: the functor's arrow at `α` is `s^{-α} • id`. -/
theorem cat_fracArrow_apply (s : ℝ) (hs : 0 < s) (a : NNReal) (f : ℝ → ℝ) :
    fracArrow s hs a f = s ^ (-(a : ℝ)) • f := rfl

/-- C8.1: for `α > 0` the functor's arrow at `α` agrees with the Liouville integral `I^α`
on the character line `ℝ · e^{sτ}`. -/
theorem cat_fracFunctor_map_char (s : ℝ) (hs : 0 < s) (a : NNReal) (ha : 0 < a) (c : ℝ) :
    fracArrow s hs a (c • expChar s) = fracInt a (c • expChar s) := by
  rw [cat_fracInt_line (a : ℝ) s c (by exact_mod_cast ha) hs, cat_fracArrow_apply]

/-- C8.1: `I^0 = id` (the identity arrow `0` of `B(ℝ≥0,+)` goes to the identity). -/
theorem cat_fracFunctor_zero (s : ℝ) (hs : 0 < s) : fracArrow s hs 0 = 1 := by
  have := (fracFunctor s hs).map_id (SingleObj.star (Multiplicative NNReal))
  exact this

/-- C8.1: functoriality `I^{α+β} = I^α ∘ I^β` (composition in `B(ℝ≥0,+)` is `+`). -/
theorem cat_fracFunctor_add (s : ℝ) (hs : 0 < s) (a b : NNReal) :
    fracArrow s hs (a + b) = fracArrow s hs a * fracArrow s hs b := by
  show fracEndHom s hs (Multiplicative.ofAdd a * Multiplicative.ofAdd b) = _
  rw [map_mul]; rfl

/-! ### C8.1 (reviewer strengthening): the functor whose arrows ARE the Liouville operators

`fracFunctor` above has arrows `s^{-α} • id` by construction. Below the arrow at `α` is the
actual Liouville operator `I^α` (with the convention `I^0 = id`, the `α → 0⁺` limit; note that
Mathlib's `Γ(0) = 0` makes the raw formula vanish at `α = 0`), restricted to the character line
`ℝ · e^{sτ}`. Functoriality is then a theorem about `I^α`, not a definition. -/

/-- The Liouville operator with the convention `I^0 = id`. -/
noncomputable def liouv (α : ℝ) (f : ℝ → ℝ) : ℝ → ℝ := if α = 0 then f else fracInt α f

/-- The character line `ℝ · e^{sτ}` as a submodule of `ℝ → ℝ`. -/
noncomputable def charLine (s : ℝ) : Submodule ℝ (ℝ → ℝ) := ℝ ∙ expChar s

/-- C8.1: for every `α ≥ 0` (including `0`), `I^α` acts on the whole character line
`ℝ · e^{sτ}` as the scalar `s^{-α}`. -/
theorem cat_liouv_charLine (s : ℝ) (hs : 0 < s) (a : NNReal) {f : ℝ → ℝ}
    (hf : f ∈ charLine s) : liouv a f = s ^ (-(a : ℝ)) • f := by
  obtain ⟨c, rfl⟩ := Submodule.mem_span_singleton.mp hf
  by_cases ha : (a : ℝ) = 0
  · simp [liouv, ha]
  · simp only [liouv, ha, ↓reduceIte]
    exact cat_fracInt_line (a : ℝ) s c (lt_of_le_of_ne a.2 (Ne.symm ha)) hs

/-- `I^α` restricted to the character line, as an `ℝ`-linear endomorphism of the line. -/
noncomputable def liouvLine (s : ℝ) (hs : 0 < s) (a : NNReal) : Module.End ℝ (charLine s) where
  toFun f := ⟨liouv a f, by
    rw [cat_liouv_charLine s hs a f.2]; exact (charLine s).smul_mem _ f.2⟩
  map_add' f g := by
    apply Subtype.ext
    have h1 : liouv a ((f : ℝ → ℝ) + g) = s ^ (-(a : ℝ)) • ((f : ℝ → ℝ) + g) :=
      cat_liouv_charLine s hs a (f + g).2
    show liouv a ((f : ℝ → ℝ) + g) = liouv a f + liouv a g
    rw [h1, cat_liouv_charLine s hs a f.2, cat_liouv_charLine s hs a g.2, smul_add]
  map_smul' c f := by
    apply Subtype.ext
    have h1 : liouv a (c • (f : ℝ → ℝ)) = s ^ (-(a : ℝ)) • (c • (f : ℝ → ℝ)) :=
      cat_liouv_charLine s hs a (c • f).2
    show liouv a (c • (f : ℝ → ℝ)) = c • liouv a f
    rw [h1, cat_liouv_charLine s hs a f.2, smul_comm]

/-- C8.1: the underlying function of `liouvLine` is the Liouville operator itself. -/
theorem cat_liouvLine_apply (s : ℝ) (hs : 0 < s) (a : NNReal) (f : charLine s) :
    ((liouvLine s hs a f : charLine s) : ℝ → ℝ) = liouv a f := rfl

/-- C8.1: `α ↦ I^α` (the genuine Liouville operators on the character line) is a monoid hom
`(ℝ≥0, +) → End(ℝ · e^{sτ})`: `I^0 = id` and `I^{α+β} = I^α ∘ I^β`. -/
noncomputable def liouvHom (s : ℝ) (hs : 0 < s) :
    Multiplicative NNReal →* Module.End ℝ (charLine s) where
  toFun a := liouvLine s hs (Multiplicative.toAdd a : NNReal)
  map_one' := by
    ext f : 1
    apply Subtype.ext
    show liouv ((0 : NNReal) : ℝ) f = f
    simp [liouv]
  map_mul' a b := by
    ext f : 1
    apply Subtype.ext
    show liouv (((Multiplicative.toAdd a : NNReal) + (Multiplicative.toAdd b : NNReal) :
        NNReal) : ℝ) f = liouv ((Multiplicative.toAdd a : NNReal) : ℝ)
          (liouvLine s hs (Multiplicative.toAdd b : NNReal) f)
    rw [cat_liouv_charLine s hs _ f.2,
      cat_liouv_charLine s hs (Multiplicative.toAdd a : NNReal)
        (liouvLine s hs (Multiplicative.toAdd b : NNReal) f).2, cat_liouvLine_apply,
      cat_liouv_charLine s hs _ f.2, smul_smul, ← Real.rpow_add hs, NNReal.coe_add, neg_add]

/-- C8.1: the functor `B(ℝ≥0, +) ⥤ B End(ℝ · e^{sτ})`, `α ↦ I^α` (Liouville operators). -/
noncomputable def liouvFunctor (s : ℝ) (hs : 0 < s) :
    SingleObj (Multiplicative NNReal) ⥤ SingleObj (Module.End ℝ (charLine s)) :=
  SingleObj.mapHom _ _ (liouvHom s hs)

/-- C8.1: the arrow of `liouvFunctor` at `α` is the Liouville operator `I^α`, and on every
element of the character line it is the scalar `s^{-α}`. -/
theorem cat_liouvFunctor_map (s : ℝ) (hs : 0 < s) (a : NNReal) (f : charLine s) :
    (((show Module.End ℝ (charLine s) from
        (liouvFunctor s hs).map (X := SingleObj.star _) (Y := SingleObj.star _)
          (Multiplicative.ofAdd a)) f : charLine s) : ℝ → ℝ) = liouv a f ∧
      liouv a f = s ^ (-(a : ℝ)) • (f : ℝ → ℝ) :=
  ⟨rfl, cat_liouv_charLine s hs a f.2⟩

/-! ## C8.2 The causal order on `ℝ⁴` via the Hermitian slice -/

/-- The closed future cone in `Herm`: Hermitian with `det ≥ 0` and `tr ≥ 0`. -/
def FutureCausal (X : M2) : Prop := Xᴴ = X ∧ 0 ≤ X.det.re ∧ 0 ≤ X.trace.re

/-- C8.2: the future cone `{det ≥ 0, tr ≥ 0}` is exactly the positive semidefinite cone. -/
theorem cat_futureCausal_iff_posSemidef (X : M2) : FutureCausal X ↔ X.PosSemidef := by
  constructor
  · rintro ⟨hH, hd, ht⟩
    have hA : X.IsHermitian := hH
    rw [hA.posSemidef_iff_eigenvalues_nonneg]
    have hdet := hA.det_eq_prod_eigenvalues
    have htr := hA.trace_eq_sum_eigenvalues
    rw [Fin.prod_univ_two] at hdet
    rw [Fin.sum_univ_two] at htr
    rw [hdet] at hd
    rw [htr] at ht
    simp at hd ht
    intro i
    fin_cases i
    · show 0 ≤ hA.eigenvalues 0
      by_contra h
      push Not at h
      nlinarith
    · show 0 ≤ hA.eigenvalues 1
      by_contra h
      push Not at h
      nlinarith
  · intro hP
    refine ⟨hP.1, ?_, ?_⟩
    · simpa using (Complex.le_def.mp hP.det_nonneg).1
    · simpa using (Complex.le_def.mp hP.trace_nonneg).1

/-- C8.2: in Minkowski coordinates the future cone is `t ≥ 0, x² + y² + z² ≤ t²`. -/
theorem cat_futureCausal_herm (t x y z : ℝ) :
    FutureCausal (herm t x y z) ↔ 0 ≤ t ∧ x ^ 2 + y ^ 2 + z ^ 2 ≤ t ^ 2 := by
  unfold FutureCausal
  rw [det_herm, trace_herm, Complex.ofReal_re, Complex.ofReal_re]
  constructor
  · rintro ⟨-, h1, h2⟩; exact ⟨by linarith, by linarith⟩
  · rintro ⟨h1, h2⟩; exact ⟨herm_isHermitian t x y z, by linarith, by linarith⟩

/-- C8.2: the future cone is closed under addition. -/
theorem cat_futureCone_add {X Y : M2} (hX : FutureCausal X) (hY : FutureCausal Y) :
    FutureCausal (X + Y) := by
  rw [cat_futureCausal_iff_posSemidef] at *
  exact hX.add hY

/-- C8.2: the future cone is closed under nonnegative scaling (so it is a convex cone). -/
theorem cat_futureCone_smul {X : M2} (hX : FutureCausal X) {c : ℝ} (hc : 0 ≤ c) :
    FutureCausal ((c : ℂ) • X) := by
  rw [cat_futureCausal_iff_posSemidef] at *
  exact hX.smul (by exact_mod_cast hc)

/-- C8.2: the future cone is salient: `X` and `-X` both future causal forces `X = 0`. -/
theorem cat_futureCone_salient {X : M2} (hX : FutureCausal X) (hX' : FutureCausal (-X)) :
    X = 0 := by
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX.1
  have hneg : -herm t x y z = herm (-t) (-x) (-y) (-z) := by
    rw [herm_eq, herm_eq]
    ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
  rw [hneg, cat_futureCausal_herm] at hX'
  rw [cat_futureCausal_herm] at hX
  have ht : t = 0 := by linarith [hX.1, hX'.1]
  subst ht
  have hx : x = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
  have hy : y = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
  have hz : z = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
  subst hx hy hz
  rw [herm_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp

/-- C8.2: congruence by ANY `G` (in particular by `G ∈ SL(2,ℂ)`) preserves the future cone. -/
theorem cat_futureCausal_congr (G : M2) {X : M2} (hX : FutureCausal X) :
    FutureCausal (G * X * Gᴴ) := by
  rw [cat_futureCausal_iff_posSemidef] at *
  exact hX.mul_mul_conjTranspose_same G

/-- Events of Minkowski space `ℝ⁴` (a type synonym, to carry the causal order). -/
def Event : Type := Fin 4 → ℝ

instance : AddCommGroup Event := inferInstanceAs (AddCommGroup (Fin 4 → ℝ))
instance : Module ℝ Event := inferInstanceAs (Module ℝ (Fin 4 → ℝ))

/-- C8.2 helper: `Event.sub_apply`. -/
theorem Event.sub_apply (p q : Event) (i : Fin 4) : (p - q) i = p i - q i := rfl
/-- C8.2 helper: `Event.add_apply`. -/
theorem Event.add_apply (p q : Event) (i : Fin 4) : (p + q) i = p i + q i := rfl
/-- C8.2 helper: `Event.smul_apply`. -/
theorem Event.smul_apply (c : ℝ) (p : Event) (i : Fin 4) : (c • p) i = c * p i := rfl
/-- C8.2 helper: `Event.zero_apply`. -/
theorem Event.zero_apply (i : Fin 4) : (0 : Event) i = 0 := rfl
/-- C8.2 helper: `Event.ext`. -/
theorem Event.ext {p q : Event} (h : ∀ i, p i = q i) : p = q := funext h

/-- An event as a Hermitian matrix `t + x σx + y σy + z σz`. -/
noncomputable def toHerm (p : Event) : M2 := herm (p 0) (p 1) (p 2) (p 3)

/-- Coordinates of a Hermitian matrix. -/
noncomputable def ofHerm (X : M2) : Event :=
  ![(X 0 0 + X 1 1).re / 2, (X 1 0).re, (X 1 0).im, (X 0 0 - X 1 1).re / 2]

/-- C8.2 helper: `toHerm_isHermitian`. -/
theorem toHerm_isHermitian (p : Event) : (toHerm p)ᴴ = toHerm p := herm_isHermitian _ _ _ _

/-- C8.2 helper: `toHerm_sub`. -/
theorem toHerm_sub (p q : Event) : toHerm (p - q) = toHerm p - toHerm q := by
  simp only [toHerm, Event.sub_apply, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

/-- C8.2 helper: `toHerm_smul`. -/
theorem toHerm_smul (c : ℝ) (p : Event) : toHerm (c • p) = (c : ℂ) • toHerm p := by
  simp only [toHerm, Event.smul_apply, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

/-- C8.2 helper: `toHerm_add`. -/
theorem toHerm_add (p q : Event) : toHerm (p + q) = toHerm p + toHerm q := by
  simp only [toHerm, Event.add_apply, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

/-- C8.2 helper: `toHerm_sub_neg`. -/
theorem toHerm_sub_neg (p q : Event) : toHerm (p - q) = -toHerm (q - p) := by
  rw [toHerm_sub, toHerm_sub]; abel

/-- C8.2 helper: `toHerm_zero`. -/
theorem toHerm_zero : toHerm 0 = 0 := by
  simp only [toHerm, Event.zero_apply, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;> simp

/-- C8.2 helper: `ofHerm_toHerm`. -/
theorem ofHerm_toHerm (p : Event) : ofHerm (toHerm p) = p := by
  apply Event.ext
  intro i
  fin_cases i <;> simp [ofHerm, toHerm, herm_eq]

/-- C8.2 helper: `toHerm_ofHerm`. -/
theorem toHerm_ofHerm (X : M2) (hX : Xᴴ = X) : toHerm (ofHerm X) = X := by
  have h01 : X 0 1 = star (X 1 0) := by
    have := congrFun (congrFun hX 0) 1
    rw [conjTranspose_apply] at this
    exact this.symm
  have h00 : (X 0 0).im = 0 := by
    have := congrFun (congrFun hX 0) 0
    simp [conjTranspose_apply] at this
    have := congrArg Complex.im this
    simp at this; linarith
  have h11 : (X 1 1).im = 0 := by
    have := congrFun (congrFun hX 1) 1
    simp [conjTranspose_apply] at this
    have := congrArg Complex.im this
    simp at this; linarith
  simp only [toHerm, ofHerm, herm_eq]
  ext i j; fin_cases i <;> fin_cases j <;>
    simp <;> apply Complex.ext <;> simp [h01, h00, h11] <;> ring

/-- C8.2: the causal order `p ≤ q ↔ q - p` is future causal (`det ≥ 0`, `tr ≥ 0`). -/
instance : PartialOrder Event where
  le p q := FutureCausal (toHerm (q - p))
  le_refl p := by
    show FutureCausal (toHerm (p - p))
    rw [sub_self, toHerm_zero]
    exact ⟨by simp, by simp, by simp⟩
  le_trans p q r hpq hqr := by
    show FutureCausal (toHerm (r - p))
    have : r - p = (r - q) + (q - p) := by abel
    rw [this, toHerm_add]
    exact cat_futureCone_add hqr hpq
  le_antisymm p q hpq hqp := by
    have h1 : FutureCausal (toHerm (q - p)) := hpq
    have h2 : FutureCausal (-toHerm (q - p)) := by
      rw [← toHerm_sub_neg]; exact hqp
    have h0 := cat_futureCone_salient h1 h2
    have := congrArg ofHerm h0
    rw [ofHerm_toHerm, ← toHerm_zero, ofHerm_toHerm] at this
    exact (sub_eq_zero.mp this).symm

/-- C8.2: unfolding the causal order: `p ≤ q ↔ q - p` is future causal. -/
theorem cat_causal_le_iff (p q : Event) : p ≤ q ↔ FutureCausal (toHerm (q - p)) := Iff.rfl

/-- C8.2: the causal order in coordinates: `Δt ≥ 0` and `|Δx|² ≤ Δt²`. -/
theorem cat_causal_le_coords (p q : Event) :
    p ≤ q ↔ 0 ≤ q 0 - p 0 ∧
      (q 1 - p 1) ^ 2 + (q 2 - p 2) ^ 2 + (q 3 - p 3) ^ 2 ≤ (q 0 - p 0) ^ 2 := by
  rw [cat_causal_le_iff, toHerm, cat_futureCausal_herm]; rfl

/-- C8.2: reflexivity. -/
theorem cat_causal_le_refl (p : Event) : p ≤ p := le_refl p

/-- C8.2: transitivity (the future cone is closed under `+`). -/
theorem cat_causal_le_trans {p q r : Event} (h1 : p ≤ q) (h2 : q ≤ r) : p ≤ r := le_trans h1 h2

/-- C8.2: antisymmetry (the future cone is salient). -/
theorem cat_causal_le_antisymm {p q : Event} (h1 : p ≤ q) (h2 : q ≤ p) : p = q :=
  le_antisymm h1 h2

/-- C8.2: translations preserve and reflect the causal order. -/
theorem cat_causal_translate (a p q : Event) : p + a ≤ q + a ↔ p ≤ q := by
  rw [cat_causal_le_iff, cat_causal_le_iff, add_sub_add_right_eq_sub]

/-- The Lorentz transformation of events induced by `X ↦ G X G†`. -/
noncomputable def lorentzMap (G : SL2) (p : Event) : Event :=
  ofHerm ((G : M2) * toHerm p * (G : M2)ᴴ)

/-- C8.2 helper: `toHerm_lorentzMap`. -/
theorem toHerm_lorentzMap (G : SL2) (p : Event) :
    toHerm (lorentzMap G p) = (G : M2) * toHerm p * (G : M2)ᴴ :=
  toHerm_ofHerm _ (congruence_herm _ _ (toHerm_isHermitian p))

/-- C8.2 helper: `lorentzMap_sub`. -/
theorem lorentzMap_sub (G : SL2) (p q : Event) :
    toHerm (lorentzMap G q - lorentzMap G p) = (G : M2) * toHerm (q - p) * (G : M2)ᴴ := by
  rw [toHerm_sub, toHerm_lorentzMap, toHerm_lorentzMap, toHerm_sub, Matrix.mul_sub,
    Matrix.sub_mul]

/-- C8.2 helper: `lorentzMap_inv`. -/
theorem lorentzMap_inv (G : SL2) (p : Event) : lorentzMap G⁻¹ (lorentzMap G p) = p := by
  have h : ((G⁻¹ : SL2) : M2) * (G : M2) = 1 := by
    simp [Matrix.SpecialLinearGroup.coe_inv, Matrix.adjugate_mul, G.2]
  have h' : (G : M2)ᴴ * ((G⁻¹ : SL2) : M2)ᴴ = 1 := by
    rw [← conjTranspose_mul, h, conjTranspose_one]
  unfold lorentzMap
  rw [toHerm_ofHerm _ (congruence_herm _ _ (toHerm_isHermitian p))]
  have : ((G⁻¹ : SL2) : M2) * ((G : M2) * toHerm p * (G : M2)ᴴ) * ((G⁻¹ : SL2) : M2)ᴴ
      = toHerm p := by
    calc _ = (((G⁻¹ : SL2) : M2) * (G : M2)) * toHerm p * ((G : M2)ᴴ * ((G⁻¹ : SL2) : M2)ᴴ) := by
            simp only [Matrix.mul_assoc]
      _ = toHerm p := by rw [h, h', Matrix.one_mul, Matrix.mul_one]
  rw [this, ofHerm_toHerm]

/-- C8.2: `S`-congruence preserves AND reflects the causal order, for every `G ∈ SL(2,ℂ)`. -/
theorem cat_causal_lorentz_iff (G : SL2) (p q : Event) :
    lorentzMap G p ≤ lorentzMap G q ↔ p ≤ q := by
  constructor
  · intro h
    have h2 : FutureCausal (toHerm (lorentzMap G⁻¹ (lorentzMap G q) -
        lorentzMap G⁻¹ (lorentzMap G p))) := by
      rw [lorentzMap_sub]; exact cat_futureCausal_congr _ h
    rwa [lorentzMap_inv, lorentzMap_inv] at h2
  · intro h
    show FutureCausal _
    rw [lorentzMap_sub]; exact cat_futureCausal_congr _ h

/-- C8.2: positive dilations preserve and reflect the causal order. -/
theorem cat_causal_dilation_iff {c : ℝ} (hc : 0 < c) (p q : Event) :
    c • p ≤ c • q ↔ p ≤ q := by
  rw [cat_causal_le_iff, cat_causal_le_iff, ← smul_sub, toHerm_smul]
  constructor
  · intro h
    have := cat_futureCone_smul h (le_of_lt (inv_pos.mpr hc))
    rwa [smul_smul, ← Complex.ofReal_mul, inv_mul_cancel₀ hc.ne', Complex.ofReal_one,
      one_smul] at this
  · intro h; exact cat_futureCone_smul h hc.le

/-- C8.2: the causal past `J⁻(x) = {y | y ≤ x}` is the slice category `Over x` of the
poset category `(Event, ≤)` (bijection on objects; arrows in both are unique). -/
def causalPastEquivOver (x : Event) : {y : Event // y ≤ x} ≃ Over x where
  toFun y := Over.mk (homOfLE y.2)
  invFun U := ⟨U.left, leOfHom U.hom⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- C8.2: `Over x` is thin, as is the poset `J⁻(x)`: parallel arrows coincide. -/
theorem cat_over_thin (x : Event) {U V : Over x} (f g : U ⟶ V) : f = g := by
  ext; exact Subsingleton.elim _ _

/-- The unit time vector `(1,0,0,0)`. -/
def timeUnit : Event := ![1, 0, 0, 0]
/-- The unit space vector `(0,1,0,0)`. -/
def spaceUnit : Event := ![0, 1, 0, 0]

/-- C8.2: the causal order is not total (spacelike separated events are incomparable). -/
theorem cat_causal_not_total : ¬ ((0 : Event) ≤ spaceUnit ∨ spaceUnit ≤ (0 : Event)) := by
  rw [cat_causal_le_coords, cat_causal_le_coords]
  simp [spaceUnit, Event.zero_apply]

/-! ## C8.3 The spinor kernel `{±1}`; surjectivity onto `SO⁺(1,3)` -/

/-- C8.3 (EXISTING `CalChecks.spinor_kernel`, Structure.lean): if `det G = 1` and
`G X G† = X` for every Hermitian `X`, then `G = ±1`. -/
theorem cat_spinor_kernel (G : M2) (hdet : G.det = 1)
    (h : ∀ t x y z : ℝ, G * herm t x y z * Gᴴ = herm t x y z) : G = 1 ∨ G = -1 :=
  spinor_kernel G hdet h

/-- C8.3 (EXISTING `CalChecks.spinor_kernel_converse`, Structure.lean): `-1` acts trivially. -/
theorem cat_spinor_kernel_converse (X : M2) : (-1 : M2) * X * (-1 : M2)ᴴ = X :=
  spinor_kernel_converse X

/-- C8.3: the kernel of the functor `BS → B Aut(Herm)` (the action hom `S → Perm Herm`)
is exactly `{±1}`. -/
theorem cat_spinor_kernel_ker (G : SL2) :
    G ∈ (MulAction.toPermHom SL2 Herm2).ker ↔ (G : M2) = 1 ∨ (G : M2) = -1 := by
  rw [MonoidHom.mem_ker]
  constructor
  · intro h
    apply spinor_kernel (G : M2) G.2
    intro t x y z
    have := congrArg Herm2.val (Equiv.ext_iff.mp h ⟨herm t x y z, herm_isHermitian t x y z⟩)
    exact this
  · intro h
    ext X : 1
    apply Herm2.ext'
    show (G : M2) * X.val * (G : M2)ᴴ = X.val
    rcases h with h | h <;> rw [h]
    · simp
    · exact spinor_kernel_converse X.val

/-- C8.3 (EXISTING in Physlib, `Lorentz.SL2C.toRestrictedLorentzGroup_surjective`):
`SL(2,ℂ) → SO⁺(1,3)` is surjective. Re-exported, not re-proved. -/
theorem cat_lorentz_surjective : Function.Surjective Lorentz.SL2C.toRestrictedLorentzGroup :=
  Lorentz.SL2C.toRestrictedLorentzGroup_surjective

/-- C8.3 (EXISTING in Physlib, `Lorentz.SL2C.toLorentzGroup_eq_one_iff`): the kernel of
Physlib's `SL(2,ℂ) → O(1,3)` is `{±1}`. -/
theorem cat_lorentz_kernel_physlib (M : SL2) :
    Lorentz.SL2C.toLorentzGroup M = 1 ↔ M.1 = 1 ∨ M.1 = -1 :=
  Lorentz.SL2C.toLorentzGroup_eq_one_iff M

/-- C8.3 (reviewer addition): Physlib's covering map IS the Hermitian congruence `X ↦ G X G†`:
its matrix is the matrix (in the Pauli basis) of the `ℝ`-linear map `toSelfAdjointMap G`,
whose action on a Hermitian `A` is `G A G†`, the same action as `SL2` on `Herm2` here. -/
theorem cat_physlib_map_is_congruence (G : SL2) :
    (Lorentz.SL2C.toLorentzGroup G : Matrix (Fin 1 ⊕ Fin 3) (Fin 1 ⊕ Fin 3) ℝ) =
      LinearMap.toMatrix PauliMatrix.pauliBasis' PauliMatrix.pauliBasis'
        (Lorentz.SL2C.toSelfAdjointMap G) ∧
    ∀ X : Herm2, ((Lorentz.SL2C.toSelfAdjointMap G ⟨X.val, X.herm⟩ :
        selfAdjoint (Matrix (Fin 2) (Fin 2) ℂ)) : M2) = (G • X).val :=
  ⟨rfl, fun _ => rfl⟩

/-- C8.3: the kernel of the action `S → Perm(Herm)` equals the kernel of Physlib's
`S → SO⁺(1,3)` (both are `{±1}`). -/
theorem cat_ker_eq_restricted_ker :
    (MulAction.toPermHom SL2 Herm2).ker = Lorentz.SL2C.toRestrictedLorentzGroup.ker := by
  ext G
  rw [cat_spinor_kernel_ker, MonoidHom.mem_ker, ← cat_lorentz_kernel_physlib]
  constructor
  · intro h; exact Subtype.ext h
  · intro h; exact congrArg Subtype.val h

/-- C8.3: the functor `BS → B Aut(Herm)` factors through `B(S/{±1}) ≅ B SO⁺(1,3)`:
`S ⧸ ker = S ⧸ {±1} ≃* SO⁺(1,3)` (surjectivity from Physlib, now proved, no longer cited). -/
noncomputable def spinorQuotientEquiv :
    SL2 ⧸ (MulAction.toPermHom SL2 Herm2).ker ≃* LorentzGroup.restricted 3 :=
  (QuotientGroup.quotientMulEquivOfEq cat_ker_eq_restricted_ker).trans
    (QuotientGroup.quotientKerEquivOfSurjective _ cat_lorentz_surjective)

/-- C8.3: the iso `S/{±1} ≅ SO⁺(1,3)` sends the class of `G` to Physlib's congruence image. -/
theorem cat_spinorQuotientEquiv_mk (G : SL2) :
    spinorQuotientEquiv (QuotientGroup.mk G) = Lorentz.SL2C.toRestrictedLorentzGroup G := rfl

/-! ## C8.4 Zeeman (cited); the easy inclusion `Poincaré ⋊ dilations ⊆ Aut(M, ≤)` -/

/-- C8.4 (easy half): translations are order automorphisms of `(Event, ≤)`. -/
def translateIso (a : Event) : Event ≃o Event where
  toEquiv := Equiv.addRight a
  map_rel_iff' := cat_causal_translate a _ _

/-- C8.4 (easy half): every `G ∈ SL(2,ℂ)` gives an order automorphism of `(Event, ≤)`. -/
noncomputable def lorentzIso (G : SL2) : Event ≃o Event where
  toFun := lorentzMap G
  invFun := lorentzMap G⁻¹
  left_inv := lorentzMap_inv G
  right_inv p := by simpa using lorentzMap_inv G⁻¹ p
  map_rel_iff' := cat_causal_lorentz_iff G _ _

/-- C8.4 (easy half): positive dilations are order automorphisms of `(Event, ≤)`. -/
noncomputable def dilationIso {c : ℝ} (hc : 0 < c) : Event ≃o Event where
  toFun p := c • p
  invFun p := c⁻¹ • p
  left_inv p := by simp [smul_smul, inv_mul_cancel₀ hc.ne']
  right_inv p := by simp [smul_smul, mul_inv_cancel₀ hc.ne']
  map_rel_iff' := cat_causal_dilation_iff hc _ _

/-- Time reversal `(t, x) ↦ (-t, x)`. -/
def timeRev (p : Event) : Event := ![-p 0, p 1, p 2, p 3]

/-- C8.4: time reversal (an isometry of the Minkowski form) is NOT causal: `Aut(M, ≤)`
contains only orthochronous maps. -/
theorem cat_time_reversal_not_monotone : ¬ Monotone timeRev := by
  intro h
  have h1 : (0 : Event) ≤ timeUnit := by
    rw [cat_causal_le_coords]; simp [timeUnit, Event.zero_apply]
  have := h h1
  rw [cat_causal_le_coords] at this
  simp [timeRev, timeUnit, Event.zero_apply] at this
  linarith

#print axioms cat_frac_integral_exp
#print axioms cat_fracInt_char
#print axioms cat_fracInt_line
#print axioms cat_fracInt_semigroup_char
#print axioms cat_charHomC_apply
#print axioms cat_fracArrow_apply
#print axioms cat_fracFunctor_map_char
#print axioms cat_fracFunctor_zero
#print axioms cat_fracFunctor_add
#print axioms cat_liouv_charLine
#print axioms cat_liouvLine_apply
#print axioms liouvHom
#print axioms liouvFunctor
#print axioms cat_liouvFunctor_map
#print axioms cat_futureCausal_iff_posSemidef
#print axioms cat_futureCausal_herm
#print axioms cat_futureCone_add
#print axioms cat_futureCone_smul
#print axioms cat_futureCone_salient
#print axioms cat_futureCausal_congr
#print axioms cat_causal_le_iff
#print axioms cat_causal_le_coords
#print axioms cat_causal_le_refl
#print axioms cat_causal_le_trans
#print axioms cat_causal_le_antisymm
#print axioms cat_causal_translate
#print axioms cat_causal_lorentz_iff
#print axioms cat_causal_dilation_iff
#print axioms causalPastEquivOver
#print axioms cat_over_thin
#print axioms cat_causal_not_total
#print axioms cat_spinor_kernel
#print axioms cat_spinor_kernel_converse
#print axioms cat_spinor_kernel_ker
#print axioms cat_lorentz_surjective
#print axioms cat_lorentz_kernel_physlib
#print axioms cat_physlib_map_is_congruence
#print axioms cat_ker_eq_restricted_ker
#print axioms spinorQuotientEquiv
#print axioms cat_spinorQuotientEquiv_mk
#print axioms translateIso
#print axioms lorentzIso
#print axioms dilationIso
#print axioms cat_time_reversal_not_monotone

end CalChecks.Category
