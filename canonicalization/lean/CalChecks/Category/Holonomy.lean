/-
Category edition, module M6: Gauge, holonomy as a functor.

* C6.1 A quiver with phases `A : edges → ℝ` has a holonomy functor
  `hol A : Paths Q ⥤ SingleObj Circle` (unit complex numbers), `γ ↦ exp(i ∑_γ A)`;
  it is the unique functor extending `e ↦ exp(i A e)`.
* C6.2 A gauge change `A' e = A e + θ (tgt e) - θ (src e)` gives a natural isomorphism
  `hol A ≅ hol A'` with components `exp(iθ)`; conversely every natural isomorphism
  `hol A ≅ hol A'` is a gauge change (modulo `2π`).
* C6.3 On loops `hol A = hol A'`: in an abelian target conjugation acts trivially, so any
  natural isomorphism into `SingleObj` of a commutative group fixes every loop.
* C6.4 The flux tube: the character `χ_Φ : ℤ → U(1)`, `m ↦ exp(i m Φ)`, is a group hom (and a
  functor `Bℤ ⥤ BU(1)`); the flux-tube holonomy of any closed `C¹` loop off the axis is
  `χ_Φ(w)` with `w` its winding number.
* C6.5 Dilations: `c (λ J) = |λ|² c J`; `tr` has degree 1, `det` degree 2, the ratio
  `C = 4 det / tr²` degree 0; the AB readouts `born_flux`, `lorentz_flux`, `conc_flux_blind`.
-/
import Mathlib
import CalChecks.AharonovBohm

open CategoryTheory Complex
open scoped Matrix

namespace CalChecks.Category

open CalChecks

/-! ## C6.1 Holonomy of a quiver with phases is a functor -/

/-- A morphism of `SingleObj M`, read as an element of `M`. -/
def homVal {M : Type*} [Monoid M] {x y : SingleObj M} (f : x ⟶ y) : M := f

/-- C6.1 helper: composition in `SingleObj M` is multiplication (in reverse order), read in `M`. -/
theorem homVal_comp {M : Type*} [Monoid M] {x y z : SingleObj M} (f : x ⟶ y) (g : y ⟶ z) :
    homVal (f ≫ g) = homVal g * homVal f := rfl

section Quiver

universe u v

variable {V : Type u} [Quiver.{v + 1} V]

/-- The total phase `∑_{e ∈ γ} A e` along a path. -/
def pathSum (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) : ∀ {a b : V}, Quiver.Path a b → ℝ
  | _, _, Quiver.Path.nil => 0
  | _, _, Quiver.Path.cons p e => pathSum A p + A e

/-- C6.1 helper: the empty path has total phase `0`. -/
@[simp] theorem pathSum_nil (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (a : V) :
    pathSum A (Quiver.Path.nil : Quiver.Path a a) = 0 := by simp [pathSum]

/-- C6.1 helper: appending an edge adds its phase. -/
@[simp] theorem pathSum_cons (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) {a b c : V}
    (p : Quiver.Path a b) (e : b ⟶ c) : pathSum A (p.cons e) = pathSum A p + A e := by
  simp [pathSum]

/-- C6.1 helper: the total phase is additive under concatenation of paths. -/
theorem pathSum_comp (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) {a b c : V}
    (p : Quiver.Path a b) (q : Quiver.Path b c) :
    pathSum A (p.comp q) = pathSum A p + pathSum A q := by
  induction q with
  | nil => simp
  | cons q e ih => rw [Quiver.Path.comp_cons, pathSum_cons, pathSum_cons, ih, add_assoc]

/-- The prefunctor `e ↦ exp(i A e)` into the one-object category of `U(1)`. -/
noncomputable def holPre (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) : V ⥤q SingleObj Circle where
  obj _ := SingleObj.star Circle
  map e := Circle.exp (A e)

/-- C6.1 The holonomy functor `hol A : Paths Q ⥤ BU(1)`. -/
noncomputable def hol (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) : Paths V ⥤ SingleObj Circle :=
  Paths.lift (holPre A)

/-- C6.1 The holonomy of a path `γ` is `exp(i ∑_γ A)`. -/
theorem hol_map (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) {a b : V} (p : Quiver.Path a b) :
    homVal ((hol A).map (X := (a : Paths V)) (Y := (b : Paths V)) p)
      = Circle.exp (pathSum A p) := by
  induction p with
  | nil => rw [pathSum_nil, Circle.exp_zero]; rfl
  | cons p e ih =>
    rw [pathSum_cons, Circle.exp_add, ← ih]
    simp only [hol, Paths.lift_cons]
    exact mul_comm _ _

/-- C6.1 Functoriality, explicitly: holonomy sends concatenation of paths to the product of
phases and the empty path to `1`. -/
theorem cat_hol_functor (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) :
    (∀ {a b c : V} (p : Quiver.Path a b) (q : Quiver.Path b c),
      Circle.exp (pathSum A (p.comp q)) = Circle.exp (pathSum A p) * Circle.exp (pathSum A q)) ∧
    (∀ a : V, Circle.exp (pathSum A (Quiver.Path.nil : Quiver.Path a a)) = 1) := by
  refine ⟨fun p q => ?_, fun a => ?_⟩
  · rw [pathSum_comp, Circle.exp_add]
  · simp

/-- C6.1 On a single edge the holonomy is `exp(i A e)`. -/
theorem hol_edge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) {a b : V} (e : a ⟶ b) :
    homVal ((hol A).map (X := (a : Paths V)) (Y := (b : Paths V)) e.toPath)
      = Circle.exp (A e) := by
  unfold hol; rw [Paths.lift_toPath]; rfl

/-- C6.1 Universal property: `hol A` is the unique functor `Paths Q ⥤ BU(1)` sending each edge
`e` to `exp(i A e)`. -/
theorem cat_hol_unique (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (F : Paths V ⥤ SingleObj Circle)
    (hF : Paths.of V ⋙q F.toPrefunctor = holPre A) : F = hol A :=
  Paths.lift_unique _ F hF

/-! ## C6.2 Gauge change is a natural isomorphism -/

/-- The gauge-transformed phases `A' e = A e + θ (tgt e) - θ (src e)`. -/
def gauge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (θ : V → ℝ) : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ :=
  fun a b e => A e + θ b - θ a

/-- C6.2 helper: the total phase changes by the endpoint difference (telescoping). -/
theorem pathSum_gauge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (θ : V → ℝ) {a b : V}
    (p : Quiver.Path a b) : pathSum (gauge A θ) p = pathSum A p + θ b - θ a := by
  induction p with
  | nil => simp
  | cons p e ih => simp only [pathSum_cons, ih, gauge]; ring

/-- The component `exp(iθ x)`, an isomorphism in `BU(1)`. -/
noncomputable def phaseIso (t : ℝ) : SingleObj.star Circle ≅ SingleObj.star Circle where
  hom := Circle.exp t
  inv := Circle.exp (-t)
  hom_inv_id := by
    rw [SingleObj.comp_as_mul, ← Circle.exp_add, neg_add_cancel, Circle.exp_zero]; rfl
  inv_hom_id := by
    rw [SingleObj.comp_as_mul, ← Circle.exp_add, add_neg_cancel, Circle.exp_zero]; rfl

/-- C6.2 The gauge natural isomorphism `hol A ≅ hol (A + dθ)` with components `exp(iθ)`. -/
noncomputable def gaugeIso (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (θ : V → ℝ) :
    hol A ≅ hol (gauge A θ) :=
  NatIso.ofComponents (fun x => phaseIso (θ x)) (by
    rintro (a : V) (b : V) (p : Quiver.Path a b)
    show Circle.exp (θ b) * homVal ((hol A).map p)
      = homVal ((hol (gauge A θ)).map p) * Circle.exp (θ a)
    rw [hol_map, hol_map, pathSum_gauge, ← Circle.exp_add, ← Circle.exp_add]
    congr 1; ring)

/-- C6.2 The components of the gauge natural isomorphism are `exp(iθ x)`. -/
theorem cat_gaugeIso_app (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (θ : V → ℝ) (x : V) :
    homVal ((gaugeIso A θ).hom.app (x : Paths V)) = Circle.exp (θ x) := rfl

/-- C6.2 Converse: every natural isomorphism `hol A ≅ hol A'` is a gauge change, i.e. there is
`θ` with `exp(i A' e) = exp(i (A e + θ (tgt e) - θ (src e)))` on every edge. Together with
`gaugeIso`: `hol A ≅ hol A'` iff `A'` is a gauge transform of `A` modulo `2π`. -/
theorem cat_hol_iso_iff (A A' : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) :
    Nonempty (hol A ≅ hol A') ↔
      ∃ θ : V → ℝ, ∀ (a b : V) (e : a ⟶ b), Circle.exp (A' e) = Circle.exp (gauge A θ e) := by
  constructor
  · rintro ⟨η⟩
    refine ⟨fun x => Complex.arg (homVal (M := Circle) (η.hom.app (x : Paths V)) : ℂ), fun a b e => ?_⟩
    have hn := congrArg (homVal (M := Circle)) (η.hom.naturality (X := (a : Paths V)) (Y := (b : Paths V)) e.toPath)
    rw [homVal_comp, homVal_comp, hol_edge, hol_edge] at hn
    simp only [gauge, sub_eq_add_neg, Circle.exp_add, Circle.exp_neg, Circle.exp_arg]
    rw [eq_mul_inv_iff_mul_eq, mul_comm (Circle.exp (A e))]
    exact hn.symm
  · rintro ⟨θ, hθ⟩
    refine ⟨gaugeIso A θ ≪≫ eqToIso ?_⟩
    have : holPre (gauge A θ) = holPre A' := by
      fapply Prefunctor.ext
      · intro _; rfl
      · intro a b e; exact (hθ a b e).symm
    unfold hol; rw [this]

/-! ## C6.3 Loops: holonomy is gauge invariant (a class function) -/

/-- C6.3 In `SingleObj` of a commutative group, a natural isomorphism fixes every loop:
conjugation acts trivially, so naturally isomorphic functors agree on endomorphisms. -/
theorem cat_loop_invariant {C : Type*} [Category C] {M : Type*} [CommGroup M]
    {F G : C ⥤ SingleObj M} (η : F ≅ G) {X : C} (f : X ⟶ X) : F.map f = G.map f := by
  have hn := congrArg (homVal (M := M)) (η.hom.naturality f)
  have hn' : homVal (M := M) (η.hom.app X) * homVal (M := M) (F.map f)
      = homVal (M := M) (η.hom.app X) * homVal (M := M) (G.map f) :=
    hn.trans (mul_comm (homVal (M := M) (G.map f)) (homVal (M := M) (η.hom.app X)))
  change homVal (M := M) (F.map f) = homVal (M := M) (G.map f)
  exact mul_left_cancel hn'

/-- C6.3 The holonomy of a loop is the same in every gauge: `hol A γ = hol (A + dθ) γ`. -/
theorem cat_hol_loop_gauge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (θ : V → ℝ) {a : V}
    (p : Quiver.Path a a) :
    homVal ((hol A).map (X := (a : Paths V)) (Y := (a : Paths V)) p)
      = homVal ((hol (gauge A θ)).map (X := (a : Paths V)) (Y := (a : Paths V)) p) :=
  congrArg (homVal (M := Circle)) <|
  cat_loop_invariant (gaugeIso A θ) (X := (a : Paths V)) p

/-- C6.3 Explicitly: the total phase around a loop is gauge invariant (not only mod `2π`). -/
theorem cat_pathSum_loop_gauge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) (θ : V → ℝ) {a : V}
    (p : Quiver.Path a a) : pathSum (gauge A θ) p = pathSum A p := by
  rw [pathSum_gauge]; ring

/-- C6.3 Class function: conjugation in `U(1)` is trivial. -/
theorem cat_U1_conj_trivial (g h : Circle) : g * h * g⁻¹ = h := by
  rw [mul_comm g h, mul_assoc, mul_inv_cancel, mul_one]

end Quiver

/-! ## C6.4 Flux tube: the character `χ_Φ : ℤ → U(1)` and the factorization -/

/-- The character `χ_Φ(m) = exp(i m Φ)`, as a group hom `ℤ → U(1)` (`ℤ` written
multiplicatively). -/
noncomputable def chi (Φ : ℝ) : Multiplicative ℤ →* Circle :=
  zpowersHom Circle (Circle.exp Φ)

/-- C6.4 `χ_Φ(m) = exp(i m Φ)`. -/
theorem chi_apply (Φ : ℝ) (m : ℤ) :
    chi Φ (Multiplicative.ofAdd m) = Circle.exp (m * Φ) := by
  simp [chi, Circle.exp_intCast_mul]

/-- C6.4 `χ_Φ` is a group hom: `χ(m + n) = χ(m) χ(n)`, `χ(0) = 1`, `χ(-m) = χ(m)⁻¹`. -/
theorem cat_chi_hom (Φ : ℝ) (m n : ℤ) :
    Circle.exp ((m + n : ℤ) * Φ) = Circle.exp (m * Φ) * Circle.exp (n * Φ) ∧
    Circle.exp ((0 : ℤ) * Φ) = 1 ∧
    Circle.exp ((-m : ℤ) * Φ) = (Circle.exp (m * Φ))⁻¹ := by
  refine ⟨?_, ?_, ?_⟩
  · rw [← chi_apply, ← chi_apply, ← chi_apply, ofAdd_add, map_mul]
  · simp
  · rw [← chi_apply, ← chi_apply, ofAdd_neg, map_inv]

/-- C6.4 The character as a functor `Bℤ ⥤ BU(1)`. -/
noncomputable def chiFunctor (Φ : ℝ) : SingleObj (Multiplicative ℤ) ⥤ SingleObj Circle :=
  SingleObj.mapHom _ _ (chi Φ)

/-- C6.4 The character is periodic in the flux, period `2π`. -/
theorem cat_chi_periodic (Φ : ℝ) (n : ℤ) : chi (Φ + 2 * Real.pi * n) = chi Φ := by
  ext1
  rw [chi_apply, chi_apply]
  push_cast
  rw [one_mul, one_mul, Circle.exp_add, Circle.exp_two_pi_mul_int, mul_one]

/-- C6.4 (EXISTING `CalChecks.AB.flux_invisible_iff`) The holonomy `e^{iΦ}` is trivial exactly
on `2πℤ`. -/
theorem cat_flux_invisible_iff (Φ : ℝ) :
    Complex.exp (Φ * I) = 1 ↔ ∃ n : ℤ, Φ = n * (2 * Real.pi) :=
  CalChecks.AB.flux_invisible_iff Φ

/-- The winding number of a closed loop off the axis: `(1/2π) Im ∮ dz/z`, rounded. -/
noncomputable def winding (γ γ' : ℝ → ℂ) : ℤ :=
  round ((∫ t in (0 : ℝ)..1, γ' t / γ t).im / (2 * Real.pi))

/-- C6.4 For every closed `C¹` loop off the axis, `∮ dz/z = 2πi w(γ)`
(from EXISTING `CalChecks.AB.loop_integral_quantized`). -/
theorem winding_spec (γ γ' : ℝ → ℂ) (hγ : ∀ t, HasDerivAt γ (γ' t) t)
    (hc : Continuous γ') (h0 : ∀ t, γ t ≠ 0) (hclosed : γ 1 = γ 0) :
    ∫ t in (0 : ℝ)..1, γ' t / γ t = winding γ γ' * (2 * Real.pi * I) := by
  obtain ⟨m, hm⟩ := CalChecks.AB.loop_integral_quantized γ γ' hγ hc h0 hclosed
  have hpi := Real.pi_ne_zero
  have hw : winding γ γ' = m := by
    unfold winding
    rw [hm]
    have : ((m : ℂ) * (2 * Real.pi * I)).im / (2 * Real.pi) = (m : ℝ) := by
      simp
    rw [this, round_intCast]
  rw [hm, hw]

/-- C6.4 Factorization: the flux-tube holonomy `exp(i ∮ A)`, `A = (Φ/2π) Im(dz/z)`, of any
closed `C¹` loop off the axis is `χ_Φ(w(γ))`: `hol = χ_Φ ∘ w`. -/
theorem cat_flux_hol_factors (Φ : ℝ) (γ γ' : ℝ → ℂ) (hγ : ∀ t, HasDerivAt γ (γ' t) t)
    (hc : Continuous γ') (h0 : ∀ t, γ t ≠ 0) (hclosed : γ 1 = γ 0) :
    Circle.exp (Φ / (2 * Real.pi) * (∫ t in (0 : ℝ)..1, γ' t / γ t).im)
      = chi Φ (Multiplicative.ofAdd (winding γ γ')) := by
  rw [winding_spec γ γ' hγ hc h0 hclosed, chi_apply]
  have hpi := Real.pi_ne_zero
  congr 1
  simp
  field_simp

/-- C6.4 The winding number of the `m`-turn unit circle `t ↦ exp(2πi m t)` is `m`; so `w` is
onto `ℤ` and the flux-tube holonomy on these loops is exactly `χ_Φ(m) = exp(i m Φ)`: the
holonomy is determined by, and determines on loops, the character. -/
theorem cat_winding_circle (m : ℤ) :
    winding (fun t => Complex.exp (2 * Real.pi * I * m * t))
      (fun t => 2 * Real.pi * I * m * Complex.exp (2 * Real.pi * I * m * t)) = m := by
  have hpi := Real.pi_ne_zero
  have h : (∫ t in (0 : ℝ)..1, 2 * Real.pi * I * m * Complex.exp (2 * Real.pi * I * m * t)
      / Complex.exp (2 * Real.pi * I * m * t)) = 2 * Real.pi * I * m := by
    simp
  unfold winding
  rw [h]
  have : ((2 * Real.pi * I * m : ℂ)).im / (2 * Real.pi) = (m : ℝ) := by
    simp
  rw [this, round_intCast]

/-- C6.4 On the `m`-turn circle the flux-tube holonomy is `χ_Φ(m)`. -/
theorem cat_flux_hol_circle (Φ : ℝ) (m : ℤ) :
    Circle.exp (Φ / (2 * Real.pi) *
      (∫ t in (0 : ℝ)..1, 2 * Real.pi * I * m * Complex.exp (2 * Real.pi * I * m * t)
        / Complex.exp (2 * Real.pi * I * m * t)).im)
      = chi Φ (Multiplicative.ofAdd m) := by
  have hd : ∀ t : ℝ, HasDerivAt (fun t : ℝ => Complex.exp (2 * Real.pi * I * m * t))
      (2 * Real.pi * I * m * Complex.exp (2 * Real.pi * I * m * t)) t := by
    intro t
    have := ((hasDerivAt_id (t : ℂ)).const_mul (2 * Real.pi * I * m)).cexp.comp_ofReal
    simpa [mul_comm] using this
  have hcl : Complex.exp (2 * Real.pi * I * m * ((1 : ℝ) : ℂ))
      = Complex.exp (2 * Real.pi * I * m * ((0 : ℝ) : ℂ)) := by
    rw [Complex.ofReal_one, mul_one, Complex.ofReal_zero, mul_zero, Complex.exp_zero,
      show 2 * (Real.pi : ℂ) * I * m = (m : ℂ) * (2 * Real.pi * I) by ring]
    exact Complex.exp_int_mul_two_pi_mul_I m
  rw [cat_flux_hol_factors Φ _ _ hd (by fun_prop) (fun t => Complex.exp_ne_zero _) hcl,
    cat_winding_circle]

/-- C6.4 (EXISTING `CalChecks.AB.flux_winding`) `m` turns of the circle integrate to `m Φ`. -/
theorem cat_flux_winding (Φ : ℝ) (m : ℤ) :
    ∫ _t in (0 : ℝ)..(2 * Real.pi * m), Φ / (2 * Real.pi) = m * Φ :=
  CalChecks.AB.flux_winding Φ m

/-! ## C6.5 Dilations and degrees -/

/-- C6.5 The closure scales by `|λ|²`: `c(λJ) = |λ|² c(J)`. -/
theorem cat_closure_dilation (l : ℂ) (J : M2) :
    (l • J) * (l • J)ᴴ = ((normSq l : ℝ) : ℂ) • (J * Jᴴ) := by
  have h2 : l * star l = ((normSq l : ℝ) : ℂ) := Complex.mul_conj l
  rw [Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, h2]

/-- C6.5 `tr` is homogeneous of degree 1. -/
theorem cat_trace_degree (t : ℂ) (X : M2) : (t • X).trace = t * X.trace := by
  rw [Matrix.trace_smul, smul_eq_mul]

/-- C6.5 `det` is homogeneous of degree 2. -/
theorem cat_det_degree (t : ℂ) (X : M2) : (t • X).det = t ^ 2 * X.det := by
  rw [Matrix.det_smul]; simp

/-- The concurrence ratio `C = 4 det / tr²`. -/
noncomputable def concRatio (X : M2) : ℂ := 4 * X.det / X.trace ^ 2

/-- C6.5 `C` is homogeneous of degree 0: it is invariant under every nonzero dilation, so it
factors through the projectivization. -/
theorem cat_conc_degree (t : ℂ) (ht : t ≠ 0) (X : M2) : concRatio (t • X) = concRatio X := by
  unfold concRatio
  rw [cat_det_degree, cat_trace_degree]
  by_cases h : X.trace = 0
  · simp [h]
  · field_simp

/-- C6.5 A nonzero dilation of the carrier does not move `C ∘ c`. -/
theorem cat_conc_closure_dilation (l : ℂ) (hl : l ≠ 0) (J : M2) :
    concRatio ((l • J) * (l • J)ᴴ) = concRatio (J * Jᴴ) := by
  rw [cat_closure_dilation]
  exact cat_conc_degree _ (by exact_mod_cast (Complex.normSq_pos.mpr hl).ne') _

/-- C6.5 (EXISTING `CalChecks.AB.closure_equal_carriers`) The flux acts on `c` by `|1 + w|²`. -/
theorem cat_closure_equal_carriers (J : M2) (w : ℂ) :
    (J + w • J) * (J + w • J)ᴴ = ((normSq (1 + w) : ℝ) : ℂ) • (J * Jᴴ) :=
  CalChecks.AB.closure_equal_carriers J w

/-- C6.5 (EXISTING `CalChecks.AB.born_flux`) Born: `tr c ↦ 4 cos²(Φ/2) tr c`. -/
theorem cat_born_flux (J : M2) (Φ : ℝ) :
    ((J + Complex.exp (Φ * I) • J) * (J + Complex.exp (Φ * I) • J)ᴴ).trace
      = ((4 * Real.cos (Φ / 2) ^ 2 : ℝ) : ℂ) * (J * Jᴴ).trace :=
  CalChecks.AB.born_flux J Φ

/-- C6.5 (EXISTING `CalChecks.AB.lorentz_flux`) Lorentz: `det c ↦ 16 cos⁴(Φ/2) det c`. -/
theorem cat_lorentz_flux (J : M2) (Φ : ℝ) :
    ((J + Complex.exp (Φ * I) • J) * (J + Complex.exp (Φ * I) • J)ᴴ).det
      = ((4 * Real.cos (Φ / 2) ^ 2 : ℝ) : ℂ) ^ 2 * (J * Jᴴ).det :=
  CalChecks.AB.lorentz_flux J Φ

/-- C6.5 (EXISTING `CalChecks.AB.conc_flux_blind`) The ratio `C` does not see the flux. -/
theorem cat_conc_flux_blind (J : M2) (w : ℂ) :
    4 * ((J + w • J) * (J + w • J)ᴴ).det * (J * Jᴴ).trace ^ 2
      = 4 * (J * Jᴴ).det * ((J + w • J) * (J + w • J)ᴴ).trace ^ 2 :=
  CalChecks.AB.conc_flux_blind J w

/-- C6.5 `C ∘ c` does not move under the flux: for `1 + w ≠ 0`,
`C(c(J + wJ)) = C(c J)` (the flux acts on `c` by the dilation `|1 + w|²`, and `C` has degree 0). -/
theorem cat_conc_flux_invariant (J : M2) (w : ℂ) (hw : 1 + w ≠ 0) :
    concRatio ((J + w • J) * (J + w • J)ᴴ) = concRatio (J * Jᴴ) := by
  rw [cat_closure_equal_carriers]
  exact cat_conc_degree _ (by exact_mod_cast (Complex.normSq_pos.mpr hw).ne') _

/-- C6.5 The hypothesis `1 + w ≠ 0` is needed: at `w = -1` (i.e. `Φ = π`) the closure is `0` and
`C = 0`, while `C(c J) = 1` for `J = 1`. -/
theorem cat_conc_flux_pi_counterexample :
    concRatio (((1 : M2) + (-1 : ℂ) • (1 : M2)) * ((1 : M2) + (-1 : ℂ) • (1 : M2))ᴴ)
      ≠ concRatio ((1 : M2) * (1 : M2)ᴴ) := by
  unfold concRatio
  simp
  norm_num

/-- C6.5 At `Φ = π` equal carriers cancel. -/
theorem cat_flux_pi_cancel (J : M2) : J + Complex.exp (Real.pi * I) • J = 0 := by
  rw [Complex.exp_pi_mul_I, neg_one_smul, add_neg_cancel]

end CalChecks.Category

#print axioms CalChecks.Category.hol_map
#print axioms CalChecks.Category.cat_hol_functor
#print axioms CalChecks.Category.cat_hol_unique
#print axioms CalChecks.Category.gaugeIso
#print axioms CalChecks.Category.cat_gaugeIso_app
#print axioms CalChecks.Category.cat_hol_iso_iff
#print axioms CalChecks.Category.cat_loop_invariant
#print axioms CalChecks.Category.cat_hol_loop_gauge
#print axioms CalChecks.Category.cat_pathSum_loop_gauge
#print axioms CalChecks.Category.cat_chi_hom
#print axioms CalChecks.Category.cat_chi_periodic
#print axioms CalChecks.Category.winding_spec
#print axioms CalChecks.Category.cat_flux_hol_factors
#print axioms CalChecks.Category.cat_closure_dilation
#print axioms CalChecks.Category.cat_trace_degree
#print axioms CalChecks.Category.cat_det_degree
#print axioms CalChecks.Category.cat_conc_degree
#print axioms CalChecks.Category.cat_conc_closure_dilation
#print axioms CalChecks.Category.cat_born_flux
#print axioms CalChecks.Category.cat_lorentz_flux
#print axioms CalChecks.Category.cat_conc_flux_blind
#print axioms CalChecks.Category.hol_edge
#print axioms CalChecks.Category.cat_U1_conj_trivial
#print axioms CalChecks.Category.chi_apply
#print axioms CalChecks.Category.cat_flux_invisible_iff
#print axioms CalChecks.Category.cat_flux_winding
#print axioms CalChecks.Category.cat_closure_equal_carriers
#print axioms CalChecks.Category.cat_flux_pi_cancel
#print axioms CalChecks.Category.cat_winding_circle
#print axioms CalChecks.Category.cat_flux_hol_circle
#print axioms CalChecks.Category.cat_conc_flux_invariant
#print axioms CalChecks.Category.cat_conc_flux_pi_counterexample
