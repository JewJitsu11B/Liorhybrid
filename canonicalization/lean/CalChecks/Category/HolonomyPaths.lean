/-
Category edition, gap G3: holonomy on path categories, path groupoids and continuous paths.

* G3.1 Flatness.
  - `cat_factors_thin_iff`: a functor factors through a thin category iff it is constant on
    parallel morphisms (the thin quotient is `Quotient` by the total relation).
  - `cat_hol_thin_imp_loops`: if `hol A : Paths V ⥤ BU(1)` factors through a thin category then
    every closed path has holonomy `1`.
  - `cat_hol_loops_not_imp_thin`: the CONVERSE IS FALSE on the directed path category `Paths V`:
    a quiver with two parallel edges and no non-trivial closed paths (counterexample).
  - Corrected statement, on the path groupoid: `holGpd A : FreeGroupoid V ⥤ BU(1)` always exists
    and extends `hol A` (`cat_hol_factors_freeGroupoid`, `cat_holGpd_inv_edge`, uniqueness
    `cat_holGpd_unique`); `holGpd A` factors through a thin category iff every loop of the free
    groupoid has holonomy `1` (`cat_holGpd_thin_iff_loops`); groupoid-flatness implies that
    `hol A` factors through a thin category (`cat_hol_thin_of_gpd_flat`).
* G3.2 Continuous paths. `lineInt A γ a b = ∫_a^b A(γ t)(γ' t) dt` for a continuous 1-form
  `A : E → (E →L[ℝ] ℝ)` on a real normed space `E` (in particular `ℝⁿ`):
  additivity (`cat_lineInt_add`, `cat_lineInt_concat`), reparametrisation invariance
  (`cat_lineInt_reparam`, which needs no monotonicity; orientation reversal
  `cat_lineInt_reparam_reverse`), multiplicativity of the holonomy (`cat_holC_concat`),
  gauge change `A + dθ` (`cat_lineInt_gauge`, `cat_holC_loop_gauge`).
  The `_on` variants (`cat_lineInt_add_on`, `cat_lineInt_concat_on`, `cat_holC_concat_on`,
  `cat_lineInt_gauge_on`, `cat_lineInt_reparam_on`, `cat_holC_reparam_on`) assume only that the
  paths are `C¹` on their parameter interval `[a,b]` (`ContDiffOn ℝ 1 γ (Icc a b)`), exactly as
  in the paper; reparametrisation there is by a strictly increasing `C¹` map `[a',b'] → [a,b]`.
-/
import Mathlib
import CalChecks.Category.Holonomy

open CategoryTheory

namespace CalChecks.Category

/-! ## G3.1 Factoring through a thin category -/

section Thin

universe u₁ v₁ u₂ v₂

/-- The total hom-relation: any two parallel morphisms are related. -/
def totalRel (C : Type u₁) [Category.{v₁} C] : HomRel C := fun _ _ _ _ => True

/-- G3.1 helper: the quotient by the total relation is thin. -/
instance totalRel_thin (C : Type u₁) [Category.{v₁} C]
    (x y : CategoryTheory.Quotient (totalRel C)) : Subsingleton (x ⟶ y) := by
  constructor
  rcases x with ⟨x⟩; rcases y with ⟨y⟩
  rintro ⟨f⟩ ⟨g⟩
  exact CategoryTheory.Quotient.sound (totalRel C) (f₁ := f) (f₂ := g) trivial

/-- G3.1 A functor `F : C ⥤ D` factors through some thin category (`F = P ⋙ G` with all hom
sets of the middle category subsingletons) iff `F` is constant on parallel morphisms. -/
theorem cat_factors_thin_iff {C : Type u₁} [Category.{v₁} C] {D : Type u₂} [Category.{v₂} D]
    (F : C ⥤ D) :
    (∃ (T : Type u₁) (_ : Category.{v₁} T) (_ : ∀ x y : T, Subsingleton (x ⟶ y))
        (P : C ⥤ T) (G : T ⥤ D), P ⋙ G = F) ↔
      ∀ (x y : C) (f g : x ⟶ y), F.map f = F.map g := by
  constructor
  · rintro ⟨T, _, hT, P, G, rfl⟩ x y f g
    simp only [Functor.comp_map]
    rw [Subsingleton.elim (P.map f) (P.map g)]
  · intro h
    exact ⟨CategoryTheory.Quotient (totalRel C), inferInstance, totalRel_thin C,
      CategoryTheory.Quotient.functor _,
      CategoryTheory.Quotient.lift _ F (fun x y f g _ => h x y f g),
      CategoryTheory.Quotient.lift_spec _ _ _⟩

/-- G3.1 In a groupoid, a functor into `SingleObj M` (`M` a group) is constant on parallel
morphisms iff it is trivial on every loop. -/
theorem cat_gpd_thin_iff_loops {G : Type u₁} [Groupoid.{v₁} G] {M : Type u₂} [Group M]
    (F : G ⥤ SingleObj M) :
    (∀ (x y : G) (f g : x ⟶ y), F.map f = F.map g) ↔
      ∀ (x : G) (f : x ⟶ x), homVal (F.map f) = 1 := by
  constructor
  · intro h x f
    rw [h x x f (𝟙 x), F.map_id]; rfl
  · intro h x y f g
    have h1 := h x (f ≫ Groupoid.inv g)
    have h2 : F.map (Groupoid.inv g) ≫ F.map g = 𝟙 _ := by
      rw [← F.map_comp, Groupoid.inv_comp, F.map_id]
    rw [F.map_comp] at h1
    have h1' : homVal (F.map (Groupoid.inv g)) * homVal (F.map f) = 1 := h1
    have h2' : homVal (F.map g) * homVal (F.map (Groupoid.inv g)) = 1 := h2
    have : homVal (F.map f) = homVal (F.map g) := by
      have e1 := eq_inv_of_mul_eq_one_right h1'
      have e2 := eq_inv_of_mul_eq_one_left h2'
      rw [e1, e2]
    exact this

end Thin

section Quiver

universe u v

variable {V : Type u} [Quiver.{v + 1} V]

/-- G3.1 (forward direction, directed paths) If `hol A : Paths V ⥤ BU(1)` factors through a thin
category, every closed path has holonomy `1`: compare the loop with the empty path. -/
theorem cat_hol_thin_imp_loops (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ)
    (h : ∃ (T : Type u) (_ : Category.{max u (v + 1)} T) (_ : ∀ x y : T, Subsingleton (x ⟶ y))
        (P : Paths V ⥤ T) (G : T ⥤ SingleObj Circle), P ⋙ G = hol A) :
    ∀ (a : V) (p : Quiver.Path a a), Circle.exp (pathSum A p) = 1 := by
  intro a p
  have h' := (cat_factors_thin_iff (hol A)).1 h (a : Paths V) (a : Paths V) p Quiver.Path.nil
  have := congrArg (homVal (M := Circle)) h'
  rw [hol_map, hol_map] at this
  rw [this, pathSum_nil, Circle.exp_zero]

/-! ### The path groupoid -/

/-- The holonomy functor on the free groupoid (path groupoid) of `V`. -/
noncomputable def holGpd (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) :
    Quiver.FreeGroupoid V ⥤ SingleObj Circle :=
  Quiver.FreeGroupoid.lift (holPre A)

/-- The canonical functor from directed paths to the free groupoid. -/
def pathsToGpd (V : Type u) [Quiver.{v + 1} V] : Paths V ⥤ Quiver.FreeGroupoid V :=
  Paths.lift (Quiver.FreeGroupoid.of V)

/-- G3.1 `hol A` always factors through the path groupoid: `hol A = pathsToGpd ⋙ holGpd A`. -/
theorem cat_hol_factors_freeGroupoid (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) :
    pathsToGpd V ⋙ holGpd A = hol A := by
  unfold hol
  apply Paths.lift_unique
  rw [← Functor.toPrefunctor_comp, ← Prefunctor.comp_assoc, pathsToGpd, Paths.lift_spec, holGpd,
    Quiver.FreeGroupoid.lift_spec]

/-- G3.1 On an edge `e`, `holGpd A` is `exp(i A e)`. -/
theorem cat_holGpd_edge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) {a b : V} (e : a ⟶ b) :
    homVal ((holGpd A).map ((Quiver.FreeGroupoid.of V).map e)) = Circle.exp (A e) := by
  have := congrArg (fun φ : V ⥤q SingleObj Circle => φ.map e)
    (Quiver.FreeGroupoid.lift_spec (holPre A))
  exact this

/-- G3.1 Inverse edges carry inverse phases: `holGpd A (e⁻¹) = exp(-i A e)`. -/
theorem cat_holGpd_inv_edge (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) {a b : V} (e : a ⟶ b) :
    homVal ((holGpd A).map (inv ((Quiver.FreeGroupoid.of V).map e))) = Circle.exp (-A e) := by
  rw [Functor.map_inv]
  have h := cat_holGpd_edge A e
  set x := (holGpd A).map ((Quiver.FreeGroupoid.of V).map e)
  have hx : inv x ≫ x = 𝟙 _ := IsIso.inv_hom_id x
  have hx' : homVal (M := Circle) x * homVal (M := Circle) (inv x) = 1 :=
    congrArg (homVal (M := Circle)) hx
  rw [h] at hx'
  rw [Circle.exp_neg]
  exact eq_inv_of_mul_eq_one_right hx'

/-- G3.1 `holGpd A` is the unique functor from the free groupoid extending `e ↦ exp(i A e)`. -/
theorem cat_holGpd_unique (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ)
    (F : Quiver.FreeGroupoid V ⥤ SingleObj Circle)
    (hF : Quiver.FreeGroupoid.of V ⋙q F.toPrefunctor = holPre A) : F = holGpd A :=
  Quiver.FreeGroupoid.lift_unique _ F hF

/-- G3.1 (corrected flatness criterion, path groupoid) `holGpd A` factors through a thin
category iff the connection is flat: every loop of the path groupoid has holonomy `1`. -/
theorem cat_holGpd_thin_iff_loops (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ) :
    (∃ (T : Type u) (_ : Category.{max u (v + 1)} T) (_ : ∀ x y : T, Subsingleton (x ⟶ y))
        (P : Quiver.FreeGroupoid V ⥤ T) (G : T ⥤ SingleObj Circle), P ⋙ G = holGpd A) ↔
      ∀ (x : Quiver.FreeGroupoid V) (f : x ⟶ x), homVal ((holGpd A).map f) = 1 :=
  (cat_factors_thin_iff (holGpd A)).trans (cat_gpd_thin_iff_loops (holGpd A))

/-- G3.1 A flat connection (trivial holonomy on every loop of the path groupoid) has holonomy
`hol A : Paths V ⥤ BU(1)` factoring through a thin category. -/
theorem cat_hol_thin_of_gpd_flat (A : ∀ ⦃a b : V⦄, (a ⟶ b) → ℝ)
    (hflat : ∀ (x : Quiver.FreeGroupoid V) (f : x ⟶ x), homVal ((holGpd A).map f) = 1) :
    ∃ (T : Type u) (_ : Category.{max u (v + 1)} T) (_ : ∀ x y : T, Subsingleton (x ⟶ y))
        (P : Paths V ⥤ T) (G : T ⥤ SingleObj Circle), P ⋙ G = hol A := by
  rw [cat_factors_thin_iff]
  intro x y f g
  have h := (cat_gpd_thin_iff_loops (holGpd A)).2 hflat _ _
    ((pathsToGpd V).map f) ((pathsToGpd V).map g)
  rw [← cat_hol_factors_freeGroupoid]
  simpa using h

end Quiver

/-! ### Counterexample: on directed paths, trivial loops do not give thinness -/

/-- Two vertices. -/
inductive TwoV | s | t
  deriving DecidableEq

/-- Edge sets: two parallel edges `s ⟶ t` (indexed by `Bool`) and nothing else. -/
def TwoHom : TwoV → TwoV → Type 1
  | .s, .t => ULift.{1} Bool
  | _, _ => PEmpty.{2}

/-- The quiver `s ⇉ t`. -/
instance : Quiver.{1} TwoV where
  Hom := TwoHom

/-- Height: edges go up. -/
def TwoV.ht : TwoV → ℕ
  | .s => 0
  | .t => 1

theorem TwoV.ht_edge : ∀ {a b : TwoV} (_ : a ⟶ b), a.ht < b.ht
  | .s, .t, _ => by decide
  | .s, .s, e => PEmpty.elim e
  | .t, .s, e => PEmpty.elim e
  | .t, .t, e => PEmpty.elim e

theorem TwoV.ht_path {a b : TwoV} (p : Quiver.Path a b) : a.ht + p.length ≤ b.ht := by
  induction p with
  | nil => simp
  | cons p e ih => have := TwoV.ht_edge e; simp [Quiver.Path.length_cons]; omega

/-- The phases: edge `false` has phase `0`, edge `true` has phase `1`. -/
def twoA : ∀ ⦃a b : TwoV⦄, (a ⟶ b) → ℝ
  | .s, .t, e => if (show ULift.{1} Bool from e).down then 1 else 0
  | _, _, _ => 0

/-- G3.1 COUNTEREXAMPLE to "trivial loops ⇒ factors through the thin category" on the
directed path category `Paths V`: on the quiver `s ⇉ t` with phases `0, 1`, every closed path
has holonomy `1` (there are no non-empty closed paths), yet the two parallel edges have
different holonomy, so `hol` does not factor through any thin category. -/
theorem cat_hol_loops_not_imp_thin :
    (∀ (a : TwoV) (p : Quiver.Path a a), Circle.exp (pathSum twoA p) = 1) ∧
    ¬ ∃ (T : Type) (_ : Category.{1} T) (_ : ∀ x y : T, Subsingleton (x ⟶ y))
        (P : Paths TwoV ⥤ T) (G : T ⥤ SingleObj Circle), P ⋙ G = hol twoA := by
  refine ⟨fun a p => ?_, fun h => ?_⟩
  · have hl : p.length = 0 := by have := TwoV.ht_path p; omega
    rw [Quiver.Path.eq_nil_of_length_zero p hl, pathSum_nil, Circle.exp_zero]
  · have h' := (cat_factors_thin_iff (hol twoA)).1 h (TwoV.s : Paths TwoV) (TwoV.t : Paths TwoV)
      (Quiver.Hom.toPath (show TwoV.s ⟶ TwoV.t from (ULift.up false : TwoHom .s .t)))
      (Quiver.Hom.toPath (show TwoV.s ⟶ TwoV.t from (ULift.up true : TwoHom .s .t)))
    have := congrArg (homVal (M := Circle)) h'
    rw [hol_edge, hol_edge] at this
    have h2 : twoA (show TwoV.s ⟶ TwoV.t from (ULift.up false : TwoHom .s .t)) = 0 := rfl
    have h3 : twoA (show TwoV.s ⟶ TwoV.t from (ULift.up true : TwoHom .s .t)) = 1 := rfl
    rw [h2, h3, Circle.exp_zero] at this
    have h4 := congrArg (fun z : Circle => (z : ℂ)) this
    simp only [Circle.coe_one, Circle.coe_exp] at h4
    have h5 := congrArg Complex.re h4
    rw [Complex.exp_ofReal_mul_I_re] at h5
    simp only [Complex.one_re] at h5
    have : Real.cos 1 < 1 := by
      have := Real.cos_lt_cos_of_nonneg_of_le_pi (x := 0) (y := 1) le_rfl
        (by linarith [Real.pi_gt_three]) (by norm_num)
      rwa [Real.cos_zero] at this
    linarith

/-! ## G3.2 Line integrals along continuous paths -/

section LineIntegral

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The line integral `∫_γ A = ∫_a^b A(γ t)(γ' t) dt` of a 1-form `A` along `γ|[a,b]`. -/
noncomputable def lineInt (A : E → (E →L[ℝ] ℝ)) (γ : ℝ → E) (a b : ℝ) : ℝ :=
  ∫ t in a..b, A (γ t) (deriv γ t)

/-- The holonomy `exp(i ∫_γ A) ∈ U(1)`. -/
noncomputable def holC (A : E → (E →L[ℝ] ℝ)) (γ : ℝ → E) (a b : ℝ) : Circle :=
  Circle.exp (lineInt A γ a b)

/-- G3.2 helper: for continuous `A` and `C¹` `γ` the integrand is continuous. -/
theorem lineInt_integrand_continuous {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    (hγ : ContDiff ℝ 1 γ) : Continuous fun t => A (γ t) (deriv γ t) :=
  (hA.comp hγ.continuous).clm_apply (hγ.continuous_deriv (le_refl _))

/-- G3.2 Additivity: the line integral over `[a,c]` splits at `b` (any `a, b, c`). -/
theorem cat_lineInt_add {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    (hγ : ContDiff ℝ 1 γ) (a b c : ℝ) :
    lineInt A γ a b + lineInt A γ b c = lineInt A γ a c := by
  have hc := lineInt_integrand_continuous hA hγ
  exact intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable _ _)
    (hc.intervalIntegrable _ _)

/-- Concatenation of `γ₁` (used on `t ≤ b`) and `γ₂` (used on `t > b`). -/
noncomputable def concat (γ₁ γ₂ : ℝ → E) (b : ℝ) : ℝ → E :=
  fun t => if t ≤ b then γ₁ t else γ₂ t

/-- G3.2 Concatenation: for `C¹` paths `γ₁` on `[a,b]` and `γ₂` on `[b,c]` (`a ≤ b ≤ c`) meeting
at `γ₁ b = γ₂ b`, the line integral of the (piecewise `C¹`) concatenation over `[a,c]` is the sum.
The derivative of the concatenation may fail to exist at the junction; that single point is
null. (The meeting condition `γ₁ b = γ₂ b`, which makes the splice a continuous path, is not
needed for this integral identity, so it is not assumed; see `cat_holC_concat`.) -/
theorem cat_lineInt_concat {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ₁ γ₂ : ℝ → E}
    (h₁ : ContDiff ℝ 1 γ₁) (h₂ : ContDiff ℝ 1 γ₂) {a b c : ℝ} (hab : a ≤ b) (hbc : b ≤ c) :
    lineInt A (concat γ₁ γ₂ b) a c = lineInt A γ₁ a b + lineInt A γ₂ b c := by
  have e1 : lineInt A (concat γ₁ γ₂ b) a b = lineInt A γ₁ a b := by
    unfold lineInt
    apply intervalIntegral.integral_congr_Ioo_of_le hab
    intro t ht
    have hev : concat γ₁ γ₂ b =ᶠ[nhds t] γ₁ := by
      filter_upwards [Iio_mem_nhds ht.2] with s hs
      simp [concat, le_of_lt (show s < b from hs)]
    simp only [hev.deriv_eq, concat, le_of_lt ht.2, ite_true]
  have e2 : lineInt A (concat γ₁ γ₂ b) b c = lineInt A γ₂ b c := by
    unfold lineInt
    apply intervalIntegral.integral_congr_Ioo_of_le hbc
    intro t ht
    have hev : concat γ₁ γ₂ b =ᶠ[nhds t] γ₂ := by
      filter_upwards [Ioi_mem_nhds ht.1] with s hs
      simp [concat, not_le.2 (show b < s from hs)]
    simp only [hev.deriv_eq, concat, not_le.2 ht.1, ite_false]
  rw [← e1, ← e2]
  have hint : ∀ {γ : ℝ → E} {p q : ℝ}, ContDiff ℝ 1 γ →
      IntervalIntegrable (fun t => A (γ t) (deriv γ t)) MeasureTheory.volume p q :=
    fun hγ => (lineInt_integrand_continuous hA hγ).intervalIntegrable _ _
  symm
  apply intervalIntegral.integral_add_adjacent_intervals
  · refine (hint (p := a) (q := b) h₁).congr_uIoo ?_
    rw [Set.uIoo_of_le hab]
    intro t ht
    have hev : concat γ₁ γ₂ b =ᶠ[nhds t] γ₁ := by
      filter_upwards [Iio_mem_nhds ht.2] with s hs
      simp [concat, le_of_lt (show s < b from hs)]
    simp only [hev.deriv_eq, concat, le_of_lt ht.2, ite_true]
  · refine (hint (p := b) (q := c) h₂).congr_uIoo ?_
    rw [Set.uIoo_of_le hbc]
    intro t ht
    have hev : concat γ₁ γ₂ b =ᶠ[nhds t] γ₂ := by
      filter_upwards [Ioi_mem_nhds ht.1] with s hs
      simp [concat, not_le.2 (show b < s from hs)]
    simp only [hev.deriv_eq, concat, not_le.2 ht.1, ite_false]

/-- G3.2 The holonomy `exp(i∫A)` is multiplicative under concatenation of `C¹` paths meeting at
`γ₁ b = γ₂ b`. -/
theorem cat_holC_concat {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ₁ γ₂ : ℝ → E}
    (h₁ : ContDiff ℝ 1 γ₁) (h₂ : ContDiff ℝ 1 γ₂) {a b c : ℝ} (hab : a ≤ b) (hbc : b ≤ c)
    (_hmeet : γ₁ b = γ₂ b) :
    holC A (concat γ₁ γ₂ b) a c = holC A γ₁ a b * holC A γ₂ b c := by
  unfold holC
  rw [cat_lineInt_concat hA h₁ h₂ hab hbc, Circle.exp_add]

/-- G3.2 The holonomy along a single `C¹` path is multiplicative under subdivision. -/
theorem cat_holC_add {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    (hγ : ContDiff ℝ 1 γ) (a b c : ℝ) :
    holC A γ a c = holC A γ a b * holC A γ b c := by
  unfold holC
  rw [← cat_lineInt_add hA hγ a b c, Circle.exp_add]

/-- G3.2 Reparametrisation invariance: for a `C¹` map `φ` with `φ a' = a`, `φ b' = b`,
`∫_{γ∘φ|[a',b']} A = ∫_{γ|[a,b]} A`. (No monotonicity is needed; in particular this covers every
increasing `C¹` diffeomorphism `[a',b'] → [a,b]`.) -/
theorem cat_lineInt_reparam {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    (hγ : ContDiff ℝ 1 γ) {φ : ℝ → ℝ} (hφ : ContDiff ℝ 1 φ) (a' b' : ℝ) :
    lineInt A (γ ∘ φ) a' b' = lineInt A γ (φ a') (φ b') := by
  unfold lineInt
  have hd : ∀ s, deriv (γ ∘ φ) s = deriv φ s • deriv γ (φ s) := fun s =>
    deriv.scomp s ((hγ.differentiable one_ne_zero) _) ((hφ.differentiable one_ne_zero) _)
  have hint : ∀ s, A ((γ ∘ φ) s) (deriv (γ ∘ φ) s)
      = ((fun u => A (γ u) (deriv γ u)) ∘ φ) s * deriv φ s := by
    intro s
    rw [hd, map_smul, smul_eq_mul, mul_comm]; rfl
  simp_rw [hint]
  exact intervalIntegral.integral_comp_mul_deriv
    (fun x _ => ((hφ.differentiable one_ne_zero) x).hasDerivAt)
    (hφ.continuous_deriv (le_refl _)).continuousOn (lineInt_integrand_continuous hA hγ)

/-- G3.2 Orientation reversal: if `φ a' = b` and `φ b' = a` (e.g. a decreasing diffeomorphism),
the line integral changes sign. -/
theorem cat_lineInt_reparam_reverse {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    (hγ : ContDiff ℝ 1 γ) {φ : ℝ → ℝ} (hφ : ContDiff ℝ 1 φ) {a b a' b' : ℝ}
    (ha : φ a' = b) (hb : φ b' = a) :
    lineInt A (γ ∘ φ) a' b' = - lineInt A γ a b := by
  rw [cat_lineInt_reparam hA hγ hφ, ha, hb, lineInt, lineInt, intervalIntegral.integral_symm]

/-- G3.2 The holonomy is reparametrisation invariant. -/
theorem cat_holC_reparam {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    (hγ : ContDiff ℝ 1 γ) {φ : ℝ → ℝ} (hφ : ContDiff ℝ 1 φ) {a b a' b' : ℝ}
    (ha : φ a' = a) (hb : φ b' = b) :
    holC A (γ ∘ φ) a' b' = holC A γ a b := by
  unfold holC; rw [cat_lineInt_reparam hA hγ hφ, ha, hb]

/-- The gauge-transformed 1-form `A + dθ`. -/
noncomputable def gaugeForm (A : E → (E →L[ℝ] ℝ)) (θ : E → ℝ) : E → (E →L[ℝ] ℝ) :=
  fun x => A x + fderiv ℝ θ x

/-- G3.2 Gauge change: for `θ` of class `C¹`, `∫_γ (A + dθ) = ∫_γ A + θ(γ b) - θ(γ a)`. -/
theorem cat_lineInt_gauge {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {θ : E → ℝ}
    (hθ : ContDiff ℝ 1 θ) {γ : ℝ → E} (hγ : ContDiff ℝ 1 γ) (a b : ℝ) :
    lineInt (gaugeForm A θ) γ a b = lineInt A γ a b + θ (γ b) - θ (γ a) := by
  unfold lineInt gaugeForm
  have hA' : Continuous fun t => A (γ t) (deriv γ t) := lineInt_integrand_continuous hA hγ
  have hθ' : Continuous fun t => fderiv ℝ θ (γ t) (deriv γ t) :=
    lineInt_integrand_continuous (hθ.continuous_fderiv one_ne_zero) hγ
  simp only [add_apply]
  rw [intervalIntegral.integral_add (hA'.intervalIntegrable _ _) (hθ'.intervalIntegrable _ _)]
  have hftc : ∫ t in a..b, fderiv ℝ θ (γ t) (deriv γ t) = θ (γ b) - θ (γ a) := by
    apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f := θ ∘ γ)
    · intro t _
      exact ((hθ.differentiable one_ne_zero) (γ t)).hasFDerivAt.comp_hasDerivAt t
        ((hγ.differentiable one_ne_zero) t).hasDerivAt
    · exact hθ'.intervalIntegrable _ _
  rw [hftc]; ring

/-- G3.2 On closed paths (`γ a = γ b`) the line integral, hence the holonomy, is gauge
invariant. -/
theorem cat_holC_loop_gauge {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {θ : E → ℝ}
    (hθ : ContDiff ℝ 1 θ) {γ : ℝ → E} (hγ : ContDiff ℝ 1 γ) {a b : ℝ} (hcl : γ b = γ a) :
    lineInt (gaugeForm A θ) γ a b = lineInt A γ a b ∧
      holC (gaugeForm A θ) γ a b = holC A γ a b := by
  have h : lineInt (gaugeForm A θ) γ a b = lineInt A γ a b := by
    rw [cat_lineInt_gauge hA hθ hγ, hcl]; ring
  exact ⟨h, by unfold holC; rw [h]⟩

/-- G3.2 Gauge change of the holonomy on open paths: `exp(i∫(A+dθ)) = e^{iθ(γ b)} exp(i∫A)
e^{-iθ(γ a)}`, the continuum analogue of the components of `gaugeIso`. -/
theorem cat_holC_gauge {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {θ : E → ℝ}
    (hθ : ContDiff ℝ 1 θ) {γ : ℝ → E} (hγ : ContDiff ℝ 1 γ) (a b : ℝ) :
    holC (gaugeForm A θ) γ a b
      = Circle.exp (θ (γ b)) * holC A γ a b * (Circle.exp (θ (γ a)))⁻¹ := by
  unfold holC
  rw [cat_lineInt_gauge hA hθ hγ, ← Circle.exp_neg, ← Circle.exp_add, ← Circle.exp_add]
  congr 1; ring

/-! ### Paths that are `C¹` only on their parameter interval -/

/-- G3.2 helper: at an interior point of `[a,b]`, a path `C¹` on `[a,b]` is differentiable and its
derivative is the one-sided-at-the-ends derivative `derivWithin γ (Icc a b)`. -/
theorem lineInt_deriv_interior {γ : ℝ → E} {a b : ℝ} (hγ : ContDiffOn ℝ 1 γ (Set.Icc a b))
    {t : ℝ} (ht : t ∈ Set.Ioo a b) :
    HasDerivAt γ (derivWithin γ (Set.Icc a b) t) t ∧ deriv γ t = derivWithin γ (Set.Icc a b) t := by
  have hn : Set.Icc a b ∈ nhds t := Icc_mem_nhds ht.1 ht.2
  have hd : DifferentiableAt ℝ γ t :=
    ((hγ.differentiableOn one_ne_zero) t (Set.Ioo_subset_Icc_self ht)).differentiableAt hn
  rw [derivWithin_of_mem_nhds hn]
  exact ⟨hd.hasDerivAt, rfl⟩

/-- G3.2 helper: for continuous `A` and `γ` of class `C¹` on `[a,b]` only, the line-integral
integrand is interval integrable on `[a,b]`. -/
theorem lineInt_integrable_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E} {a b : ℝ}
    (hab : a ≤ b) (hγ : ContDiffOn ℝ 1 γ (Set.Icc a b)) :
    IntervalIntegrable (fun t => A (γ t) (deriv γ t)) MeasureTheory.volume a b := by
  rcases hab.eq_or_lt with rfl | hlt
  · exact IntervalIntegrable.refl
  have hg : ContinuousOn (fun t => A (γ t) (derivWithin γ (Set.Icc a b) t)) (Set.Icc a b) :=
    (hA.comp_continuousOn hγ.continuousOn).clm_apply
      (hγ.continuousOn_derivWithin (uniqueDiffOn_Icc hlt) le_rfl)
  refine (hg.intervalIntegrable_of_Icc hab).congr_uIoo ?_
  rw [Set.uIoo_of_le hab]
  intro t ht
  simp only [(lineInt_deriv_interior hγ ht).2]

/-- G3.2 Additivity for a path that is `C¹` only on `[a,c]`: for `a ≤ b ≤ c`,
`∫_{[a,c]} = ∫_{[a,b]} + ∫_{[b,c]}`. -/
theorem cat_lineInt_add_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E} {a b c : ℝ}
    (hab : a ≤ b) (hbc : b ≤ c) (hγ : ContDiffOn ℝ 1 γ (Set.Icc a c)) :
    lineInt A γ a b + lineInt A γ b c = lineInt A γ a c :=
  intervalIntegral.integral_add_adjacent_intervals
    (lineInt_integrable_on hA hab (hγ.mono (Set.Icc_subset_Icc_right hbc)))
    (lineInt_integrable_on hA hbc (hγ.mono (Set.Icc_subset_Icc_left hab)))

/-- G3.2 Concatenation of a path `C¹` on `[a,b]` and a path `C¹` on `[b,c]`. -/
theorem cat_lineInt_concat_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ₁ γ₂ : ℝ → E}
    {a b c : ℝ} (hab : a ≤ b) (hbc : b ≤ c) (h₁ : ContDiffOn ℝ 1 γ₁ (Set.Icc a b))
    (h₂ : ContDiffOn ℝ 1 γ₂ (Set.Icc b c)) :
    lineInt A (concat γ₁ γ₂ b) a c = lineInt A γ₁ a b + lineInt A γ₂ b c := by
  have q1 : Set.EqOn (fun t => A (concat γ₁ γ₂ b t) (deriv (concat γ₁ γ₂ b) t))
      (fun t => A (γ₁ t) (deriv γ₁ t)) (Set.Ioo a b) := by
    intro t ht
    have hev : concat γ₁ γ₂ b =ᶠ[nhds t] γ₁ := by
      filter_upwards [Iio_mem_nhds ht.2] with s hs
      simp [concat, le_of_lt (show s < b from hs)]
    simp only [hev.deriv_eq, concat, le_of_lt ht.2, ite_true]
  have q2 : Set.EqOn (fun t => A (concat γ₁ γ₂ b t) (deriv (concat γ₁ γ₂ b) t))
      (fun t => A (γ₂ t) (deriv γ₂ t)) (Set.Ioo b c) := by
    intro t ht
    have hev : concat γ₁ γ₂ b =ᶠ[nhds t] γ₂ := by
      filter_upwards [Ioi_mem_nhds ht.1] with s hs
      simp [concat, not_le.2 (show b < s from hs)]
    simp only [hev.deriv_eq, concat, not_le.2 ht.1, ite_false]
  have i1 := (lineInt_integrable_on hA hab h₁).congr_uIoo
    (by rw [Set.uIoo_of_le hab]; exact q1.symm)
  have i2 := (lineInt_integrable_on hA hbc h₂).congr_uIoo
    (by rw [Set.uIoo_of_le hbc]; exact q2.symm)
  unfold lineInt
  rw [← intervalIntegral.integral_add_adjacent_intervals i1 i2,
    intervalIntegral.integral_congr_Ioo_of_le hab q1,
    intervalIntegral.integral_congr_Ioo_of_le hbc q2]

/-- G3.2 Gauge change for a path `C¹` only on `[a,b]`, `a ≤ b`:
`∫_γ (A + dθ) = ∫_γ A + θ(γ b) - θ(γ a)`. -/
theorem cat_lineInt_gauge_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {θ : E → ℝ}
    (hθ : ContDiff ℝ 1 θ) {γ : ℝ → E} {a b : ℝ} (hab : a ≤ b)
    (hγ : ContDiffOn ℝ 1 γ (Set.Icc a b)) :
    lineInt (gaugeForm A θ) γ a b = lineInt A γ a b + θ (γ b) - θ (γ a) := by
  unfold lineInt gaugeForm
  have hdθ := hθ.continuous_fderiv one_ne_zero
  simp only [add_apply]
  rw [intervalIntegral.integral_add (lineInt_integrable_on hA hab hγ)
    (lineInt_integrable_on hdθ hab hγ)]
  have hftc : ∫ t in a..b, fderiv ℝ θ (γ t) (deriv γ t) = θ (γ b) - θ (γ a) := by
    apply intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le (f := θ ∘ γ) hab
      (hθ.continuous.comp_continuousOn hγ.continuousOn)
    · intro t ht
      have h := lineInt_deriv_interior hγ ht
      rw [h.2]
      exact ((hθ.differentiable one_ne_zero) (γ t)).hasFDerivAt.comp_hasDerivAt t h.1
    · exact lineInt_integrable_on hdθ hab hγ
  rw [hftc]; ring

/-- G3.2 Reparametrisation invariance in the form asked: `γ` of class `C¹` on `[a,b]` (`a < b`),
`φ : [a',b'] → [a,b]` strictly increasing, `C¹` on `[a',b']`, with `φ a' = a`, `φ b' = b`
(e.g. an increasing `C¹` diffeomorphism). Then `∫_{γ∘φ|[a',b']} A = ∫_{γ|[a,b]} A`. -/
theorem cat_lineInt_reparam_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    {a b a' b' : ℝ} (hab : a < b) (ha'b' : a' ≤ b') (hγ : ContDiffOn ℝ 1 γ (Set.Icc a b))
    {φ : ℝ → ℝ} (hφ : ContDiffOn ℝ 1 φ (Set.Icc a' b')) (hmono : StrictMonoOn φ (Set.Icc a' b'))
    (ha : φ a' = a) (hb : φ b' = b) :
    lineInt A (γ ∘ φ) a' b' = lineInt A γ a b := by
  rcases ha'b'.eq_or_lt with rfl | hlt'
  · exact absurd (ha ▸ hb ▸ rfl : a = b) hab.ne
  have hU' : UniqueDiffOn ℝ (Set.Icc a' b') := uniqueDiffOn_Icc hlt'
  set g : ℝ → ℝ := fun u => A (γ u) (derivWithin γ (Set.Icc a b) u) with hgdef
  set f' : ℝ → ℝ := derivWithin φ (Set.Icc a' b') with hf'def
  have hmem : ∀ s ∈ Set.Icc a' b', φ s ∈ Set.Icc a b := fun s hs =>
    ⟨ha ▸ hmono.monotoneOn ⟨le_rfl, ha'b'⟩ hs hs.1,
     hb ▸ hmono.monotoneOn hs ⟨ha'b', le_rfl⟩ hs.2⟩
  have hmemo : ∀ s ∈ Set.Ioo a' b', φ s ∈ Set.Ioo a b := fun s hs =>
    ⟨ha ▸ hmono ⟨le_rfl, ha'b'⟩ (Set.Ioo_subset_Icc_self hs) hs.1,
     hb ▸ hmono (Set.Ioo_subset_Icc_self hs) ⟨ha'b', le_rfl⟩ hs.2⟩
  have key := intervalIntegral.integral_comp_mul_deriv'' (a := a') (b := b') (f := φ) (f' := f')
    (g := g) (by rw [Set.uIcc_of_le ha'b']; exact hφ.continuousOn)
    (by
      intro x hx
      rw [min_eq_left ha'b', max_eq_right ha'b'] at hx
      exact ((lineInt_deriv_interior (E := ℝ) hφ hx).1).hasDerivWithinAt)
    (by rw [Set.uIcc_of_le ha'b']; exact hφ.continuousOn_derivWithin hU' le_rfl)
    (by
      rw [Set.uIcc_of_le ha'b']
      refine ((hA.comp_continuousOn hγ.continuousOn).clm_apply
        (hγ.continuousOn_derivWithin (uniqueDiffOn_Icc hab) le_rfl)).mono ?_
      rintro _ ⟨s, hs, rfl⟩; exact hmem s hs)
  rw [ha, hb] at key
  unfold lineInt
  rw [intervalIntegral.integral_congr_Ioo_of_le ha'b' (g := fun x => (g ∘ φ) x * f' x), key]
  · apply intervalIntegral.integral_congr_Ioo_of_le hab.le
    intro u hu
    simp only [hgdef, (lineInt_deriv_interior hγ hu).2]
  · intro s hs
    have hφs := lineInt_deriv_interior (E := ℝ) hφ hs
    have hγs := lineInt_deriv_interior hγ (hmemo s hs)
    have hd : deriv (γ ∘ φ) s = f' s • derivWithin γ (Set.Icc a b) (φ s) :=
      (hγs.1.scomp s hφs.1).deriv
    simp only [Function.comp_apply, hd, map_smul, smul_eq_mul, hgdef]
    ring

/-- G3.2 The holonomy `exp(i∫A)` is multiplicative under concatenation of a path `C¹` on `[a,b]`
and a path `C¹` on `[b,c]` meeting at `γ₁ b = γ₂ b` (the splice is then a continuous, piecewise
`C¹` path). -/
theorem cat_holC_concat_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ₁ γ₂ : ℝ → E}
    {a b c : ℝ} (hab : a ≤ b) (hbc : b ≤ c) (h₁ : ContDiffOn ℝ 1 γ₁ (Set.Icc a b))
    (h₂ : ContDiffOn ℝ 1 γ₂ (Set.Icc b c)) (_hmeet : γ₁ b = γ₂ b) :
    holC A (concat γ₁ γ₂ b) a c = holC A γ₁ a b * holC A γ₂ b c := by
  unfold holC
  rw [cat_lineInt_concat_on hA hab hbc h₁ h₂, Circle.exp_add]

/-- G3.2 The holonomy of a path `C¹` on `[a,b]` is invariant under increasing `C¹`
reparametrisation. -/
theorem cat_holC_reparam_on {A : E → (E →L[ℝ] ℝ)} (hA : Continuous A) {γ : ℝ → E}
    {a b a' b' : ℝ} (hab : a < b) (ha'b' : a' ≤ b') (hγ : ContDiffOn ℝ 1 γ (Set.Icc a b))
    {φ : ℝ → ℝ} (hφ : ContDiffOn ℝ 1 φ (Set.Icc a' b')) (hmono : StrictMonoOn φ (Set.Icc a' b'))
    (ha : φ a' = a) (hb : φ b' = b) :
    holC A (γ ∘ φ) a' b' = holC A γ a b := by
  unfold holC; rw [cat_lineInt_reparam_on hA hab ha'b' hγ hφ hmono ha hb]

end LineIntegral

end CalChecks.Category

#print axioms CalChecks.Category.cat_factors_thin_iff
#print axioms CalChecks.Category.cat_gpd_thin_iff_loops
#print axioms CalChecks.Category.cat_hol_thin_imp_loops
#print axioms CalChecks.Category.cat_hol_factors_freeGroupoid
#print axioms CalChecks.Category.cat_holGpd_edge
#print axioms CalChecks.Category.cat_holGpd_inv_edge
#print axioms CalChecks.Category.cat_holGpd_unique
#print axioms CalChecks.Category.cat_holGpd_thin_iff_loops
#print axioms CalChecks.Category.cat_hol_thin_of_gpd_flat
#print axioms CalChecks.Category.cat_hol_loops_not_imp_thin
#print axioms CalChecks.Category.cat_lineInt_add
#print axioms CalChecks.Category.cat_lineInt_concat
#print axioms CalChecks.Category.cat_holC_concat
#print axioms CalChecks.Category.cat_holC_add
#print axioms CalChecks.Category.cat_lineInt_reparam
#print axioms CalChecks.Category.cat_lineInt_reparam_reverse
#print axioms CalChecks.Category.cat_holC_reparam
#print axioms CalChecks.Category.cat_lineInt_gauge
#print axioms CalChecks.Category.cat_holC_loop_gauge
#print axioms CalChecks.Category.cat_holC_gauge
#print axioms CalChecks.Category.cat_lineInt_add_on
#print axioms CalChecks.Category.cat_lineInt_concat_on
#print axioms CalChecks.Category.cat_holC_concat_on
#print axioms CalChecks.Category.cat_lineInt_gauge_on
#print axioms CalChecks.Category.cat_lineInt_reparam_on
#print axioms CalChecks.Category.cat_holC_reparam_on
