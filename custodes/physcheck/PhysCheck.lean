import Physlib.Particles.StandardModel.GaugeGroup.Basic
import Custodes.Algebra.NonAbelianLieExamples

/-! # Cross-check in Physlib (PhysLean): Standard Model gauge group

Physlib defines the unquotiented Standard Model gauge group
`StandardModel.GaugeGroupI = SU(3) × SU(2) × U(1)` with projections `toSU3`, `toSU2`. Here the
custodes SU(3) (colour) and SU(2) (weak) torus bundles are embedded as Standard Model bundles,
and the custodes results are re-derived for them in Physlib's own group:
* Physlib's `SU(3)` and `SU(2)` factors are, definitionally, custodes' `SU 3`, `SU 2`;
* the embedded bundles are flat;
* the two colour bundles are inequivalent under every `GaugeGroupI` gauge (any equivalence would
  project along Physlib's `toSU3` to an SU(3) equivalence, which `su3_inequiv` excludes); the same
  for the weak bundles along `toSU2`. -/

namespace PhysCheck

open StandardModel Custodes.NonAbelian Custodes.NonAbelian.Lie Custodes.NonAbelian.Lie.Examples
  Custodes.NonAbelian.Examples

theorem su3_is_physlib_factor : (SU 3 : Type) = Matrix.specialUnitaryGroup (Fin 3) ℂ := rfl
/-- Physlib's unquotiented Standard Model group is, by definition, the product of the groups used
in custodes. -/
theorem physlib_gauge_group : GaugeGroupI = (SU 3 × SU 2 × unitary ℂ) := rfl
theorem su2_is_physlib_factor : (SU 2 : Type) = Matrix.specialUnitaryGroup (Fin 2) ℂ := rfl

/-- Gauge equivalence is carried along any group homomorphism. -/
theorem cohom_map {G H : Type*} [Group G] [Group H] (f : G →* H) {n : ℕ} {N : Nerve n}
    {g g' : Fin n → Fin n → G} (h : Cohom N g g') :
    Cohom N (fun i j => f (g i j)) (fun i j => f (g' i j)) := by
  obtain ⟨k, hk⟩ := h
  exact ⟨fun v => f (k v), fun e he => by simp [hk e he]⟩

theorem cocycle_map {G H : Type*} [Group G] [Group H] (f : G →* H) {n : ℕ} {N : Nerve n}
    {g : Fin n → Fin n → G} (h : IsCocycle N g) : IsCocycle N (fun i j => f (g i j)) :=
  fun t ht => by simp [← map_mul, h t ht]

/-- A colour bundle as a Standard Model bundle: `(U, 1, 1)`. -/
noncomputable def colour (gq : Fin 9 → Fin 9 → Matrix (Fin 3) (Fin 3) Custodes.QI) :
    Fin 9 → Fin 9 → GaugeGroupI := fun i j => (liftC gq i j, 1, 1)

/-- A weak bundle as a Standard Model bundle: `(1, U, 1)`. -/
noncomputable def weak (gq : Fin 9 → Fin 9 → Matrix (Fin 2) (Fin 2) Custodes.QI) :
    Fin 9 → Fin 9 → GaugeGroupI := fun i j => (1, liftC gq i j, 1)

theorem colour_flat : IsCocycle torus (colour su3_g1) ∧ IsCocycle torus (colour su3_g2) := by
  constructor <;> intro t ht <;> simp only [colour, Prod.mk_mul_mk, mul_one] <;>
    congr 1 <;> [exact su3_g1_flat t ht; exact su3_g2_flat t ht]

theorem weak_flat : IsCocycle torus (weak su2_g1) ∧ IsCocycle torus (weak su2_g2) := by
  constructor <;> intro t ht <;> simp only [weak, Prod.mk_mul_mk, mul_one] <;>
    congr 2 <;> [exact su2_g1_flat t ht; exact su2_g2_flat t ht]

/-- **Colour:** no Standard Model gauge change relates the two SU(3) bundles. -/
theorem colour_inequiv : ¬ Cohom torus (colour su3_g1) (colour su3_g2) :=
  fun h => su3_inequiv (cohom_map GaugeGroupI.toSU3 h)

/-- **Weak:** no Standard Model gauge change relates the two SU(2) bundles. -/
theorem weak_inequiv : ¬ Cohom torus (weak su2_g1) (weak su2_g2) :=
  fun h => su2_inequiv (cohom_map GaugeGroupI.toSU2 h)


/-! ## The full group SU(3) × SU(2) × U(1)

Hypercharge U(1) is Physlib's `unitary ℂ`; its data are Gaussian rationals on the unit circle. For
an abelian group the holonomy itself, not just its conjugacy class, is gauge invariant
(`hol_invariant_comm`). `GaugeGroupI` is the group before the discrete `ℤ₆` quotient of the
physical Standard Model group. -/

open Custodes in
/-- A Gaussian rational with `|a| = 1`, decided exactly. -/
def checkU1 (a : QI) : Bool := decide (star a * a = 1)

open Custodes in
theorem mem_U1 {a : QI} (h : checkU1 a = true) : QI.toC a ∈ unitary ℂ := by
  rw [Unitary.mem_iff_star_mul_self, ← QI.toC_star, ← QI.toC_mul, of_decide_eq_true h, QI.toC_one]

open Custodes in
noncomputable def ofU1 (a : QI) : unitary ℂ := if h : checkU1 a = true then ⟨QI.toC a, mem_U1 h⟩ else 1

open Custodes in
noncomputable def liftU1 (y : Fin 9 → Fin 9 → QI) : Fin 9 → Fin 9 → unitary ℂ := fun i j => ofU1 (y i j)

open Custodes in
def holQ1 (y : Fin 9 → Fin 9 → QI) : Fin 9 → List (Fin 9 × Bool) → QI
  | _, [] => 1
  | a, (b, f) :: p => (if f then y a b else star (y b a)) * holQ1 y b p

open Custodes in
def pathU1 (y : Fin 9 → Fin 9 → QI) : Fin 9 → List (Fin 9 × Bool) → Bool
  | _, [] => true
  | a, (b, f) :: p => (if f then checkU1 (y a b) else checkU1 (y b a)) && pathU1 y b p

open Custodes in
theorem hol_lift1 {y : Fin 9 → Fin 9 → QI} : ∀ (a : Fin 9) (p : List (Fin 9 × Bool)),
    pathU1 y a p = true → ((hol (liftU1 y) a p : unitary ℂ) : ℂ) = QI.toC (holQ1 y a p)
  | a, [], _ => by simp [hol, holQ1, QI.toC_one]
  | a, (b, f) :: p, hp => by
    simp only [pathU1, Bool.and_eq_true] at hp
    have ih := hol_lift1 b p hp.2
    cases f with
    | true =>
      have h1 : checkU1 (y a b) = true := by simpa using hp.1
      simp only [hol, holQ1, step, liftU1, Submonoid.coe_mul, ih, QI.toC_mul, ↓reduceIte, ofU1, h1, dite_true]
    | false =>
      have h1 : checkU1 (y b a) = true := by simpa using hp.1
      simp only [hol, holQ1, step, liftU1, Submonoid.coe_mul, ih, QI.toC_mul, ofU1, h1, dite_true,
        Bool.false_eq_true, ↓reduceIte, ← Unitary.star_eq_inv, Unitary.coe_star, QI.toC_star]

/-- In an abelian group, gauge-equivalent cochains have equal holonomy around every closed loop. -/
theorem hol_invariant_comm {G : Type*} [CommGroup G] {n : ℕ} {N : Nerve n}
    {g g' : Fin n → Fin n → G} (h : Cohom N g g') {a : Fin n} {p : List (Fin n × Bool)}
    (hp : onEdges N a p = true) (hc : endpt a p = a) : hol g' a p = hol g a p := by
  obtain ⟨k, hk⟩ := h
  rw [hol_gauge hk a p hp, hc, mul_comm (k a), mul_assoc, mul_inv_cancel, mul_one]

/-- Gauge equivalence in a product is gauge equivalence in each factor. -/
theorem cohom_prod_iff {G H : Type*} [Group G] [Group H] {n : ℕ} {N : Nerve n}
    {g g' : Fin n → Fin n → G × H} :
    Cohom N g g' ↔ Cohom N (fun i j => (g i j).1) (fun i j => (g' i j).1) ∧
      Cohom N (fun i j => (g i j).2) (fun i j => (g' i j).2) := by
  constructor
  · intro h; exact ⟨cohom_map (MonoidHom.fst G H) h, cohom_map (MonoidHom.snd G H) h⟩
  · rintro ⟨⟨k1, h1⟩, ⟨k2, h2⟩⟩
    exact ⟨fun v => (k1 v, k2 v), fun e he => Prod.ext (h1 e he) (h2 e he)⟩

def hyperA_tbl : List ((Fin 9 × Fin 9) × Custodes.QI) := [((0, 1), ⟨1, 0⟩), ((0, 2), ⟨5/13, -12/13⟩), ((0, 3), ⟨1, 0⟩), ((0, 4), ⟨1, 0⟩), ((0, 6), ⟨3/5, -4/5⟩), ((0, 8), ⟨-33/65, -56/65⟩), ((1, 2), ⟨1, 0⟩), ((1, 4), ⟨1, 0⟩), ((1, 5), ⟨1, 0⟩), ((1, 6), ⟨3/5, -4/5⟩), ((1, 7), ⟨3/5, -4/5⟩), ((2, 3), ⟨5/13, 12/13⟩), ((2, 5), ⟨1, 0⟩), ((2, 7), ⟨3/5, -4/5⟩), ((2, 8), ⟨3/5, -4/5⟩), ((3, 4), ⟨1, 0⟩), ((3, 5), ⟨5/13, -12/13⟩), ((3, 6), ⟨1, 0⟩), ((3, 7), ⟨1, 0⟩), ((4, 5), ⟨1, 0⟩), ((4, 7), ⟨1, 0⟩), ((4, 8), ⟨1, 0⟩), ((5, 6), ⟨5/13, 12/13⟩), ((5, 8), ⟨1, 0⟩), ((6, 7), ⟨1, 0⟩), ((6, 8), ⟨5/13, -12/13⟩), ((7, 8), ⟨1, 0⟩)]

def hyperA (i j : Fin 9) : Custodes.QI := (hyperA_tbl.lookup (i, j)).getD 1

def hyperB_tbl : List ((Fin 9 × Fin 9) × Custodes.QI) := [((0, 1), ⟨1, 0⟩), ((0, 2), ⟨5/13, 12/13⟩), ((0, 3), ⟨1, 0⟩), ((0, 4), ⟨1, 0⟩), ((0, 6), ⟨3/5, -4/5⟩), ((0, 8), ⟨63/65, 16/65⟩), ((1, 2), ⟨1, 0⟩), ((1, 4), ⟨1, 0⟩), ((1, 5), ⟨1, 0⟩), ((1, 6), ⟨3/5, -4/5⟩), ((1, 7), ⟨3/5, -4/5⟩), ((2, 3), ⟨5/13, -12/13⟩), ((2, 5), ⟨1, 0⟩), ((2, 7), ⟨3/5, -4/5⟩), ((2, 8), ⟨3/5, -4/5⟩), ((3, 4), ⟨1, 0⟩), ((3, 5), ⟨5/13, 12/13⟩), ((3, 6), ⟨1, 0⟩), ((3, 7), ⟨1, 0⟩), ((4, 5), ⟨1, 0⟩), ((4, 7), ⟨1, 0⟩), ((4, 8), ⟨1, 0⟩), ((5, 6), ⟨5/13, -12/13⟩), ((5, 8), ⟨1, 0⟩), ((6, 7), ⟨1, 0⟩), ((6, 8), ⟨5/13, 12/13⟩), ((7, 8), ⟨1, 0⟩)]

def hyperB (i j : Fin 9) : Custodes.QI := (hyperB_tbl.lookup (i, j)).getD 1


open Custodes in
/-- A Standard Model bundle: colour, weak and hypercharge transition functions on each overlap. -/
noncomputable def sm (c : Fin 9 → Fin 9 → Matrix (Fin 3) (Fin 3) QI)
    (w : Fin 9 → Fin 9 → Matrix (Fin 2) (Fin 2) QI) (y : Fin 9 → Fin 9 → QI) :
    Fin 9 → Fin 9 → GaugeGroupI := fun i j => (liftC c i j, liftC w i j, liftU1 y i j)

/-- Hypercharge holonomies around the two cycles: `hyperA` has `(z, w)`, `hyperB` has `(z, w̄)`. -/
theorem hyper_hol : holQ1 hyperA 0 torus_y = ⟨5/13, 12/13⟩ ∧ holQ1 hyperB 0 torus_y = ⟨5/13, -12/13⟩ ∧
    holQ1 hyperA 0 torus_x = ⟨3/5, 4/5⟩ ∧ holQ1 hyperB 0 torus_x = ⟨3/5, 4/5⟩ := by decide +kernel

theorem hyper_flat : IsCocycle torus (liftU1 hyperA) ∧ IsCocycle torus (liftU1 hyperB) := by
  have key : ∀ y : Fin 9 → Fin 9 → Custodes.QI,
      (torus.tris.all fun t => checkU1 (y t.1 t.2.1) && checkU1 (y t.2.1 t.2.2) &&
        checkU1 (y t.1 t.2.2) && decide (y t.1 t.2.1 * y t.2.1 t.2.2 = y t.1 t.2.2)) = true →
      IsCocycle torus (liftU1 y) := by
    intro y hy t ht
    simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hy
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hy t ht
    apply Subtype.ext
    simp only [liftU1, ofU1, h1, h2, h3, dite_true, Submonoid.coe_mul, ← Custodes.QI.toC_mul, h4]
  exact ⟨key _ (by decide +kernel), key _ (by decide +kernel)⟩

/-- All three sectors flat. -/
theorem sm_flat : IsCocycle torus (sm su3_g1 su2_g1 hyperA) := by
  intro t ht
  simp only [sm, Prod.mk_mul_mk]
  rw [su3_g1_flat t ht, su2_g1_flat t ht, hyper_flat.1 t ht]

/-- The Standard Model bundle admits no global gauge (its colour sector is obstructed). -/
theorem sm_obstructed : ¬ IsTrivial torus (sm su3_g1 su2_g1 hyperA) := by
  intro h
  have := cohom_map GaugeGroupI.toSU3 h
  simp only [map_one] at this
  exact su3_g1_obstructed this

/-- **Differ only in colour:** inequivalent, although weak and hypercharge sectors are identical. -/
theorem sm_colour_inequiv : ¬ Cohom torus (sm su3_g1 su2_g1 hyperA) (sm su3_g2 su2_g1 hyperA) :=
  fun h => su3_inequiv (cohom_map GaugeGroupI.toSU3 h)

/-- **Differ only in the weak sector:** inequivalent, although colour and hypercharge sectors are
identical. -/
theorem sm_weak_inequiv : ¬ Cohom torus (sm su3_g1 su2_g1 hyperA) (sm su3_g1 su2_g2 hyperA) :=
  fun h => su2_inequiv (cohom_map GaugeGroupI.toSU2 h)

/-- **Differ only in hypercharge:** inequivalent (the U(1) holonomy around `y` differs), although
colour and weak sectors are identical. -/
theorem sm_hyper_inequiv : ¬ Cohom torus (sm su3_g1 su2_g1 hyperA) (sm su3_g1 su2_g1 hyperB) := by
  intro h
  have hu := hol_invariant_comm (cohom_map GaugeGroupI.toU1 h) (a := 0) (p := torus_y)
    (by decide +kernel) (by decide +kernel)
  have := congrArg Subtype.val hu
  change ((hol (liftU1 hyperB) 0 torus_y : unitary ℂ) : ℂ) = ((hol (liftU1 hyperA) 0 torus_y : unitary ℂ) : ℂ) at this
  rw [hol_lift1 _ _ (by decide +kernel), hol_lift1 _ _ (by decide +kernel), hyper_hol.1,
    hyper_hol.2.1] at this
  have := Custodes.QI.toC_injective this
  revert this; decide +kernel

/-- **Weak and colour together:** equivalence in `GaugeGroupI` is exactly equivalence in each of
the three sectors. -/
theorem sm_cohom_iff {c c' : Fin 9 → Fin 9 → Matrix (Fin 3) (Fin 3) Custodes.QI}
    {w w' : Fin 9 → Fin 9 → Matrix (Fin 2) (Fin 2) Custodes.QI} {y y' : Fin 9 → Fin 9 → Custodes.QI} :
    Cohom torus (sm c w y) (sm c' w' y') ↔ Cohom torus (liftC c) (liftC c') ∧
      Cohom torus (liftC w) (liftC w') ∧ Cohom torus (liftU1 y) (liftU1 y') := by
  rw [cohom_prod_iff, cohom_prod_iff]; rfl

/-! ## The physical group `GaugeGroupI ⧸ ℤ₆`

Physlib's `GaugeGroupℤ₆` is the quotient of `GaugeGroupI` by the central `ℤ₆` generated by
`(α² I₃, ᾱ³ I₂, α)`, `α⁶ = 1`. It is not a product, so `sm_cohom_iff` does not apply. Equivalence in
a quotient `G ⧸ K` gives, around a closed loop, conjugate holonomies up to an element of `K`
(`hol_quot`); invariants that `K` cannot change then still separate bundles: the sixth power of the
hypercharge holonomy, and the cube of the colour Wilson loop. -/

/-- Holonomy commutes with group homomorphisms. -/
theorem hol_map {G H : Type*} [Group G] [Group H] (f : G →* H) {n : ℕ} (g : Fin n → Fin n → G) :
    ∀ (a : Fin n) (p : List (Fin n × Bool)), hol (fun i j => f (g i j)) a p = f (hol g a p)
  | _, [] => by simp [hol]
  | a, (b, fl) :: p => by cases fl <;> simp [hol, step, hol_map f g b p]

/-- **Quotients.** If two bundles become equivalent in `G ⧸ K`, then around a closed loop their
holonomies are conjugate up to an element of `K`. -/
theorem hol_quot {G : Type*} [Group G] {K : Subgroup G} [K.Normal] {n : ℕ} {N : Nerve n}
    {g g' : Fin n → Fin n → G}
    (h : Cohom N (fun i j => QuotientGroup.mk' K (g i j)) (fun i j => QuotientGroup.mk' K (g' i j)))
    {a : Fin n} {p : List (Fin n × Bool)} (hp : onEdges N a p = true) (hc : endpt a p = a) :
    ∃ k : G, ∃ c ∈ K, hol g' a p = k * hol g a p * k⁻¹ * c := by
  obtain ⟨h, hh⟩ := h
  have e := hol_gauge (g := fun i j => QuotientGroup.mk' K (g i j))
    (g' := fun i j => QuotientGroup.mk' K (g' i j)) hh a p hp
  rw [hc, hol_map, hol_map] at e
  obtain ⟨k, hk⟩ := QuotientGroup.mk'_surjective K (h a)
  rw [← hk, ← map_inv, ← map_mul, ← map_mul, QuotientGroup.mk'_eq_mk'] at e
  obtain ⟨c, hcK, hce⟩ := e
  exact ⟨k, c⁻¹, K.inv_mem hcK, by rw [← hce, mul_inv_cancel_right]⟩

/-- The physical (smallest) Standard Model group `GaugeGroupI ⧸ ℤ₆` is literally such a quotient. -/
theorem z6_is_quotient : (GaugeGroupℤ₆ : Type) = (GaugeGroupI ⧸ gaugeGroupℤ₆SubGroup) := rfl

/-- A Standard Model bundle pushed to the physical group `GaugeGroupℤ₆`. -/
noncomputable def smZ6 (c : Fin 9 → Fin 9 → Matrix (Fin 3) (Fin 3) Custodes.QI)
    (w : Fin 9 → Fin 9 → Matrix (Fin 2) (Fin 2) Custodes.QI) (y : Fin 9 → Fin 9 → Custodes.QI) :
    Fin 9 → Fin 9 → GaugeGroupℤ₆ := fun i j => GaugeGroupℤ₆.mk (sm c w y i j)

theorem root6 (α : rootsOfUnity 6 ℂ) : ((α : ℂˣ) : ℂ) ^ 6 = 1 := by
  simpa using (mem_rootsOfUnity' 6 (α : ℂˣ)).mp α.prop

/-- Every element of the `ℤ₆` subgroup acts on hypercharge by a sixth root of unity. -/
theorem u1_of_mem {c : GaugeGroupI} (hc : c ∈ gaugeGroupℤ₆SubGroup) :
    ((GaugeGroupI.toU1 c : unitary ℂ) : ℂ) ^ 6 = 1 := by
  obtain ⟨α, rfl⟩ := (mem_gaugeGroupℤ₆SubGroup_iff c).mp hc
  simpa using root6 α

theorem su3_of_mem {c : GaugeGroupI} (hc : c ∈ gaugeGroupℤ₆SubGroup) :
    ∃ s : ℂ, s ^ 3 = 1 ∧ ((GaugeGroupI.toSU3 c : SU 3) : Matrix (Fin 3) (Fin 3) ℂ) = s • 1 := by
  obtain ⟨α, rfl⟩ := (mem_gaugeGroupℤ₆SubGroup_iff c).mp hc
  refine ⟨((α : ℂˣ) : ℂ) ^ 2, ?_, gaugeGroupℤ₆SU3OfRoot_eq_mul_id α⟩
  rw [← pow_mul]; exact root6 α

theorem hyperA_y : ((hol (liftU1 hyperA) 0 torus_y : unitary ℂ) : ℂ) = Custodes.QI.toC ⟨5/13, 12/13⟩ := by
  rw [hol_lift1 _ _ (by decide +kernel), hyper_hol.1]

theorem hyperB_y : ((hol (liftU1 hyperB) 0 torus_y : unitary ℂ) : ℂ) = Custodes.QI.toC ⟨5/13, -12/13⟩ := by
  rw [hol_lift1 _ _ (by decide +kernel), hyper_hol.2.1]

theorem toC_pow6 (q : Custodes.QI) : (Custodes.QI.toC q) ^ 6 = Custodes.QI.toC (q*q*q*q*q*q) := by
  simp only [Custodes.QI.toC_mul]; ring

theorem toC_pow3 (q : Custodes.QI) : (Custodes.QI.toC q) ^ 3 = Custodes.QI.toC (q*q*q) := by
  simp only [Custodes.QI.toC_mul]; ring

theorem toC_pow2 (q : Custodes.QI) : (Custodes.QI.toC q) ^ 2 = Custodes.QI.toC (q*q) := by
  simp only [Custodes.QI.toC_mul]; ring

/-- Every element of the `ℤ₆` subgroup acts on the weak sector by `±1`: its SU(2) part is `ᾱ³ I₂`. -/
theorem su2_of_mem {c : GaugeGroupI} (hc : c ∈ gaugeGroupℤ₆SubGroup) :
    ∃ s : ℂ, s ^ 2 = 1 ∧ ((GaugeGroupI.toSU2 c : SU 2) : Matrix (Fin 2) (Fin 2) ℂ) = s • 1 := by
  obtain ⟨α, rfl⟩ := (mem_gaugeGroupℤ₆SubGroup_iff c).mp hc
  refine ⟨star ((α : ℂˣ) : ℂ) ^ 3, ?_, gaugeGroupℤ₆SU2OfRoot_eq_mul_id α⟩
  calc (star ((α : ℂˣ) : ℂ) ^ 3) ^ 2 = star (((α : ℂˣ) : ℂ) ^ 6) := by rw [star_pow]; ring
    _ = 1 := by rw [root6, star_one]

/-- **Obstructed in the physical group.** Even modulo `ℤ₆`, no global gauge trivializes the bundle:
the sixth power of the hypercharge holonomy around `y`, a `ℤ₆` invariant, is not `1`. -/
theorem smZ6_obstructed : ¬ IsTrivial torus (smZ6 su3_g1 su2_g1 hyperA) := by
  intro h
  have h' : Cohom torus (fun i j => QuotientGroup.mk' gaugeGroupℤ₆SubGroup ((fun _ _ => (1 : GaugeGroupI)) i j))
      (fun i j => QuotientGroup.mk' gaugeGroupℤ₆SubGroup (sm su3_g1 su2_g1 hyperA i j)) := by
    simp only [map_one]; exact h
  obtain ⟨k, c, hcK, he⟩ := hol_quot h' (a := 0) (p := torus_y) (by decide +kernel) (by decide +kernel)
  rw [hol_one, mul_one, mul_inv_cancel, one_mul] at he
  have hu := congrArg (fun x => ((GaugeGroupI.toU1 x : unitary ℂ) : ℂ) ^ 6) he
  simp only [← hol_map] at hu
  change ((hol (liftU1 hyperA) 0 torus_y : unitary ℂ) : ℂ) ^ 6 = _ at hu
  rw [u1_of_mem hcK, hyperA_y, toC_pow6, ← Custodes.QI.toC_one] at hu
  have := Custodes.QI.toC_injective hu
  revert this; decide +kernel

/-- **Hypercharge, in the physical group.** Bundles that differ only in hypercharge stay
inequivalent modulo `ℤ₆`: the sixth powers of their `y`-holonomies differ. -/
theorem smZ6_hyper_inequiv :
    ¬ Cohom torus (smZ6 su3_g1 su2_g1 hyperA) (smZ6 su3_g1 su2_g1 hyperB) := by
  intro h
  obtain ⟨k, c, hcK, he⟩ := hol_quot (K := gaugeGroupℤ₆SubGroup) h (a := 0) (p := torus_y)
    (by decide +kernel) (by decide +kernel)
  have hu := congrArg GaugeGroupI.toU1 he
  simp only [map_mul, map_inv, ← hol_map] at hu
  rw [mul_right_comm (GaugeGroupI.toU1 k), mul_inv_cancel, one_mul] at hu
  have hc6 := u1_of_mem hcK
  have h6 := congrArg (fun x : unitary ℂ => (x : ℂ) ^ 6) hu
  simp only [Submonoid.coe_mul, mul_pow, hc6, mul_one] at h6
  change ((hol (liftU1 hyperB) 0 torus_y : unitary ℂ) : ℂ) ^ 6 =
    ((hol (liftU1 hyperA) 0 torus_y : unitary ℂ) : ℂ) ^ 6 at h6
  rw [hyperA_y, hyperB_y, toC_pow6, toC_pow6] at h6
  have := Custodes.QI.toC_injective h6
  revert this; decide +kernel

/-- **Colour, in the physical group.** Bundles that differ only in colour stay inequivalent modulo
`ℤ₆`: the centre multiplies an SU(3) holonomy by a cube root of unity, so the cube of the Wilson
loop is a `ℤ₆` invariant, and it differs. -/
theorem smZ6_colour_inequiv :
    ¬ Cohom torus (smZ6 su3_g1 su2_g1 hyperA) (smZ6 su3_g2 su2_g1 hyperA) := by
  intro h
  obtain ⟨k, c, hcK, he⟩ := hol_quot (K := gaugeGroupℤ₆SubGroup) h (a := 0) (p := torus_xy)
    (by decide +kernel) (by decide +kernel)
  have hu := congrArg (fun x => ((GaugeGroupI.toSU3 x : SU 3) : Matrix (Fin 3) (Fin 3) ℂ).trace) he
  simp only [map_mul, map_inv, ← hol_map] at hu
  obtain ⟨s, hs3, hs⟩ := su3_of_mem hcK
  rw [Submonoid.coe_mul, hs, Matrix.mul_smul,
    Matrix.mul_one, Matrix.trace_smul, trace_conj, smul_eq_mul] at hu
  change ((hol (liftC su3_g2) 0 torus_xy : SU 3) : Matrix (Fin 3) (Fin 3) ℂ).trace =
    s * ((hol (liftC su3_g1) 0 torus_xy : SU 3) : Matrix (Fin 3) (Fin 3) ℂ).trace at hu
  rw [hol_lift _ _ (by decide +kernel), hol_lift _ _ (by decide +kernel), Custodes.Cert.toCM_trace,
    Custodes.Cert.toCM_trace, su3_wilson.1, su3_wilson.2] at hu
  have h3 : (Custodes.QI.toC ⟨31/65, -56/65⟩) ^ 3 = (Custodes.QI.toC ⟨-1241/845, 10752/4225⟩) ^ 3 := by
    rw [hu]; linear_combination (Custodes.QI.toC ⟨-1241/845, 10752/4225⟩) ^ 3 * hs3
  rw [toC_pow3, toC_pow3] at h3
  have := Custodes.QI.toC_injective h3
  revert this; decide +kernel

/-- **Weak sector, in the physical group.** Bundles that differ only in the weak SU(2) sector stay
inequivalent modulo `ℤ₆`: the centre multiplies an SU(2) holonomy by `±1`, so the square of the
Wilson loop is a `ℤ₆` invariant, and it differs (`(-14/25)² ≠ 2²`). -/
theorem smZ6_weak_inequiv :
    ¬ Cohom torus (smZ6 su3_g1 su2_g1 hyperA) (smZ6 su3_g1 su2_g2 hyperA) := by
  intro h
  obtain ⟨k, c, hcK, he⟩ := hol_quot (K := gaugeGroupℤ₆SubGroup) h (a := 0) (p := torus_xy)
    (by decide +kernel) (by decide +kernel)
  have hu := congrArg (fun x => ((GaugeGroupI.toSU2 x : SU 2) : Matrix (Fin 2) (Fin 2) ℂ).trace) he
  simp only [map_mul, map_inv, ← hol_map] at hu
  obtain ⟨s, hs2, hs⟩ := su2_of_mem hcK
  rw [Submonoid.coe_mul, hs, Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul, trace_conj,
    smul_eq_mul] at hu
  change ((hol (liftC su2_g2) 0 torus_xy : SU 2) : Matrix (Fin 2) (Fin 2) ℂ).trace =
    s * ((hol (liftC su2_g1) 0 torus_xy : SU 2) : Matrix (Fin 2) (Fin 2) ℂ).trace at hu
  rw [hol_lift _ _ (by decide +kernel), hol_lift _ _ (by decide +kernel), Custodes.Cert.toCM_trace,
    Custodes.Cert.toCM_trace, su2_wilson.1, su2_wilson.2] at hu
  have h2 : (Custodes.QI.toC ⟨2, 0⟩) ^ 2 = (Custodes.QI.toC ⟨-14/25, 0⟩) ^ 2 := by
    rw [hu]; linear_combination (Custodes.QI.toC ⟨-14/25, 0⟩) ^ 2 * hs2
  rw [toC_pow2, toC_pow2] at h2
  have := Custodes.QI.toC_injective h2
  revert this; decide +kernel

/-! ## Every global form `GaugeGroupI ⧸ Γ`, `Γ ≤ ℤ₆` -/

/-- Equivalence modulo a smaller normal subgroup implies equivalence modulo a larger one. -/
theorem cohom_quot_mono {G : Type*} [Group G] {K L : Subgroup G} [K.Normal] [L.Normal] (hKL : K ≤ L)
    {n : ℕ} {N : Nerve n} {g g' : Fin n → Fin n → G}
    (h : Cohom N (fun i j => QuotientGroup.mk' K (g i j)) (fun i j => QuotientGroup.mk' K (g' i j))) :
    Cohom N (fun i j => QuotientGroup.mk' L (g i j)) (fun i j => QuotientGroup.mk' L (g' i j)) := by
  have := cohom_map (QuotientGroup.map K L (MonoidHom.id G) hKL) h
  simp only [QuotientGroup.mk'_apply, QuotientGroup.map_mk, MonoidHom.id_apply] at this ⊢
  exact this

/-- The four separations (obstructed; colour, weak and hypercharge pairs inequivalent) for the bundle
pushed to `GaugeGroupI ⧸ Γ`. -/
def Separated (Γ : Subgroup GaugeGroupI) [Γ.Normal] : Prop :=
    ¬ Cohom torus (fun _ _ => (1 : GaugeGroupI ⧸ Γ)) (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g1 hyperA i j)) ∧
    ¬ Cohom torus (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g1 hyperA i j))
        (fun i j => QuotientGroup.mk' Γ (sm su3_g2 su2_g1 hyperA i j)) ∧
    ¬ Cohom torus (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g1 hyperA i j))
        (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g2 hyperA i j)) ∧
    ¬ Cohom torus (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g1 hyperA i j))
        (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g1 hyperB i j))

theorem sm_quot_separated {Γ : Subgroup GaugeGroupI} [Γ.Normal] (hΓ : Γ ≤ gaugeGroupℤ₆SubGroup) :
    Separated Γ := by
  refine ⟨fun h => smZ6_obstructed ?_, fun h => smZ6_colour_inequiv (cohom_quot_mono hΓ h),
    fun h => smZ6_weak_inequiv (cohom_quot_mono hΓ h), fun h => smZ6_hyper_inequiv (cohom_quot_mono hΓ h)⟩
  have h' : Cohom torus (fun i j => QuotientGroup.mk' Γ ((fun _ _ => (1 : GaugeGroupI)) i j))
      (fun i j => QuotientGroup.mk' Γ (sm su3_g1 su2_g1 hyperA i j)) := by
    simp only [map_one]; exact h
  have := cohom_quot_mono hΓ h'
  simp only [map_one] at this
  exact this

/-- **Every global form.** The Standard Model group is `GaugeGroupI ⧸ Γ` for some `Γ ≤ ℤ₆`; for each
of Physlib's `Γ = ℤ₂, ℤ₃, ℤ₆` (and `Γ = 1`, see `sm_obstructed` etc.) the bundle is obstructed and
the colour, weak and hypercharge pairs stay inequivalent. -/
theorem sm_Z2_separated : Separated gaugeGroupℤ₂SubGroup := sm_quot_separated gaugeGroupℤ₂SubGroup_le_gaugeGroupℤ₆SubGroup
theorem sm_Z3_separated : Separated gaugeGroupℤ₃SubGroup := sm_quot_separated gaugeGroupℤ₃SubGroup_le_gaugeGroupℤ₆SubGroup
theorem sm_Z6_separated : Separated gaugeGroupℤ₆SubGroup := sm_quot_separated (le_refl gaugeGroupℤ₆SubGroup)

/-! ## Satisfiability witnesses (G4): the cited hypotheses can be met -/

/-- Realized by the Standard Model torus bundle, equivalent to itself modulo `ℤ₆`, and the loop `y`. -/
theorem hol_quot_sat : ∃ (G : Type) (_ : Group G) (K : Subgroup G) (_ : K.Normal) (n : ℕ) (N : Nerve n)
    (g g' : Fin n → Fin n → G),
    Cohom N (fun i j => QuotientGroup.mk' K (g i j)) (fun i j => QuotientGroup.mk' K (g' i j)) ∧
      ∃ (a : Fin n) (p : List (Fin n × Bool)), onEdges N a p = true ∧ endpt a p = a :=
  ⟨GaugeGroupI, inferInstance, gaugeGroupℤ₆SubGroup, inferInstance, 9, torus,
    sm su3_g1 su2_g1 hyperA, sm su3_g1 su2_g1 hyperA, ⟨fun _ => 1, fun _ _ => by simp⟩,
    0, torus_y, by decide +kernel, by decide +kernel⟩

/-- Realized by `Γ = ℤ₆` itself. -/
theorem sm_quot_separated_sat :
    ∃ (Γ : Subgroup GaugeGroupI), Γ.Normal ∧ Γ ≤ gaugeGroupℤ₆SubGroup :=
  ⟨gaugeGroupℤ₆SubGroup, inferInstance, le_refl _⟩

end PhysCheck

#print axioms PhysCheck.colour_inequiv
#print axioms PhysCheck.weak_inequiv
#print axioms PhysCheck.colour_flat
#print axioms PhysCheck.weak_flat
#print axioms PhysCheck.su3_is_physlib_factor
#print axioms PhysCheck.sm_flat
#print axioms PhysCheck.sm_obstructed
#print axioms PhysCheck.sm_colour_inequiv
#print axioms PhysCheck.sm_hyper_inequiv
#print axioms PhysCheck.sm_cohom_iff
#print axioms PhysCheck.physlib_gauge_group
#print axioms PhysCheck.smZ6_obstructed
#print axioms PhysCheck.smZ6_hyper_inequiv
#print axioms PhysCheck.smZ6_colour_inequiv
#print axioms PhysCheck.smZ6_weak_inequiv
#print axioms PhysCheck.sm_weak_inequiv
#print axioms PhysCheck.hol_quot
#print axioms PhysCheck.sm_Z2_separated
#print axioms PhysCheck.sm_Z3_separated
#print axioms PhysCheck.sm_Z6_separated
#print axioms PhysCheck.z6_is_quotient
#print axioms PhysCheck.sm_quot_separated
#print axioms PhysCheck.hyper_hol
#print axioms PhysCheck.hyper_flat
