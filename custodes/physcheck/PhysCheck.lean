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
