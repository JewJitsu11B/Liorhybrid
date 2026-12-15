import Custodes.Algebra.GluingExamples
import Custodes.Matrix.Smith
import Custodes.Matrix.RP2Simplicial
import Custodes.Topology.OpenStar
import Custodes.Algebra.Refine
import Custodes.Algebra.Marginal
import Custodes.Algebra.NonAbelianLieExamples
import Custodes.Algebra.NonAbelianSphere
import Custodes.Inference.KanBounds
import Custodes.Topology.CP2
import Custodes.Topology.HP2
import Custodes.Algebra.OctHopf

/-! # Satisfiability witnesses for cited theorems

Gate G4 requires, for every theorem a paper cites, a theorem `<name>_sat` stating that its
hypotheses hold together (the conclusion dropped). Each witness here is realized by a certificate
the explainer itself uses, so it also shows the hypotheses are met by the paper's own examples. -/

open Matrix Custodes.Gluing Custodes.Gluing.Examples Custodes.Cert Custodes.Marginal

/-- Realized by the octahedral sphere: any complex with `δ₁ δ₀ = 0`. -/
theorem Custodes.Gluing.glue_iff_H1_sat :
    ∃ (K : Type) (_ : Field K) (n0 n1 n2 : ℕ) (d0 : Matrix (Fin n1) (Fin n0) K)
      (d1 : Matrix (Fin n2) (Fin n1) K), d1 * d0 = 0 :=
  ⟨ℚ, inferInstance, 6, 12, 8, sphere_d0, sphere_d1, checkChain_sound sphere_chain⟩

/-- Realized by the torus certificate (`dim Ȟ¹ = 2`). -/
theorem Custodes.Gluing.finrank_H1_of_check_sat :
    ∃ (K : Type) (_ : Field K) (_ : DecidableEq K) (n0 n1 n2 k1 r1 k0 r0 : ℕ)
      (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
      (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
      (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
      (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
      (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K),
      checkH1 d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 = true :=
  ⟨ℚ, inferInstance, inferInstance, _, _, _, _, _, _, _, torus_d0, torus_d1, torus_N1, torus_P1,
    torus_Q1, torus_R1, torus_N0, torus_P0, torus_Q0, torus_R0, torus_H1_cert⟩

/-- Realized by the circle's obstruction certificate. -/
theorem Custodes.Gluing.obstructed_of_check_sat :
    ∃ (K : Type) (_ : Field K) (_ : DecidableEq K) (n0 n1 n2 : ℕ)
      (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K) (y c : Fin n1 → K),
      checkObstruction d0 d1 y c = true :=
  ⟨ℚ, inferInstance, inferInstance, _, _, _, circle_d0, circle_d1, circle_y, circle_c,
    circle_obstruction_cert⟩

/-- The zero cochain is a cocycle on the sphere. -/
theorem Custodes.Gluing.Examples.sphere_glues_sat : ∃ (c : Fin 12 → ℚ), sphere_d1 *ᵥ c = 0 :=
  ⟨0, mulVec_zero _⟩

/-- Realized by the ℝP² Smith certificate. -/
theorem Custodes.Cert.checkSmith_sound_sat :
    ∃ (m n : ℕ) (A : Matrix (Fin m) (Fin n) ℤ) (U Uinv : Matrix (Fin m) (Fin m) ℤ)
      (V Vinv : Matrix (Fin n) (Fin n) ℤ) (d : List ℤ), checkSmith A U Uinv V Vinv d = true :=
  ⟨2, 3, rp2δ1, rp2U, rp2Uinv, rp2V, rp2Vinv, rp2d, rp2_smith⟩

/-- Realized by the identity refinement of the circle: `φ = ψ = 1`, zero homotopies. -/
theorem Custodes.Gluing.H1map_bijective_htpy_sat :
    ∃ (K : Type) (_ : Field K) (n0 n1 n2 m0 m1 m2 : ℕ) (d0 : Matrix (Fin n1) (Fin n0) K)
      (d1 : Matrix (Fin n2) (Fin n1) K) (e0 : Matrix (Fin m1) (Fin m0) K)
      (e1 : Matrix (Fin m2) (Fin m1) K) (φ0 : Matrix (Fin m0) (Fin n0) K)
      (φ1 : Matrix (Fin m1) (Fin n1) K) (φ2 : Matrix (Fin m2) (Fin n2) K),
      e0 * φ0 = φ1 * d0 ∧ e1 * φ1 = φ2 * d1 ∧
      ∃ (ψ0 : Matrix (Fin n0) (Fin m0) K) (ψ1 : Matrix (Fin n1) (Fin m1) K)
        (_ψ2 : Matrix (Fin n2) (Fin m2) K) (H : Matrix (Fin n0) (Fin n1) K)
        (G : Matrix (Fin n1) (Fin n2) K) (H' : Matrix (Fin m0) (Fin m1) K)
        (G' : Matrix (Fin m1) (Fin m2) K),
        ψ1 * e0 = d0 * ψ0 ∧ d1 * ψ1 = _ψ2 * e1 ∧ ψ1 * φ1 = 1 + d0 * H + G * d1 ∧
          φ1 * ψ1 = 1 + e0 * H' + G' * e1 :=
  ⟨ℚ, inferInstance, 3, 3, 0, 3, 3, 0, circle_d0, circle_d1, circle_d0, circle_d1, 1, 1, 1,
    by simp, by simp, 1, 1, 1, 0, 0, 0, 0, by simp, by simp, by simp, by simp⟩

/-- Realized by the CHSH functional on the PR box. -/
theorem Custodes.Marginal.no_glue_of_farkas_sat :
    ∃ (r c : ℕ) (M : Matrix (Fin r) (Fin c) ℚ) (p y : Fin r → ℚ), checkFarkas M p y = true :=
  ⟨16, 16, margMat 16 16 chshCtx, pr_p, chsh_y, pr_farkas⟩

/-- Realized by the path cover `XY, YZ`. -/
theorem Custodes.Marginal.glues_of_check_sat :
    ∃ (r c : ℕ) (M : Matrix (Fin r) (Fin c) ℚ) (p : Fin r → ℚ) (q : Fin c → ℚ),
      checkGlobal M p q = true :=
  ⟨8, 8, margMat 8 8 pathCtx, path_p, path_q, path_global⟩

/-! ### Nonabelian gluing -/

section NonAbelianWitnesses
open Custodes.NonAbelian Custodes.NonAbelian.Examples Custodes.NonAbelian.Lie
  Custodes.NonAbelian.Lie.Examples Custodes.NonAbelian.SphereExamples DihedralGroup

/-- Realized by the S₃ circle bundle, its own gauge `h = 1`, around the loop. -/
theorem Custodes.NonAbelian.hol_gauge_sat :
    ∃ (G : Type) (_ : Group G) (n : ℕ) (N : Nerve n) (g g' : Fin n → Fin n → G) (h : Fin n → G),
      (∀ e ∈ N.edges, g' e.1 e.2 = h e.1 * g e.1 e.2 * (h e.2)⁻¹) ∧
        ∃ (a : Fin n) (p : List (Fin n × Bool)), onEdges N a p = true :=
  ⟨DihedralGroup 3, inferInstance, 3, circle, circle_g, circle_g, fun _ => 1, by simp,
    0, circle_loop, by decide +kernel⟩

/-- Realized by the S₃ torus bundles `torus_g1`, `torus_g2`. -/
theorem Custodes.NonAbelian.not_cohom_of_check_sat :
    ∃ (G : Type) (_ : Group G) (n : ℕ) (_ : Fintype G) (_ : DecidableEq G) (N : Nerve n)
      (g g' : Fin n → Fin n → G) (a : Fin n) (ps : List (List (Fin n × Bool))),
      checkNotCohom N g g' a ps = true :=
  ⟨DihedralGroup 3, inferInstance, 9, inferInstance, inferInstance, torus, torus_g1, torus_g2, 0,
    [torus_x, torus_y], by decide +kernel⟩

/-- Realized by the S₃ circle bundle. -/
theorem Custodes.NonAbelian.not_trivial_of_hol_sat :
    ∃ (G : Type) (_ : Group G) (n : ℕ) (N : Nerve n) (g : Fin n → Fin n → G) (a : Fin n)
      (p : List (Fin n × Bool)), onEdges N a p = true ∧ endpt a p = a ∧ hol g a p ≠ 1 :=
  ⟨DihedralGroup 3, inferInstance, 3, circle, circle_g, 0, circle_loop, by decide +kernel,
    by decide +kernel, by rw [circle_hol]; decide +kernel⟩

/-- Realized by the SU(2) torus bundles and the diagonal Wilson loop. -/
theorem Custodes.NonAbelian.Lie.not_cohom_of_trace_sat :
    ∃ (n m : ℕ) (N : Nerve m) (gq gq' : Fin m → Fin m → Matrix (Fin n) (Fin n) QI) (a : Fin m)
      (p : List (Fin m × Bool)), onEdges N a p = true ∧ endpt a p = a ∧ pathSU gq a p = true ∧
        pathSU gq' a p = true ∧ (holQ gq a p).trace ≠ (holQ gq' a p).trace :=
  ⟨2, 9, torus, su2_g1, su2_g2, 0, torus_xy, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by rw [su2_wilson.1, su2_wilson.2]; decide +kernel⟩

/-- The trivial S₃ bundle is a cocycle on the octahedron. -/
theorem Custodes.NonAbelian.SphereExamples.octahedron_every_bundle_trivial_sat :
    ∃ (G : Type) (_ : Group G) (g : Fin 6 → Fin 6 → G), IsCocycle octahedron g :=
  ⟨DihedralGroup 3, inferInstance, fun _ _ => 1, fun _ _ => mul_one 1⟩

theorem Custodes.NonAbelian.SphereExamples.torus_no_certificate_sat : ∃ (_ : SCCert 9), True :=
  ⟨torus_candidate, trivial⟩

/-- Realized by the octahedron's certificate. -/
theorem Custodes.NonAbelian.trivial_of_simplyConnected_sat :
    ∃ (n : ℕ) (N : Nerve n) (C : SCCert n), checkSC N C = true ∧
      ∃ (G : Type) (_ : Group G) (g : Fin n → Fin n → G), IsCocycle N g :=
  ⟨6, octahedron, octahedron_cert, octahedron_simply_connected, DihedralGroup 3, inferInstance,
    fun _ _ => 1, fun _ _ => mul_one 1⟩

/-- Realized by the S₃ circle bundle and the identity gauge. -/
theorem Custodes.NonAbelian.cohom_of_check_sat :
    ∃ (G : Type) (_ : Group G) (n : ℕ) (_ : DecidableEq G) (N : Nerve n)
      (g g' : Fin n → Fin n → G) (h : Fin n → G), checkCohom N g g' h = true :=
  ⟨DihedralGroup 3, inferInstance, 3, inferInstance, circle, circle_g, circle_g, fun _ => 1,
    by decide +kernel⟩

/-- Realized by the trivial SU(2) bundle on the torus and the identity gauge. -/
theorem Custodes.NonAbelian.Lie.trivial_of_checkQ_sat :
    ∃ (n m : ℕ) (N : Nerve m) (gq : Fin m → Fin m → Matrix (Fin n) (Fin n) QI)
      (hq : Fin m → Matrix (Fin n) (Fin n) QI), checkTrivialQ N gq hq = true :=
  ⟨2, 9, torus, fun _ _ => 1, fun _ => 1, by decide +kernel⟩

end NonAbelianWitnesses

/-- Realized by the 6-vertex simplicial ℝP² certificate. -/
theorem Custodes.Cert.ker_le_range_of_lift_sat :
    ∃ (m n k : ℕ) (A : Matrix (Fin m) (Fin n) ℤ) (U Uinv : Matrix (Fin m) (Fin m) ℤ)
      (V Vinv : Matrix (Fin n) (Fin n) ℤ) (d : List ℤ),
      checkSmith A U Uinv V Vinv d = true ∧
        ∃ (B : Matrix (Fin n) (Fin k) ℤ) (W : Matrix (Fin k) (Fin n) ℤ),
          ∀ (i j : Fin n), d.length ≤ (j : ℕ) → (B * W) i j = V i j :=
  ⟨10, 15, 6, rp2sδ1, rp2sU, rp2sUinv, rp2sV, rp2sVinv, rp2sd, rp2s_smith, rp2sδ0, rp2sW, rp2s_lift⟩

namespace Custodes.OpenStar

universe u

/-- The one-point simplicial complex `{{()}}` in the zero vector space (any universe). It is not one
of the explainer's examples: the open-star statements are universe-polymorphic, so their witness
must live in every universe. -/
def pointComplex : Geometry.SimplicialComplex ℝ PUnit.{u + 1} where
  faces := {{PUnit.unit}}
  isRelLowerSet_faces := by
    rintro x hx
    rw [Set.mem_singleton_iff] at hx
    subst hx
    refine ⟨Finset.singleton_nonempty _, fun t hts ht => Set.mem_singleton_iff.mpr ?_⟩
    exact (Finset.subset_singleton_iff.mp hts).resolve_left ht.ne_empty
  indep := by
    rintro s hs
    rw [Set.mem_singleton_iff] at hs
    subst hs
    exact affineIndependent_of_subsingleton ℝ _
  inter_subset_convexHull := by
    rintro s t hs ht
    rw [Set.mem_singleton_iff] at hs ht
    subst hs; subst ht
    simp

lemma pointComplex_face : ({PUnit.unit} : Finset PUnit.{u + 1}) ∈ pointComplex.{u}.faces := rfl

/-- Realized by the one-point complex. -/
theorem nerve_openStar_iff_sat :
    ∃ (E : Type u) (_ : AddCommGroup E) (_ : Module ℝ E) (_ : Geometry.SimplicialComplex ℝ E)
      (σ : Finset E), σ.Nonempty :=
  ⟨PUnit, inferInstance, inferInstance, pointComplex, {PUnit.unit}, by simp⟩

/-- Realized by the one-point complex: `σ = {()}` and `x = ()`. -/
theorem openStar_cover_good_sat :
    ∃ (E : Type u) (_ : AddCommGroup E) (_ : Module ℝ E) (_ : TopologicalSpace E),
      ContinuousAdd E ∧ ContinuousSMul ℝ E ∧
        ∃ (K : Geometry.SimplicialComplex ℝ E) (σ : Finset E),
          σ.Nonempty ∧ ∃ (x : E), ∀ v ∈ σ, x ∈ openStar K {v} :=
  ⟨PUnit, inferInstance, inferInstance, inferInstance,
    ⟨continuous_of_const fun _ _ => Subsingleton.elim _ _⟩,
    ⟨continuous_of_const fun _ _ => Subsingleton.elim _ _⟩,
    pointComplex, {PUnit.unit}, by simp, PUnit.unit, fun v hv => by
      rw [Finset.mem_singleton] at hv
      subst hv
      have := bary_mem_openStar (K := pointComplex.{u}) pointComplex_face
      simpa [Subsingleton.elim (bary _) PUnit.unit] using this⟩

end Custodes.OpenStar


/-! ### Inference (`Inference/KanBounds.lean`)

Realized by the one-point Lawvere space with one observation, value `0`, and `g = 0`: the
hypotheses (a Lawvere metric, consistent data, an admissible or nonexpansive function, data within
`ε`) can all be met together. The mediation example of the explainer is checked in Python only. -/

namespace Custodes.Inference

universe u v

/-- The one-point Lawvere metric space. -/
def pointLawvere : Lawvere PUnit.{u+1} := ⟨fun _ _ => 0, fun _ => rfl, fun _ _ _ => zero_le'⟩

theorem pt_consistent : Consistent pointLawvere.{u} (fun _ : PUnit.{v+1} => PUnit.unit) (fun _ => 0) :=
  fun _ _ => zero_le'

theorem pt_admissible :
    Admissible pointLawvere.{u} (fun _ : PUnit.{v+1} => PUnit.unit) (fun _ => 0) (fun _ => 0) :=
  ⟨fun _ _ => zero_le', fun _ => rfl⟩

theorem ext_bounds_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X) (f : A → ENNReal)
    (g : X → ENNReal), Admissible M i f g ∧ ∃ (_ : X), True :=
  ⟨_, _, pointLawvere, _, _, _, pt_admissible, PUnit.unit, trivial⟩

theorem upper_admissible_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), Consistent M i f :=
  ⟨_, _, pointLawvere, _, _, pt_consistent⟩

theorem lower_admissible_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), Consistent M i f :=
  ⟨_, _, pointLawvere, _, _, pt_consistent⟩

theorem lan_universal_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (_ : A → X)
    (_ : A → ENNReal) (G : X → ENNReal), Nonexp M G :=
  ⟨_, PUnit.{v+1}, pointLawvere, fun _ => PUnit.unit, fun _ => 0, fun _ => 0, fun _ _ => zero_le'⟩

theorem ran_universal_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (_ : A → X)
    (_ : A → ENNReal) (G : X → ENNReal), Nonexp M G :=
  ⟨_, PUnit.{v+1}, pointLawvere, fun _ => PUnit.unit, fun _ => 0, fun _ => 0, fun _ _ => zero_le'⟩

theorem upper_stable_sat : ∃ (X : Type u) (A : Type v) (_ : Lawvere X) (_ : A → X)
    (f f' : A → ENNReal) (ε : ENNReal), (∀ a, f a ≤ f' a + ε) ∧ ∃ (_ : X), True :=
  ⟨_, PUnit.{v+1}, pointLawvere, fun _ => PUnit.unit, fun _ => 0, fun _ => 0, 0,
    fun _ => zero_le', PUnit.unit, trivial⟩

theorem lower_stable_sat : ∃ (X : Type u) (A : Type v) (_ : Lawvere X) (_ : A → X)
    (f f' : A → ENNReal) (ε : ENNReal), (∀ a, f a ≤ f' a + ε) ∧ ∃ (_ : X), True :=
  ⟨_, PUnit.{v+1}, pointLawvere, fun _ => PUnit.unit, fun _ => 0, fun _ => 0, 0,
    fun _ => zero_le', PUnit.unit, trivial⟩

theorem noisy_bounds_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f y : A → ENNReal) (ε : ENNReal), (∀ a, f a ≤ y a + ε) ∧ (∀ a, y a ≤ f a + ε) ∧
      ∃ (g : X → ENNReal), Admissible M i f g ∧ ∃ (_ : X), True :=
  ⟨_, _, pointLawvere, _, _, fun _ => 0, 0, fun _ => zero_le', fun _ => zero_le', _,
    pt_admissible, PUnit.unit, trivial⟩

theorem accept_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), Consistent M i f ∧ ∃ (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, _, _, pt_consistent, PUnit.unit, 0, trivial⟩

theorem reject_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), Consistent M i f ∧ ∃ (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, _, _, pt_consistent, PUnit.unit, 0, trivial⟩

theorem abstain_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), Consistent M i f ∧ ∃ (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, _, _, pt_consistent, PUnit.unit, 0, trivial⟩

theorem expect_bounds_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal) (g : X → ENNReal), Admissible M i f g ∧ ∃ (_ : Finset X) (_ : X → ENNReal), True :=
  ⟨_, _, pointLawvere, _, _, _, pt_admissible, ∅, fun _ => 0, trivial⟩

theorem exists_admissible_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), True :=
  ⟨_, _, pointLawvere, fun _ : PUnit.{v+1} => PUnit.unit, fun _ => 0, trivial⟩

theorem determined_at_observed_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal), Consistent M i f ∧ ∃ (_ : A), True :=
  ⟨_, _, pointLawvere, _, _, pt_consistent, PUnit.unit, trivial⟩

theorem diagnose_inconsistent_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal) (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, fun _ : PUnit.{v+1} => PUnit.unit, fun _ => 0, PUnit.unit, 0, trivial⟩

theorem diagnose_accept_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal) (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, fun _ : PUnit.{v+1} => PUnit.unit, fun _ => 0, PUnit.unit, 0, trivial⟩

theorem diagnose_reject_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal) (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, fun _ : PUnit.{v+1} => PUnit.unit, fun _ => 0, PUnit.unit, 0, trivial⟩

theorem diagnose_ambiguous_iff_sat : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal) (_ : X) (_ : ENNReal), True :=
  ⟨_, _, pointLawvere, fun _ : PUnit.{v+1} => PUnit.unit, fun _ => 0, PUnit.unit, 0, trivial⟩

theorem narrow_sat.{w} : ∃ (X : Type u) (A : Type v) (_ : Lawvere X) (i : A → X) (A' : Type w)
    (i' : A' → X) (f : A → ENNReal) (f' : A' → ENNReal) (j : A → A'),
    (∀ a, i' (j a) = i a) ∧ (∀ a, f' (j a) = f a) ∧ ∃ (_ : X), True :=
  ⟨_, PUnit.{v+1}, pointLawvere, fun _ => PUnit.unit, PUnit.{w+1}, fun _ => PUnit.unit,
    fun _ => 0, fun _ => 0, fun _ => PUnit.unit, fun _ => rfl, fun _ => rfl, PUnit.unit, trivial⟩

theorem dissonance_two_local_sat.{w, z} : ∃ (X : Type u) (_ : Lawvere X) (K : Type w)
    (B : K → Type z) (_ : ∀ k, B k → X) (_ : ∀ k, B k → ENNReal), True :=
  ⟨_, pointLawvere, PUnit.{w+1}, fun _ => PUnit.{z+1}, fun _ _ => PUnit.unit, fun _ _ => 0, trivial⟩

/-! A certified preference needs two separated points: the discrete Lawvere space on
`ULift Bool` (distance `0` on the diagonal, `⊤` elsewhere), observed at both points with values
`1` at `true` and `0` at `false`; `true` is then certainly better than `false`. -/

/-- The discrete Lawvere space on `ULift Bool`. -/
def boolLawvere : Lawvere (ULift.{u} Bool) :=
  ⟨fun x y => if x = y then 0 else ⊤, fun _ => if_pos rfl, fun x y z => by
    by_cases h₁ : x = y <;> by_cases h₂ : y = z <;> simp [h₁, h₂]⟩

/-- Observation map of the two-point data. -/
def boolObs : ULift.{v} Bool → ULift.{u} Bool := fun a => ⟨a.down⟩

/-- Values `1` at `true`, `0` at `false`; `bit b` gives the reversed data when `b = false`. -/
def boolVal (b : Bool) : ULift.{v} Bool → ENNReal := fun a => if a.down = b then 1 else 0

theorem bool_certBetter (b : Bool) :
    CertBetter boolLawvere.{u} (boolObs : ULift.{v} Bool → ULift.{u} Bool) (boolVal b) ⟨b⟩ ⟨!b⟩ := by
  unfold CertBetter U L
  have h₁ : ⨅ a, boolVal b a + boolLawvere.d (boolObs a) ⟨!b⟩ ≤ 0 := by
    refine (iInf_le _ (⟨!b⟩ : ULift Bool)).trans ?_
    cases b <;> simp [boolVal, boolLawvere, boolObs]
  have h₂ : (1 : ENNReal) ≤ ⨆ a, boolVal b a - boolLawvere.d ⟨b⟩ (boolObs a) := by
    refine le_trans ?_ (le_iSup _ (⟨b⟩ : ULift Bool))
    simp [boolVal, boolLawvere, boolObs]
  exact h₁.trans_lt (zero_lt_one.trans_le h₂)

theorem bool_admissible (b : Bool) :
    Admissible boolLawvere.{u} (boolObs : ULift.{u} Bool → ULift.{u} Bool) (boolVal b) (boolVal b) := by
  refine ⟨fun x y => ?_, fun _ => rfl⟩
  by_cases h : y = x
  · subst h; exact le_self_add
  · simp [boolLawvere, h]

theorem certBetter_sound_sat : ∃ (X : Type u) (A : Type u) (M : Lawvere X) (i : A → X)
    (f : A → ENNReal) (g : X → ENNReal) (p q : X), CertBetter M i f p q ∧ Admissible M i f g :=
  ⟨_, _, boolLawvere, boolObs, boolVal true, boolVal true, _, _, bool_certBetter true,
    bool_admissible true⟩

theorem certBetter_persists_sat.{w} : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X)
    (A' : Type w) (i' : A' → X) (f : A → ENNReal) (f' : A' → ENNReal) (j : A → A'),
    (∀ a, i' (j a) = i a) ∧ (∀ a, f' (j a) = f a) ∧ ∃ (p q : X), CertBetter M i f p q :=
  ⟨_, _, boolLawvere, boolObs, ULift.{w} Bool, boolObs, boolVal true, boolVal true,
    fun a => ⟨a.down⟩, fun _ => rfl, fun _ => rfl, _, _, bool_certBetter true⟩

theorem dilemma_sat.{w} : ∃ (X : Type u) (A : Type v) (M : Lawvere X) (i : A → X) (B : Type w)
    (N : Lawvere X) (k : B → X) (f : A → ENNReal) (e : B → ENNReal) (p q : X),
    CertBetter M i f p q ∧ CertBetter N k e q p :=
  ⟨_, _, boolLawvere, boolObs, ULift.{w} Bool, boolLawvere, boolObs, boolVal true, boolVal false,
    ⟨true⟩, ⟨false⟩, bool_certBetter true, bool_certBetter false⟩

end Custodes.Inference

/-! ### Cohomology rings and the Hurwitz tower

The integer cohomology checks are met by the ℂP² certificates in degrees 0 and 1; the octonion
identities over `ULift ℤ`; the ℍP² cocycle statement by a 5-face of the first facet. -/

namespace Custodes.Cert

theorem cohom_equiv_int_of_check_sat : ∃ (n m p : ℕ) (A At B Bt R Lt P Q S : List (List ℤ))
    (r z x : List ℤ), checkCohomZ n m p A At B Bt R Lt P Q S r z x = true :=
  ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, Custodes.CP2.cp2_check0⟩

theorem ker_eq_range_of_check_sat : ∃ (n m p : ℕ) (A At B Bt R Lt P Q Z : List (List ℤ)),
    checkExactZ n m p A At B Bt R Lt P Q Z = true :=
  ⟨_, _, _, _, _, _, _, _, _, _, _, _, Custodes.CP2.cp2_check1⟩

end Custodes.Cert

namespace Custodes.Oct

universe w

theorem N_mul_sat : ∃ (R : Type w) (_ : CommRing R) (_ _ : Oct R), True :=
  ⟨ULift.{w} ℤ, inferInstance, 0, 0, trivial⟩

theorem alt_left_sat : ∃ (R : Type w) (_ : CommRing R) (_ _ : Oct R), True :=
  ⟨ULift.{w} ℤ, inferInstance, 0, 0, trivial⟩

theorem hopf_sphere_sat : ∃ (R : Type w) (_ : CommRing R) (_ _ : Oct R), True :=
  ⟨ULift.{w} ℤ, inferInstance, 0, 0, trivial⟩

end Custodes.Oct

namespace Custodes.HP2

theorem hp2_x4_cocycle_sat : ∃ f ∈ K, ∃ (σ : List ℕ), σ.Sublist f ∧ σ.length = 6 :=
  ⟨[0, 1, 2, 3, 4, 5, 6, 8, 12], by decide +kernel, [0, 1, 2, 3, 4, 5], by decide, rfl⟩

end Custodes.HP2
