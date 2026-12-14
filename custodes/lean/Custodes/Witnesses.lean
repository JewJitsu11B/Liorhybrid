import Custodes.Algebra.GluingExamples
import Custodes.Matrix.Smith
import Custodes.Algebra.Refine
import Custodes.Algebra.Marginal
import Custodes.Algebra.NonAbelianLieExamples
import Custodes.Algebra.NonAbelianSphere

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
