import Challenge.Custodes_Algebra_Gluing
-- Challenge definitions mirroring Custodes.Algebra.Refine, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Refinement isomorphisms on Ȟ¹, certified

Resolution is enough once refining no longer changes the answer. Let `X'` refine `X` (e.g. its
barycentric subdivision) with cochain complexes `C⁰ →d₀ C¹ →d₁ C²` for `X` and `e₀, e₁` for `X'`.
A cochain map `φ : C(X) → C(X')` (the pullback along a vertex map `X' → X` that sends each new vertex
to a vertex of its carrier) induces `H1map : Ȟ¹(X) → Ȟ¹(X')`.

`refine_bijective`: if a certificate checks, that *specific* map is a bijection. The certificate:
* `e₀ φ₀ = φ₁ d₀`, `e₁ φ₁ = φ₂ d₁` (φ is a cochain map);
* `ψ₁ e₀ = d₀ ψ₀` and `ψ₁ φ₁ = 1 + d₀ H + G d₁` (a back-map and a cochain homotopy: `ψ φ` is the
  identity on Ȟ¹, so `H1map` is injective);
* `checkH1` certificates for both complexes giving the same `dim Ȟ¹`, so injective ⇒ bijective.

An abstract isomorphism would follow from equal dimensions alone and say nothing; the content is
that the map induced by refinement is the isomorphism. -/

namespace Custodes.Gluing

open Matrix Module

variable {K : Type*} [Field K] [DecidableEq K] {n0 n1 n2 m0 m1 m2 : ℕ}

omit [DecidableEq K] in
lemma mem_ker_iff {m n : ℕ} {A : Matrix (Fin m) (Fin n) K} {x : Fin n → K} :
    x ∈ LinearMap.ker (toLin' A) ↔ A *ᵥ x = 0 := sorry
/-- The map `Ȟ¹(X) → Ȟ¹(X')` induced by a cochain map `φ`. -/
def H1map (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (e0 : Matrix (Fin m1) (Fin m0) K) (e1 : Matrix (Fin m2) (Fin m1) K)
    (φ0 : Matrix (Fin m0) (Fin n0) K) (φ1 : Matrix (Fin m1) (Fin n1) K)
    (φ2 : Matrix (Fin m2) (Fin n2) K) (h0 : e0 * φ0 = φ1 * d0) (h1 : e1 * φ1 = φ2 * d1) :
    H1 d0 d1 →ₗ[K] H1 e0 e1 :=
  Submodule.mapQ _ _
    ((toLin' φ1).restrict (p := LinearMap.ker (toLin' d1)) (q := LinearMap.ker (toLin' e1))
      (fun c hc => by
        rw [mem_ker_iff] at hc ⊢
        rw [toLin'_apply, mulVec_mulVec, h1, ← mulVec_mulVec, hc, mulVec_zero]))
    (by
      rintro ⟨x, hx⟩ ⟨t, ht⟩
      refine ⟨φ0 *ᵥ t, ?_⟩
      simp only [toLin'_apply] at ht ⊢
      simp only [LinearMap.restrict_apply, Submodule.coe_subtype, toLin'_apply]
      rw [mulVec_mulVec, h0, ← mulVec_mulVec, ht]
      rfl)

omit [DecidableEq K] in
lemma H1map_injective {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    {e0 : Matrix (Fin m1) (Fin m0) K} {e1 : Matrix (Fin m2) (Fin m1) K}
    {φ0 : Matrix (Fin m0) (Fin n0) K} {φ1 : Matrix (Fin m1) (Fin n1) K}
    {φ2 : Matrix (Fin m2) (Fin n2) K} (h0 : e0 * φ0 = φ1 * d0) (h1 : e1 * φ1 = φ2 * d1)
    {ψ0 : Matrix (Fin n0) (Fin m0) K} {ψ1 : Matrix (Fin n1) (Fin m1) K}
    {H : Matrix (Fin n0) (Fin n1) K} {G : Matrix (Fin n1) (Fin n2) K}
    (hψ : ψ1 * e0 = d0 * ψ0) (hh : ψ1 * φ1 = 1 + d0 * H + G * d1) :
    Function.Injective (H1map d0 d1 e0 e1 φ0 φ1 φ2 h0 h1) := sorry
omit [DecidableEq K] in
/-- Surjectivity from a back-map that is a cochain map in degree 1 and a homotopy `φ ψ ≃ 1`. -/
lemma H1map_surjective {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    {e0 : Matrix (Fin m1) (Fin m0) K} {e1 : Matrix (Fin m2) (Fin m1) K}
    {φ0 : Matrix (Fin m0) (Fin n0) K} {φ1 : Matrix (Fin m1) (Fin n1) K}
    {φ2 : Matrix (Fin m2) (Fin n2) K} (h0 : e0 * φ0 = φ1 * d0) (h1 : e1 * φ1 = φ2 * d1)
    {ψ1 : Matrix (Fin n1) (Fin m1) K} {ψ2 : Matrix (Fin n2) (Fin m2) K}
    {H' : Matrix (Fin m0) (Fin m1) K} {G' : Matrix (Fin m1) (Fin m2) K}
    (hψ : d1 * ψ1 = ψ2 * e1) (hh : φ1 * ψ1 = 1 + e0 * H' + G' * e1) :
    Function.Surjective (H1map d0 d1 e0 e1 φ0 φ1 φ2 h0 h1) := sorry
omit [DecidableEq K] in
/-- **Refinement isomorphism from a cochain homotopy equivalence.** No dimension certificates:
`ψ φ ≃ 1` on `X` gives injectivity, `φ ψ ≃ 1` on `X'` gives surjectivity. -/
lemma H1map_bijective_htpy_challenge_stmt {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    {e0 : Matrix (Fin m1) (Fin m0) K} {e1 : Matrix (Fin m2) (Fin m1) K}
    {φ0 : Matrix (Fin m0) (Fin n0) K} {φ1 : Matrix (Fin m1) (Fin n1) K}
    {φ2 : Matrix (Fin m2) (Fin n2) K} (h0 : e0 * φ0 = φ1 * d0) (h1 : e1 * φ1 = φ2 * d1)
    {ψ0 : Matrix (Fin n0) (Fin m0) K} {ψ1 : Matrix (Fin n1) (Fin m1) K}
    {ψ2 : Matrix (Fin n2) (Fin m2) K}
    {H : Matrix (Fin n0) (Fin n1) K} {G : Matrix (Fin n1) (Fin n2) K}
    {H' : Matrix (Fin m0) (Fin m1) K} {G' : Matrix (Fin m1) (Fin m2) K}
    (hψ0 : ψ1 * e0 = d0 * ψ0) (hψ1 : d1 * ψ1 = ψ2 * e1)
    (hl : ψ1 * φ1 = 1 + d0 * H + G * d1) (hr : φ1 * ψ1 = 1 + e0 * H' + G' * e1) :
    Function.Bijective (H1map d0 d1 e0 e1 φ0 φ1 φ2 h0 h1) := sorry
/-- Certificate that refinement induces an isomorphism on `Ȟ¹`. -/
def checkRefine {k1 r1 k0 r0 k1' r1' k0' r0' : ℕ}
    (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (e0 : Matrix (Fin m1) (Fin m0) K) (e1 : Matrix (Fin m2) (Fin m1) K)
    (φ0 : Matrix (Fin m0) (Fin n0) K) (φ1 : Matrix (Fin m1) (Fin n1) K)
    (φ2 : Matrix (Fin m2) (Fin n2) K)
    (ψ0 : Matrix (Fin n0) (Fin m0) K) (ψ1 : Matrix (Fin n1) (Fin m1) K)
    (H : Matrix (Fin n0) (Fin n1) K) (G : Matrix (Fin n1) (Fin n2) K)
    (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
    (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
    (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
    (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K)
    (N1' : Matrix (Fin m1) (Fin k1') K) (P1' : Matrix (Fin k1') (Fin m1) K)
    (Q1' : Matrix (Fin m1) (Fin r1') K) (R1' : Matrix (Fin r1') (Fin m2) K)
    (N0' : Matrix (Fin m0) (Fin k0') K) (P0' : Matrix (Fin k0') (Fin m0) K)
    (Q0' : Matrix (Fin m0) (Fin r0') K) (R0' : Matrix (Fin r0') (Fin m1) K) : Bool :=
  decide (e0 * φ0 = φ1 * d0) && decide (e1 * φ1 = φ2 * d1) && decide (ψ1 * e0 = d0 * ψ0) &&
    decide (ψ1 * φ1 = 1 + d0 * H + G * d1) &&
    checkH1 d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 && checkH1 e0 e1 N1' P1' Q1' R1' N0' P0' Q0' R0' &&
    decide (k1 - r0 = k1' - r0')

section
variable {k1 r1 k0 r0 k1' r1' k0' r0' : ℕ}
    {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    {e0 : Matrix (Fin m1) (Fin m0) K} {e1 : Matrix (Fin m2) (Fin m1) K}
    {φ0 : Matrix (Fin m0) (Fin n0) K} {φ1 : Matrix (Fin m1) (Fin n1) K}
    {φ2 : Matrix (Fin m2) (Fin n2) K}
    {ψ0 : Matrix (Fin n0) (Fin m0) K} {ψ1 : Matrix (Fin n1) (Fin m1) K}
    {H : Matrix (Fin n0) (Fin n1) K} {G : Matrix (Fin n1) (Fin n2) K}
    {N1 : Matrix (Fin n1) (Fin k1) K} {P1 : Matrix (Fin k1) (Fin n1) K}
    {Q1 : Matrix (Fin n1) (Fin r1) K} {R1 : Matrix (Fin r1) (Fin n2) K}
    {N0 : Matrix (Fin n0) (Fin k0) K} {P0 : Matrix (Fin k0) (Fin n0) K}
    {Q0 : Matrix (Fin n0) (Fin r0) K} {R0 : Matrix (Fin r0) (Fin n1) K}
    {N1' : Matrix (Fin m1) (Fin k1') K} {P1' : Matrix (Fin k1') (Fin m1) K}
    {Q1' : Matrix (Fin m1) (Fin r1') K} {R1' : Matrix (Fin r1') (Fin m2) K}
    {N0' : Matrix (Fin m0) (Fin k0') K} {P0' : Matrix (Fin k0') (Fin m0) K}
    {Q0' : Matrix (Fin m0) (Fin r0') K} {R0' : Matrix (Fin r0') (Fin m1) K}

lemma checkRefine_facts (h : checkRefine d0 d1 e0 e1 φ0 φ1 φ2 ψ0 ψ1 H G N1 P1 Q1 R1 N0 P0 Q0 R0
      N1' P1' Q1' R1' N0' P0' Q0' R0' = true) :
    e0 * φ0 = φ1 * d0 ∧ e1 * φ1 = φ2 * d1 ∧ ψ1 * e0 = d0 * ψ0 ∧
      ψ1 * φ1 = 1 + d0 * H + G * d1 ∧ finrank K (H1 d0 d1) = finrank K (H1 e0 e1) := sorry
/-- **Certified refinement isomorphism.** The map on `Ȟ¹` induced by the refinement cochain map is
a bijection: refining the cover neither creates nor destroys a gluing obstruction. -/
lemma refine_bijective (h : checkRefine d0 d1 e0 e1 φ0 φ1 φ2 ψ0 ψ1 H G N1 P1 Q1 R1 N0 P0 Q0 R0
      N1' P1' Q1' R1' N0' P0' Q0' R0' = true) :
    Function.Bijective (H1map d0 d1 e0 e1 φ0 φ1 φ2 (checkRefine_facts h).1
      (checkRefine_facts h).2.1) := sorry
/-- The certified refinement isomorphism as a linear equivalence. -/
noncomputable def refineEquiv (h : checkRefine d0 d1 e0 e1 φ0 φ1 φ2 ψ0 ψ1 H G N1 P1 Q1 R1 N0 P0
      Q0 R0 N1' P1' Q1' R1' N0' P0' Q0' R0' = true) : H1 d0 d1 ≃ₗ[K] H1 e0 e1 :=
  LinearEquiv.ofBijective _ (refine_bijective h)

end

end Custodes.Gluing
