import Challenge.Custodes_Algebra_Octonion
-- Challenge definitions mirroring Custodes.Algebra.OctHopf, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # The octonionic Hopf map lands on S⁸

The algebraic core of the attaching map of the 16-cell of 𝕆P²: for octonions `a, b`,
`h(a, b) = (N a − N b, 2 ā b) ∈ R × 𝕆` satisfies `|h|² = (N a + N b)²`, so the unit sphere
`S¹⁵ = {N a + N b = 1}` maps to the unit sphere `S⁸`. Uses only the multiplicativity of the octonion
norm (`Oct.N_mul`). That this map has Hopf invariant one, which is what makes the cup square of the
generator of `H⁸(𝕆P²)` a generator of `H¹⁶`, is background (Adams), not certified: no finite
triangulation of 𝕆P² is available to check it on. -/

namespace Custodes.Oct

open Quaternion

variable {R : Type*} [CommRing R]

lemma N_star (x : Oct R) : N (star x) = N x := sorry
/-- **The Hopf map is sphere-valued.** `(N a − N b)² + N(2 ā b) = (N a + N b)²`. -/
lemma hopf_sphere_challenge_stmt (a b : Oct R) :
    (N a - N b) ^ 2 + N ((⟨2, 0⟩ : Oct R) * (star a * b)) = (N a + N b) ^ 2 := sorry
end Custodes.Oct
