# Plan: chapter "The Bloch ball, and how it transforms"

## Where it goes

The new chapter goes after chapter 5 (Sylvester). Chapter 5 ends on the light cone of J J†. Slicing that cone at unit
trace gives the ball, and holonomy (currently chapter 6) already draws the Bloch sphere without having built it.
The chapters after it renumber: new 6 = Bloch ball, holonomy → 7, forced nonlinearity → 8.

## Source

Clifford edition, "What in the Hol_γ Bloch Ball, Batman?!":
- the normalization row (line 150)
- the purity row (line 199)
- the three readouts (line 282)

Each row already cites Lean (`su2_acts_by_rotation`, `boost_changes_trace`, `purity_unit_trace`, `purity_velocity`,
`purity_boost_dependent`, `threeway_su2`) and SymPy (L13–L17, D11, T1–T7). The chapter visualizes these rows.
It adds no new claims beyond the two derivations marked NEW below, which get their own checks.

## Beats (about 4 minutes)

1. **From cone to ball.** J J† = t + x·σ, with t² − |x|² = |det J|² ≥ 0, so it lies in the closed future cone.
   Dividing by the scale (quotient by dilations R>0) gives ρ̂ = ½(1 + v), with v = x/t and |v| ≤ 1.
   Animation: the cone from chapter 5, sliced at t = 1. The slice disc becomes the ball.

2. **What the radius means.** Purity is 2⟨ρ̂²⟩₀ = ½(1 + v²).
   - The surface, |v| = 1, is null: pure, rank one, det J = 0.
   - The interior is timelike: mixed.
   - The center is maximally mixed.

   The Bloch radius is the velocity of the closure paravector. Colour the radial shells by purity.

3. **Pure states and the sphere: the Möbius transform.** At rank one, J J† ∝ ψψ† with ψ ∈ ℂ². The surface is
   ℂP¹, the Riemann sphere, with stereographic coordinate z = ψ₂/ψ₁. G ∈ SL(2,ℂ) acts on it by
   z ↦ (a z + b)/(c z + d). Animation: a grid on the sphere carried by rotations (rigid) and by a boost (crowds
   toward one pole).

4. **Rotations versus boosts inside the ball.** X ↦ G X G†.
   - A rotor turns v rigidly (SO(3)) and keeps the purity.
   - A boost along n with rapidity η gives Einstein velocity addition:
     v∥′ = (v∥ + β)/(1 + β v∥), v⊥′ = v⊥ /(γ(1 + β v∥)), with β = tanh η.
   - The center moves to v = β, so the maximally mixed state no longer looks maximally mixed.
   - The surface maps to itself: pure stays pure, and only pure vs. mixed is Lorentz-invariant.

   Animation: a lattice of points in the ball flowing under a boost. The interior is the Klein model of hyperbolic
   3-space, and boosts are its isometries.

5. **The right action is invisible.** J ↦ J U† leaves J J† fixed, so the U(2) of chapter 7 (renumbered 8) moves
   nothing in the ball. Only G acts on what the closure reads.

6. **Back to attention.** The three readouts:
   - ⟨·⟩₀ (Born) reads t.
   - N (Lorentz) reads t² − |x|².
   - κ (Killing) reads |x|².

   A boost keeps N and trades Born for Killing. So "how much of the score is scalar" is a choice of time axis,
   and the dot product keeps only the part of the ball that a boost redefines. This leads into holonomy:
   transport around a loop is a rotation of the ball (the sphere picture in the next chapter).

## Narration rules (as for all chapters)

- Every equation is spoken in plain words: "v sub parallel prime equals v sub parallel plus beta, over one plus
  beta v sub parallel".
- The UNSPEAKABLE guard applies.
- Every equation cue is checked with speech recognition before render.

## Checks to add: `checks/check_bloch.py` (SymPy, exact)

- B1: t² − |x|² = |det J|² for general J ∈ M₂(ℂ)
- B2: purity 2⟨ρ̂²⟩₀ = ½(1 + v²)
- B3: rotor action keeps |v| and t
- B4 (NEW): boost of ρ̂ gives the velocity-addition formulas above
- B5: |v| = 1 ⇒ |v′| = 1 (surface invariant); |v| < 1 ⇒ |v′| < 1
- B6 (NEW): the Möbius action on z = ψ₂/ψ₁ equals G ψψ† G† read through stereographic projection
- B7: J ↦ J U† leaves J J† fixed

## Scene file

- `scenes/ch6_bloch.py`, class `Chapter6`, built on `lorentz_model.py` (`su2`, `bloch`), plus a `boost(n, eta)` helper.
- The ball is drawn with the same orthographic view as holonomy (tilt 20°, turn 35°), so the two chapters match.
