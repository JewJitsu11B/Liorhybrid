# falsify/arb — certified enclosures (python-flint 0.9 / Arb, 200 bits)

Script: `fts_arb.py` — **PASS 82 / FAIL 0** (after the mutation pass, falsify/mutmut/RESULTS.md) (exit 0). Salvo: mypy 0 errors, pyright 0 errors, `tools/bt_run.py`
rc 0 with byte-identical stdout. No numpy arrays (jaxtyping does not apply).

## Trigger search
Both text extractions were searched for decimals, √, π, ≈, angles and trigonometric/hyperbolic values. The only
decimals in either edition are version and cross-reference numbers (Lean 4.35.0, Mathlib v4.35.0, Lean 4.14,
"Lemma 4.2", "Thm. 6.1"); none is a computed value, so no printed rounding needs certifying. The stated numeric
constants, values and signs are certified instead:

| Item | Claim (Matrix page; Category page) | Certified |
|---|---|---|
| A1 | Tsirelson value 2√2 and 2√2 > 2 (pp. 6, 17; 6, 16) | enclosure, strict sign |
| A2 | S of the joint closure at the stated configuration (b ⊥ b′, a, a′ aligned) = 2√2 (p. 17; 16) | enclosure of −cos(3π/4)+cos(π/4)−cos(3π/4)−cos(3π/4) − 2√2 ∋ 0, radius < 1e−50 |
| A3 | the bound is sharp only at b·b′ = 0 (p. 17; 16) | f(c) = √(2−2c)+√(2+2c): f(0.001) < 2√2 and f′(c) < 0 on [0.001, 0.999] (998 cells) |
| A4 | the cosine, not the local line −(1−2θ/π), exceeds 2 (p. 17; 16) | cos θ > 1 − 2θ/π on [0.0016, π/2 − 0.001] (3000 cells); local line gives S = 2 at the same settings |
| A5 | θ = απ/2 = π at α = 2, e^{iπ} = −1; e^{iΦ} = 1 iff Φ ∈ 2πZ (pp. 7–8, 14) | enclosures; e^{iΦ} ≠ 1 certified at Φ = π, 1, 3 |
| A6 | fringe factor 4cos²(Φ/2) = \|1+e^{iΦ}\|², 16cos⁴ (p. 14; 13) | enclosures at 5 sample Φ, > 0 there; ∋ 0 at Φ = π, 3π, −π |
| A7 | cosh d = γ, \|v\| = tanh d, C = sech η = √(1−v²), p± = e^{±η}/(2cosh η), 1 − tr ϱ̂² = ½sech²; rapidities add (pp. 10–11) | at v = 3/5 (η = log 2): 5/4, 3/5, 4/5, 4/5 and 1/5, 8/25; tanh(artanh 3/5 + artanh 5/13) = 4/5 |
| A8 | I^α e^{sτ} = s^{−α} e^{sτ} (lower limit −∞, Re s > 0) (p. 18; 17) | Arb integral on [1e−30, 200] plus explicit tail bounds, α ∈ {½, 3/2, 5/2}, s ∈ {1, 2, 3/2 + i} |
| A9 | ∮A = mΦ: winding numbers of an ellipse, a doubled circle, a loop missing the axis (pp. 14–15; 13–14) | winding 1, 2, 0 certified (ball radius < 1/4 around the integer) |
| A10 | signs: real Killing form < 0 on rotations, > 0 on boosts; det signature (1,3); generator slice (−,+,+,+) (pp. 6, 12–13) | strict signs |

Negative controls (rejected): 2√2 ≤ 2; S = 2 for the cosine correlation; "2.82" as a 2-place rounding of 2√2;
f(0.001) > 2√2; linear velocity addition; I^{1/2}e^{2τ} = 2^{−1}e^{2τ}; the square [1,2]² winding once. On a scratch
copy, replacing cosh η = 5/4 by 5/3 gave one FAIL and exit status 1.

## Findings
- A6 confirms finding 3 of `checks/FINDINGS.md`: the display "C ↦ C (Φ ≠ π)" (Matrix p. 14, Category p. 13) is
  under-stated; the closure vanishes at every Φ ∈ π + 2πZ (enclosures at 3π and −π contain 0 with radius < 1e−50;
  exact zero in `checks/check_matrix_sec3.py`).
- No printed number or sign is wrong.

## Not certified (with reason)
- Theorem counts and test counts in "Machine verification" are counts, not floating-point values.
