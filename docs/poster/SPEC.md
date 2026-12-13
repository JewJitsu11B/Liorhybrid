# Poster v2: correction spec

Base: `original_v1.jpg` (1320 × 1967). Every pixel outside the patched regions stays identical to the
original. Each patch below replaces only the quoted text: paint it out with the local parchment (or navy)
background and set the new text in a matching typeface, size, weight, style and colour, aligned to the
same baseline grid and margins.

Checked by: Lean 4 + Mathlib, `canonicalization/lean/CalChecks/ClosureMn.lean` (theorem names in
brackets); sympy `canonicalization/python/check_closure_mn.py` (M-labels) and `check_closure_poster.py`
(P-labels).

## Patches

**S1. §1, the two lines under the boxed J_n formula**
Old: "where e₀ = Iₙ and the remaining eₐ form a basis of su(n) (taken over ℂ)."
New: "where e₀ = √(2/n) Iₙ and eₐ = iλₐ (generalized Gell-Mann), so tr Xₙ = 2Σ|Zₐ|².
With Aₐ ∈ [0,1] and Hₐ ≥ 0, Zₐ fills exactly the closed unit disk."
[P8; law_bound, law_unit_disk]
Reason: with e₀ = Iₙ the Born weights are unequal (n = 3: tr X = 3|Z₀|² + 2Σ|Zₐ|²).

**S2. §2D caption**
Old: "Readouts that do not depend on representation."
New: "Invariants of unitary conjugation at fixed n; embeddings need not preserve det."
[embed_det_nonunital, kron_one_trace_det; P3, P4]

**S3. §4 heading line**
Old: "SU(n) algebra (real dimensions):"
New: "su(n) as a vector space (real dimensions):"
Reason: the ⊕ is a direct sum of vector spaces, not of Lie algebras: [m, m] lands in su(n−1) ⊕ u(1). [P7]

**S4. §5 n = 2 box, bullets**
Old bullet 1: "Hermitian carrier: 4 real dim."
New bullet 1: "Closure space Herm(2): 4 real dim."
Old bullet 2 last line: "→ closed future light cone."
New: "= e₂(X₂); Herm₊(2) = closed future cone."
[e2_eq_det_two, clo_future (⊆), two_cone_eq (⊇)]
Reason: the carrier is M₂(ℂ) (8 real dim); Herm(2) is where closures live.

**S5. §5 n ≥ 3 box, bullets** (keep the cube illustration; fit the text beside it)
New bullets:
• "Closure space Herm(n): n² real dim."
• "Determinant is degree n, and det ≠ e₂."
• "e₂ = (n−1)/(2n)(tr X)² + κ(iX₀, iX₀)/(4n), X₀ = X − (tr X/n)Iₙ, κ the Killing form: still Lorentzian, signature (1, n²−1)."
• "Herm₊(n) is a proper subcone of the future cone of e₂; spectra {λ₁,…,λₙ}."
[e2_readout, killing_eq_kappa, e2_one, e2_polar_one_traceless, e2_traceless_neg, clo_future,
three_null_not_psd, three_timelike_not_psd, null_not_psd_general (every n ≥ 3), e2_split, e2_ne_det_three; M5, M6, M7]

**S6. §6B caption**
Old: "Build composites; entangle degrees of freedom."
New: "Product carriers: unentangled across n | m. Entangled carriers are the non-products."
[kronecker_entries, clo_kronecker; P5]

**S7. §7 'Identify what is lost' line**
Old: "e.g., Lorentzian light-cone geometry at n > 2."
New: "e.g., det = e₂ and Herm₊ = e₂-cone at n > 2: SL(n,ℂ) no longer acts by e₂-isometries."
[e2_ne_det_three, three_sl_not_isometry, two_cone_eq; M10]
(Herm₊(n) itself stays SL(n,ℂ)-invariant for every n: clo_left.)

**S8. Key takeaway panel**
Old text: "The biquaternionic case (n = 2) is distinguished by its Lorentzian geometry, but it sits
naturally inside a broader categorical family:"
New text: "The biquaternionic case (n = 2) is distinguished by det = e₂: its Lorentzian cone is the
SL(2,ℂ) one. It sits inside a broader family:"
Old boxed formula: "M₂(ℂ) ⊂ M₃(ℂ) ⊂ ⋯ ⊂ Mₙ(ℂ)"
New boxed formula: "Mₙ(ℂ) ↪ Mₙ₊ₖ(ℂ), J ↦ J ⊕ 0"   (small line under it if it fits: "non-unital")
[embed_star_hom, embed_trace_e2, embed_det_nonunital]

**S10. §7 'Identify what is preserved' line**
Old: "e.g., su(n) symmetry, trace invariance."
New: "e.g., U(n) gauge; tr and e₂ under J ↦ J ⊕ 0."
[clo_right_unitary, embed_trace_e2]
Reason: J ⊗ 1ₘ multiplies the trace by m, and SL(n,ℂ) congruence changes it.

**S9. Verification line** (new; small, in the dark band directly above the bottom tagline, gold, centred)
"v2 · checked in Lean 4 + Mathlib (ClosureMn.lean, 41 theorems, no sorry) and sympy (67/67)"
