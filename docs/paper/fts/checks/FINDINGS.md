# checks/ — independent exact re-derivation (SymPy + jaxtyping)

Papers: `pdf/FieldTheoretic_SelfAttention_Born_Lorentz_Killing_Matrix_5.pdf` (Matrix edition 5, 19 pp) and
`..._Category_3.pdf` (Category edition 3, 18 pp). Nothing in `canonicalization/python` was imported or re-run; every
identity is recomputed from the definitions printed in the papers. Exact arithmetic: sympy over Q(i) and polynomial
rings in real symbols. numpy is used only for seeded random instances (`np.random.default_rng(seed)`) of existence
statements (polar decomposition, fibre of the closure, Schmidt weights), with jaxtyping shapes on every array argument
and return (`Complex[np.ndarray, "2 2"]`).

## Scripts and results

| Script | Matrix-edition scope | Result |
|---|---|---|
| `check_matrix_sec1.py` | pp. 1–7: dictionary M2(C) = Cl(3,0) (relations, injectivity, dim 8, grades 1,3,3,1, reversion = †, Clifford conjugation = adj, q adj q = det q 1, ½Re tr = scalar part, I = i1 central, rotors, second iso I ↦ −i, h i = σx); Definition 1 (tomographic completeness; only invariant functional is 0); Motivation (Hom_K(V,Herm) = 0 and Hom_K(Sym²V,Herm) = R·c solved as linear systems on the Lie algebra of K); the lift (transpose claims (i)–(iv), εJᵀε⁻¹ = adj J, ab = a·b + a∧b, RoPE identity, signature (1,3)); CAL at α = 2; Carrier (table e_j e_k, e_a†, ie_j = σ_j, orthonormality, ½tr JJ† = Σ\|Z\|², det J = ΣZ², 1⊕3 under SU(2)) | PASS 87 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `check_matrix_sec2.py` | pp. 7–12: Born (columns P±, right-U(2) invariance, congruence, positivity, image = cone, fibre c(K)=c(J) ⇒ K = JU incl. rank one, polar decomposition, ϱ̂ = ½(1+v·σ), null rays = CP¹ stereographically, SU(2) → SO(3), half turn, Hilbert–Schmidt, SO(4) on the channel index, POVM pairing/naturality, effects = PSD); Lorentz (H, A, kernel {±1}, image in SO⁺(1,3) on 12 exact SL(2,Q(i)) samples + explicit rotations/boosts, det = interval, adj contragredient, ⟨,⟩ symmetric non-degenerate, \|det G\|² factor, purity/Klein formulas, observer slice); purity from the channels (Lagrange identity, invariances, real and phase branches, Boltzmann limit, scope limits, non-monotone example); entanglement (partial trace, Schmidt weights, C formulas, naturality on pairs, rapidity addition, C = 1 / C = 0, Möbius action, Kronecker) | PASS 166 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `check_matrix_sec3.py` | pp. 12–18: Killing form computed as tr(ad ad) from 4×4 ad matrices (= 4tr(A′B′)), Ad-invariance, centre in the kernel, su(2) values, invariant-form dimensions 1 and 2, real Killing form computed as the 6×6 trace on sl(2,C)_R (= 8 Re tr, signature (3,3)); wedge (traceless, equivariant, rank 6, Gram identity); three-way identity; gauge (centre, D_A covariance, transport, line integral, two-path cross term, flux tube, m-turn circles, ellipse, 2πZ, χ_Φ, equal carriers); Bell (singlet, E = −a·b, marginals, ε, local sheets ±2, Tsirelson sharp, the stated configuration, the local line gives 2); Legend uniqueness; necessity chain (weights of (½,½)⊗², Λ², Sym², fractional integral, Beta semigroup, past cone, dilations, Schur commutants R and C) | PASS 124 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `check_category_added.py` | Category edition, every computational item marked [added in this edition] (pp. 1, 6–11, 13, 16): musical iso, Klein model, causal paths, polar/fibre, cosh d, C on pairs, Möbius, line integral, Definition 1, conjugation of det J; fresh code and samples (seed 777) | PASS 80 / FAIL 0 (after the mutation pass, falsify/mutmut/RESULTS.md) |
| `fts_common.py` | shared helpers (no checks) | — |

Every script has negative controls (perturbed claims that the same test must reject). By hand, on scratch copies:
changing det J = ΣZ² to ΣZ² + 1 (sec1), S = 2√2 to S = 3 (sec3), (det X)²(det Y)² to (det X)²(det Y) (sec2) each
gave one FAIL and exit status 1; `check(True, 5)` under `tools/bt_run.py` raised `BeartypeCallHintParamViolation`;
passing a 3×3 array to `fibre_unitary` raised a jaxtyping shape violation through beartype.

Standard salvo (all 5 files): mypy 0 errors, pyright 0 errors; `tools/bt_run.py` rc 0 with stdout byte-identical
to the plain run for all four scripts. No `Any`, no ignores. Run time: sec1 4 s, sec2 11 s, sec3 6 s, category 2 s.

## Findings (mathematical; no copy-editing)

1. **Dictionary, Bloch-ball row — open vs closed ball.** Matrix p. 1 and Category p. 1. Printed: Clifford column
   "paravectors with ⟨q⟩₀ > \|⟨q⟩₁\|, mod R>0" ↔ "Bloch ball P(Herm(2)+)" ↔ "(Herm+ \ 0)/R>0, the closed Klein
   model". True: t1 + x·σ is PSD iff t ≥ \|x\| (eigenvalues t ± \|x\|); the strict inequality describes the
   positive-definite cone, i.e. the open ball (mixed states only) and omits the pure states on the boundary that the
   other two columns include. The Clifford entry should read ⟨q⟩₀ ≥ \|⟨q⟩₁\|, q ≠ 0. Evidence: `check_matrix_sec1.py`
   "D: the pure state (t = \|x\|) is in Herm+ but violates the strict <q>_0 > \|<q>_1\| of the Clifford column".
   Severity: minor (dictionary mismatch between columns).

2. **One symbol κ for two Killing forms (factor 2).** Matrix p. 13 (Group class of so(1,3) row), Category p. 12.
   Printed: "−det h = ¼ κ(A,A)". The preceding displays (Matrix p. 12) define κ(A,B) = tr(ad_A ad_B) = 4 tr(A′B′),
   the complex Killing form of gl(2,C), and use it in "det A = −⅛ κ(A,A)" and in the three-way identity
   "⅛ κ(iX,iX)". On wedges of Hermitian matrices κ_C(A,A) is real and −det h = ½ κ_C(A,A); the printed ¼ holds only
   for the real Killing form κ_R = 8 Re tr(AB) = 2 Re κ_C named one sentence earlier (Lean `cat_gram_killing` uses
   `killingForm ℝ`). The identity is correct in the Lean reading; as printed the symbol is under-specified and, read
   with the κ of p. 12, off by a factor 2. Evidence: `check_matrix_sec3.py` "W: −det h = (1/4) kappa_R(A,A) …",
   "W: … −det h = (1/2) kappa_C(A,A)" and the negative control "−det h = (1/4) kappa_C(A,A)" (rejected).

3. **Equal carriers: "C ↦ C (Φ ≠ π)" is under-stated.** Matrix p. 14 display, Category p. 13 display. The closure
   of J + e^{iΦ}J is \|1 + e^{iΦ}\|² c(J) = 4cos²(Φ/2) c(J), which vanishes for every Φ ∈ π + 2πZ (Φ = 3π, −π, 5π…),
   not only at Φ = π. The Group-class sentence below the display ("holds exactly for e^{iΦ} ≠ −1") is correct; the
   display's parenthesis should be e^{iΦ} ≠ −1 (or Φ ∉ π + 2πZ). Evidence: `check_matrix_sec3.py` "G: the closure of
   J + e^{i Phi} J vanishes at Phi = pi, 3 pi, -pi, 5 pi"; Arb: `falsify/arb/fts_arb.py` A6.

4. **Born-rule limit k = δ(τ − τ₀) does not give 2J(x) + J(x′).** Matrix p. 7 heading and display, Category p. 7.
   With the law T = αJ(x) − (1−α)∫_{J⁻(x)} k(τ;x,x′)(…)J(x′) d⁴x′, the choice k = δ(τ − τ₀) (a delta in proper time
   only) leaves an integral of J over the 3-surface {τ = τ₀} of the past cone (dimension [J]·m⁴/s), not the value
   J(x′) at one event. The display T^{α=2,δ} = 2J(x) + J(x′) needs a four-dimensional delta δ⁴(x′ − x′₀) and trivial
   Π, Φ and internal transport (P → 1 covers only the transport). The algebra at α = 2 (−(1−α) = +1) is correct
   (`check_matrix_sec1.py` "T: …"). Evidence: `falsify/pint/fts_pint.py` U5. Severity: under-specified limit.

5. **"Summing to one observer" holds as matrices only at u = 1.** Matrix p. 2 (Definitions) and p. 9, Legend p. 17
   ("Σ E_m = 1 = u"), Category p. 2; Category p. 8 says "summing to the identity". Effects pair by X ↦ tr(EX) and the
   observer pairing is ⟨X,u⟩ = ½ tr(X adj u). A detector of the boosted observer u = GG† (E ↦ G^{−†}EG^{−1}) sums to
   adj u = u⁻¹, not to u; Σ tr(E_n X) = 2⟨X,u⟩. The two agree only at the rest observer u = 1, which is the only case
   the papers compute with, so no stated result is affected; the general phrase should read Σ E_n = adj u (with the
   normalization 2⟨X,u⟩). Evidence: `check_matrix_sec2.py` "B: the boosted detector sums to adj u = u^-1 …" and
   "B: sum_n tr(E_n X) = tr(adj(u) X) = 2 <X, u> …". Severity: minor, convention.

6. **"The Schmidt weights are the Doppler factors e^{±η}".** Matrix p. 11, Category p. 11. The weights are
   p± = e^{±η}/(2 cosh η) (printed correctly in the display on the same page); they are proportional to the Doppler
   factors, not equal to them (p₊/p₋ = e^{2η}). Evidence: `check_matrix_sec2.py` "E: p+- = e^{+-eta}/(2 cosh eta)"
   and "E: … Schmidt weights are prop. to e^{+-eta}". Severity: wording-level imprecision of a mathematical claim.

7. **Fractional order vs. interpolation weight (units).** Matrix p. 7 ("One α"), p. 18; Category p. 6, p. 17. If α is
   both the weight of αJ and the order of the accumulation integral I^α, the two terms differ by [time]^α; a fixed
   time scale τ₀ (proper time τ/τ₀) is needed and is not stated. Evidence: `falsify/pint/fts_pint.py` U5.

No other printed computational claim failed. All dimensions, eigenvalues, norms, signatures ((1,3), (−,+,+,+),
(3,3)), Killing values (−8I on su(2), ±16 real), the three-way identity, Tsirelson 2√2 (sharp iff b ⊥ b′, attained at
the stated settings), Schmidt/concurrence formulas, Möbius maps and Kronecker identities are confirmed.

## Not checked here (with reason)
- Theorem counts in "Machine verification" (1029 theorems, 589 Category, 104/104, 67/67, 286 identifiers): counts of
  the Lean library and of other test suites, outside this folder's scope (Lean agent).
- Surjectivity SL(2,C) → SO⁺(1,3): checked that the image is in SO⁺(1,3) and contains all rotations about z and all
  boosts along z (with SU(2) → SO(3) onto, this generates SO⁺(1,3) by the KAK decomposition, which is cited, not
  re-proved). Zeeman's theorem, Stokes, homotopy invariance of the winding number, Clebsch–Gordan as a decomposition:
  cited in the papers and not machine-checkable here (weights and dimensions are checked).
- Readings (weighted colimit, time-dilation reading of C, Yoneda remark, dynamics, forward lemma): not computational.
- mutmut on these scripts: not run in this folder (the mutation-testing task belongs to `falsify/mutmut/`).
