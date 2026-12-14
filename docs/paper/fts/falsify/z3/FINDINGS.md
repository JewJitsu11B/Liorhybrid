# Z3 falsification: Field Theoretic Self-Attention (Matrix_5, Category_3)

Run: `cd docs/paper/fts/falsify/z3 && PYTHONDONTWRITEBYTECODE=1 python3 fts_z3.py`, which takes about 95 s with
z3 5.5.0 (nlsat).

Result: `PASS 81 / FAIL 0`, made up of 79 pinned checks, the count check and the zcommon selftest. The elapsed time goes
to stderr, so stdout is reproducible.

Method:
- Each claim is negated and the negation is refuted (UNSAT).
- Each refuted formula gets a non-vacuity check: a weakened hypothesis must be SAT.
- Each countermodel the papers mention is found by Z3 and checked again in exact Fraction arithmetic.
- Bounds and encodings are listed in the module docstring.
  - Equivariance uses finite generating sets: elementary matrices that generate SL(2, Z[i]), which is Zariski dense in
    SL(2, C), and infinite-order rational U(2)/SU(2) elements.
  - Polynomial claims are decided by nlsat over all of R, so no bound is needed.
  - Causal paths have length 1..8 over an arbitrary strict order.
  - CHSH uses all 16 answer sheets and all of their convex mixtures.

Salvo (run from this folder; a run from the parent directory makes the folder name `z3` shadow the z3 package):

| File | mypy | pyright | beartype |
|---|---|---|---|
| fts_z3.py | 0 | 0 | rc 0 under bt_run |
| zcommon.py | 0 | 0 | (imported by fts_z3) |

- The bt_run stdout is byte-identical to the plain run.
- z3's operators are typed as wide unions that pyright rejects in chained expressions. Nonlinear terms therefore use a
  small typed wrapper `T`, whose comparisons return `z3.BoolRef`.
- `T` has two targeted `type: ignore[override]` comments, on `__eq__` and `__ne__`, because `==` builds a formula. It
  has one `type: ignore[assignment]` on `__hash__ = None`.
- No numpy is used, so jaxtyping does not apply.
- Hand-break: a scratch copy with the CHSH mixture bound tightened from 2 to 1 prints `FAIL ... COUNTERMODEL`, the count
  check FAILs, and rc is 1.

## Findings
- **"Two such isomorphisms" (M p.9 / C p.9; M p.1 / C p.1):**
  - Z3 proves what is two-valued: the central square roots of -1 in M2(C) are exactly ±i·1. Every R-algebra
    isomorphism Cl(3,0) -> M2(C) therefore sends I to ±i (Lean `cat_iso_Ips`).
  - A non-vacuity check shows that without centrality there are more square roots of -1 (i sigma_z).
  - The count of isomorphisms is not two. See hypothesis/FINDINGS.md F-H2 and the property `clifford_iso_count`.
- **Phi = pi (M p.14 / C p.13 [corrected]):**
  - Z3 finds the countermodel J = 1, w = -1: the closure is 0 and C(1) = 1.
  - It proves |1+w|^2 = 0 on the unit circle iff w = -1.
  - The value "C = 0" at the zero closure is the convention x/0 = 0 (F-H3 in hypothesis/FINDINGS.md).
- **No new false finite claim.** Every [corrected] claim in the finite or polynomial domain is confirmed, and the
  countermodel each correction cites exists.

## Claims checked (M = Matrix_5, C = Category_3)
### Hom-spaces and invariants
- Hom_K(V, Herm) = 0 under (SL(2,C) x U(2)) and under the left action alone (M p.5 / C p.4).
  - Non-vacuity: congruence admits a nonzero intertwiner.
  - c is equivariant on each generator.
- Every equivariant quadratic map V -> Herm is a real multiple of c. Non-vacuity: without U(2) there are others.
- [corrected] Def 1 (M p.4 / C p.4): the only SL(2,C)-invariant linear functional on Herm(2) is 0.
  - The printed claim is refuted: 1 and 0 are separated by no invariant functional.
  - Non-vacuity: the Born functional (1/2) tr is SU(2)-invariant.
- Tomographic completeness: {1, sigma_j} and the positive effects {1, 1 + sigma_j} separate Herm(2).
- [corrected] Effects form the positive dual cone, in both directions (M p.9, 17 / C p.8, 16).

### Kernels and invariant forms
- The kernel of SL(2,C) -> GL(Herm(2)) is {±1} (M p.9 / C p.9).
- The kernel of SU(2) x SU(2) -> SO(4) is {(1,1), (-1,-1)} (M p.9 / C p.8).
- Spinor form (M p.17 / C p.16): G^T B G = B on the generators forces B = λε.
- Invariant quadratic forms:
  - SU(2) on Herm: span(t^2, |x|^2).
  - On the adjoint 3: multiples of |x|^2.
  - SL(2,C) on Herm: multiples of det.

### Planes (Category edition: cat_root_real_iff, cat_plane_*; [corrected] in both editions)
- **Root real iff the plane contains a causal vector:**
  - Forward direction: explicit witnesses.
  - Backward direction: lemma chain CS3, RCS, ID and GLUE.
- **Strict case:** lemmas NULL and RAD.
- **W4 countermodel:** the null plane contains no timelike vector. The plane is checked again in Python.
- **Real Killing form:** signature (3,3), negative on su(2) and positive on boosts.

### Flux and concurrence
- |1+w|^2 = 2 + 2 Re w.
- C^2 is invariant under positive dilation.
- C^2 = 1 iff the closure is scalar.

### Bell and CHSH (M p.17 / C p.16)
- Answer sheets give S = ±2, and every mixture has |S| <= 2.
- Tsirelson bound S^2 <= 8, proved through the lemma chain CS3, the norm identity and SUM.
- The bound is attained iff b·b' = 0.
- The stated configuration attains 2√2, for r^2 = 2.

### Uniqueness, paths and scope
- Uniqueness: αJ = JJ^dag on J = 1 + λ n·σ forces α = 2 and λ = ±1 (M p.17 / C p.16).
- **Causal paths (C edition):**
  - No closed forward path of length 1..8 exists. Non-vacuity: open paths exist.
  - cat_hol_loops_not_imp_thin countermodel: two parallel edges with different phases.
- **Scope and transpose (M p.5, 11, 12 / C p.5, 10, 11):**
  - v^2 is not monotone in the real branch (Z3 finds its own countermodel, and the printed 0 -> 3/4 witness is checked
    again).
  - tr(JJ^T) = 0 has nonzero solutions.
  - JJ^T need not be Hermitian.
  - tr(JJ^dag) = 0 only at J = 0.
  - (det over ⊗ is not checked here; it is in hypothesis, property `kronecker`.)

## Not checked here
- Statements over infinite structures that need more than first-order real arithmetic: homotopy, winding numbers,
  Stokes. These are cited in the papers, not derived.
- Floating-point values, which belong to falsify/arb.
- Group orders and representation decompositions, which belong to falsify/sage.
