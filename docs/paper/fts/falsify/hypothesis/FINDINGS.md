# Hypothesis falsification: Field Theoretic Self-Attention (Matrix_5, Category_3)

Run: `cd docs/paper/fts/falsify/hypothesis && PYTHONDONTWRITEBYTECODE=1 python3 run_all.py`
(beartype: `python3 docs/paper/fts/tools/bt_run.py docs/paper/fts/falsify/hypothesis/run_all.py`).

Result: `PASS 50 / FAIL 0`, which is 44 properties plus 6 negative controls that are correctly falsified. 32 coverage
keys are required (one added by the mutation pass: a path of two or more edges) and every one is hit. The property and control counts are pinned (44 + 6), and so is the tally (passed + failed = 50).

Method:
- All arithmetic is exact over Q(i) (class `C`: Fraction real and imaginary parts). No floats and no numpy, so
  jaxtyping does not apply.
- Settings are `derandomize=True`, `deadline=None` and `database=None`.
- Every counterexample to a printed claim is kept as an `@example`.

Generators:
- SL(2, Z[i]) as products of elementary matrices (Zariski dense in SL(2, C)).
- Rational SU(2) and U(2) through the Cayley transform (dense).
- Observers as u = G G^dag.
- Rational unit vectors through inverse stereographic projection.
- Random quivers for the holonomy functor.

Salvo:

| File | mypy | pyright | beartype |
|---|---|---|---|
| fts_core.py | 0 | 0 | rc 0 under bt_run |
| props_matrix.py | 0 | 0 | rc 0 under bt_run |
| props_category.py | 0 | 0 | rc 0 under bt_run |
| props_controls.py | 0 | 0 | rc 0 under bt_run |
| run_all.py | 0 | 0 | rc 0 under bt_run |

- The bt_run stdout is byte-identical to the plain run.
- `cfg()` returns `Callable[[TestFn], TestFn]`, because beartype rejects the `hypothesis.settings` hint.
- Hand-break: a scratch copy with the closure changed to J J^T gives many FAILs and rc 1.

## Findings

### F-H1: purity and concurrence against a general observer u (under-specified)
- **Where:**
  - Purity: M p.10 and C p.9, display "cosh d = <X^, u> = gamma, |v| = tanh d, 1 - tr rhohat^2 = 1/(2 gamma^2) =
    1/2 sech^2 d" [added].
  - The same reading for C: M p.11 and C p.11, "C = 2|det J|/tr JJ^dag = ... = sech d_H3([c(J)], u)". Also M p.16
    and C p.15, "C(J) = sech d_H3([c(J)], u) = ... = 2|det J|/tr JJ^dag = gamma_u^{-1}(JJ^dag)".
- **Printed:** rhohat = (1/2)(1 + v.sigma) with v = x/t, so rhohat, |v| and 2|det J|/tr JJ^dag are all read in the
  frame u = 1. They are then equated with functions of d_H3([X], u) for a general observer u.
- **True:** the literal identities hold for u = 1 only. For u = G G^dag they hold when rhohat (and v, C) are taken in
  the observer's frame, that is, with X pulled back to G^{-1} X G^{-dag}. This is what Lean `cat_obs_purity` states.
  The following line in the paper ("Fixing the observer at u = 1 ... gives the statement") restricts only the SU(2)
  corollary, not the display.
- **Evidence:**
  - Property `purity_observer` checks the observer-frame identity for all (J, G) and finds that the literal identity
    fails. The `@example` is J = diag(2, 1), G = diag(2, 1/2).
  - Control `ctl_purity_literal_trace` (the literal claim as a property) is falsified.
  - Property `concurrence` shows that a boost moves 2|det|/tr while C_u = sqrt(det X)/<X, u> is invariant on pairs.
- **Fix:** state the display at u = 1 or define rhohat_u := rhohat(G^{-1} X G^{-dag}).

### F-H2: "two such isomorphisms, I -> i and I -> -i" (false as a count)
- **Where:** M p.9 and C p.9, Clifford row: "There are two such isomorphisms, I -> i and I -> -i, differing by
  complex conjugation". Also M p.1 and C p.1, the table entry "two isomorphisms, I -> +-i".
- **Printed:** "such" means a real-algebra isomorphism Cl(3,0) -> M2(C) that carries reversion to dagger, Clifford
  conjugation to adj, the norm to det, and the scalar part to (1/2) Re tr. The text says there are exactly two.
- **True:** for every unitary U, Ad_U composed with the standard isomorphism has all of these properties and sends I to
  the same i·1. It differs from the standard isomorphism whenever U is not scalar. These isomorphisms therefore form a
  family indexed by PU(2) ≅ SO(3), times Gal(C/R).
  - What is two-valued is the image of the pseudoscalar I: it must be a central square root of -1, so it is ±i·1. The
    Z3 file proves this, and it matches Lean `cat_iso_Ips`.
  - The p.16 / p.15 remark ("the groupoid of these isomorphisms contains Gal(C/R)") is correct. The count "two" is
    not.
- **Evidence:** property `clifford_iso_count` (44th) checks the homomorphism and the preservation of dagger, adj, det,
  tr and I for all U ∈ U(2) generated. In 145 of the 150 examples Ad_U moves some sigma_j. The `@example` is
  U = diag(1, i), which moves sigma_x.
- **Fix:** "two choices of the image of I, I -> +-i; isomorphisms are unique up to *-inner automorphisms Ad_U, U ∈ U(2)".

### F-H3: C at Phi = pi (under-specified, convention-dependent)
- **Where:** M p.14 and C p.13 [corrected]: "At Phi = pi equal carriers cancel: the closure is 0 and C = 0".
- **True:** the closure is 0 (checked by `flux_equal_carriers`, `@example` w = -1). The printed formula
  C = 2|det J|/tr JJ^dag is 0/0 at J = 0, so the value C = 0 is a convention: Lean's concRatio uses x/0 = 0. The
  corrected claim "C -> C holds exactly for e^{iPhi} != -1" is right under that convention.
- **Fix:** state the convention, or say C is undefined at Phi = pi.

### Observation (not an error)
Hom_K(V, Herm) = 0 for the (SL(2,C) x U(2)) action already follows from the central element G = -1 (or U = -1). It
does not need Schur's lemma.

## Confirmed (all pass)
### Matrix edition, with Category pages in parentheses
- **Closure c(J) = JJ^dag:**
  - c is natural, c(GJ) = G c(J) G^dag.
  - c coequalizes the right U(2) action.
  - The fibres of c are exactly J U.
  - In rank 1 the fibre of c is larger.
  - rhohat has unit trace.
- **Cones, observers and effects:**
  - A Euclidean ball needs an observer: a boost moves the trace.
  - Hilbert–Schmidt pairing and the four channels.
  - The effect pairing is natural, with unitary and non-unitary examples.
  - [corrected] Effects form the positive dual cone, with a binary-search witness.
- **Minkowski structure:**
  - Projectors h_a.
  - det(adj) is the Minkowski form.
  - The Minkowski form is nondegenerate.
  - Spinor kernel {±1}.
  - Orthochronous property.
  - Clifford dictionary.
- **Born and Bloch readouts:**
  - Born stabilizer iff unitary.
  - Purity is not monotone in the real channel: Z = (0, i, 0, 0) gives 3/4.
  - Concurrence, Schmidt weights and C_u invariance.
  - Boost rapidity.
  - Möbius action, including the point at infinity.
- **Tensor structure:**
  - Kronecker products, with det not multiplicative.
  - Partial trace: causality fails for non-unitary U = 2·1.
- **Killing form and wedge:**
  - Killing form 4 tr(A'B'), invariance and the real form.
  - Wedge Gram −det h = (1/4) kappa_R(W, W), with the [corrected] W4 null-plane counterexample.
  - Slice form.
  - Two paths agree.
- **Flux, transpose and Bell:**
  - Flux on equal carriers: |1+w|^2 scaling and Phi = pi.
  - Transpose vs dagger: counterexamples (i), (ii) and (iv).
  - Bell singlet.
  - CHSH local mixtures are at most 2.
  - Uniqueness of alpha = 2 and lam = ±1.
- **Galois readouts:** [corrected] v and C are moved by the non-unitary diag(2, 1); real readouts are fixed by every
  automorphism.

### Category edition
- **Functors and naturality:**
  - The K action is a functor.
  - Naturality squares for c, Born, adj and det on concrete representations.
  - Born slice naturality: the stabilizer, and a boost breaks naturality at a fixed u.
  - Monoidal structure (Kronecker).
- **Holonomy and paths:**
  - Holonomy functor on random quivers, with gauge as a natural isomorphism.
  - Thin factorization: the `@example` of two parallel edges has trivial loops but is not thin.
  - Causal slice.
- **Further checks:**
  - Character chi.
  - Galois groupoid: conjugation is not C-linear; inner automorphisms are C-linear.
  - Cup–cap naturality.

## Negative controls (props_controls.py; each must be falsified)
| Control | Wrong claim it states |
|---|---|
| `ctl_closure_transpose` | J J^T as the closure |
| `ctl_three_readouts_coeff` | wrong coefficient in det = (1/4) tr^2 + (1/8) kappa |
| `ctl_det_kron_multiplicative` | det multiplicative over ⊗ |
| `ctl_det_gl_invariant` | det invariant under GL(2,C) |
| `ctl_purity_literal_trace` | F-H1 read literally |
| `ctl_w4_printed` | the W4 claim as originally printed |

## Not checked here
- Floating-point or Arb statements: the fractional integral s^{-alpha} and the numerical values. These belong to
  falsify/arb.
- Irreducibility of Herm(2) as a representation (Sage).
- Winding numbers and Stokes statements: these are cited, not derived, in the papers.
