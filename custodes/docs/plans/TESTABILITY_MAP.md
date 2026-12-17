# Testability map: every domain, what it claims, and where a known answer could come from

DRAFT, pending audits and checks. Step one of the domain validation program (Sam, 2026-12-17: "first map out
everything that is testable. then we will work through what tests"). This map chooses no tests. It lists, per
domain, what is claimed, how it is checked today, and which kinds of known answer exist, so the choice can be
made per domain.

## Kinds of known answer

| Code | Source of the expected answer | Deviation means | Strength |
|---|---|---|---|
| D | The definition itself, by brute force on small instances | FAIL (exact) | Strongest; small sizes only |
| P | A published exact value (paper, table, library) | FAIL (exact) | Exact; every source needs a citation check |
| O | An independent program sharing no code (Sage, GAP, LiE, clifford, Gambit, an exact LP solver) | FAIL (exact) | Exact; trust is the oracle's |
| M | A property every correct answer has (invariance, monotonicity, duality, a theorem) | FAIL (exact) | Needs no data; catches a different class of errors |
| S | A simulated or semi-synthetic benchmark with known truth | FAIL beyond a tolerance fixed in advance | Statistical claims only |

All sources named below are candidates and **unvalidated**: none has been checked against the source yet.

## A. Exact linear algebra

Modules: `LinAlg`, `Matrix/Basic`, `Pivot`, `Band`, `IntList`, `IntCert`, `Rank`, `Transport`, `Scalar/QI`.
Claim kinds: det, det with pivoting, inverse, singular, unique solution, nullity, positive definite (LDL, over
Q and Q(i)), unitary. Checked today: G0 planted cases, G5 corruption suite, self-test certificates.

| Known answer | Candidates |
|---|---|
| P | Closed forms: Hilbert matrices (exact det and inverse), Cauchy and Vandermonde determinants, Pascal matrices (det 1) |
| O | Sage / FLINT exact arithmetic; sympy (already used as cross-checks in `tools/independent`) |
| M | det(AB) = det A det B; rank-nullity; inverse of inverse; Sylvester's criterion against LDL |
| D | All 2x2 and 3x3 matrices over a small entry range |

## B. Integer (co)homology and cohomology rings

Modules: `Smith`, `CohomZ`, `CohomZList`, `Sparse`, `RP2Simplicial`, `Hodge`, `Topology/CP2`, `Topology/HP2`.

| Known answer | Candidates |
|---|---|
| P | Lutz's Manifold Page and the Benedetti-Lutz library of triangulations (homology stated per triangulation); Kuehnel's 9-vertex CP2 and the Brehm-Kuehnel 15-vertex HP2 with their known rings |
| O | Sage simplicial homology (`tools/independent/sage_homology.py` already exists) |
| M | Euler characteristic; Poincare duality on closed orientable manifolds; Kuenneth on products; invariance under barycentric subdivision |
| D | Smith normal form of all small integer matrices |

## C. Local-to-global gluing (Cech, abelian)

Modules: `Gluing`, `GluingExamples`, `Refine*`, `Topology/OpenStar`.

| Known answer | Candidates |
|---|---|
| P | H1 of circle, disk, sphere and torus; Abramsky-Brandenburger empirical models (Bell, Hardy, PR box: a global section exists or does not) |
| O | Sage Cech / simplicial cohomology |
| M | Refinement does not change H1 (already the subject of `Refine`); a contractible nerve glues every consistent family |

## D. Non-abelian holonomy and path functors

Modules: `NonAbelian`, `NonAbelianExamples` (S3), `NonAbelianLie` (SU(n)), `NonAbelianLieExamples` (SU(2),
SU(3)), `NonAbelianSphere`. Holonomy along edge paths is the path functor here: the edge-path groupoid of the
nerve mapped to G. No module is named "path functor". `Matrix/Transport` is transport between number fields,
not parallel transport.

| Known answer | Candidates |
|---|---|
| P | Flat bundles on simply connected spaces are trivial; classes of flat G-bundles = Hom(pi1, G)/G for known pi1 (circle, torus, RP2, lens spaces); spin-1/2 Berry phase (holonomy fixed by the enclosed solid angle); discrete Gauss-Bonnet (angle defects of polyhedra) |
| O | GAP for Hom(pi1, G)/G counts over finite groups; `clifford` for SU(2) rotor holonomy |
| M | Functoriality (composition, inverse paths); invariance under thin homotopy; gauge covariance by conjugation; trace and conjugacy class are gauge invariant |
| D | Every S3-valued cocycle on small covers |

## E. Algebras and spacetime

Modules: `Cl3`, `Pauli`, `Kronecker`, `Lorentz`, `Killing`, `Octonion`, `Hurwitz`, `OctHopf`.

| Known answer | Candidates |
|---|---|
| P | Clifford classification table Cl(p,q) (Lounesto); the Killing form of gl(n) in closed form; Peres-Horodecki on 2x2 systems (Bell states, the Werner-state separability threshold); a known zero divisor among the sedenions |
| O | `clifford` (already the oracle in LiorFresh); LiE / Sage for Lie data; sympy |
| M | Moufang identities and alternativity for octonions; norm multiplicativity up to dimension 8, failing at 16; SL(2,C) to SO+(1,3) two-to-one with kernel {1, -1} |

## F. Finite structures

Module: `Finite/Monoid` (Cayley tables, faithful representations).

| Known answer | Candidates |
|---|---|
| P | Counts of monoids of small order (OEIS); the GAP `smallsemi` library |
| D | All tables of order up to 3 or 4 |

## G. F1 linear programs (shipped)

Module: `Optimization/LP` (optimum, infeasibility, unboundedness, each with a witness).

| Known answer | Candidates |
|---|---|
| P | Netlib LP set with Koch's exact rational optima ("The final NETLIB-LP results", 2004); Netlib's infeasible set |
| O | An exact rational LP solver (SoPlex exact mode or QSopt_ex) |
| M | Strong duality; scaling and permutation invariance; adding a redundant constraint changes nothing |
| D | Small LPs by vertex enumeration |

## H. F2 finite games (shipped)

Modules: `Games/Normal`, `Correlated`, `ZeroSum`, `Interval` (14 claim kinds).

| Known answer | Candidates |
|---|---|
| P | Textbook games with known equilibria (prisoner's dilemma, matching pennies, rock-paper-scissors, Shapley's game, Aumann's chicken for correlated equilibria) |
| O | Gambit (enumeration of equilibria); GAMUT as a generator, with Gambit supplying the answers |
| M | Invariance under positive affine payoff changes and strategy relabelling; the zero-sum value equals the LP value |
| D | All pure profiles of small games; interval games by enumerating corner payoffs |

## I. Inference: Kan-extension bounds (shipped), F4 moderation and marginal bounds (planned)

Module: `Inference/KanBounds` (29 theorems: sharp bounds, stability, noisy bounds, universal properties,
accept / reject / abstain).

| Known answer | Candidates |
|---|---|
| D | Enumerate every admissible extension on small finite Lawvere spaces; the lowest and highest are L and U |
| P | Manski worst-case bounds; Balke-Pearl instrumental-variable bounds; Tian-Pearl bounds on probabilities of causation |
| S | Population-level simulation from a known causal model (exact); IHDP, ACIC 2016 / 2018 (semi-synthetic); LaLonde with Dehejia-Wahba (experiment against observation) |
| M | More data never widens; stronger assumptions never widen; point-identified cases collapse to the point |

## J. Marginal problems

Module: `Algebra/Marginal` (do local distributions glue).

| Known answer | Candidates |
|---|---|
| P | Fine's theorem (CHSH and gluing); the PR box (does not glue); Vorob'ev (acyclic context hypergraphs always glue); Frechet bounds |
| O | An exact LP solver on the gluing LP |
| D | Small binary models by enumeration |

## K. Machinery (not mathematics)

| Unit | Known answers available | Today |
|---|---|---|
| Gates G0 to G8, release policy, signing, receipts, sandbox | Planted fixtures and the attack catalogue (A01 to A31): every expected verdict is stated in advance | G0 meta-gate; attacks harness (v0.1.8 step 7) |
| `Witnesses` (satisfiability of cited hypotheses) | D: each witness instantiates its hypotheses | G4 |
| Memory scheduler | Lean: Python decision equals the compiled Lean `mayGo` on about 150,000 cases | tests/test_membudget.py |
| Timing ledger | Planted ledgers with known averages | tests/test_timings.py |
| OCR and paper review | arXiv papers whose TeX source is public: the source is the ground truth for the OCR output; the four benchmark papers (step 8) | none yet |
| Cert Library of Alexandria | Re-certifying a stored certificate must reproduce its receipt | ALEXANDRIA gate |

## L. Planned families

| Family | Known answer candidates |
|---|---|
| F3 collective decision | PrefLib real elections, with winners recomputed by an oracle; textbook profiles (Condorcet cycles) |
| F3b impossibility by SAT | Tang-Lin computer-aided base cases (known UNSAT); SATLIB uf / uuf sets (known SAT / UNSAT) |
| Coalitions | Glove and majority games (core known non-empty or empty); Bondareva-Shapley as M |
| Minimal infeasibility | Netlib infeasible set with published irreducible infeasible subsystems (Chinneck) |
| F5 nonlinear | Maros-Meszaros QP set (known optima); MINLPLib (proved global optima only); the Motzkin polynomial (non-negative, not a sum of squares) |
| Entropy bounds | Shannon inequalities (M); Zhang-Yeung non-Shannon inequality (P) |
| Semiotics corpora (v0.1.9) | No external ground truth; constructed cases with stated interpretive constraints (D) |
| Certificate composition | M only: scope never widens, assumptions accumulate, trust is the weakest link |

## Not testable against external data

- Claims whose content is a convention (sign choices pinned to `cal.*`): testable only for internal
  consistency (M) and against an oracle once its convention is pinned.
- Exceptional algebras and other cited results (declared data, see "cited, not proved"): the dimensions are
  checked against the citation, not recomputed.
- Physical taglines and interpretive prose: out of scope.

## Next

Work through the domains one at a time and, for each, choose: which known-answer kinds, which sources, the
pass rule, and where the cases live (a G0-style corpus with an expected answer per case, held in a signed lock).
