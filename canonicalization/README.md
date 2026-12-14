# Canonicalization checks

Machine checks of the algebra and representation theory in "Field Theoretic Self-Attention:
A Canonicalization of Born, Lorentz, and Killing", the companion to "On Information Physics"
(the Causal Accumulation Law). The paper comes in two editions that say the same thing block for
block: the matrix edition in M2(C), `FieldTheoretic_SelfAttention_Born_Lorentz_Killing.pdf`, and
the Clifford edition in Cl(3,0), `FieldTheoretic_SelfAttention_Born_Lorentz_Killing_Clifford.pdf`,
both in this folder with their LaTeX sources. Each step carries a short bracketed tag naming
the principal Lean theorems and sympy checks below. Two independent methods:

- `lean/` - Lean 4 (v4.35.0) with Mathlib v4.35.0 and PhysLean. 413 theorems, no `sorry`,
  no `native_decide`, no custom axioms. `CalChecks/Crosscheck.lean` prints the axioms of
  every theorem; all depend only on `propext`, `Classical.choice`, `Quot.sound`.
- `python/` - sympy exact symbolic checks, 67 of 67 passing, `check_biquaternion.py`, 18 of 18, and `check_entanglement.py`, 10 of 10.

Of the first 294, 207 are in the nine original files, whose axioms `Crosscheck.lean` prints. The
other 87 (`ThreeWay.lean` 12, `CliffordNative.lean` 72, `CliffordPhyslib.lean` 3) are under the
same conditions; each of those files ends with its own `#print axioms` lines.

## Run

```
cd lean
lake exe cache get
lake build CalChecks
```

```
python python/check_onesheet_sympy.py
python python/check_clifford_dictionary.py
python python/check_clifford_native.py
python python/check_naturality.py
python python/check_area_killing.py
python python/check_schild.py
python python/check_threeway.py
python python/check_radius.py
python python/check_biquaternion.py
python python/check_entanglement.py
```

## Python files

| File | Content |
|---|---|
| `check_onesheet_sympy.py` | The 67 checks of the matrix edition, in M2(C) |
| `check_clifford_dictionary.py` | D1-D18: each Clifford operation against its matrix counterpart, in the Pauli representation |
| `check_clifford_native.py` | The same labels again in Cl(3,0) built from the generator relations, with no matrices until a final block `REP` that ties the product to the Pauli representation; 104 of 104 |
| `check_naturality.py` | N1-N3: no linear equivariant map from the carrier to the Hermitian slice; `J J†` is the only quadratic one invariant under right U(2), up to scale |
| `check_area_killing.py` | W1-W4: the area element of a plane of vectors is a Killing norm |
| `check_schild.py` | S1-S8: the squared area element against its root. The square is Schild's integrand and is invariant only under unit-Jacobian changes of sheet coordinates; its solutions have constant area density and solve the Nambu-Goto equations; a rotating string as a worked case. Classical, flat space |
| `check_threeway.py` | T1-T3: `det X = (tr X)^2/4 + (1/8) kappa(iX, iX)` on the Hermitian slice, in matrix and Clifford form; runs three scripts in `threeway/` |
| `check_radius.py` | T4-T7: the relation solved for the radius, `|x|^2 = (tr X)^2/4 - det X = -(1/8) kappa(iX, iX)`; rank one, where the Born and Killing readouts coincide; conjugation keeps all three readouts; congruence keeps only the determinant, a boost trading trace for Killing form, while SU(2) keeps all three. Each in matrix form and in Cl(3,0) without matrices. Sympy only |
| `threeway/` | Eight independent tests of that relation: exact, 50-digit numeric, mutation, pure-Python rational, step-by-step and symmetry arguments |
| `check_biquaternion.py` | Q1-Q9: biquaternions, complex 2x2 matrices and Cl(3,0) built independently and compared: the three are one algebra; the involutions, norm, trace, units and grades correspond |
| `check_closure_mn.py` | M1-M10 at n = 2, 3, 4, 55 of 55: the closure `J J†` in M_n(C). Naturality, `det = |det J|^2`, Hermitian split, Killing form of gl(n), `e2 = (n-1)/(2n)(tr X)^2 + kappa(iX0,iX0)/(4n)`, `e2 = det` only at n = 2, `e2` Lorentzian of signature (1, n^2-1), closures in its future cone (a proper subcone for n >= 3), partial trace, I- and G-concurrence separating at n >= 3, SL(n) congruence fixing det but not `e2` for n >= 3 |
| `check_closure_poster.py` | P1-P12, 12 of 12: enlargements `J (+) 0` (non-unital; keeps tr and `e2`, kills det), `J (x) 1` (tr x m, det^m), `J (x) K` (product carrier), direct-sum `e2` cross term, Born weights of the basis `{1, i lambda_a}` (unequal unless `e0 = sqrt(2/n) 1`), and the image of the component law `Z = A e^{-H/tau} + (1-A) e^{iS/hbar}` |
| `check_component_law.py` | G1-G7, 8 of 8: the component-law region `L = {|Z_a| <= 1}` is not preserved by the gauge `J -> JU`, by `J (x) 1_m`, or by an adjoint basis change; it is preserved by `J (+) 0` with nested Gell-Mann bases; G7: with `H > 0`, `A < 0` reaches every `|z| > 1` |
| `check_fft_unitary.py` | F1-F9, 33 of 33: right-U(n) invariants of bidegree (d,d) are exactly the polynomials in `G = J J†` (n = 2, 3; d <= 3); the closure is the unique GL-equivariant, right-U(n)-invariant quadratic map up to a real scalar (n = 3, 4) |
| `check_natural_invariants.py` | 564 of 564: natural invariants along injective *-homs are functions of the normalized nonzero spectral measure; witnesses that tr, det, e2, rank and purity are not natural; the zero map collapses naturality |
| `check_entanglement.py` | E1-E9: Schmidt weights and concurrence of one carrier, in matrix form and in Cl(3,0) without matrices: closure as partial trace, eigenvalues `(1 +- v)/2`, `C = 2|det J|/tr = sqrt(1 - v^2)`, purity `= 1 - C^2/2`, invariance under unitaries, boosts adding rapidities, product carriers |

## Lean files

| File | Content |
|---|---|
| `Basic.lean` | Carrier, quaternion relations, Born quadratic, Hermitian slice and Minkowski determinant, purity, Lagrange identity, CHSH, uniqueness of alpha = 2 |
| `Extras.lean` | Bell correlation E = -a.b, Killing form of gl(2), Cl(3,0) map to the Pauli matrices |
| `RepTheory.lean` | Characters and weights for Clebsch-Gordan, SO(4) by left and right quaternion multiplication, real Killing signature, fractional integral eigenfunction |
| `Complete.lean` | Carrier bijection, cone stabilizer, POVM rows, purity from channels, SU(2) to SO(3), Tsirelson bound |
| `Structure.lean` | Kernel {+1, -1} of the spinor map, Mathlib `killingForm` over C and R, positive cone as one congruence orbit |
| `Clifford.lean` | Cl(3,0) isomorphic to M2(C) as real algebras, dimension 8 |
| `Final.lean` | 1 + 3 split under conjugation, boost dependence of purity, the Born rule as a kinematic theorem (`born_kinematic`) |
| `SO4.lean` | (Sp(1) x Sp(1)) / {+1, -1} isomorphic to SO(4) as groups: every rotation of the four channels is x -> p x q for unit quaternions (via Cartan-Dieudonne), kernel exactly (1,1) and (-1,-1) |
| `Crosscheck.lean` | Agreement with PhysLean's Pauli matrices and SL(2,C) results; axiom audit |
| `ThreeWay.lean` | `det X = (tr X)^2/4 + (1/8) kappa(iX, iX)` with Mathlib's `killingForm`: for all complex 2x2 over C, and for Hermitian X with the real form on su(2) |
| `CliffordNative.lean` | The dictionary as theorems, with Mathlib's `reverse` and `involute` on `CliffordAlgebra`: reversion is dagger, Clifford conjugate is adjugate, `q * conj q` is the determinant, scalar part is half the real trace. Then Clifford-form statements: closure, norm, sign flip under the pseudoscalar, real Killing form, three-readout relation |
| `CliffordPhyslib.lean` | PhysLean's own Cl(3,0) (`PauliMatrix.ofCliffordAlgebra`): same quadratic form, same map to the Pauli matrices |
| `Biquaternion.lean` | 29 theorems. `C (x) H = H[C] = M2(C) = Cl(3,0)` as algebra isomorphisms; the map `H[C] -> M2(C)` is the carrier itself. Quaternion conjugate is adjugate is Clifford conjugate; coefficient conjugate is grade involution; both together are dagger and reversion; quaternion norm is det is `N`; `i, j, k` are the unit bivectors; the complex unit is the pseudoscalar; which coefficient part lands in which grade |
| `Naturality.lean` | 11 theorems. The commuting squares in Mathlib's category-theory types: the closure `c(J) = J J†` as a `NatTrans` between `GL(2,C)`-sets (`closureNat`) and as a morphism in `Action (Type) GL(2,C)` (`closureAction`); trace, det and the Killing quadratic as `NatTrans` into the constant functor, for `U(2)`, `SL(2,C)` and `GL(2,C)` under Ad |
| `ClosureMn.lean` | 41 theorems, general n (any finite index type) unless stated. Naturality and gauge of `c(J) = J J†`; `det c(J) = det J conj(det J)`; Mathlib's `killingForm` on gl(n,C) equals `2n tr(AB) - 2 trA trB` (`toMatrix_ad`, `killing_eq_kappa`); the `e2` readout relation (`e2_readout`); `e2 = det` at n = 2 and not at n = 3; `e2` positive on 1, orthogonal to traceless, negative on traceless Hermitian; every closure in the closed future cone of `e2` (`clo_future`); the n = 3 null and timelike non-semidefinite matrices; direct sums, the non-unital embedding `J (+) 0`, Kronecker products, `J (x) 1`; `Herm+(2)` equals the closed future cone of `e2` (`two_cone_eq`), and for every n >= 3 it is a proper subcone (`null_not_psd_general`); `e2` splits along `R 1 (+) Herm_0` (`e2_split`); `SL(3,C)` congruence is not an `e2`-isometry (`three_sl_not_isometry`); `J -> J (+) 0` is a *-homomorphism (`embed_star_hom`); the component law reaches exactly the closed unit disk for `A in [0,1]` and all of C for real `A` (`law_bound`, `law_unit_disk`, `law_surj`). Ends with its own `#print axioms` lines |
| `ComponentLaw.lean` | 7 theorems. Exact counterexamples: the component law breaks under the gauge (`gauge_breaks`), under `(x) 1_2` (`tensor_breaks`) and under an adjoint SU(2) basis change (`adjoint_breaks`) |
| `NaturalInvariants.lean` | 47 theorems. *-homomorphism closure properties; the zero map makes every natural invariant constant; `charpoly(X (x) 1_k) = charpoly(X)^k`; standard morphisms multiply all nonzero multiplicities by one k; diag(1,1,2) and diag(1,2,2) are separated by a natural invariant; non-naturality witnesses for tr, det, e2, rank, purity. See `natural_invariants.md` |
| `Entanglement.lean` | 13 theorems. The carrier as a vector in `C^2 (x) C^2`: the closure is the partial trace over the column factor; the eigenvalues of the normalized closure are the Schmidt weights `(1 +- v)/2`; concurrence `C = 2 sqrt(p+ p-)`; purity `= 1 - C^2/2`; unitaries on either factor fix `C`; `C = |det J| / t`; a boost along the axis adds rapidities; the closure of a product carrier is the product of closures; the same in `Cl(3,0)`. Builds on `conc_sq`, `conc_eq_sqrt`, `conc_sech`, `schmidt_weights` of `SchrodingerEdge.lean` |

## Conventions the Clifford checks pin down

- The constant 1/8 in the three-readout relation is for the Killing form over the centre
  (the complex Lie algebra) and for the bivector algebra. With Mathlib's real Killing form on
  all of Cl(3,0) it is 1/16 (`threeway_Cl3_real`, against `threeway_spin3`).
- `N q = q * conj q` is central, in the span of 1 and the pseudoscalar, and is a real scalar
  only on paravectors and bivectors (`N_eq`, `N_pre`, `N_biv_val`).
- The Bell correlation `E(a,b) = -a.b` holds in the tensor product over the centre and fails
  in the plain real tensor product of two copies of Cl(3,0) (sympy, notes under C1-C3 and D17).

## Kinematics

The Born, Lorentz and Killing results are kinematic: they are proved from the carrier
`J` in M2(C) and its closure `J J†` alone, with no equation of motion. For Born this is
`born_kinematic`: for any nonzero carrier and any measurement (`E_m` positive semidefinite,
summing to 1), the weights `tr(E_m J J†) / tr(J J†)` are non-negative, sum to one, and are
unchanged under `J -> J U` with `U` unitary. Additivity is `born_additive`.

## Not formalized

- The complex Killing form stated in Clifford form (sympy only). Several Clifford-form
  theorems are on coordinate families, and most of their proofs transport through the
  isomorphism; only the statements are matrix-free.
- Naturality N1-N3 and area W1-W4, S1-S8 (sympy only).
- Zeeman's theorem.
- Clebsch-Gordan as a decomposition of representations (characters and weights only).
- The dynamics: the CAL integral itself and the transport and holonomy rows, which the paper defers.
- The forward lemma the paper discloses as unwritten (that the alpha = 2 integration carries
  the source current to 1 - R_n). `uniq_alpha_dotσ` proves the compatibility result only.
- The Bayesian reading of `J J†` and the category-theory remark, which the paper marks as readings.

## Wording fixed in the paper

These three points were found by the checks and are corrected in the current edition.

1. The uniqueness lemma needs 1 and R_n linearly independent; R^dagger = R and R^2 = 1
   alone allow R = +1 or -1. It does hold for R_n = n.sigma (`uniq_alpha_dotσ`).
2. The Bell paragraph's local line 1 - 2 theta/pi has the opposite sign to E = -cos theta.
3. I^alpha e^{s tau} = s^{-alpha} e^{s tau} needs lower limit -infinity and Re s > 0.

## The Schrodinger edge (alpha -> 1 from below)

Independent checks of "Schrodinger evolution from the bare Causal Accumulation Law at alpha -> 1^-"
(`docs/paper/cal_schrodinger_collapse.pdf`) and of its five-page canonical sheet
(`docs/paper/cal_schrodinger_canonicalization.pdf`). The paper's own script is
`scripts/cal_edge_transducer.py`; none of the checks below reuse it, except `N_followup.py`,
which loads it to compare numbers.

| File | Content |
|---|---|
| `lean/CalChecks/SchrodingerEdge.lean` | 28 theorems: a normalizable memory has no root on or outside the unit circle; flat-weight roots below, at and above alpha = 1; the weights tend to 1; the homogeneous recurrence above the edge; concurrence equals 1/gamma and sech of the rapidity; the self-normalization lemma |
| `python/edge/E_exact.py`, `E_rotation.py` | Exact algebra in sympy: 70 checks labelled by the paper's statement, including the order-by-order expansion behind the rotation theorem and its next-order terms |
| `python/edge/A_*.py` | mpmath at 40 digits or more: the Weyl integral, the Jonquiere memory sum, exact roots down to 1 - alpha = 1e-40, the tables, root counts by the argument principle |
| `python/edge/N_own.py`, `N_followup.py` | Direct iteration with independent code, then the paper's script run for comparison |
| `python/edge/G_check.py` | G1-G4: the corrected impulse response above the edge, the SL(2,R) class of the flat-weight recurrence, the unitarity exponents |

With `SchrodingerEdge.lean` the library has 322 theorems.

`E_exact.py` reports one failure by design: it tests the impulse response as the paper first
stated it (`exp(-s|n-n0|)/(2 sinh s)`), which has the wrong sign and answers a source held on.
The paper and the sheet now carry the corrected form, which `G_check.py` verifies.

What the checks changed in the paper: the impulse response above the edge; the wavepacket table
now shows the norm lost and the distance without rescaling; "70 to 97 percent of the norm" is a
ratio of amplitudes; the brake thresholds are for the simulated weights (0.097, 0.513); the
long-wavelength exponent keeps its -(pi/4)(1 - alpha) term; two rows of the normalizable-kernel
table depended on a 400-lag cut; the frozen carrier at alpha = 1 is stated for convergent sums.

Not proved: the rotation theorem (formal expansion, reproduced symbolically and matched by exact
roots to 34 digits); Jonquiere's formula (cited, verified numerically); the two-carrier
"no interaction" remark, which no check covers.

## The closure at alpha = 2 (the Feynman path sum)

Independent checks of "An Axiomatic Derivation of the Feynman Path Sum at the Light-Cone Kernel Width and
Closure Order alpha = 2 of the Causal Accumulation Law"
(`docs/paper/cal_feynman_alpha2.pdf`) and of its five-page canonical sheet
(`docs/paper/cal_feynman_canonicalization.pdf`). The paper's own script is
`scripts/cal_feynman_alpha2.py`; none of the checks below reuse it, except `N_compare.py`,
which loads it unchanged to compare numbers.

| File | Content |
|---|---|
| `lean/CalChecks/FeynmanAlphaTwo.lean` | 38 theorems: the light-cone profile `h_alpha` is constant on (0, pi/2) exactly at alpha = 2; the Klein-Gordon dispersion relation with `mu tau_c = 1/sqrt 2` and its sign-flipped form; `(-mu^2)^n = (i mu)^(2n)` and the step from one term of the path sum to the next; an absolute-convergence majorant for the path sum; constancy of the closure on one sign of frequency and the cross terms on two; the two-sided bound on the nonrelativistic dispersion error |
| `python/alpha2/E_exact.py` | Exact algebra in sympy: 95 checks labelled by the paper's statement |
| `python/alpha2/G_check.py` | G1-G4: the boost on null coordinates, the class of the pair matrix, the next coefficient of the Lorentz defect, the rotation of (s, c\|k\|) |
| `python/alpha2/A_symbol.py`, `A_near2.py`, `A_pathsum.py`, `A_nr.py` | mpmath at 40 digits or more, 231 checks: the symbol of the light-cone memory, exact roots near alpha = 2, the path-sum terms and Bessel resummations, the nonrelativistic limit |
| `python/alpha2/N_sim.py`, `N_tables.py`, `N_compare.py` | Direct simulation on a null lattice with independent code (29 checks), the paper's tables rebuilt, then the paper's script run for comparison |
| `python/alpha2/T_alpha_test.py` | The law at any one alpha near 2: roots, decay rates, and the crossover from exponential decay to the algebraic tail (`python T_alpha_test.py 1.9 long`) |

With `FeynmanAlphaTwo.lean` the library has 360 theorems. The file ends with its own
`#print axioms` lines. `Biquaternion.lean` (29) and `Naturality.lean` (11), added afterwards, bring it to 400. `Entanglement.lean` (13), written for the six-page edition of the sheet, brings it to 413.

`A_near2.py` reports one failure by design: it tests a figure in the caption of the near-2 table
as the paper first gave it. The paper now carries the corrected figure. `N_tables.py` reports
five, also by design: its independent rebuild starts the checkerboard walk with a free first step
(four rows) and differences the 3+1 tail in the interior of the grid (one row), where the paper's
script fixes the first step and includes the grid edge. Both differences are now stated in the
paper's captions; `N_compare.py` runs the paper's script and confirms the grid-edge cause.

What the checks changed in the paper: no displayed formula was wrong. The proof of the symbol
formula now covers 0 < alpha <= 1 by continuation; the first-order rate near 2 is stated for the
imaginary part only, with its measured next-order coefficient; "not constant" on mixed
frequencies became "in general not constant", with the exact condition and a counterexample;
the rescaled nonrelativistic kernel is said not to be a group at finite c; the checkerboard
normalization is spelled out; three table captions now say what the grid and the counting
threshold actually do.

New in the paper, found by the checks: below alpha = 2 the exponential decay belongs to the poles
only. The symbol also has branch points at omega = +-c|k|, and their contribution falls as
t^(-alpha) at the massless frequency and dominates at late times. This is measured, with the
origin identified; it is not derived.

Not proved: the symbol formula itself; the retarded Green function and the descent to 3+1; the
Bessel resummations; the lattice limit of the checkerboard; the near-2 theorem; the step from one
Fourier mode to L2. All of these are checked symbolically or numerically only.

## Errata: the component law (December 2026)

Two statements made while checking the M_n(C) poster were wrong and were corrected by the checks
before anything was published:

1. "With only `A + B = 1`, `A < 0` reaches every `|z| > 1`." True when `H > 0` is allowed, false
   with `H = 0`. (This entry first called the statement false outright; the closure-family paper's
   peer audit caught that.) With `H = 0` the parameter that reaches `z` is
   `A = (1 - |z|^2) / (2 (1 - Re z))`; for `|z| > 1` it is negative when `Re z < 1` and greater than 1
   (so `B < 0`) when `Re z > 1`. With `H > 0`: put `s = (|z| - 1)/4`, `t = |z + s| - 1 > s`, `A = -t`,
   `e^{-H/tau} = s/t`, `w = (z + s)/(1 + t)`; then `A e^{-H/tau} + (1 - A) w = z` (`check_component_law.py` G7).
   Conversely `A < 0` forces `|z| >= 1`. (`check_closure_poster.py` P11 first failed on the `H = 0` case.)
2. "`H = 0` reaches every `z`." False on the line `Re z = 1`, `z != 1`, where `|z - A|^2 - (1 - A)^2 = y^2 > 0`
   for every real `A`. There `e^{-H/tau} = 1/2`, `A = -t` with `(3/4) t^2 + t = y^2` works (`law_surj`, P12).
