# Held-out papers: inventory of mathematical machinery (v0.1.9 semiotics sources), 2026-12-18

Papers (held out as a future test of rigorization; not verified here, not copied anywhere):
- P1: `~/custodes-w3kan/docs/06New_DAG_city (6).pdf` (6 pages)
- P2: `~/custodes-w3kan/docs/0Non_markovian_game_theory_paper_2_0_1 (1).pdf` (11 pages)

Contamination rule applied: every row names generic machinery only. No theorem, lemma, claim, number, model,
example or construction of either paper is restated. Every proposed fixture is a textbook instance or "standard".

Coverage sources: shipped Custodes families (`custodes/lean/Custodes/`, read at `~/custodes-w3kan`), Mathlib at rev
`56a0058` (grepped in `~/custodes-v018/custodes/lean/.lake/packages/mathlib`, the same rev the w3kan manifest
pins; the w3kan worktree has no `.lake`), Physlib in `~/custodes-local/custodes/physcheck` (alpha-tier files marked).
"Partial" means a definition or theorem exists but no certificate or fixture path does.

Size: S = one Library entry or a corpus file on a shipped spec; M = a new spec or a small Lean development;
L = a new family or a substantial formal development.

## 1. Machinery tables

### P1 (causal graphs, estimation, Lorentzian geometry)

| # | Machinery (neutral name) | Kind | Covered by | Generic fixture or Library entry | Size |
| --- | --- | --- | --- | --- | --- |
| D1 | Finite directed acyclic graphs: directed paths, ancestor sets, topological orders | structure | Partial: Mathlib `Digraph`, `Quiver.Path`, `Quiver.Reachable`, core `Relation.TransGen`; no acyclicity predicate for digraphs (`SimpleGraph.IsAcyclic` is undirected). GAP for an acyclicity certificate | Rank function strictly increasing along every edge implies acyclic; ancestor set of a node in a five-node textbook DAG, by `decide` | S |
| D2 | Conditional probability, Bayes rule, law of total probability on finite spaces | standard theorem | Mathlib `ProbabilityTheory.cond`, `cond_apply`, `cond_eq_inv_mul_cond_mul`, `cond_add_cond_compl_eq`, `sum_meas_smul_cond_fiber`. GAP for an exact finite certificate | Rational joint table on two binary variables; posterior and marginal checked exactly | S |
| D3 | Conditional independence | definition | Mathlib `ProbabilityTheory.CondIndepFun`. GAP for a finite factorization check | Three binary variables, factorization p(x,y given z) = p(x given z) p(y given z) checked on a rational table, plus a planted non-factorizing table | S |
| D4 | Structural causal models, the do-operator, truncated factorization | definition / structure | GAP | Pearl (2009) ch. 3 generic three-node model with rational mechanisms; interventional distribution computed by truncated factorization | M |
| D5 | d-separation and path blocking (chains, forks, colliders) | standard theorem / technique | GAP | Koller and Friedman (2009) sec. 3.3 reachability ("Bayes-ball") on a textbook DAG; planted wrong separation statement refused | M |
| D6 | Backdoor criterion and adjustment formula | standard theorem | GAP | Pearl (2009) Thm 3.3.2 on a generic confounded triple with rational tables: adjusted and unadjusted quantities computed exactly | M |
| D7 | Collider (selection) bias, Berkson's paradox | standard theorem | GAP | Two independent binary causes, one common effect; independence holds marginally and fails conditional on the effect (Berkson 1946, standard) | S |
| D8 | Cross-entropy objective, Kullback-Leibler divergence, maximum likelihood | definition | Partial: Mathlib `InformationTheory.klDiv` (measure level), `Real.negMulLog`. Exact finite verdicts need intervals (logarithms) | Gibbs inequality on a two-point distribution, verdict as an interval against a threshold | M |
| D9 | Consistency of empirical estimators (law of large numbers); bias-variance decomposition of mean squared error | standard theorem | Mathlib `ProbabilityTheory.strong_law_ae`; bias-variance identity not probed by name, elementary | Library citation of the strong law; bias-variance identity on a finite rational distribution | S |
| D10 | Finite-state compression of unbounded histories (pigeonhole counting) | standard theorem | Mathlib `Fintype.exists_ne_map_eq_of_card_lt` | No injection from length-n words over k letters into m states when m < k^n, small instance by `decide` | S |
| D11 | Memoryless versus history-integrating kernels: Dirac measures, normalized memory kernels, convolution in time | definition | Mathlib `MeasureTheory.Measure.dirac`, `ProbabilityTheory.Kernel`, `IsMarkovKernel`, `MeasureTheory.convolution`, discrete convolution in `Topology/Algebra/InfiniteSum/DiscreteConvolution` | Discrete convolution with nonnegative weights summing to 1 preserves total mass, rational instance | S |
| D12 | Lorentzian causal structure: light cones, causal past of an event | structure | Partial: Physlib `PhyslibAlpha/Relativity/Causality/LightCone` (alpha tier); Custodes `Algebra/Lorentz` (Minkowski matrices over Q); nothing in Mathlib | Causal precedence of rational events in Minkowski space (interval sign and time order), and its invariance under a rational Lorentz matrix | S/M |
| D13 | Retarded Green's function of the wave operator; linearized gravity in trace-reversed form | standard theorem | Partial: Physlib `PhyslibAlpha/ClassicalFieldTheory/KleinGordon/GreenOperators`, `WaveEquation/Kirchhoff` (alpha tier); linearized Einstein equations GAP | Physcheck target only: support of the retarded propagator in the closed future cone (standard) | L |
| D14 | Pseudo-Riemannian metric, Levi-Civita connection, Christoffel symbols, index raising | structure | Partial: Mathlib `RiemannianBundle`, `CovariantDerivative.IsLeviCivitaConnection` (Koszul formula, uniqueness) | Christoffel symbols of the round 2-sphere in spherical coordinates | M |
| D15 | Riemann curvature tensor and its contractions (Ricci, scalar, full quadratic invariants); Jacobi (tidal) operator along a curve | definition / standard theorem | GAP (Mathlib none; Physlib only metric-specific files) | Constant-curvature 2-sphere: sectional curvature 1, Jacobi operator along a great circle | L |
| D16 | Curve functionals: length and energy of a curve, line integral of a field along a path | definition | Partial: Mathlib interval integrals; no manifold length functional found | Length of a polygonal path under a constant rational metric, exact with square-root-free energy functional | M |
| D17 | Variational problems over admissible paths: infimum, minimizers, geodesics; discrete analogue: shortest paths on a weighted DAG | standard technique | Continuous: GAP. Discrete: F1 LP (shipped) via the shortest-path LP and its dual potentials; Mathlib `Quiver.shortestPath` (length only) | Ahuja, Magnanti and Orlin (1993) ch. 4 shortest-path LP on a textbook weighted DAG, optimality certified by dual potentials | S (discrete) / L (continuous) |
| D18 | Symmetry notions: global phase invariance versus diffeomorphism invariance (general covariance) | structure | GAP (Mathlib has the circle group; no general-covariance statement) | None proposed before v0.2 | L |
| D19 | Unitary evolution by exponentiation of a skew-Hermitian generator | standard theorem | Mathlib `NormedSpace.exp`, `Matrix.exp` (`Analysis/Normed/Algebra/MatrixExponential`) | Exponential of a skew-Hermitian 2x2 matrix is unitary (Library citation) | S |

### P2 (finite games, dynamics, Hilbert-space measurement, field theory)

| # | Machinery (neutral name) | Kind | Covered by | Generic fixture or Library entry | Size |
| --- | --- | --- | --- | --- | --- |
| N1 | Finite normal-form games: players, product strategy spaces, utility vectors | structure | F2 games (`Games/Normal`: `Profile`, `payoff`) | Standard | S |
| N2 | Mixed strategies as distributions on pure strategies | definition | F2 (`IsDist`, `IsMixed`, `dirac`) | Standard | S |
| N3 | Nash equilibrium: pure, mixed, epsilon | definition | F2 (`checkPureNash`, `checkMixedNash`, `checkEpsNash`, soundness theorems) | Matching pennies, battle of the sexes | S |
| N4 | Best responses and the best-response correspondence | definition | F2 partial (`payoff_le_of_pure`, `not_dominated_of_belief`; no standalone best-response spec) | Best-response certificate per player in a 3x3 textbook game, corpus on mixed-Nash spec | S |
| N5 | Utility decomposed into own and pairwise terms: polymatrix and graphical games | structure | F2 via the strategic form (small player counts) | Janovskaya (1968) three-player polymatrix game in strategic form | S |
| N6 | Coordination games and Pareto ranking of equilibria | structure | F2 (`ParetoDominates`, `checkParetoDominated`) | Stag hunt | S |
| N7 | Trembling-hand perfect equilibrium (Selten 1975) | definition / standard theorem | Partial: for two players, perfect iff Nash in undominated strategies (van Damme 1991, cited); checkable as an F2 mixed-Nash certificate plus undominated certificates | A bimatrix game with one Nash equilibrium in a weakly dominated strategy (standard) | S/M |
| N8 | Evolutionarily stable strategies (Maynard Smith and Price 1973) | definition | GAP | Hawk-dove with rational payoffs (ESS); rock-paper-scissors (Nash, not ESS) | M |
| N9 | Potential games and the finite improvement property (Monderer and Shapley 1996) | standard theorem | GAP | Rosenthal (1973) congestion game: exact potential checked on every unilateral deviation; an improvement path ending at a pure Nash equilibrium | M |
| N10 | Learning and evolutionary dynamics: best-response dynamics, gradient flows, replicator dynamics, stability of rest points (Lyapunov, Taylor-Jonker) | standard theorem / technique | GAP (Mathlib `IsPicardLindelof` for ODE existence only) | Replicator rest points of a 2x2 symmetric game, stability by sign of a rational derivative | L |
| N11 | Repeated games with histories, history-dependent strategies, perfect monitoring (finite horizon) | structure | GAP as a family; a finite-horizon instance flattened to its reduced strategic form is F2 | Twice-repeated prisoner's dilemma in reduced strategic form | M |
| N12 | Finite stochastic games, stationary strategies, Markov perfect equilibrium (Shapley 1953) | structure / standard theorem | GAP | Two-state discounted game with rational discount; one-shot-deviation check as a finite linear system | L |
| N13 | Finite Markov chains: row-stochastic matrices, stationary distributions | definition / standard theorem | Partial: Mathlib `Matrix.rowStochastic`; stationary distribution GAP | Rational 3-state chain with pi P = pi checked exactly | S |
| N14 | Sequential Bayesian updating on observed histories | standard theorem | Mathlib `cond_eq_inv_mul_cond_mul`, `cond_cond_eq_cond_inter` | Two-step posterior on a rational table (shares D2) | S |
| N15 | Bayesian games with a common prior, in ex-ante strategic form | structure | F2 via the S-B3 pattern (Lewis signaling with a rational prior) | Standard two-type game | S |
| N16 | Extensive-form games with information sets (imperfect information) | structure | GAP | Kuhn poker in extensive form (standard) | L |
| N17 | Hilbert-space measurement: orthonormal bases, superposition, Born probabilities as squared moduli, orthogonal projections summing to the identity | standard theorem | Mathlib `OrthonormalBasis.sum_inner_mul_inner`, `orthogonalProjectionOnto`; Custodes `Algebra/Pauli` (arithmetic over Q(i)) | Qubit state with Gaussian-rational amplitudes; squared moduli sum to 1 (Library) | S |
| N18 | Polar form of a complex number (modulus and argument) | standard theorem | Mathlib `Complex.norm_mul_exp_arg_mul_I` | Library citation | S |
| N19 | Time-ordered exponential (Dyson series) for a time-dependent generator | definition | GAP (Mathlib exponential covers constant generators only) | Piecewise-constant generator: ordered product of matrix exponentials over two non-commuting steps | L |
| N20 | Algebra generated by a set of operators: closure under linear combination, composition, commutator | definition | Mathlib `Algebra.adjoin`, `LieSubalgebra.lieSpan` | Lie closure of two Pauli generators spans su(2) over Q(i) | M |
| N21 | Structure-preserving bijections and naturality: isomorphisms, conjugacy of dynamical maps | definition | Mathlib `Equiv`, `Function.Semiconj` | Two finite dynamical systems conjugate by an explicit bijection, by `decide`; planted non-commuting square refused | S |
| N22 | Lagrangian field theory: action with volume form sqrt|g|, first variation, Euler-Lagrange equations | standard theorem | Partial: Physlib `PhyslibAlpha/ClassicalFieldTheory/Local/FirstVariation` (alpha tier); Mathlib none | Free scalar field Lagrangian, Euler-Lagrange equation (physcheck) | L |
| N23 | Second-order conditions: stationary point with positive-definite second variation is a strict local minimum | standard theorem | Partial: Mathlib `IsLocalMin.hasFDerivAt_eq_zero`, `isLocalMin_of_deriv_deriv_pos` (one variable), `Matrix.PosDef`; multivariable test not found | Rational quadratic form with positive-definite Hessian | S/M |
| N24 | Pseudo-Riemannian manifolds with a covariant time derivative; complex tensor fields of rank 2 and rank-(2,2) operators on them | structure | Partial (as D14) | Shares D14 fixture | M |
| N25 | Fractional-order derivatives and power-law memory kernels (Riemann-Liouville, Caputo) | definition | GAP (not in Mathlib) | Riemann-Liouville integral of a monomial, standard closed form | L |
| N26 | Chaotic dynamics: sensitive dependence on initial conditions, Lyapunov exponents | definition | GAP | Doubling map on the circle (standard) | L |
| N27 | Stochastic perturbation of dynamics (noise processes) | structure | Partial (Mathlib probability; not probed by name) | None proposed before v0.2 | L |
| N28 | Integral operators with inverse-distance kernels (Newtonian or Coulomb type) | definition | GAP | Newtonian potential of a uniform ball (standard) | L |
| N29 | Canonical uncertainty relation (Robertson) | standard theorem | GAP (Mathlib none; Physlib only model-specific files) | Robertson inequality for Pauli X and Z on a rational qubit state | M |
| N30 | Path-integral or Gibbs weighting of trajectories by an action | technique | GAP | Log-sum-exp over the paths of a small weighted DAG, interval verdict | M |

Row counts: P1 19, P2 30, total 49.

## 2. Gaps, merged and ordered by number of uses across both papers

| # | Gap | Uses (rows) | Proposed home | v0.1.9? |
| --- | --- | --- | --- | --- |
| G1 | Variational calculus over paths and fields: curve functionals, infimum over admissible paths, action functionals, Euler-Lagrange, second-order conditions, path weighting | 5 (D16, D17, N22, N23, N30) | Discrete shortest path: F1 corpus (shipped). Continuous parts: after v0.2, F5 widened ("nonlinear optimization and dynamics"); Euler-Lagrange via physcheck | Discrete shortest-path LP fits; rest waits |
| G2 | Causal identification on finite DAGs: acyclicity certificate, d-separation, do-operator, backdoor adjustment | 4 (D1, D4, D5, D6) | Acyclicity / topological order: new Library lemma certificate (v0.1.10). The rest: after v0.2, "identifiability of interpretive mechanisms" family (DoWOPRCalc build, re-checked here) | Waits |
| G3 | Curvature and covariant machinery on pseudo-Riemannian manifolds: Riemann tensor, contractions, Jacobi operator, Christoffel symbols | 3 (D14, D15, N24) | After v0.2: physcheck target on Physlib plus Mathlib's Levi-Civita connection; no Custodes family | Waits |
| G4 | Exact finite probability certificates: Bayes posterior, total probability, conditional-independence factorization | 3 (D2, D3, N14) | New Library lemma certificates citing Mathlib's `ProbabilityTheory.cond` lemmas (v0.1.10) | Waits (theorems exist in Mathlib; only the certificate path is missing) |
| G5 | Equilibrium refinements and structure in F2: ESS, exact potentials and finite improvement, trembling-hand perfection | 3 (N7, N8, N9) | Perfection for two players: F2 corpus composing mixed-Nash and undominated certificates, characterization cited. ESS and potentials: new F2 specs | Perfection corpus fits; ESS and potential specs wait unless a new spec inside F2 is approved |
| G6 | Repeated and stochastic games, Markov chains: finite-horizon repeated games, stationary distributions, Markov perfect equilibrium | 3 (N11, N12, N13) | Finite-horizon repeated game: F2 corpus in reduced strategic form. Stationary distribution: Library lemma (v0.1.10). Stochastic games and MPE: after v0.2, with "interpretation as a non-Markovian dynamical system" | Repeated-game corpus fits; rest waits |
| G7 | Lorentzian causal structure and retarded propagators | 2 (D12, D13) | After v0.2, physcheck (Physlib alpha tier); rational causal-precedence fixture could reuse Custodes `Algebra/Lorentz` as a Library entry | Waits |
| G8 | Learning and evolutionary dynamics with stability of rest points | 1 (N10) | After v0.2, F5 widened | Waits |
| G9 | Collider (selection) bias | 1 (D7) | Library lemma certificate on a rational table (v0.1.10); later the identifiability family | Waits |
| G10 | Divergences on finite distributions (KL, cross-entropy) | 1 (D8) | After v0.2, the Shannon-type entropy family | Waits |
| G11 | Bias-variance identity as a certificate | 1 (D9) | Library lemma (v0.1.10) | Waits |
| G12 | Extensive-form games with information sets | 1 (N16) | After v0.2, new games family | Waits |
| G13 | Time-ordered exponential | 1 (N19) | After v0.2, F5 widened | Waits |
| G14 | Fractional calculus | 1 (N25) | After v0.2; needs a Mathlib development first | Waits |
| G15 | Chaotic dynamics, Lyapunov exponents | 1 (N26) | After v0.2, F5 widened | Waits |
| G16 | Stochastic perturbation of dynamics | 1 (N27) | After v0.2 | Waits |
| G17 | Inverse-distance integral operators | 1 (N28) | After v0.2, physcheck | Waits |
| G18 | Robertson uncertainty relation | 1 (N29) | After v0.2, physcheck; a rational qubit instance could be a Library entry on `Algebra/Pauli` | Waits |
| G19 | General covariance versus global phase symmetry | 1 (D18) | Out of scope before v0.2 | Waits |

What fits v0.1.9 (corpora on shipped families, no new family, no new spec):
1. Shortest path on a weighted DAG as an F1 LP with dual potentials (part of G1).
2. Two-player trembling-hand perfection as an F2 corpus pair, mixed-Nash plus undominated certificates, with van Damme's characterization as a declared cited result (part of G5; composition rules 1 and 2 of V0.2_PLAN apply).
3. Finite-horizon repeated games in reduced strategic form on F2 (part of G6).
Covered rows that also yield v0.1.9 corpus files with no gap: N3 to N6 and N15 (F2), N17 (Pauli arithmetic as a Library entry is v0.1.10, so not counted here).

## 3. Novel machinery (statement-free; left for the future test)

P1:
- novel machinery: curvature-stress functional along a representation trajectory
- novel machinery: least-action selection rule over admissible causal trajectories built on that functional
- novel machinery: curvature-intensity threshold switching between kernel regimes
- novel machinery: memory-weight times delayed-propagator kernel factorization
- novel machinery: navigational address structure (core, metric, transport, neighbor sets)
- novel machinery: attractor and repulsor contrastive correction to a conditional
- novel machinery: information-to-capacity ratio between a causal past and a hidden state

P2:
- novel machinery: operator basis for a tensor-valued cognitive field and its evolution equation
- novel machinery: recursive history-referencing operator and the algebra it generates
- novel machinery: correspondence map between games and field configurations
- novel machinery: action functional encoding utility
- novel machinery: collective coupling operator on a cognitive manifold
- novel machinery: helical fiber bundle trajectories and phase-based adjustment
- novel machinery: substrate-dependent parameter family modulating updates
- novel machinery: self-play formulation of individual learning

## 4. Contamination note

No theorem, lemma, corollary, claim, number, worked case or construction of either paper appears above; machinery
is named generically and every fixture is a textbook instance or marked standard.
Novel items are names only, without statements, so the future rigorization test is not handed its answers.
