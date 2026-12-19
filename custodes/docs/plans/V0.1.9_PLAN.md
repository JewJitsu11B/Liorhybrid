# Plan: v0.1.9, semiotics corpora and the imaging-fidelity family (rev. 1, 2026-12-18)

*DRAFT, pending audits and checks. Prepared so the release runs straight through once v0.1.8.1 is released
(Sam, 2026-12-18: "get 0.1.9 prepped and ready to go for when this is done so it can just run straight
through"). Sources: `V0.2_PLAN.md`, track B (semiotics); `IMAGING_FIDELITY_PLAN.md` rev. 3 (option A: the
family lands in v0.1.9); the decisions of 17 December 2026 (below).*

## What v0.1.9 is

Two bodies of outside claims on the hardened chain, with no change to the trust model:

1. **Semiotics corpora (track B, items S-B1 to S-B5).** Fixture corpora and scope statements on families that
   already shipped, so no family is added. Every certificate establishes compatibility or incompatibility under
   stated interpretive constraints, never what a sign means (Pauli's condition; G8 refuses citing one for a
   claim about meaning).
2. **Imaging fidelity (items I1 to I11).** A second outside domain: exact claims about whole-slide images
   converted, transformed and served to browsers, with tolerance stacking and holonomy of conversion and
   registration loops. One new family (imaging), on F1, Kan bounds, F4 and the gluing and S3 machinery.

## Held-out sources (Sam, 2026-12-18)

Two papers join the semiotics sources but are **set aside as a future test** of the system's ability to rigorize
a paper: `docs/06New_DAG_city (6).pdf` (P1) and `docs/0Non_markovian_game_theory_paper_2_0_1 (1).pdf` (P2).
They are not verified in v0.1.9. What v0.1.9 takes from them is only the mathematical machinery they use, so that
the families and the Cert Library cover it before the test.

- **Contamination rule.** Fixtures, Library entries and specs built for this cover generic machinery with
  textbook instances. None restates a theorem, claim, number, example or construction of either paper. Machinery
  that is the papers' own is recorded by name only, without a statement, and left for the test. No agent working
  on v0.1.9 reads the two PDFs; the inventory below is the only input.
- **Inventory.** `~/v018-briefs/v019/HELDOUT_MATH_INVENTORY.md`: 49 rows (19 in P1, 30 in P2), 19 merged gaps
  (G1 to G19), 15 novel items by name.
- **In v0.1.9 (step 4b):** the three gap slices that fit corpora on shipped families: a shortest path on a
  weighted DAG as an F1 linear program certified by dual potentials (part of G1); trembling-hand perfection for
  two players as an F2 corpus pairing a mixed-Nash certificate with undominated certificates, with the
  two-player characterization (van Damme 1991) declared as a cited result (part of G5); finite-horizon repeated
  games flattened to reduced strategic form on F2 (part of G6).
- **Decided (Sam, 2026-12-18): in v0.1.9 (step 4c).** Evolutionarily stable strategies and exact potential
  games (rest of G5) as new specs inside F2: the one exception to "no new spec" in this release, since they
  extend a shipped family rather than add one.
- **v0.1.10, Cert Library lemma certificates:** exact Bayes and conditional independence, DAG acyclicity,
  stationary distributions of finite Markov chains, collider bias, the bias-variance identity.
- **After v0.2:** the identifiability family (d-separation, the do-operator, backdoor adjustment); F5 widened
  for continuous variational problems and dynamics; the physcheck target on Physlib (curvature, Lorentzian
  causality, propagators, Euler-Lagrange, Robertson uncertainty); a Shannon-type entropy family (KL
  divergence); extensive-form games.
- **The future test** (after the gaps above are covered, date not set): the pipeline of C1 runs on both papers
  from the PDF alone, with simulated confirmation as in the v0.1.8 benchmark step, and reports coverage,
  verified, refuted, in scope but not extracted, and out of scope.

Release v0.1.9 is the first release whose families rest on v0.1.8.1's tooling: the preflight, declared
timeouts, the release principal in code, the record-only papers step and the incident log.

## Starts when

- Now. The owner approved starting v0.1.9 with "begin the 0.1.9 stuff" (19 December 2026), after the analysis
  that only step 14's version bump depends on v0.1.8.2 being tagged and published. Steps 0 to 13 build on the
  main branch; step 14's version bump waits for v0.1.8.2's tag and PyPI upload, because the publishing workflow
  releases whichever untagged version the main branch carries. Every family here inherits v0.1.8.2's gates.
- Specifically used from v0.1.8.1: step 10 (minimal infeasibility on F1) for I10d; step 6 (F4 moderation) for
  I7; step 11 (marginal problems) for nothing directly, but its Z3 wiring pattern; the preflight (step 1) for
  the imaging preflight additions; step 14's `B.` tag and bounded heartbeat raise, available to any
  certificate that needs them.

## Decisions already taken (do not reopen)

- 2026-12-16: v0.1.9 is semiotics on shipped families (Sam: "So v0.1.9 step").
- 2026-12-17: the imaging family lands in v0.1.9, foundations planned beside v0.1.8.1 (option A).
- 2026-12-17: decoder libraries go to the Library of Alexandria part (v0.1.10), except a minimal set enough to
  test basic functionality (Sam). The full set (OpenSlide with libvips, imagecodecs, pydicom) is v0.1.10 work.
- 2026-12-17: Lean is the check; Python is not a check of Lean (Sam: "Python isn't a reliable check of lean.
  Just lean for now."). Python checkers here stay where the kernel cannot go (gigapixel pixel data), are labeled
  as such, and never stand in for a kernel check of anything Lean can hold.
- 2026-12-17: generated certificates may raise maxHeartbeats, declared in the sidecar and bounded by the policy
  ceiling (built in v0.1.8.1 step 14).

## Defaults for the imaging decisions still open (proceed on these unless Sam changes them)

These are the recommendations of `IMAGING_FIDELITY_PLAN.md`. They are marked so an agent never decides them:

- **D-I3 Roadmap naming:** v0.1.9 is named "semiotics corpora and the imaging-fidelity family".
- **D-I5 Stacking norm:** maximum per pixel (exact, matches "no pixel off by more than k"); root-sum-square only
  as an estimate, never as a bound.
- **D-I6 Holonomy scope:** affine coordinate loops first, exact on rationals; color loops only after I10e, as
  bounded holonomy.

## The minimal decoder set (Sam's decision applied)

Enough to test basic functionality, in a separate venv `~/.venvs/imaging` (never `~/.venvs/custodes` or
`~/miniforge3`), versions pinned with hashes in `requirements-imaging.lock`:

- **tifffile** (pure Python with numpy): TIFF and pyramidal TIFF, uncompressed and deflate.
- **Pillow** (C decoders): a second, independently written TIFF and PNG reader, and the JPEG decoder for the
  one-decoder lossy cases.

Limits this sets, stated now so they are not rediscovered: lossless claims get two independent readers (both
link zlib for deflate; uncompressed tiles share no decoding code at all); lossy claims get one decoder, so
every lossy claim carries a stated tolerance (never a pinned-decoder equality) until the full set arrives in
v0.1.10; vendor formats and DICOM whole-slide images are out of v0.1.9.

## Steps, by wave (stitched by dependence)

Every step lands with planted faults its checks must refuse for a named reason, a sabotage of each new check,
and its integration check. Heavy runs go through the preflight and the memory-budget scheduler.

**Step 0 comes first (Sam, 2026-12-18: "I want to finish this before moving on").** It closes the gaps found by
the feature and fixture audit (`FEATURES_AND_FIXTURES.md`, generated by `tools/audit/feature_audit.py`) before any
other v0.1.9 step starts, so the new corpora and the imaging family are built on a chain with no known coverage
hole. It is numbered 0 so the briefed steps keep their numbers; every step below depends on it.

| Step | Wave | Item | What | Depends on |
| --- | --- | --- | --- | --- |
| 0 | 0 | gaps | Close the audit's gaps and make the audit itself checkable (section "Step 0" below). Exit: the regenerated audit reports 0 gaps, on main. | v0.1.8.1 released |
| 1 | 1 | S-B1 | Local-to-global readings: corpus on the gluing certificates (abelian, cyclic stance scale) and the S3 certificates (permutation of readings): a coherent global reading, and a slogan coherent in every community and every pair with no global reading. Sidecars state the formalization as an assumption. | none |
| 2 | 1 | S-B2 | Semantic holonomy: history graphs as fixtures on the nonabelian S3 certificates; two histories with shared endpoints, trivial and nontrivial loop holonomy. | none |
| 3 | 1 | S-B3 | Strategic signaling in F2: Lewis sender-receiver games (states, messages, acts, rational prior) in strategic form; equilibria certified separating or pooling and efficient or not; a deception example (uninformative message in a mixed or correlated equilibrium). | none |
| 4 | 1 | S-B4, S-B5 | Exposure effects on the Kan bounds (accept, reject, abstain under a stated rate rule), and the adversarial corpus of published persuasion claims (neuro-linguistic programming), where abstention is expected; sources enter the citation ledger as unvalidated. | none |
| 4b | 1 | S-B6 | Held-out machinery (section above), generic instances only: DAG shortest path as an F1 LP with dual potentials; two-player trembling-hand perfection on F2 (mixed Nash plus undominated certificates, van Damme 1991 cited); finite-horizon repeated games in reduced strategic form on F2. Each with a planted fault. The agent does not read the two held-out PDFs. | none |
| 4c | 1 | S-B6 | New F2 specs (decided 2026-12-18): evolutionarily stable strategies in symmetric two-player games (Maynard Smith's two conditions, exact rationals) and exact potential games (a potential whose differences equal every unilateral payoff difference; a pure Nash equilibrium at its maximum). Lean soundness theorems, a re-check, Z3 decision, Rust form check, textbook corpus, planted faults. Does not read the held-out PDFs. | none |
| 5 | 1 | I1, I2, I3 | Requirements note (claim kinds, scope of what is not claimed); the minimal decoder venv with its lock and an imaging preflight (venv present, lock hashes match, both readers agree on a reference tile); the synthetic-slide generator with known answers, deterministic by seed. | none |
| 6 | 1 | I10a | Lean: the stacked bound E <= sum_i e(i) prod_{j>i} L(j) on finite vectors in the maximum norm, with kernel-checked instances on fractions. | none |
| 7 | 2 | I4, I5 | Decoder study within the minimal set (lossless agreement; lossy tolerance per codec from the one decoder against the generator's known answers), and the exact pixel checkers: equality, exact error sums, pyramid recomputation, tile-grid partition, rational level factors and coordinate maps, each emitting e(i) and L(i). | 5 |
| 8 | 2 | I6 | Lean kernel side: tile-grid partition, coordinate maps, the error-budget verdict, small-tile equality, each with a soundness theorem; G8 scope text says gigapixel checks stay outside the kernel. | 5, 6 |
| 9 | 2 | I10b, I10c, I10e | The four design-rule checks; the pass, fail or abstain verdict from measured worst case and stacked bound, naming the dominant stage; compose-then-norm for linear stages, interval bounds for nonlinear ones. | 6, 7 |
| 10 | 2 | I10d | Budget split as an F1 linear program with dual prices; infeasibility through v0.1.8.1's minimal-infeasibility certificate, naming the stages that cannot all be met. | 6 |
| 11 | 3 | I7, I11 | Decision layer (Kan bounds with the monotone quality rule, F4 per format, dominance over measured error, bytes and decode time); holonomy of affine coordinate loops on exact rationals, reusing the gluing certificate for translations and the S3 machinery pattern for noncommuting transforms; planted loops that do not close. | 7, 8, 9; step 2 (pattern) |
| 12 | 3 | I8 | Imaging corpus from synthetic slides, each sidecar with decoder pins or tolerance and the stage list. | 7, 8, 9, 10 |
| 13 | 4 | wiring | Self-test pool, G0 planted cases, G8 declarations and scope texts (semiotics meaning rule; imaging kernel scope), mutation scope, Z3 scope, citation ledger pass (one writer). | 1 to 12 |
| 14 | 5 | release | Full battery (preflight, record-only papers step, timeouts), advanced self-test, release v0.1.9. | all |

Outside the sequence: **I9, real-scanner confirmation**, run by the outside imaging-core reviewer on the
reviewer's own machine with an anonymized subset; only certificates (numbers) come back. It is the family's
graduation test, not a release condition for v0.1.9, and it waits on the reviewer.

Critical path: 0, then 5, 7, 9, 11, 12, 13, 14. Wave 1 starts six steps; at most one heavy Lean run at a time goes
through the scheduler.

## Step 0: close the audit gaps (planned 2026-12-18)

Input: the audit regenerated on main after the v0.1.8.1 release. On the wave 3 tree it reported 18 gaps of 3
kinds; the list below is that run's, and step 0 starts from the regenerated one.

**0a. Audit the auditor (first, because 0b and 0c are judged by it).**
- Planted gap fixtures: a minimal fake repository tree under `tests/fixtures/audit/` with one instance of every
  gap rule (a spec with no planted fault, a spec with no Z3 procedure, a gate with no fail case, a gate with no
  pass case, a step with no timeout, a re-check script outside the claim map, an exit code with no GUI line, a
  test file collecting 0 tests, a spec with no Rust re-check). Each must appear in the gaps section with its kind.
- Rule sabotage: disabling any one gap rule (copied to `*_sabotage_tmp`) must fail the test for its fixture.
- Counting rules checked the same way: a fixture tree with known counts; the generated totals must equal them.
- Regeneration in `.githooks/pre-commit` and in CI next to the repo maps (done in the audit's own pull request if
  not already).

**0b. Close the listed gaps.**
1. Before writing anything: check whether the G5 corruption suite or a re-check script's built-in faults already
   plant faults for the F0 specs. Where they do, teach the audit to count that source (with a test) instead of
   duplicating faults; where they do not, add faults.
2. Planted faults (8 specs): `Q.inverse`, `Q.det`, `Q.nullity`, `QI.unitary`, `QI.spin`, `Fin.monoid`,
   `Q.singular`, `Q.marg_lower`. Each spec gets at least one fault per condition it checks, refused for a named
   reason, re-sealed so only a check that reads the mathematics catches it.
3. Z3 decision procedures (9 specs): the seven F0 specs (exact rational arithmetic; `QI.*` over Gaussian
   rationals as pairs of reals; `Fin.monoid` as a finite table with associativity and identity), and
   `Q.coop_core_member`, `Q.coop_core_empty` (linear constraints; emptiness by a Farkas-style certificate). Each
   decides every claim in its corpus, refuses its planted faults, and has its own sabotage case.
4. GUI: a bottom line for runner exit code 5 (REUSED), stating it is never PASS, with a test.
5. **Rust re-check is standard for every spec** (Sam, 2026-12-18: "make rust standard then"). `custodiet cert
   recheck`, compiled into the wheel, is the second route a pip user has without a clone; in 0.1.8.1 it errors on
   `Q.nullity`, `Q.lp_optimal` and `QI.spin` (found by the paper review the same day). Every spec gets a Rust
   re-check in `rust/custodes-check` (exact arithmetic: rationals by `num-rational` over big integers, Gaussian
   rationals as pairs), deciding every claim in its corpus and refusing every planted fault for a named reason,
   with the existing rust sabotage harness (`tools/rust_spec_sabotage.py`) extended to it. New gap kind in the
   audit: a spec with no Rust re-check (0a fixture included). A spec added later is not complete without one;
   G0 gains a case where a registry spec lacking a Rust re-check is refused. The SymPy re-check scripts stay as
   the battery's independent Python route (G6); they do not replace the Rust one, and the Rust one does not
   replace them.

**0c. Adequacy, so counts are not mistaken for coverage.**
- Mutation score per spec: the audit reads the existing mutmut results and reports killed and surviving mutants
  for each spec's checker. New gap kind: a checker below a stated kill rate (threshold set from the current
  measured distribution, not a round number) or with survivors not listed in `tools/mutmut_equivalent.toml`.
- Faults mapped to conditions: every spec declares its conditions by name; every planted fault is tagged with the
  condition it breaks. New gap kind: a condition with no fault that breaks it alone.
- Gaps that 0c reveals are closed inside step 0, by the same rules as 0b.

**Exit criteria.** The audit, regenerated on main, reports 0 gaps; every gap rule and counting rule has a planted
fixture that fails when the rule is removed; the full G0 count is stated before and after; the integration
check passes. Only then do waves 1 to 5 start.

**Size.** 0a small; 0b medium to large (nine Z3 procedures and the missing Rust re-checks are the bulk); 0c medium (tagging about 150 faults). About two
to three days with 0b's items in parallel, one writer per file.

**0d. Observational equivalence is not dynamical equivalence (owner, 18 December 2026: "Add this to feature and
fixture update plan").** The Lissajous grid x = cos(a theta), y = sin(b theta), a, b in 1..5: the projection from a
parameterized trajectory to its image is not injective. Every diagonal (n, n) traces the unit circle, yet
r_n'(theta) = n(-sin n theta, cos n theta), so the speed is n, the acceleration is n^2 and the period is 2 pi / n.
(2, 4) has the image of (1, 2) and (4, 2) that of (2, 1). So 25 parameterized curves give 19 distinct images: two
curves share an image exactly when (a, b) and (a', b') are proportional, since reparameterizing theta by the
common factor covers the same set. Same orbit, different clocks, different dynamics. The fixtures make a check
that compares only images unable to certify that two processes are the same.
- **Claims, each exact and kernel-checked:**
  - image equality for proportional pairs, by a reparameterization witness;
  - image inequality for non-proportional pairs, by a separating point, for example (1, 2) against (2, 1);
  - speed n and acceleration n^2 on the diagonal, as Lean derivative facts over Mathlib's `Real.cos` and
    `Real.sin`;
  - the count of 19 images among 25.
- **Scope rule, in the FAMSCOPE style:** a document or certificate that cites image equality as equality of
  processes, dynamics or histories, without a parameterization or clock certificate, is refused for a named
  reason (`image-not-dynamics`).
- **Planted faults, each refused for its named reason:**
  - (1, 1) and (2, 2) certified as the same process;
  - (1, 2) and (2, 1) certified as the same image;
  - the image count stated as 25, or as 5;
  - speed n where the certificate states n^2;
  - the scope rule disabled (a `*_sabotage_tmp` copy), which must fail its fixture.
- **Connection:** this is the general case of the lossy readout the construction already states. A readout that
  discards the parameterization loses the dynamics, so two equal readouts are evidence of equal images only.
  Equivalence claims name which equivalence they certify: image, parameterized curve, or dynamics.
- **Exit:** the feature audit lists the family with its fixtures, its planted faults and its scope rule, and reports
  no gap for it.

## Preflight additions (on v0.1.8.1's preflight)

1. Imaging venv present at `~/.venvs/imaging`; every installed distribution's hash equals the lock.
2. Reference tile: both readers decode the generator's reference tile to identical pixels; a mismatch refuses
   the run before any imaging step.
3. Generator determinism: the reference slide regenerated from its seed hashes to the recorded value.
4. Corpus sidecars: every semiotics sidecar states its interpretive constraints and its family; a sidecar
   without the scope statement refuses the run.

## Exit criteria

- Each semiotics item S-B1 to S-B5: at least one positive certificate, one obstruction or impossibility
  certificate, and one planted fault refused (from `V0.2_PLAN.md`).
- Imaging: every claim kind of I1 has a corpus entry, a kernel or exact check as I6 and I5 assign it, planted
  faults refused, and the stacked-bound theorem with instances; the decision rule abstains where it should.
- Full battery green; papers' self-test recorded (record-only); release refused on any waived gate.

## Risks

- **Scope creep in semiotics:** a certificate read as a claim about meaning. Mitigation: the G8 meaning rule and
  the sidecar scope statement, both with planted cases.
- **Readings without a group structure:** not cohomology; they need F3b's SAT machinery. Out of v0.1.9 unless a
  corpus case requires it, then built on step 14 of v0.1.8.1.
- **One lossy decoder:** lossy claims are tolerance-based only until v0.1.10. Stated in every lossy sidecar.
- **Lean cost of pixel data:** small tiles only in the kernel; gigapixel stays in I5, labeled.
- **The reviewer's run (I9) is external:** its absence never blocks the release.

## Ready to launch (prepared 2026-12-18)

- Briefs: `~/v018-briefs/v019/COMMON.md` and `BRIEFS.md` (one section per step).
- Worktrees: created at launch from the v0.1.8.1 release commit by `~/v018-briefs/v019/setup.sh`.
- Decoder venv: `~/.venvs/imaging`, built and locked in advance (see "The minimal decoder set").
