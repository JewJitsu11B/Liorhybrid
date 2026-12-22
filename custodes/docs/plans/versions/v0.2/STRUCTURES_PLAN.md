# Mathematical structures in the architecture: use now, prepare for later (DRAFT, pending audits and checks)

**Owner, 18 December 2026:** "let's integrate them into the architecture either to uuse them now or prep them for
implementation in the future. Ad proceed with reccomendations."

Each structure gets one job, a "now" item where it already pays, and a "prepared" item that is specified but not
built. Nothing is adopted as general machinery.

| Structure | The question it answers | Where it acts | Now (built in this round) | Prepared (specified, not built) |
|---|---|---|---|---|
| Sheaves | Do locally valid checks glue into a globally valid one? | gluing obstructions, marginal problems, the multi-check verdict | already in use (F3 and F4, marginal problems) | a gluing condition across the four papers' claims registers (one claim stated in several papers must agree) |
| Kan extensions | What is the best extension from partial data, and is it forced? | the discretion band, Theorem 12 | already in use (KanBounds, the synthesis paper) | the admissible-discretion design candidate (v0.2.1) |
| Path functors and holonomy | Does the result depend on the order of events? | discretion decisions, revision history, renames across pinsets | **N1.** A Lean theorem that commitments to the band commute and are idempotent, so the order of decisions is irrelevant (no holonomy) | a holonomy check for any future rule whose decision feeds back into the data, which would break commutation |
| Tangent and difference categories | How does a small input change propagate to the output? | the incremental G3 ledger | **N2.** The incremental-equals-cold law as a property test in the ledger build | change-action semantics for the ledger, if more than verdict equality is ever needed |
| Copulas | How do check failures depend on each other? | tolerance stacking, rater agreement, the retro benchmark graders | **N3.** Frechet-Hoeffding bounds on joint miss risk, reported beside the independence product. **N4.** A dependence estimate from the existing check-by-fault catch matrix (G0 sabotage cases and the 31-attack catalogue) | a parametric (t or Clayton) tail-dependence fit, once the catch matrix holds enough joint failures |

## Now items

- **N1. Order-independence (Lean).**
  - The update `(L, R) -> (L join c on x >= x0, R meet c on x <= x0)` on monotone maps into a complete lattice.
  - Prove that two updates commute and that each is idempotent.
  - State where commutation fails: an update that changes the data set.
  - Location: the synthesis Lean folder, or a new `lean/discretion/` module in Custodes, under the usual gate (no
    sorry; standard axioms only).
- **N2. Incremental equals cold.**
  - For random edits to Lean declarations, an incremental G3 run against the ledger must give the same verdict, per
    declaration, as a cold run.
  - Added to the ledger build as a property test plus a G0 case: a planted stale certificate must make the
    equality fail.
- **N3. Frechet bounds.**
  - For miss rates p_1..p_n, P(all miss) lies in `[max(0, sum p_i - (n-1)), min p_i]`. **Both endpoints are
    attained for every n** (correction, 18 December 2026): the upper by nested miss events, the lower by making the
    catch events (complements) pairwise disjoint when sum (1 - p_i) <= 1, and covering the space otherwise. What
    fails for n >= 3 is a different object, the Frechet-Hoeffding lower bound *function* W, which is not a copula;
    that does not affect these pointwise bounds.
  - Added to the poster's panel 5 computation (`tolerance_mc.py`), with the residual-risk chart showing the interval
    beside the independent and correlated bars.
  - Added to FM rev 19 and the side report.
- **N4. Catch matrix.**
  - A script reads the existing results: which check catches which planted fault, across the G0 sabotage cases, the
    attack catalogue, the mechanical self-test, and rater calibration.
  - It writes the matrix.
  - It estimates:
    - pairwise joint miss rates;
    - an upper tail-dependence estimate where the data allow;
    - the observed common-mode failures, for example raters R1 and R2 both missing the refuted Killing claim.
  - Report counts with their small-sample caveats, and no fitted model.
  - Three states per cell, not two: caught, missed, and not applicable (the check was never run on, or cannot
    see, that fault). Joint miss rates use only cells where both checks applied.
  - The matrix is evidence about the tested fault population only, not a sample of future faults.
  - Tail dependence is a hypothesis to investigate. Shared specifications suggest it; they do not establish a
    copula family or its tail behavior.
- **N5. Exact residual-risk LP.**
  - Variables: the probability of each joint catch/miss pattern over the checks (2^n patterns; n small, or
    grouped).
  - Constraints: the observed marginals, plus every observed pairwise (and, where counts allow, higher-order)
    joint miss rate, each as an interval from its Clopper-Pearson bounds.
  - Objective: minimize and maximize P(all miss). The result tightens the Frechet interval using the dependence
    actually observed.
  - Both optima are emitted as F1 LP certificates and checked by the kernel, so the reliability of the checks is
    itself certified by the checks (with the circularity stated: a bug shared by F1 and this LP is not caught here).

- **N6. Cross-testing: every check against every planted fault (approved 18 December 2026; queued to start after the ledger build finishes).**
  - **Why.** N4 found 0 jointly tested pairs among the 22 G0 gates, the 7 attack checks and the 8 mechanical
    measures. Each check is tested only on its own faults, so the dependence between checks cannot be identified.
  - **What.** Run each check over the whole planted-fault pool:
    - the 291 G0 fixtures;
    - the 31 attacks;
    - the mechanical self-test faults.

    Record each cell as caught, missed or not applicable.
  - **Applicability is declared before the run, independent of the outcome.** Each check states its scope (the
    input kinds it reads) in a committed table. A cell outside that scope is n/a; a cell inside it that the check
    passes is a miss. A test plants a fault inside a check's declared scope that the check does not catch, and it
    must be counted a miss, never n/a; the sabotage reclassifies that miss as n/a after the fact, and the test must
    fail.
  - **Four outcomes per cell:**
    - **caught:** an applicable check detects the fault;
    - **missed:** an applicable check fails to detect it;
    - **n/a:** outside the check's predeclared scope;
    - **unresolved:** timeout, resource exhaustion or execution failure. This establishes neither detection nor a
      miss; it is reported and never counted as either.
  - **Baseline.** The current N4 matrix (`structures/catch_matrix.json`) is frozen with its sha256 as the baseline
    and is never overwritten.
  - **Stable configuration.** N6 runs on one pinned commit, recorded in its output, after the ledger build has
    merged. The ledger is included as a check, so its own common-mode failures are measured.
  - **Prepared now, cheaply:**
    - the scope registry;
    - per-check fixture adapters;
    - resource budgets;
    - the unresolved-outcome handling;
    - the sabotage tests, checked on a small dry-run subset only.
  - **Seeded random sabotage (owner, 18 December 2026: "Yes, add it to N6").** The planted faults so far were
    chosen by the author of each test, who knew in advance which fault the test had to catch. A seeded random
    sample removes that discretion. The hand-picked sabotages stay as a fixed floor; the random sample is an
    unbiased estimate on top of them.
    1. **Declared corruption operators.** Each check's operators are committed in the scope registry before any
       draw, and each operator is tied to the property it attacks:
       - code: negate a condition, delete a check, swap a comparison, return early, change a constant by one;
       - data: flip a byte of a signature, edit one field of a receipt or report, reorder lines, truncate a log
         or ledger.

       This is the same list as ADAPTERS.md request 8. It also makes the signature faults transplantable to other
       checks' artifacts.
    2. **Freeze, then draw, from a public randomness beacon (owner, 18 December 2026: "Use a true RNG or QRNG since
       it's an on demand pulse ... a free online api will be more than enough").** The seed is one pulse, fetched
       once per run, not a stream.
       - **Commit first, visibly.** Before either pulse exists, the run commits to:
         - the pinned commit's sha256 and the operator list's sha256;
         - the exact NIST pulse (chain index and pulse index) and the exact drand network (chain hash) and round,
           not an approximate time.

         **Chronology needs an external witness (panel, 18 December 2026).** A signed git commit authenticates
         content, not time: git timestamps are set by the committer. The latest already-published NIST pulse inside
         the commitment proves only that it was written after that pulse, not before the targets. So:
         - the commitment's sha256 is registered with an external witness whose timestamp the committer does not
           control, before the target NIST pulse;
         - the witness receipt is stored with the commitment;
         - `draw` refuses a commitment without a witness receipt dated before the target pulse
           (`commitment not witnessed before target`).
         - Witness options, for the owner:
           - an RFC 3161 timestamp authority;
           - a Sigstore Rekor transparency-log entry, whose signed entry timestamp is checkable later;
           - the GitHub push time from the repository's event record, which trusts GitHub.
         - Targets are set far enough ahead (minutes, not seconds) that the witness round trip completes first.
       - **Sources (checked reachable 18 December 2026, 17:41 MST):**
         - the NIST Randomness Beacon 2.0 (`beacon.nist.gov/beacon/2.0/pulse/time/<ms>`): one pulse a minute from
           hardware entropy, hash-chained and signed with a published certificate;
         - drand, the League of Entropy beacon (`api.drand.sh/public/<round>`): a threshold BLS signature from
           independent operators, verifiable against the chain's public key.
       - **Seed derivation, unambiguous.** SHA-256 (pinned) over a canonical serialization: the domain-separation
         string `custodes.n6.sabotage-seed/1`, then each field length-prefixed in a fixed order (pinned commit,
         operator list sha, NIST chain and pulse index, NIST outputValue, drand chain hash and round, drand
         randomness). The driver and a test both pin this encoding; a test vector is committed.
       - **What the two beacons guarantee, and under which assumptions (panel, 18 December 2026).** Publication
         order alone does not make the beacons independent. The claim is stated per beacon:
         - *drand cannot adapt to NIST.* A drand round's randomness is a unique BLS threshold signature over the
           round (quicknet, unchained), so its value is fixed by the group key and the round number. No operator
           can choose it, given the uniqueness of BLS signatures. A colluding threshold of operators could compute
           it early, but cannot change it.
         - *NIST cannot adapt to drand.* The target drand round is published no earlier than the target NIST pulse,
           so NIST cannot see it before fixing its own value.
         - *Hence* the seed is unpredictable at commitment time if either of the following holds, and the report
           states this condition rather than an unconditional claim:
           - NIST is honest and its pulse was unpredictable before publication;
           - fewer than drand's threshold of operators collude.
         - It can be biased only if NIST is dishonest and also learns the drand value before publishing, which
           needs a colluding drand threshold.
       - **Verification.** The run verifies both signatures and the NIST hash chain before drawing, and stores both
         raw pulses in the receipt. Anyone can refetch them later by pulse index and round, recompute the seed,
         and replay the draw.
       - **Why not a private QRNG API.** A private QRNG such as ANU's would give quantum entropy, but a fetched
         value cannot be checked later; whoever runs the draw could fetch several and keep one. A public, signed
         pulse fixed in advance has no second chance. No third source is added: it would cost availability without
         improving resistance to selection.
       - **Abandoned campaigns are recorded.** Every commitment is logged, append-only, when it is made. A campaign
         that never completes its draw stays in the log as abandoned, with its reason, so starting campaigns and
         dropping unfavorable draws is visible. The report lists every commitment, completed or not.
       - **If a beacon is unreachable,** the run waits and retries for the committed pulse. It does not switch to
         a local RNG; an offline run is recorded as unresolved.
    3. **Draw.** The driver samples (operator, site) pairs, stratified by check so that every check receives
       mutants, and applies each to a copy. Sites are taken only from files inside the check's declared scope.
       Code mutants use mutmut's operators where they apply; data mutants use the corruption operators directly.
    4. **Recorded as N6 cells.** Each mutant is an extra planted fault, so it gets the same four outcomes,
       including a control run on the unmutated copy, and it enters the joint matrix, N4 and N5. Mutants are kept
       apart from the frozen baseline faults and labeled `random:<seed>:<n>`.
    5. **Reported as a statistic.** Per check: the kill rate with an exact interval. Mutants are drawn without
       replacement from a fixed finite inventory of (operator, site) pairs, so the bound is the exact hypergeometric
       one over that inventory. The Clopper-Pearson interval holds for independent Bernoulli draws and is reported
       beside it only as the large-inventory limit (panel, 18 December 2026). As a reference value, Clopper-Pearson
       gives a 95 percent upper bound of 0.116 on the survival rate when 30 of 30 mutants are killed; the
       hypergeometric bound is tighter when the sample is a large fraction of the inventory. There is no
       pass or fail threshold until the owner sets one.
    6. **Every survivor is triaged; none is dropped.**
       - **Equivalent:** no observable behavior changes. A written reason is required, and a test that shows the
         mutant and the original agree on the check's own fixtures.
       - **Test gap:** logged as an incident (E-TEST) with the mutant's label. The lifecycle verifies it once a
         later seeded run kills the same (operator, site).
    7. **Sabotage of the sampler itself.** Six planted faults that the run must refuse:
       - a fixed seed in place of the freeze-then-draw seed;
       - a pulse with a bad signature, or one other than the committed pulse or round;
       - a commitment made after the target pulse was published;
       - an abandoned campaign missing from the report;
       - a draw whose sites fall outside the check's scope;
       - a survivor dropped from the report.
    8. **Cost.** The number of mutants per check comes from the timing ledger's measured cost per run, inside the
       N6 budget. Lean-backed checks get fewer mutants and a wider interval, which is reported as such.
  - **Goal beyond aggregate reliability:** identify which checks give complementary protection and which duplicate
    one another. This informs scheduling, the allocation of compute, and the design of future gates.
  - **Then:** rerun N4 and N5 on the filled matrix. Report the joint miss rates and the certified LP interval
    against Frechet.
  - **Cost.** Gates whose cases need Lean builds run through `timed.sh` with a budget. The run is never part of a
    release battery.

- **N7. Value-of-information scheduling: prior-free minimax experimental design (prepared, 18 December 2026; triggered
  by N6's results, not built before them).**
  - **Why.** N5 found the optimization was not the bottleneck: the certified LP equals the Frechet interval because the
    evidence is thin. Two kinds of evidence are short:
    - **marginal:** the two-sided 95% Clopper-Pearson upper end for 0 misses in n trials is `U(n) = 1 - 0.025^(1/n)`,
      giving 0.459 at n = 6 and 0.116 at n = 30;
    - **joint:** check pairs observed on the same faults.
  - **Mathematics.**
    - Let C be the current admissible set of joint failure distributions, and W(C) the width of the certified
      interval for P(all miss).
    - For a candidate experiment e with possible outcomes O_e, the guaranteed gain is
      `G(e) = W(C) - max over o in O_e of W(C_{e,o})`. It assumes no prior; it is a worst case over outcomes, and
      it is the gain that can be guaranteed, not the gain that can be hoped for.
    - Selection: `e* = argmax_e G(e) / cost(e)`, with costs read from the measured timing ledger.
    - Each `W(C_{e,o})` is an LP. The selected design's optima are emitted as F1 certificates and kernel-checked, as
      in N5.
  - **Qualifications, encoded as requirements:**
    1. **Adaptive selection breaks fixed-sample guarantees.** Experiments chosen from earlier outcomes invalidate
       ordinary per-sample confidence intervals. Use one of the following, and state which:
       - anytime-valid confidence sequences;
       - an alpha-spending schedule fixed in advance;
       - the separation of design data from evaluation data (choose on one batch, estimate on a fresh batch).

       A test must show that the reported coverage is not computed from fixed-sample intervals after adaptive
       selection.
    2. **Batches are eligible.** A single observation can have zero guaranteed gain. Candidate experiments include
       batches (k faults for one check, or one fault class across several checks); `G` is computed per batch.
    4. **Certified selection, not only certified optima.** Certifying the chosen experiment's LP optima does not show
       that it beats every alternative. For the selection itself to be certified, every competing candidate needs
       certified bounds:
       - a certified lower bound on `G(e*)`;
       - a certified upper bound on `G(e)` for every other e;

       with the ratio comparisons following from those. Otherwise the report says "selected, not certified optimal".
    5. **Nested updates.** Each updated set is built as `C_{e,o} = C intersected with the new constraints`, so it is
       nested and `W(C_{e,o}) <= W(C)` and `G(e) >= 0` by construction. An interval recomputed from scratch on the
       enlarged sample can be wider than the old one and break nesting. With confidence sequences the intersection
       stays valid. A test checks `G >= 0` on every candidate and fails if an update is not built as an
       intersection.
    3. **Scope of certification.** The kernel certifies the optimization bounds conditional on the statistical
       constraints. It does not certify that the planted-fault population represents future scientific errors.
       Every report states this.
  - **The loop.** N7 selects experiments, N6 runs them, N4 records them, N5 recomputes the bounds, and N7 selects
    again. N3 to N7 together:
    - N3 bounds the uncertainty;
    - N4 observes it;
    - N5 constrains it;
    - N6 acquires the missing information;
    - N7 optimizes the acquisition.
  - **Trigger.** It is built once N6 has produced a filled matrix on a pinned commit and the timing ledger has costs
    for the cross-test series.

## Prepared items

The specification text lives here, and each item is cross-referenced from the v0.2.1 plan. None is built until an
owner decision.

## Stateful components: when memory is required (owner, 18 December 2026: "Add it"; revised after review)

**Three separate properties.** The first draft treated them as one. Any one can hold without the others.
1. **Order independence:** the permitted updates commute.
2. **Sufficiency (Markov):** the current state determines all future evolution, given future inputs. A product of
   matrices is order-dependent (AB is not BA), yet the accumulated product is sufficient for further
   multiplication. Path dependence does not, by itself, force keeping the history.
3. **Auditability:** the past sequence of events can be reconstructed and authenticated. This is required wherever
   accountability, provenance or security demands it, whatever the first two say.

**Memory is lossy (owner).** "But remember that the memory kernel exists for a reason and that stateful memory is
necessarily lossy or non-conservative."
- **A bounded state is lossy.** Any state of fixed size summarizing an unbounded history discards information. A
  state is lossless only when it grows with the history, that is, when it is the history.
- **Sufficiency is relative.** A sufficient state is lossless only with respect to the future evolution and queries
  it was declared sufficient for. It is lossy with respect to the history.
- **When no small state is sufficient,** the choice is to augment the state, or to keep a memory kernel: a weighting
  of the past that is itself a lossy, non-conservative contraction.
- **Erasure is a design decision.** It is never a hidden side effect.

So each component declares:
- the queries its state must answer;
- what its state discards;
- where the discarded part is kept, if it is kept at all (the authenticated history).

Data, checks and audit trails are never discarded to save space without such a declaration.

**One abstraction, two instances.** One mathematical structure, two systems that instantiate it. What is shared and
what belongs to each instance are stated separately. A common structure does not mean identical semantics, and
membership in the abstraction is shown per instance.

*Shared abstraction:*
- a state reached by a sequence of updates;
- three properties of an update, related but not interchangeable:
  - **contraction:** norm non-increasing. A contraction can still be invertible: multiplication by a nonzero
    scalar below 1 contracts and erases nothing;
  - **non-injectivity:** distinct histories map to the same state. This is information erasure, the logical sense;
  - **physical irreversibility:** erasure carried out in a physical system. By Landauer's principle it has a
    minimum thermodynamic cost under the appropriate conditions.
- a **memory kernel**: a weighting of past updates; a lossy summary of the history when the map is non-injective;
- **sufficiency**: whether a bounded statistic of the history determines future evolution for the declared queries.

Modulus preservation in one channel does not by itself show that information is conserved in the full coupled
system.

| | CAL | This architecture |
|---|---|---|
| Order parameter | physical proper time `tau`, in the history kernel `k(tau; x, x')` | event order in a log or ledger |
| Preserving part | the phase channel, `B_I exp(h S_I / hbar_eff)`: modulus `B_I` preserved, because the exponent lies on the `h` axis; this is not by itself conservation for the coupled system | the append-only archive (ledger chain, incident and receipt history): injective, nothing erased |
| Contracting part | the geometric channel, `A_I exp(-H_I / tau_E)`: real exponent, contracts where `H_I >= 0` (`tau_E > 0`); under the signed gauge `H^nu` it can also grow | caches, summaries and sufficient states: non-injective, declared erasure |
| Memory kernel | `k(tau; x, x')`, physical history dependence | decaying trend weights, rolling windows |
| Irreversibility | physical dynamics | logically irreversible state reduction |
| Resource constraint | physical information capacity | physical storage and computation |
| How membership is shown | physics: the construction's axioms and their consequences | software: the order, sufficiency and audit tests above |

Landauer's principle links logical erasure in the architecture to a physical cost. It does not make computational
erasure and CAL's thermal dissipation quantitatively the same, and no such claim is made. The correspondence is a
structural feedback loop between the two instances, not empirical evidence for CAL. Computational path dependence does not show that a
physical system is non-Markovian, nor the reverse.

**Quasi-conservation (owner).** A store of fixed capacity, such as an adult brain or a bounded cache, keeps its
budget roughly constant by regulation (homeostasis), not by a symmetry; it is Noether-like only in that sense. Where
that regulation breaks (growth, decline), the budget is not conserved. A growing archive has no such budget.

| Regime | Substrate | Loss |
|---|---|---|
| Growing archive | capacity added as needed | lossless |
| Fixed-capacity working state | budget held roughly constant by regulation | lossy, reconstructive |
| Kernel-weighted memory | either | lossy at a declared weighting (the dissipation term) |

**The rule:**
1. **Inventory** every stateful component, now and whenever one is added.
2. **Classify** each on all three axes:
   - order: commuting or path-dependent;
   - sufficiency: is the current state sufficient for the declared queries;
   - auditability: is authenticated history required.
3. **Commuting updates:** an order-independence test.
4. **Path-dependent updates:** composition and ordering tests against a declared commutation table, with explicit
   precedence where events conflict.
5. **Sufficient state:** caching allowed, and the discarded information is declared.
6. **Insufficient state:** augment the state, or keep a memory kernel or the full history. State which, and what is
   lost.
7. **History required:** append-only, hash-chained, with a signed head and rollback protection, whatever the
   sufficiency.

**Escalation criteria.** Advanced mathematics is introduced on an observed problem, never for its own sake:

| Observed problem | Escalation |
|---|---|
| Local consistency fails globally | sheaf-theoretic obstruction analysis |
| Evidence underdetermines the conclusion | Kan extensions, partial identification |
| Equivalent transformation paths disagree | path functors and holonomy |
| Incremental changes propagate incorrectly | change actions over the dependency graph; tangent and difference categories only if differential structure is needed |
| Verification failures are dependent | copulas, certified joint-risk bounds (Frechet, the N5 LP) |

| Component | Order | Sufficient state | History required | Test | Status |
|---|---|---|---|---|---|
| Certificate ledger | independent certifications commute; certification against revocation needs explicit precedence (a revocation dominates any certification of the same key, whatever the order) | the key-to-certificate map is sufficient for lookups | yes (signed head, rollback) | two dependency orders give identical maps; a revocation and a certification in both orders give the declared result | sent to the ledger build (S1) |
| Incident lifecycle | path-dependent transitions | derived status is sufficient for routing, not for accountability | yes | declared commutation table; both orders tested | sent to the incident build (S2) |
| Discretion band | commitments commute and are idempotent under the lattice operations | the band is sufficient | the commitment list, for the record | N1 (Lean) | in progress |
| Alexandria renames across pinsets | composition along a declared migration path must be coherent; two different migration paths need not agree, and a disagreement is reported as holonomy, not silently resolved | the current alias table is sufficient for lookup | yes (the pin history) | composition test on every pin move; disagreement between paths reported | prepared |
| Pass, timing and budget ledgers | exact integer totals commute; floating-point sums and adaptive budgets may not | totals are sufficient for totals; trends need the records | records kept | totals in integers (milliseconds, KB), invariant under permutation; adaptive budget rules tested for order | prepared |
| Run receipts, override log | path-dependent by design | n/a | yes, an institutional requirement | covered by the signed head and the rollback checks | exists |
