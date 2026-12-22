# Plan: no mathematics is checked twice, and iteration time is a gate (18 December 2026)

DRAFT, pending audits and checks. Owner, 18 December 2026: "Make a plan to make this the last time! So the
addressing part and other things to reduce iteration time are priority now."

## The rule this plan enforces

**A declaration is checked once per content key, ever.** After that, every target, every battery, every
self-test and every agent gets it by lookup. A full re-check happens only as an explicit, scheduled audit (the
owner's cold run on v0.2), never as a side effect of a battery, a release, a measurement or a new project.

## Why it kept happening (measured on 18 December 2026, not inferred)

| # | Cause | Evidence |
| --- | --- | --- |
| C1 | Cache keys bound to the environment, not the content. Each unit key covered every .olean on LEAN_PATH, so a one-line edit re-keyed everything and the same Mathlib declaration got a different key in each project. | Ledger agent, measurement c: a one-line edit re-checked all of Custodes (over 20 minutes, 11 GB). |
| C2 | Three Lean projects, one mathematics, three builds. custodes, physcheck and liorhybrid pin the same Mathlib (56a005855e), Physlib (8c87bdfb01) and toolchain (v4.35.0), and each replays its whole closure. | The three lake-manifest.json files. |
| C3 | Release mode disables all reuse. `CUSTODES_COLD=1` made the self-test re-run G3 cold on three targets after the battery had already run G3. | v0.1.8.1 release log: custodes 4,820 s, physcheck 367 s, liorhybrid 7,200 s. The self-test took 7,531 s of the 11,571 s battery. |
| C4 | Validation results were thrown away. Signed G3 PASS results were never turned into certificates; every run started from zero. | Six G3 runs from 17 to 18 December, 2,333 to 3,600 s each. |
| C5 | Our own modules are checked per file, not per declaration. | Measurement c. |
| C6 | Heavy jobs were re-run to measure things, by agents and by the integrating session. Nothing stopped an identical run from repeating. | Measurements a, b0 and c; the killed v0.1.8.2 battery. |
| C7 | The battery is built serially. The self-test runs alone at the end, and its estimate (3,000 s) is stale against the 7,531 s measured. | steps.toml; timing ledger. |
| C8 | Finding existing mathematics has no index: agents search and rediscover. | ALEXANDRIA_ADDRESSING_PLAN.md (planned, not built). |

## Targets (each one a measured acceptance test, not an estimate)

| Target | Now | Required |
| --- | --- | --- |
| Battery with no Lean change since the last signed run | 11,571 s | 15 minutes or less |
| G3 after a one-declaration edit | over 20 minutes | 2 minutes or less |
| Mathlib and Physlib declarations checked per (revision, toolchain, checker) | 4 times per battery | once, ever |
| Advanced self-test | 7,531 s | 20 minutes or less |
| Heavy runs with identical inputs repeated without a stated reason | unbounded | 0 (refused) |

## Work, in order

### P1. One content-addressed certificate store (lands in the ledger PR now in progress)

1. One store for every target: one hash chain, one signed head.
2. Content-only keys: the name, the sha256 of type and value as exported, the dependency keys, the toolchain, the
   checker binary hashes and the policy fingerprint. Never the project, the target, LEAN_PATH or the files present.
3. Seeding from signed receipts. Where a signed G3 PASS covers a module whose .olean sha256, toolchain and checker
   hashes equal today's, its declarations enter the store as certified, citing that receipt. A mismatch or a bad
   signature is refused.
4. Our own modules go per declaration: an edit re-checks only the changed declarations and their dependents. If
   this does not fit in the PR, it is the first item of P2 and the PR says so.
5. The self-test's G3 on all three targets uses the store, under `CUSTODES_COLD=1` too.
6. Tests, each failing under sabotage:
   - one declaration from two projects gets one key and one entry;
   - an edit changes only its own key and its dependents' keys;
   - incremental equals cold (N2);
   - seeding refuses a hash mismatch and a bad signature.

### P2. Never repeat a run (one to two days, after the release)

1. **Duplicate-run guard in `timed.sh`.** Every heavy series declares its inputs. `timed.sh` hashes them and
   refuses a run whose inputs equal a previous rc-0 run's, printing that run's result. `--rerun "<reason>"`
   overrides it, and the reason is recorded in the timing ledger. G0 gains a case for the refusal and one for the
   override.
2. **Step-level reuse keyed on step inputs, not the tree hash.** Each battery step declares its inputs (files,
   binaries, toolchain). A step whose inputs equal those of a signed PASS takes that result. Today's key is the
   whole tree, so a documentation edit invalidates every step.
3. **What "cold" means.** Cold (release) re-derives every key and verifies every signature, the ledger chain and
   its signed head; it never re-checks a certified declaration. The full re-check stays behind the explicit
   `--fresh-closure` audit, which the runner never passes.
4. **Own-module declaration keys,** if not done in P1.

### P3. One build of the shared mathematics (half a day)

The three projects share one built copy of Mathlib, Physlib and the other dependencies, through Lake's packages
directory, so their .olean files are byte-identical by construction. A check refuses a project whose dependency
revisions differ from the shared set. It saves disk and build time, and identical files make P1's seeding
trivially exact.

### P4. Addressing: the Library of Alexandria's phase-line index (priority, per the owner; two to three days)

From `~/v018-briefs/v02/ALEXANDRIA_ADDRESSING_PLAN.md`, re-ordered so that the parts that cut iteration time come
first.

1. **The address index over the store.** Every certified declaration gets its address
   (`alx:/<pinset>/<package>/<module>/<kind>/<name>`, with the compositional namespace such as `cert.cat.kan.left`
   as a resolving layer). The index is a SQLite WITHOUT ROWID table clustered by address. Exact lookup and prefix
   ranges replace scans.
2. **Merkle roots that follow the address tree.** Each address subtree has a root hash. "Nothing under
   `mathlib/56a005855e` changed" becomes one comparison, so a battery with no change to an imported package checks
   one root instead of 231,004 keys.
3. **Retrieval for agents:** `resolve`, `ls` and `get` by address or by topic. A brief can then name a theorem by
   address instead of making the agent search for it.
4. **The benchmark already in the addressing plan** (step 6: 30 tasks, paired and counterbalanced, including setup
   cost and the break-even N). No efficiency claim is made before it runs.

Owner decisions D1 to D4 of the addressing plan are needed before 1 starts. The recommendations stand:
- D1: a resolving layer for imports, identity for our own;
- D2: a fresh short-word vocabulary;
- D3: SQLite;
- D4: the Merkle tree follows the address tree.

### P5. Battery structure and the time gate (half a day)

1. The self-test runs beside the battery, not alone after it. Its results stay record-only and are still recorded
   for every release.
2. `est_s` is regenerated from the timing ledger at every battery, instead of being written by hand.
3. **The iteration-time gate.** The preflight prints the predicted wall time from the timing ledger. A
   non-release battery whose prediction exceeds the target for its kind (warm: 15 minutes) prints the steps
   responsible and requires `--accept-slow "<reason>"`.
4. Every incident records `time_lost_s`; the incident check refuses one without it. Today 10 of 59 do.

### P6. Agent discipline (in every brief, starting with the next one)

- No heavy re-run to measure something: measure on a fixture-size case, or read the timing ledger.
- Before any heavy run, the brief's preflight checks the store and the duplicate-run guard.
- Status and estimates come from the log or the ledger (the standing rule: measure, do not infer).

### P7. Random audits of certified addresses (owner, 18 December 2026: "add a plan to plan for random statistically significant audits of hash addresses. I don't want to trust they stay valid but they are reliable enough that even for v0.2 samples are enough for those that have been previously validated.")

A certificate stays trusted only while a random audit keeps finding it valid. A sample of previously validated
addresses replaces a full re-check, including at v0.2.

1. **Three classes of oversight.** Sampling supplements the cryptographic invariants and never replaces them:
   a single bad foundational declaration can have thousands of dependents.
   - **Universal, inexpensive, every entry, every battery:** signatures, key recomputation from the exported
     type and value and the dependency keys, the chain and its signed head, dependency closure, pin
     compatibility and axiom admissibility. Hashing and graph walks only, no kernel work, so all 231,004
     entries are covered without sampling. The dependency graph must be complete, authenticated and traversed
     transitively: a missing or unauthenticated dependency fails closed.
   - **Random, expensive, sampled:** for each sampled address, the declaration is exported from the current
     build and re-checked by both kernels (nanoda and leanchecker), with its certified dependencies supplied as
     axioms, the same way as an on-demand miss. It also checks that the address still resolves to the same
     content.
   - **Mandatory, targeted, never sampled:** every entry whose dependencies changed, every entry certified
     under a policy that has since changed, every entry tied to a compromised or revoked key or certificate,
     and the whole affected population after an audit failure.
2. **The draw.** Seeded by the dual-beacon protocol of N6 (commit first, an exact NIST pulse and drand round,
   abandoned audits recorded). The seed and every sampled address go into the audit's signed record, so anyone
   can replay it.
3. **Statistical assurance, by design.** The audit states how large a defective fraction it rules out at a
   given confidence, not a significance test. With zero failures in n uniformly drawn samples, the one-sided 95
   percent Clopper-Pearson upper bound on the defective fraction is 1 - 0.05^(1/n):

   | n | Upper bound on the defective fraction (95%) |
   | --- | --- |
   | 300 | 0.99% |
   | 1,000 | 0.30% |
   | 3,000 | 0.10% |
   | 5,990 | 0.05% |

   **Owner's bound (18 December 2026): 0.05 percent at 95 percent, so n = 5,990 per stratum per audit period.**
   It is conditional on uniform sampling and on the re-check detecting a defect. The exact finite-population
   (hypergeometric) bound is tighter for small strata and is the one reported. A declaration with its
   dependencies supplied as axioms is cheap to check (a fresh check of all 231,004 took 3,335 s, about 14 ms
   each on average), so 5,990 samples are expected to take minutes. This is to be measured on the first audit,
   not assumed.
   **Confidence by run kind (von Neumann and Weber panel, 18 December 2026):** 95 percent is the floor for routine
   development batteries; six sigma one-sided (tail 9.87 x 10^-10) is the standard for releases, subject to the
   measured cost. Confidence enters logarithmically: at 0.05 percent, six sigma needs 41,464 samples per
   stratum (binomial), about 6.9 times the 95 percent count; the finite-population count for the whole library
   as one population is 37,806. Each stratum computes its own count from its own size.

   **Cost is not yet known.** The 14 ms figure is the average over a whole-library fill, where export and kernel
   start-up are shared. A sampled re-check exports one declaration and starts two kernels, so its per-sample cost
   is dominated by that overhead unless samples are batched into one export per kernel run. The first audit
   measures per-sample cost batched and unbatched; the release standard is fixed from that measurement.

   **What the sample does not certify.** It bounds the defective fraction of certificates. It does not establish
   the reliability of the infrastructure itself:
   - a defect shared by both kernels is mitigated only by their independence;
   - a compromised trust root is covered by key custody and revocation;
   - incomplete dependency records are covered by the fail-closed universal check.

   **Three further requirements (panel, 18 December 2026):**
   - **Batch integrity.** Every sampled declaration gets its own attributable verdict from each kernel, recorded
     by address. A batch's successful exit never stands in for coverage: a sampled address with no individual
     verdict counts as unaudited, and the audit fails if any remains.
   - **Simultaneous assurance.** A release claim of six sigma across all regions together divides the tail
     probability among the k regions (Bonferroni: 9.87 x 10^-10 / k each). Six sigma per region is a different,
     weaker claim, and the report says which one it makes. At 0.05 percent, per-region counts (binomial) are:

     | Regions k | Samples per region |
     | --- | --- |
     | 1 | 41,464 |
     | 3 | 43,660 |
     | 5 | 44,682 |
     | 8 | 45,622 |

   - **Policy enforcement.** If the measured cost makes six sigma impractical, the release stays uncertified
     under that standard until the owner authorizes a policy change, recorded in the policy file with its date.
     Cost never silently redefines compliance.

   **Verification standard by function:**

   | Function | Standard |
   | --- | --- |
   | Continuous oversight | universal integrity checks, every entry |
   | Routine development | 95 percent statistical assurance |
   | Release authorization | six sigma, simultaneous across regions |
   | Systemic dependency risks | mandatory targeted verification |
   | Detected failure | re-verification of the affected population |
   | Resource optimization | N7, never below the mandatory standards |

4. **Stratified, so no region goes unwatched.** The sample is spread across strata, each with its own bound:
   - each package and pin set (Mathlib, Physlib, our own modules), following the address tree of P4;
   - entries seeded from the pre-ledger bundles, which are audited at a higher rate until they reach the same
     bound as entries certified under the ledger;
   - entries certified since the last audit;
   - high fan-in declarations (the most dependents), which are always included because a bad one would
     invalidate the most.
5. **Continuous evidence.** Audits accumulate across batteries in an anytime-valid confidence sequence, so
   checking the bound after every audit does not inflate it. The current bound per stratum is printed in every
   battery report and in the release report.
6. **A failure is never averaged away.** One invalid sample:
   - revokes that entry and everything that depends on it (the ledger's revocation);
   - logs an incident;
   - escalates that stratum: a much larger sample at once, and a full re-check of the stratum if a second failure
     appears.

   A key that does not recompute in the integrity audit is treated the same way.
7. **At v0.2.** The cold release run re-checks in full only what was never validated. Everything previously
   validated is covered by the integrity audit of every entry plus a validity sample meeting the owner's bound.
   The release report states the bound achieved per stratum.
8. **Sabotage tests** (each must fail the run):
   - a planted invalid entry in a sampled stratum is found and revoked with its dependents;
   - a tampered key fails the integrity audit;
   - a sample drawn from a fixed seed in place of the beacon seed is refused;
   - an audit that skips a stratum is refused.

## Order and dependence

| When | Item | Depends on |
| --- | --- | --- |
| tonight | P1 in the ledger PR; merge; v0.1.8.2 battery with the store | the agent's report |
| next | P2.1 duplicate-run guard, P2.3 cold definition, P5.1 to P5.2 | P1 merged |
| next | P3 one shared build | P1 merged |
| next | P4.1 and P4.2 index and Merkle roots | P1 merged, owner decisions D1 to D4 |
| then | P2.2 step-level reuse, P4.3 retrieval, P5.3 to P5.4, P4.4 benchmark | the above |
| then | P7.1 integrity audit of every entry (with P1), P7.2 to P7.6 sampled validity audits | P1; beacon driver from N6 |
| then | v0.1.9 launches on the new loop | P1, P2.1, P5.1 at minimum |

## Owner decisions

Approved by the owner on 18 December 2026: the plan with D1 to D4 as recommended, option A, and the shared build.
P7 bound set by the owner: 0.05 percent at 95 percent (n = 5,990 per stratum per audit period). Later, N7 may
optimize audit intensity above that floor, never below it.


1. **Addressing D1 to D4** (recommendations above).
2. **Release reuse of step results (P2.2).** The compiled release policy refuses REUSED (a proved Lean theorem).
   Declaration certificates from the store are certification, not REUSED, so P1 needs no policy change. Reusing
   whole *step* results in a release does need one.
   - **Option A (recommended):** step reuse for non-release batteries only; releases use the store for G3 and
     re-run the other steps, which are cheap (under 15 minutes in total).
   - **Option B:** releases accept a step result whose inputs are content-identical to a signed PASS. This needs
     a change to the policy theorem and a new G0 case.
3. **P3 shared build:** pros, one build and identical files; cons, one broken dependency build breaks all three
   projects at once, and it touches Lake configuration. Recommended.
