# Plan: v0.1.10, the library release (DRAFT, 27 December 2026)

Status: draft, pending independent review. Only parts 8a and 8b exist in this repository, as a prototype. Decided by the owner on
27 December 2026: v0.1.10 holds the library alone. Abduction, the coframe program and the benchmark on law school
and bar examinations move to v0.1.11.

This plan adds to [CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md](../../CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md) and does not
replace it. Its settled facts (section 1), planted faults (section 3) and decisions (section 6) stay in force.

## How the parts fit together

| Existing phase | Stays in v0.1.10 | Relation to the steps below |
|---|---|---|
| 1. Core and command line | yes | its search and lookup use the index of step 5 |
| 2. MCP server and sandbox | yes | after step 5 |
| 3. Authoring aids | yes, first to move out if the release runs late | independent of the steps below |
| 3b. Lemma certificates of the library | yes | steps 1 to 4 make it faster and resumable |
| 4. Measurement | yes | one trial together with step 6 |
| 5. Composition | after v0.2, as before | |

The addressing plan (`versions/v0.2/ALEXANDRIA_ADDRESSING_PLAN.md`) names a verification key; step 1 splits it in two.

## Steps

### Step 0. Measure first
Two runs, one mostly reused and one mostly new, show the same picture:

| Part | 26 December: 75,699 declarations, 97 percent reused | 27 December: 50,530 declarations, 23 percent reused |
|---|---|---|
| Build, export and fingerprinting | 00:19:40 (83%) | 00:16:32 (81%) |
| Both kernels, side by side | 00:00:31 (2%) | 00:01:08 (6%) |
| Replay of the unit's own modules | 00:00:46 (3%) | 00:00:10 (1%) |
| Everything else | 00:02:49 (12%) | 00:02:35 (13%) |
| Whole run | 00:23:45 | 00:20:25 |

Even infinitely fast kernels would shorten these runs by only 2 and 6 percent. Export and fingerprinting are
recorded as one number in both runs. Timed apart on the category theory set, 31,053 declarations, one run each on 27 December:

| Part | Time |
|---|---|
| Export | 00:00:35 |
| Fingerprinting everything from the .olean files | 00:04:14 |
| The same, certified pieces skipped | 00:00:27 |
| Digest of the export and list of dependencies, both in Python | 00:00:15 |

So fingerprinting is the slow part, not the export. The step is **done**.

### Step 1. Two fingerprints
| Fingerprint | Covers | When it changes |
|---|---|---|
| **Check** (new) | The proof, the statements of the theorems it uses, the full definitions it reaches, Lean version, checkers and their settings | Check the piece again |
| **Chain** (exists as the node key) | Everything beneath the piece | Recompute hashes and the list of axioms; check nothing again |

This splits the "verification key" in the approved addressing plan. The statement hash and the certificate hash there stay as they are.

- The new fingerprint is stored **beside** the old one. The old key and its format stay unchanged, because earlier versions audit the shared store by the old rule and would permanently revoke entries that do not fit it.
- Existing certificates get a check fingerprint without a new check only where the stored facts are sufficient. Where they are not, the piece counts as unchecked under the new fingerprint.
- A proof that needs the inside of another theorem's proof is checked with that proof present, and it becomes part of the fingerprint.

**Done when** a replaced proof under the same statement leads to one new check and none above it; and a changed statement, a changed definition and a new axiom are each noticed.

### Step 2. Faster fingerprinting (now the first building step after step 1)
Three candidates, tried in this order, each measured alone:
1. **Stop at pieces already certified.** The fingerprinter has this option (`--known`), used today only by the batch builder; the certification gate walks everything again.
2. **A faster hash routine.** The fingerprinter computes SHA-256 with its own code written in Lean on one core. The processor has instructions for this hash. How much of the time the hash itself takes is not measured.
3. **Several cores.** Local fingerprints side by side, chain fingerprints in the order of dependency.

The fingerprinter shares no code with the exporter on purpose, because the two check each other. That separation stays.
**Prototype, 27 December:** candidate 2 with a hash routine in C takes 00:00:07 instead of 00:04:14 for everything and 00:00:03 with certified pieces skipped, with identical output. Still open: larger sets, planted faults, a second reader.
**Done when** every fingerprint is identical to the old program's on the whole category theory set.

### Step 3. The queue
Batches grouped by shared definitions, one ledger, results saved as they arrive, resumable. A piece is certified only when everything beneath it is.
**Done when** verdicts and chain fingerprints equal those of the ordinary run; a run killed in the middle resumes; and all eight faults are refused: altered statement, altered proof, altered definition, missing piece, circular chain, new axiom, forged receipt, wrong checker.

### Step 4. Seeding by area
A command that takes a list of modules, shows the number of declarations, the expected disk use and how much is already certified, and then queues them. The per-declaration rule stays: only what is requested, and what lies beneath it.
**Done when** the category theory set can be reproduced with the command alone.

### Step 5. Fast index
Joins the addressing plan's steps A3 and A6. It can always be rebuilt from the signed files and never counts as evidence itself. Each answer says CURRENT, STALE or UNKNOWN.
**Done when** a second, independent program gives the same answers, and the times hold with 16 and 32 readers and at a million entries. Measured so far, inside one program: median under 1 ms for a lookup.

### Step 6. Element protocol for agents
**Done when** the paired trial of the addressing plan (30 tasks, with and without the library) has run. No claim of saved time before that.

### Step 7. Claim library
Records of claims, their proofs and their refuted predecessors, with what falls when one is withdrawn. Kept from the prototype plan, with three additions: premises stored as joint sets per part of a claim, a hash chain over the history, and deletion by value. No claims of any project are shipped.
**Done when** each recorded fault has a test that failed on the prototype.

### Step 8. Library architecture (added 29 December 2026)
What the records of step 7 may say about each other, and how the library is kept and used. The first two parts work in the
[claim library prototype](../../../../prototypes/claim_library/ARCHITECTURE.md); the other four are not in this repository.

| Part | What it does | State |
|---|---|---|
| **8a. Typed links** | Links with types, assumptions and a status (certified, candidate, invalid). A table says which types compose. A path without a valid rule proves nothing | prototype with tests |
| **8b. Assumption sets** | Smallest sets of assumptions that show or refute a claim; conflicts tested as whole sets, not in pairs; states shown, refuted, contested, open; resilience; floors for statements about entries | prototype with tests |
| **8c. Search before derivation** | Before anything is derived or computed, the library is searched by element, and each hit is judged. Every new subproblem starts a new search. Recomputing is allowed for new results, changed assumptions, an invalid certificate or independent verification | built outside this repository; two reviews said no; not installed until the tests they ask for exist |
| **8d. Scratchpad** | A place for working notes of one task. When the task ends, a second reader lists what is new, it enters the library as candidates, and only then the notes are wiped | built outside this repository; its first review found 15 of 17 attacks successful, so it is not included |
| **8e. Synthesis** | A search for joins between verified claims. Its results are candidates; a second reader confirms each | first run done, no result certified |
| **8f. Fiber of the library** | Asks of every claim whether the established results determine it. Determined: every admissible assignment of true and false agrees, and a recorded route shows it. Open: two admissible assignments disagree, and both are kept as the certificate of ignorance. Every link says whether its premise is in all recorded ways to the claim (but-for) or only in some (replaceable), and the unproved premise that would settle most claims is named. An empty fiber means that the library contradicts itself | prototype run on a library of 2,372 entries, rules proved in Lean; not in this repository |

**Part 8f, method and first numbers (31 December 2026).** The idea is that of partial identification: what is recorded leaves a set of
admissible assignments, and a claim is known if it has the same value on all of them. The routes are rules "these premises
give this claim". Five facts carry the method and are proved in Lean: the set is empty exactly if the recorded facts derive something refuted;
a claim is forced exactly if it follows from the facts by the rules; it is excluded exactly if adding it derives something refuted;
it is open exactly if two admissible assignments differ on it; and a premise is but-for exactly if the claim no longer follows
when the premise is taken away.

| First run | Count |
|---|---|
| Entries, checked routes | 2,372 and 1,495 |
| Determined, open | 1,300 and 1,072 |
| Links that are but-for, links that are replaceable | 2,579 and 928 |
| Answers equal to complete enumeration | 1,954 of 1,954 |
| Drawn spoiled certificates refused | 200 of 200 |

Gates G1, G2, G3 and G4 were sampled by the same standard on the same day: 77, 72, 60 and 72 drawn faults, all refused, each with a sound control that
passed. Open: the same sample for G7, whose population is the finite list of pinned tools and packages.

**Done when**
- 8a, 8b: the rules of the table hold for all statements over three cases, each planted fault is noticed, malformed input is refused, and a second program that shares no code gives the same labels on a real library.
- 8c: every known way around the gate is refused, needless refusals are counted, and recall is measured on questions that were not used to build it, separately for refuted ideas and conflicts.
- 8d: all 17 recorded attacks are refused, and no note is wiped before its content is accounted for.
- 8e: every candidate carries its premises, assumptions and the search that found it.
- 8f: the limits below hold in a program of this repository, and a second program written without sight of the first gives the same answers on a real library.

### Readiness review for every experiment
Before a simulation, benchmark or agent trial starts, a review shows that it can answer its question at all: `EXPERIMENT_READINESS_PLAN.md` in this folder (pull request 184). The agent trial of step 6 is the first customer: with 30 pairs, the smallest difference it can detect is worked out before it runs.

### Acceptance limits, fixed before any test runs

| Subject | Limit |
|---|---|
| **Completeness of the check fingerprint** | Every field a kernel reads is listed from the kernels' own input format: kind, universe parameters, type, body, unfolding hints, inductive data, recursor rules, literals, axioms allowed, versions and settings. One planted change per field; each must change the fingerprint. An unlisted field is refused, not ignored |
| **Old and new versions on one store** | 0.1.9 and 0.1.10 read and write the same copy of the store: one after the other, at the same time, and with a migration killed at random points. No good entry is revoked, no wrong one accepted |
| **History** | A hash chain only shows changes relative to a trusted point. The head is therefore signed, and signed heads are also kept outside the store. Test: a completely rewritten and rehashed history is refused |
| **Speed of the index** (99th percentile, a million entries, with 16 and with 32 readers) | Cached lookup 10 ms; claim with direct dependencies 50; full dependencies 200; combined orders 500 where feasible; withdrawal 2,000 |
| **Links and assumption sets** (step 8) | Every planted fault noticed; labels equal those of a second program on a real library; no composed link counts as certified unless both of its links are |
| **Search before derivation** (step 8) | No recorded way around it open; recall reported on unseen questions, refuted ideas and conflicts separately |
| **Scratchpad** (step 8) | All 17 recorded attacks refused before it is installed anywhere |
| **Fiber of the library** (step 8f) | Every "open" carries two assignments that a second program accepts as admissible and that differ on the claim; every "determined" carries its route. Answers equal those of complete enumeration on small libraries. A route that covers only a part of a claim never settles the whole claim. A determined claim is not shown as verified until its statement has been read against its words |
| **Planted faults, every test in this plan** | The faults are drawn at random with a recorded seed from a described population, and every kind occurs. The sample shows with 95 percent confidence that at least 95 percent of such faults are found: 59 drawn and none missed, 93 with one missed, 124 with two; fewer only for a finite population that is counted (20: 16; 100: 39; 500: 54). A sound control must pass. The list of faults, the program that drew them and the hashes of the tested files are kept. Faults chosen by hand stay as examples and do not count toward the sample |
| **Agent trial** (30 paired tasks, a pilot) | Reported side by side: correct answers, missed conditions, invalid reuse, tokens, wall time. One invalid reuse stops the rollout, whatever the time saved |

### Order
Step 0, then 1, then 2. Step 3 follows if the measurements still support it; 5, 7 and 8 can run beside them; 8 builds on 7. Step 4 follows 3, step 6 follows 5. All changes to the certification gate go into **one** pull request, because each change to it renews records.

## Later

| Item | When | Waits for |
|---|---|---|
| Certification on several machines | only if a measured run shows that checking dominates | the queue, and a rule for the point below |
| Trust between libraries of different people | v0.2 | a rule about whose signatures count |
| Caching that adapts to use | after v0.2 | a log of real use |

**Open point.** If a second machine runs the second kernel, the first cannot tell whether that kernel really ran.
Until that is settled, one machine runs both. A graphics card may search for candidates; it never checks proofs.

## Risks

- **A wrong check fingerprint reuses a check that no longer applies.** The most dangerous fault here. Step 1 needs an
  independent referee before the store uses it.
- **The release grows too large.** Phase 3, then steps 2 and 4, are the first to move to v0.1.11.
- **The queue saves little.** It is built only if step 2 leaves enough to gain.
