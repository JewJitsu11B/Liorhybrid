# v0.1.10 preflight plan: checks that must pass before each run (draft, 18 December 2026)

DRAFT, pending audits and checks. Planning only; nothing here is built.

## Scope

v0.1.10 is the Cert Library of Alexandria (`docs/plans/CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md`, phases 1, 2, 3, 3b
and 4) plus the imaging work moved to it from v0.1.9 (Sam, 17 December 2026): the full decoder set
(OpenSlide with libvips, imagecodecs, pydicom), a second lossy decoder, and the decoder study I4.

The rule is the one v0.1.8.1 set for G3 (Sam, 17 December 2026: "especially G3"): a run that can fail on its
setup fails in seconds, before the expensive part starts, with a named reason; every check has a planted
failing case in G0, and a sabotage of every check is caught. The preflight records its result in the
signed receipt.

## What already exists (v0.1.8.1, step 1 and later)

`python/custodes_cert/preflight.py`, 53 planted cases: toolchain and binary pins (`leanexport` included),
PATH shadowing, signing keys and namespaces, tree clean and lock, disk, memory against the 64 GB pool,
declared timeouts, forbidden flags (`--fresh-closure`), and the G3 group (build current, export format,
coverage, mode, unit memory, threads, time estimate). Being added in wave 3: the release key fingerprint pin
(decision 6, option A) and the heartbeat ceiling. v0.1.10 reuses all of these; the plan below lists only
what is new.

## The runs v0.1.10 adds, and what can go wrong before each

| Run | Cost when it fails late | Typical setup failure |
| --- | --- | --- |
| R1 Index build: names and types of every declaration in Custodes, Mathlib and Physlib | about 10 to 30 min, 10+ GB | Mathlib or Physlib not built at the manifest commit; stale oleans; export format changed |
| R2 Certify on first use: export a cone, axiomatize certified theorems, check in nanoda and `leanchecker --from-export`, sign | minutes to hours per batch | an uncertified theorem axiomatized; a definition axiomatized; missing key; threads over budget |
| R3 Idle-time certification batches (low priority) | hours, overnight | same as R2, plus running when a release or G0 run is active |
| R4 Sandboxed `check` for the API and MCP | seconds per call, but every call | user namespaces disabled; network not cut; bubblewrap missing or unpinned |
| R5 MCP server session | an agent's whole session | wrong verbs exposed; a network listener; stale package |
| R6 Decoder runs and the decoder study I4 | hours over whole-slide images | the two stacks share a decoding library, so they are not independent; unpinned wheels; venv drift |
| R7 Measurement (agent task set, with and without the API) | a full measurement day, not repeatable cheaply | the arms differ in more than the API; the task set changed between arms |
| R8 Release v0.1.10 | the release battery | Library certificates used in a way the release rule forbids |

## New checks

### P1 Library store (R2, R3, R4, R8)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| store location | the Library store is inside a checkout, or not writable | `library store inside checkout` / `library store unwritable` |
| signer | the battery key or the `custodes.lemmacert/1` namespace probe fails | `lemmacert signing unavailable` |
| store integrity | the signed root over the store's entries does not verify, or an entry's file hash differs from the root | `library root signature invalid` / `library entry altered: NAME` |
| pin set | the store's toolchain, Mathlib and Physlib pins differ from `lake-manifest.json` and `lean-toolchain` (entries under old pins are reported as void, not deleted) | note: `N entries void under new pins` |

### P2 Certify on first use (R2, R3)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| axiomatized set | any name turned into an axiom lacks a valid signed certificate with an equal key | `axiomatized without certificate: NAME` |
| theorems only | an axiomatized name is a definition, inductive or instance | `axiomatized non-theorem: NAME` |
| permitted axioms | the nanoda config lacks `unpermitted_axiom_hard_error: true`, or its permitted list differs from the axiomatized set plus the three standard axioms | `nanoda axiom config mismatch` |
| order | the batch is not in dependency order, or contains a cycle | `dependency order violated: NAME` |
| threads | `num_threads` exceeds the memory-budget reservation's share or 12 | `nanoda threads over budget` |
| cone size | the estimated export size and memory from the timing ledger exceed the reservation | `cone over budget: N declarations, X GB` |
| no reuse in cold runs | the run is a release or G0 run and the cache is enabled | `reuse refused in cold run` (attack A30) |

### P3 Idle-time batches (R3)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| priority | the job is not `--priority low` | `idle batch not low priority` |
| exclusivity | a release battery, G0 or G3 holds the battery lock | `idle batch blocked: NAME running` (a queue note, not an error) |

**Why the first Library Builder was stopped (Sam, 18 December 2026).** It was meant to be the lowest-priority
job, using down time to build the Library incrementally, and it was stopped on 17 December because it was
prioritizing work wrongly. The record shows how:
- priority acted only in the queue: `membudget.py` orders waiters by priority, but a granted job keeps its
  memory to the end;
- it reserved 40 GB per batch against measured peaks of 2.9 to 3.8 GB;
- a batch ran up to 53 minutes (3156 s), so a real job arriving during one waited up to an hour behind it;
- a 2-minute timer restarted it, so it took the memory back between real jobs.

The two checks above apply only at admission and would not have prevented any of this. **Decided (Sam, 18
December 2026: "your defense in depth plan works"):** four layers, each with its own planted case.

| Layer | Rule | Refuses or acts when | Reason string |
| --- | --- | --- | --- |
| A Measured reservation | an idle batch reserves `--budget auto` (1.25 times its recorded peak), never a fixed size; a series with no recorded peak runs one declaration at 4 GB to measure it | a low-priority job asks for more than 1.25 times its recorded peak | `idle batch over-reserved: N GB asked, peak M GB` |
| B Yield between declarations | the batch certifies one declaration at a time (the on-demand path of P2); before each, it asks the scheduler whether a normal or critical job is waiting, and if so finishes the current declaration, saves its position and releases the memory | a test holds a normal waiter while the batch keeps starting declarations | `idle batch did not yield: waiter NAME` |
| C Forced stop (backstop) | the scheduler stops a low-priority holder when a higher-priority waiter does not fit and has waited past 60 s; the stopped declaration's partial output is discarded, never signed | a partial certificate from a stopped declaration is found in the Library | `partial certificate from a stopped batch` |
| D Start only when idle | the batch starts only when no job holds or waits for memory and none has for 10 minutes; the 2-minute restart timer is replaced by this condition | a batch starts while a job holds or waits for memory, or within the quiet period | `idle batch started while busy: NAME` |

G0 cases: one per row (an over-reserving request; a batch with B disabled and a waiter present, which must be
caught by B's test and then stopped by C; a stopped batch leaving a partial certificate; a start during the quiet
period). Sabotage: each layer disabled in turn must make its own case fail, and with B disabled the waiter must
still be served within C's limit. Measured on landing: the longest wait of a normal job behind an idle batch
(target: one declaration's time plus the check, recorded, not assumed).

The old unit (`custodes-library-builder.service` and `.timer`: 40 GB fixed, module batches, runs from the
pre-v0.1.8 worktree `~/custodes-v018s4`) stays disabled and is removed when this replacement lands.

### P4 Sandbox (R4)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| bubblewrap | missing, or its hash differs from `binaries.toml` | `binary hash mismatch: bwrap` |
| user namespaces | an unprivileged user namespace cannot be created (probe) | `sandbox unavailable: user namespaces` |
| network | a probe inside the sandbox can open a socket | `sandbox: network reachable` |
| write set | a probe can write outside the allowed paths | `sandbox: write outside allowed paths` |
| caps | the memory and time caps are not applied (probe allocates past the cap and must be stopped) | `sandbox cap not enforced` |

### P5 MCP server (R5)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| verbs | the tools the server lists differ from the API's verb table | `mcp verbs differ from api` |
| local only | the server opens any listening socket (decision 4: local only) | `mcp listener open` |
| package | the installed package's hash differs from the checkout's built wheel | `mcp package stale` |
| typed text | a planted certificate note with instruction-like text comes back other than as a string field | `mcp returned untyped text` |

### P6 Decoders (R6)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| venv lock | `~/.venvs/imaging` differs from its hash lock | `imaging venv drift: PACKAGE` |
| isolation | any imaging package is importable from `~/.venvs/custodes` or `~/miniforge3` | `decoder installed in a protected environment` |
| independence | the two stacks load a shared decoding library (compared by `ldd` and the bundled shared objects, for example one libjpeg-turbo under both Pillow and OpenSlide) | `decoder stacks share LIB` |
| reference tile | the stacks disagree on the pinned lossless reference tile | `decoders disagree on reference tile` |
| tolerance declared | a lossy run has no declared tolerance for its codec (until I4 fixes one) | `lossy codec without tolerance: CODEC` |
| input hashes | a whole-slide input's hash differs from its manifest | `input altered: FILE` |

### P7 Measurement (R7)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| task set | the task set's hash differs from the frozen one | `task set changed` |
| arms | the two arms differ in anything but the API (model id, effort, tools, inputs) | `arms differ: FIELD` |
| control arm | the API or MCP server is reachable in the control arm (probe) | `api reachable in control arm` |
| recording | the counts ledger is not writable, or the run id already exists | `measurement ledger unavailable` |

### P8 Release (R8)

| Check | Refuses when | Reason string |
| --- | --- | --- |
| lemma certificates in release | the release uses Library certificates in a way the release rule (open decision below) forbids | `lemma reuse refused in release` |
| cone check present | the on-demand cone check (amended decision 6, 17 December) is absent from the release plan | `release without cone check` |

## Choices, with trade-offs

**C1. Where the new checks live.**

| Option | For | Against |
| --- | --- | --- |
| A. Groups in `preflight.py`, selected by run kind (as the G3 group is) | one tool, one receipt line, one G0 case style; the runner already calls it | `preflight.py` grows (now about 800 lines) |
| B. A preflight per tool (Library, sandbox, MCP, decoders), each called by its tool | each tool owns its checks | four reason formats and four G0 styles; a run must remember to call each |
| C. Checks only inside each tool, at start | no separate step | fails after setup work, which is what the preflight exists to avoid |

Recommendation: A, with each group in its own module under `preflight/` so the file does not grow.

**C2. Library store integrity (P1).**

| Option | For | Against |
| --- | --- | --- |
| A. Signed root over all entry hashes, checked once per run; each entry's signature checked when it is used | seconds for the whole store; any altered entry is found | a root must be re-signed after each batch |
| B. Verify every entry's signature every run | no root to maintain | grows with the store; minutes once the store is large |
| C. Sample a fixed number of entries | constant time | a single altered entry is found only by chance |

Recommendation: A.

**C3. Decoder independence (P6).**

| Option | For | Against |
| --- | --- | --- |
| A. Compare the shared libraries both stacks load (`ldd` plus the shared objects bundled in wheels) | finds a shared libjpeg or libtiff, the real failure | a library loaded at run time only by a plugin is missed unless probed by decoding a tile |
| B. Declared only: each stack lists its libraries in the lock | cheap | trusts the declaration |
| C. A plus a decode probe that records the libraries actually mapped (`/proc/self/maps`) | catches run-time loads too | one probe per codec, seconds each |

Recommendation: C.

## Decision (Sam, 18 December 2026: "Sounds good"): option (c) (from the Library plan, item 5)

How a release treats lemma certificates. The amended decision 6 (17 December: on-demand cone check in
release runs, no file-level fresh replay) changes the options listed in the Library plan:
- (a) a release re-checks every declaration in its cone, ignoring Library certificates: safest, slowest;
- (b) a release reuses Library certificates signed with the release key under identical pins: fastest; the
  release then depends on that key and on the reuse key covering every input (pass ledger rule);
- (c) a release reuses certificates signed by the release key and re-checks those signed by the battery key.

The Library plan's proposal was (a) until the attack catalogue covers reuse. A planted reuse case (A22 to
A26, A30) is already in the catalogue, so (c) becomes possible. Decided: (c). A release reuses Library
certificates signed with the release key under identical pins (pass ledger rule: valid signature, equal key)
and re-checks every certificate signed only with the battery key. P8's first check enforces it.

## Decision (Sam, 18 December 2026, evening: "Approve option 1 with those safeguards"): release coverage by counter-signed checkpoint

How option (c) applies to the declaration ledger merged in PR 99. The ledger's entries are signed with the battery
key, which is delegated operational authority. Release authority is reserved to the owner. A battery's evidence
counts in a release only after the owner ratifies it by counter-signing a checkpoint.

- **Mechanism.** The owner's release key signs one checkpoint record. The record holds:
  - the ledger head counter and head hash;
  - the toolchain, Mathlib and Physlib pins and the checker binary hashes;
  - the policy fingerprint and permitted axioms;
  - the receipt of the battery whose evidence it ratifies;
  - the eligible set, defined below.
  One signature replaces signing each entry: for the 124,523 seeded entries that is 1 owner signature instead
  of 124,523. Verification work is not reduced by the same factor; that is set by which entries are eligible.
- **Six safeguards, each a P8 check with a planted failing case in G0 and a sabotage:**
  1. *Explicit coverage.* The signature covers exactly the ledger state at the signed head. Entries appended after
     it are not covered, even though the hash chain extends past it. Reason: `release: entry after ratified head`.
  2. *Policy binding.* The checkpoint binds pins, checker identities and policy fingerprint. A release under
     different values treats the checkpoint as void. Reason: `release: checkpoint pins or policy differ`.
  3. *Evidence eligibility.* Being in the ledger is not enough. The checkpoint names its eligible set explicitly,
     as a Merkle root over eligible entry keys, so it never means "everything up to the head". An entry is
     eligible only if:
     - it was produced or re-verified by the ratified battery's own receipt;
     - or it passed that battery's sampled audit at the release standard: six sigma, simultaneous across
       regions, P7.
     Entries that merely sit in the same ledger, such as unaudited seeding, are not elevated. This closes the attack
     where a holder of the battery key inserts entries and waits for a routine counter-signature. Reason:
     `release: entry outside ratified evidence set`.
  4. *Revocation precedence.* A revocation recorded after the checkpoint invalidates the entry and its dependents,
     notwithstanding the earlier release signature. Reason: `release: revoked after ratification`.
  5. *Rollback resistance.* A release uses the newest checkpoint the pin file outside the checkout records. An older
     validly signed checkpoint cannot resurrect evidence revoked since. Reason: `release: checkpoint rollback`.
  6. *Fail closed.* An entry without eligible release-key coverage is sent to the kernel, never counted.
- **Two structural invariants (Sam, 18 December 2026: "Add both to the plan now").** The ledger is event sourced:
  the changelog (`ledger.jsonl`, append-only, hash-chained) is the record of every transition, and the library
  state (which keys are alive) is derived from it. As merged in PR 99, the state is not stored; it is rebuilt in
  memory by replaying the changelog on every open. Both invariants become real checks once v0.1.10 stores a state
  with its own Merkle root: the addressing index (P4) and the release checkpoint's eligible set.
  - *Safeguard 7, changelog consistency.* The changelog becomes a Merkle tree, as in Certificate Transparency (RFC 6962,
     revised by RFC 9162). Each checkpoint carries its tree size and root.
     - Between any two checkpoints, a consistency proof shows the older log is a prefix of the newer one: nothing
       rewritten, reordered or removed. That costs a logarithmic number of hashes instead of a replay of the chain.
     - It replaces the replay-based checks behind safeguards 1 and 5, which stay as the fallback.
     - Reason: `changelog not append-only since checkpoint N`.
  - *Safeguard 8, state equals replay.* At every checkpoint, the stored library state root must equal the root computed by
     replaying the authenticated changelog from empty. Otherwise both structures could verify on their own while
     disagreeing. Reason: `library state differs from changelog replay`.
     - The replay is the authority; a stored state is a cache of it.
     - Replay cost grows with the changelog. The check runs at checkpoints and in release preflight, not on every
       lookup. Its measured cost goes in the timing ledger before a frequency is fixed.
     - Planted cases:
       - a stored state with one key alive that the changelog revoked;
       - a stored state missing a key the changelog certified;
       - a changelog with one line rewritten under a valid-looking later head;
       - a checkpoint pair whose consistency proof is forged.
     - Sabotage: skipping either check must fail its case.
  - *Together with the checkpoint:*
     - the changelog's growth is proved append-only (safeguard 7);
     - the state is proved to be the changelog's replay (safeguard 8);
     - the owner's signature authorizes a named subset of that state (safeguard 3).

     Each claim is separately checkable.

     | Obligation | Property, for changelog L(n) = (e1, ..., en) | Safeguard |
     | --- | --- | --- |
     | Historical integrity | L(m) is a prefix of L(n) for every checkpoint m < n | 7 |
     | State integrity | stored state S(n) = Replay(L(n)), a deterministic function of the changelog | 8 |
     | Authorization integrity | ratified evidence A(n) is a subset of S(n), each element eligible and covered by the release key | 1 to 6 |

  - *Two qualifications (Sam, same day).* These are architectural invariants. Their implementation is worked out when
    P8 comes due.
    - *Incremental replay must be proved equal to full replay.* Full replay at every checkpoint is the first
      implementation. A later optimization may update the state incrementally from the events since the last
      checkpoint, but only with a test that the incremental state equals the full replay over planted edit
      sequences.
      - N2, the incremental-equals-cold test merged in PR 99, is the precedent.
      - Principle: an optimization that adds a degree of freedom, here a state that can now disagree with its
        history, carries a check of that freedom.
    - *Recertification does not restore a release authorization.* The merged ledger lets a later `cert` line
      revive a revoked key (a re-check). That revival must not inherit the earlier checkpoint's coverage.
      - The eligible set is therefore keyed by certifying event (the changelog line and its hash), not by
        declaration key alone.
      - After revoke and recertify, the new event is outside every earlier checkpoint and needs its own
        ratification.
      - Planted case: certify, ratify, revoke, recertify the same key; a release must re-check it. Reason:
        `release: recertified after ratification`.
- **Before v0.1.8.2 (Sam, same message: "resolve the existing ledger's release-mode conflict before the v0.1.8.2
  release").** As merged, PR 99 counts a live ledger entry as checked in a release run (`gates/g3_replay.py`,
  module docstring and `finish_ledger`). That contradicts option (c). A small fix before the v0.1.8.2 release:
  - release runs apply safeguard 6 at once;
  - with no counter-signed checkpoint yet in existence, every entry is uncovered, so a release re-checks its
    whole cone in the kernel, at the measured cold cost of about 55 minutes;
  - development and battery runs keep using the ledger as now.
  The checkpoint record, the counter-signing command and safeguards 1 to 5 are built in v0.1.10 as P8.
- **Not claimed.** A counter-signature authenticates what the owner authorized. It does not establish that the
  authorization was justified. Justification is the battery receipt and the audit named in the checkpoint, which
  any later reader can re-verify.

## Size and order

- About 30 new checks, each with a failing case and a sabotage: medium, roughly 2 days.
- P1, P2 and P4 come first: phase 2 (sandbox) and phase 3b (lemma certificates) cannot run without them.
- P6 can be built during v0.1.9: it has no dependency on the Library, only on the imaging venv.
- P5 and P7 follow phases 2 and 4.
- Proposed as step 1 of the v0.1.10 plan, as the preflight was for v0.1.8.1.
