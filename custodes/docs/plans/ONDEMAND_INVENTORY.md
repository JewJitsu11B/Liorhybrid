# On-demand declaration certificates in G3: inventory and build (18 December 2026)

Brief: `~/v018-briefs/v0182/ONDEMAND_CERT_BRIEF.md` (owner, 18 December 2026: "Stop and build it"), with the
additions relayed the same day: a hash-locked ledger of certificate keys ("So compile once. keep a hashlocked
ledger of the hashtable of cert keys or whatever, and check those instead of recompiling."), transitive dependency
binding, a policy fingerprint, revocation, and rollback (freshness) protection.

Branch `g3-ondemand-certs`, worktree `~/custodes-ondemand`, cut from `origin/main` at 64753de.

## 1. What already exists (read before writing code)

| Item | What it does | Tested by | Wired into G3? |
| --- | --- | --- | --- |
| `python/custodes_cert/declcert.py` | custodes.declcert/1. `compute_keys`: per-declaration key = sha256 over (members: name, kind, Merkle type hash, value hash; toolchain; lean, leanchecker and nanoda_bin pins; the sorted keys of the direct dependencies), computed in dependency order over strongly connected components (inductive blocks, mutual groups and cycles share one node). So the key is already a Merkle node over the whole closure. `write_bundle`: one bundle per unit, `$CUSTODES_ALEXANDRIA/decls/<closure_sha256>.jsonl`, refused inside the checkout. `check_bundle` recomputes every key. `Index.load` accepts a bundle only if its signature verifies (namespace custodes.declcert/1), its keys recompute and, for a release, it was written in this run. | `tests/test_declcert.py` (9 tests), G0 gate DECLCERT (8 cases) | Yes, as a by-product: G3 writes a bundle per passing unit and signs it with the battery key when one is configured. Only a release run reads bundles, and only those of the same run. No run skips any kernel work because of a bundle. |
| `python/custodes_cert/lemmacert.py` | custodes.lemmacert/1: a certificate for one lemma, made by exporting a one-theorem module through G3 and keyed by declaration, `Expr.hash` statement fingerprint and pins. | `tests/test_alexandria.py`, G0 gate ALEXANDRIA | No. Used by the Alexandria query API, not by G3. |
| `python/custodes_cert/certbatch.py` | The Library Builder: certifies Mathlib modules in batches through G3's own functions (export, both kernels, cross-check, bundle, path B). With `known`, OleanDigest stops at Library-certified declarations and `cross_check(known=...)` matches them by hash and key. | `tests/test_certbatch.py` (9 tests) | No. A separate command. It reduces the cross-check, never the kernel work: both kernels still read the whole closure. |
| `python/custodes_cert/library.py` | The committed lemma library (`library/<pinset>/...`), first-run question, fetch and verify of archives. | `tests/test_alexandria.py` | No. |
| `python/custodes_cert/alexindex.py` | The declaration index (`index.jsonl`) and its trust seed from G3 run records. | `tests/test_alexandria.py` | No (reads G3 run records). |
| `gates/declcert_check.py` | G0 harness for declcert bundles: forged, foreign key, key mismatch, changed dependency, unsigned in a release, older run, store in checkout, good. | G0 DECLCERT | n/a |
| `gates/alexandria_check.py` | G0 harness for the Alexandria API and the lemma library. | G0 ALEXANDRIA | n/a |
| `tools/library_promote.py` | Promotes lemma certificates from the cache into the committed library, signed, from a signed run only. | `tests/test_alexandria.py` | No. |
| `gates/fixtures/declcert`, `gates/fixtures/alexandria` | The planted cases above. | G0 | n/a |
| `tests/test_g3_release_mode.py` | A release never passes `--fresh`; the runner never passes `--fresh-closure`; release refuses a unit without a bundle. | itself | Yes. |
| `tests/test_g3_known.py` | `cross_check(known=...)`. | itself | Through certbatch only. |
| `gates/g3_replay.py` | Exports each unit with its whole closure (Mathlib included), cross-checks it against OleanDigest, runs `leanchecker --from-export` and nanoda on the whole export, then path B (leanchecker on the unit's .olean files, default mode). Step 5 of its docstring writes the declcert bundle; a release run then requires every imported declaration certified by a bundle of the same run, which means the whole cone is re-checked in every release. `--fresh-closure` is a manual audit only. | G0 G3 fixtures, the tests above | n/a |
| `python/custodes_cert/reuse.py` | Per-unit reuse receipts keyed by the whole export (`g3_unit_inputs`). Any change anywhere in a unit misses the whole unit, Mathlib included. Refused in cold and release runs. | `tests/test_reuse.py`, G0 REUSE | Yes, per unit. |
| `python/custodes_cert/passledger.py` | Signed per-step verdicts keyed by tree hash and inputs; reused only with CUSTODES_G3_LEDGER=reuse. One signature per entry, no chain. | `tests/test_passledger.py`, G0 PASSLEDGER | Yes, whole gate. |
| `python/custodes_cert/overrides.py` | The override log: append-only JSONL hash chain (`prev`, `sha256` over the line without it, genesis 64 zeros), `verify_chain`, `log_head`. Its head goes into every signed run receipt (`receipt.py`, `override_log_head`), and G8 refuses a log that no longer contains the receipt's head (A16). | `tests/test_overrides.py`, G0 G8 | No (G8). |
| `python/custodes_cert/release_pin.py` | A pin file outside every checkout (`~/.config/custodes/release.fpr`), refused if missing, malformed, writable by others or inside the checkout. | `tests/test_release_pin.py` | No (runner). |
| `python/custodes_cert/sign.py` | Detached `ssh-keygen -Y` signatures per namespace; signing key `$CUSTODES_SIGNING_KEY`, else `~/.config/custodes/keys/battery`; verification against `keys/allowed_signers` and `keys/revoked`. | `tests/test_sign.py` | Yes. |
| The design in `docs/plans/V0.1.8_PLAN.md` ("On-demand certification of imported declarations") and the v0.1.8 hardening plan | Key per declaration; Library hit means signature valid and key equal; misses checked by both kernels in dependency order and certified; certified theorems turned into axioms named in nanoda's `permitted_axioms` with `unpermitted_axiom_hard_error: true` (nanoda 0.4.19 has no "trusted declaration" option; neither checker is patched); definitions and inductives stay whole. | n/a | Not built. |

## 2. What was missing

Nothing existing skips kernel work. Concretely:

1. **No lookup.** No G3 code asks "is this key already certified?" before the kernels. Bundles are only read
   after the kernels, by a release run, and only from the same run.
2. **No export rewrite.** No code turns a certified theorem into an axiom, so both kernels re-check every proof of
   the closure (Mathlib included) on every run.
3. **No hash-locked ledger.** Certificates are a pile of per-unit bundles, each with its own signature; there is no
   key-to-certificate table, no chain, no signed head, no revocation, no freshness checkpoint.
4. **No policy fingerprint in the key.** The declcert key binds toolchain and binary pins, not the permitted-axiom
   set or nanoda's settings.
5. **No export cache.** Every run re-exports and re-digests every unit, even with unchanged .olean files, and
   re-runs path B on unchanged .olean files.
6. **The axiom check (step 1)** knows nothing of temporary axioms (none exist yet).
7. **Release** counts only bundles of the same run.

Checked and present already, so not rebuilt: transitive dependency binding (the declcert key chains through the
keys of direct dependencies; `tests/test_declcert.py::test_block_members_share_one_key_and_keys_chain` and the
DECLCERT `fail_dep_changed` case), dependency-order key computation, the bundle format, the signing machinery, the
chain format of the override log, and the outside-the-checkout pin pattern of `release_pin.py`.

## 3. What was built

None of the ledger existed before this branch: no key-to-certificate table, no chain over certificates, no signed
head, no revocation, no freshness checkpoint, no export or OleanDigest cache. Reused patterns: the chaining of
`overrides.py` (`prev` = sha256 of the previous line, genesis 64 zeros), the out-of-checkout pin of
`release_pin.py` (refused inside the checkout or writable by others), the receipt-head binding of
`override_log_head`, and `sign.py` for every signature.

| File | What it adds |
| --- | --- |
| `python/custodes_cert/declledger.py` (new) | The ledger. `$CUSTODES_ALEXANDRIA/ledger/ledger.jsonl` (append-only, one canonical JSON line per entry, each with `prev`), `head.json` + `.sig` (counter, line count, last line hash, previous head id, date; one signature per append batch). Entries: `batch` (a certificate file and its sha256), `cert` (a node key, pointing at its batch line), `revoke` (key and reason), `unit` (a whole-unit record), `pathb` (a path B result). `open_ledger` verifies the head signature once, walks the chain once, checks the checkpoints, and builds in-memory tables; every later lookup is a dict membership test. `plan` decides per node key: reusable, or why not (not certified, revoked, a dependency not reusable, a dependency certified on a later line, certificate file changed). `append` re-verifies under a file lock, appends, signs one new head, writes the pin. CLI: `status`, `verify`, `revoke --key --reason`. |
| `python/custodes_cert/declcert.py` | `node_key(..., policy)`: the policy fingerprint (sha256 of permitted axioms, nanoda settings, toolchain, binary pins) is bound into every node key when the ledger is on. Bundles get a per-run file name, so a recorded certificate file is never rewritten. |
| `gates/g3_replay.py` | Item 8 of the docstring. Per unit: a unit key by content only (its modules, emitted sources, the .olean content by module name of every module they import transitively across all packages, G3 code, policy; see section 4); a live unit record means the unit is reused whole (no export, no kernel, no path B). Otherwise the cached export and OleanDigest output are reused if their recorded sha256 still holds, else exported. Every declaration is keyed, `plan` runs, every reusable theorem is turned into an axiom of the same name, universe parameters and type (`rewrite_export`), and `changed_lines` compares the rewrite with the original line by line, independently, while the Lean program `custodes-decide` judges each changed line (`Kernels.changeAnswer`, since 0.1.9.1): only certified theorems, never definitions, inductives or uncertified theorems. Step 1's axiom check excludes exactly those names; nanoda gets them in `permitted_axioms` with `unpermitted_axiom_hard_error: true` (now always on); leanchecker reads the same rewritten export. Path B runs only on modules whose path B key is not alive. Entries are appended once per run, after every unit, only for units that passed everything. The OleanDigest binary is compiled once per toolchain and cached by the sha256 of `lean` and the driver. Release (corrected 18 December 2026, option (c)): no ledger entry counts as checked, since the ledger is signed with the battery key and no release-key checkpoint exists yet (at that time; item 8e of the docstring has today's rule, decided by `custodes-decide`); every declaration is checked in full by both kernels, and every node key of every unit must be alive in the ledger after the run's own append. The run reports "certified fresh / reused by key / checked in full / path B". |
| `python/custodes_cert/receipt.py` | Optional `declledger_head` in every signed run receipt: the ledger checkpoint, a second, signed copy beside the pin file. |
| `gates/declledger_check.py`, `gates/fixtures/declledger/` (23 cases), `gates/gates.toml` | G0 gate DECLLEDGER. Fixture builder `_build/build_fixtures.py`; `_build/build_export.py` makes the small real export the axiom cases use. |
| `tests/test_declledger.py` | Unit tests and G3 end to end on a copy of `pass_decide`: cold fills, unchanged does no export and no kernel call, a one-line change re-checks only what changed. |
| `tests/test_declledger_sabotage.py` | Every new check removed in a copy of its function; its G0 case must then stop failing. |
| `tests/test_declledger_incremental.py` | N2: incremental equals cold, property test on a small Lean file. |
| `tests/test_declledger_order.py` | S1: order independence, precedence, and their sabotage. |
| `tests/conftest.py` | Tests never touch the real ledger pin; G3 tests written before the ledger run with it off. |

### Semantics

- **Hit** = the node key is certified in a ledger whose head signature, chain and checkpoints verified at the start
  of the run, it is not revoked, every dependency is reusable and was certified on an earlier line, and the
  certificate file still hashes to what the ledger recorded.
- **Precedence** (STRUCTURES_PLAN S1, owner review): a revocation of a key dominates every certification of the same
  key, in whatever order the two lines arrive. A revoked key is dead for good; only a new key (changed content,
  policy or binaries) can be certified again. Revocation propagates to dependents through the plan.
- **Three distinct properties** (S1): order independence (independent certifications commute: the key-to-certificate
  map and the live set do not depend on arrival order; tested), Markovian sufficiency (that map is the whole state a
  lookup needs), and historical auditability (the hash chain is the authenticated history, path-dependent by
  design). **The key-to-certificate map is a sufficient state for lookups, and it is lossy with respect to history**:
  it forgets when, in which order and in which run a key was certified or revoked. The ledger chain is the
  authenticated history and is kept whole.

### Remaining trust (stated, not overclaimed)

- An attacker who can replace the ledger folder AND every checkpoint together (the pin file under
  `~/.config/custodes/declledger/` and the `declledger_head` of the latest signed run receipt, which needs the
  signing key) can roll the ledger back undetectably on this machine. The only defense against that is an anchor
  outside the machine: committing the pin (head id and counter) to git, or publishing the head. Neither is built here.
- Whoever holds a key listed for custodes.declcert/1 in `keys/allowed_signers` can sign any head. Revocation of a
  signer works through `keys/revoked`, as for every other signature.
- A reused theorem is trusted because both kernels accepted it in an earlier run under the same key; the kernels
  are not re-run on it. Definitions and inductives are always checked whole, so a reused theorem's statement is
  re-typechecked every run, only its proof is not.
- Path B (leanchecker on .olean files) on the aggregate module `Custodes` replays the whole library when it misses,
  because of leanchecker's prefix expansion; its key changes whenever any module it imports changes.
- Seeded certificates (section 4) rest on the signature of the bundle that recorded both kernels' PASS, not on a
  kernel run in this ledger's history.

## 4. One content-addressed store (ITERATION_TIME_PLAN P1, and P7.1)

1. **One store for every target.** The ledger lives at `$CUSTODES_ALEXANDRIA/ledger` (default
   `~/.cache/custodes/alexandria/ledger`), outside every checkout: one hash chain, one signed head. custodes,
   physcheck and liorhybrid open the same store; nothing in its location or its keys names the target.
2. **Content-only keys.** A declaration's node key is the sha256 of its members (name, kind, Merkle type hash, value
   hash as exported), its dependency keys, the toolchain, the three checker binary hashes and the policy
   fingerprint. The whole-unit and path B shortcut keys were the bug: they bound every .olean on LEAN_PATH, so a
   one-line edit re-keyed every unit and the same unit had a different key in each project. They now bind the
   .olean content, by module name, of the unit's transitive import closure across all packages (read from the
   source headers; if any source is missing, the key falls back to every .olean, which is sound but not
   incremental). No path, project, label or LEAN_PATH enters a key.
3. **Seeding from signed validation.** The signed run receipts do not record per-module .olean hashes, so they
   cannot seed. The signed declaration bundles G3 wrote after both kernels passed can: each row is one declaration
   with its type and value hashes and dependency keys. `tools/ledger_seed.py` (`declseed.py`) imports a bundle only
   if its signature verifies, every key recomputes, its toolchain and three kernel pins equal today's, and both
   kernel verdicts are PASS; else it is refused with the reason ("bad signature", "hash mismatch: ..."). Keys are
   recomputed under today's policy fingerprint, dependencies first. **The policy mapping is a verified fact, not a
   judgment:** for every seeded node the axiom declarations reachable through its dependency keys (bundle graph
   only, no kernel run) must be a subset of {propext, Classical.choice, Quot.sound}; a node that fails is not seeded
   and stays for on-demand checking. **A missing or unauthenticated dependency fails closed:** a bundle naming a
   dependency key with no row is refused whole; inside `translate` a missing row carries a marker no permitted set
   contains, so it and all its dependents are refused even if that bundle check were removed; an unsigned bundle is
   refused whole.
4. **Own modules per declaration: a limit, moved to P2.** Declaration certificates are per declaration already
   (an edit re-keys only the edited declaration and its dependents; tested). But the export is per unit, and the
   Custodes library is one unit of 69 modules, so an own-module edit re-exports the whole library (about 440 s)
   before the ledger skips the kernels on the unchanged declarations; and path B on the aggregate module `Custodes`
   replays every module it prefixes (leanchecker's default mode). Splitting the export per module and checking path
   B per changed module is the first item of P2.
5. **Self-test G3 on all three targets uses the store**, under `CUSTODES_COLD=1` too: `ledger_applies_to` turns the
   ledger off only for `CUSTODES_DECLLEDGER=off`, `--fresh-closure`, the tamper hook and G0 fixture targets, never
   for `CUSTODES_COLD` (tested). Ledger hits are certification, not REUSED: they never enter `rep.reused`, so the
   step reports PASS and the release policy (which refuses REUSED) is unchanged. A unit reused whole by key also
   reports PASS (its node keys are all alive in the ledger); this is a policy point for the owner to confirm.
   A release run is the exception (corrected 18 December 2026, option (c)): it opens the store but counts no entry
   as checked, reuses no unit, cached export or path B result, and sends its whole cone to both kernels, until
   v0.1.10 builds the release-key checkpoint (P8). Expected release G3 cost: the cold run in section 5, row (a).
6. **Per-run audit (P7.1), hashing only.** Every G3 run that opens the store verifies the head signature, the chain
   and the checkpoints, then recomputes every certified key from its certificate file (`declseed.audit`, the same
   code seeding uses). A key that does not recompute is revoked for the run (and the revocation appended, signed,
   at the end); the plan propagates it to every dependent; the run reports the count. No kernel runs. Sampled
   kernel re-check audits (P7.2 to P7.6) are not in this branch.

Tests (each also run under sabotage, where the removed check must let the fault through), in
`tests/test_declseed.py`: a good bundle seeds exactly today's keys; bad signature refused; pin mismatch refused; a
planted extra axiom does not seed, nor its dependents; a deleted dependency row fails closed (both layers); one
declaration exported from two projects gets one key and one ledger entry; an edit changes only its own key and its
dependents' keys; unit and path B keys are equal across two project locations, unchanged by an .olean outside the
import closure, and changed by one inside it; the audit catches a validly signed cert entry whose key its
certificate file does not produce.

## 5. Measurements (custodes target unless named; times wall clock, peaks RSS)

| Run | Time | Peak | What happened |
| --- | --- | --- | --- |
| (a) cold, empty ledger | 3335 s | 15.27 GB | 198,614 declarations checked in full by both kernels; library unit leanchecker 1956 s, nanoda 391 s, export 445 s; ledger 43,888 lines |
| (b0) after a partial G3 code change | 645.7 s | 5.1 GB | library unit re-exported (442 s); 45,408 declarations reused by key, 28,363 theorems checked as axioms; leanchecker 7.2 s, nanoda 2.5 s |
| (b) unchanged | 37.95 s | 1.75 GB | all 12 units reused by key; nothing compiled, exported or checked; 31.6 s of it hashing 2.4 GB of .olean files; ledger verified in 0.09 s |
| (c) one-line edit to an own module | stopped after 20 min | 11 GB | build 4.4 s; every unit re-keyed (the old whole-LEAN_PATH unit key, fixed in section 4) and path B replayed all of Custodes. Stopped on the owner's instruction; the finding is the measurement. |
| Ledger scale | append+sign 1.1 s; open+verify 0.41 to 0.50 s; 231,004 lookups 0.131 s | 379 MB | 231,005 lines, 38.6 MB |
| Seeding from signed bundles | 57.7 s (second run, idempotent: 66.1 s, 0 new) | 1.74 GB | 222 bundle files: 55 signed and importable, 167 refused (no signature: written by the unsigned Library Builder measurement mode). 124,523 node keys seeded from 934,654 declaration rows; axiom check 866,358 node checks within the permitted set, 0 refused |
| N2 (8 edits) | 34 to 45 s per incremental run vs 42 to 47 s cold | | 0 mismatches; small file, so build and export dominate |
| G0 (all gates) | 177.8 s | 7.3 GB | PASS, 23 DECLLEDGER cases as expected |

**Chain, not a Merkle root.** At 231,005 lines the whole chain verifies in under half a second and every lookup is a
dict membership test, so a Merkle root over the store buys nothing now. Merkle roots that follow the address tree are
P4.2, where they replace 231,004 key comparisons with one root comparison per package.

**liorhybrid's 7200 s was not a timeout.** The run exited 0 with G1 1.3 s, G2 3139.1 s, G3 3766.2 s, G4 9.9 s, G6
90.9 s, all PASS (sum about 7007 s). G2 (3139 s) is not covered by the store.

## 6. Signing keys (brief item 7)

- Declaration bundles, the pass ledger and reuse receipts are signed with `sign.signing_key`: `$CUSTODES_SIGNING_KEY`,
  else `~/.config/custodes/keys/battery`. That battery key exists on this machine and is registered in
  `keys/allowed_signers` as `battery@custodes` with namespace custodes.declcert/1 among others. A non-release run
  therefore signs with the battery key, through `ssh-keygen -Y sign`; no code here reads the private key itself.
- The ledger head is signed under the existing namespace custodes.declcert/1 (the head carries its own schema
  field, `custodes.declledger/1`, so a bundle signature cannot be presented as a head or the reverse: the two
  documents do not parse as each other). A namespace of its own (custodes.declledger/1) would need a new entry on
  the battery line of `keys/allowed_signers`: that is a key-policy change for the owner, listed as an open decision,
  not a blocker.
- Tests and G0 cases make throwaway keys in temporary folders. No real key was created, copied, read or modified.
