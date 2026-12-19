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
| `gates/g3_replay.py` | Item 8 of the docstring. Per unit: a unit key (sha256 of every .olean on LEAN_PATH, sources, G3 code, policy); a live unit record means the unit is reused whole (no export, no kernel, no path B). Otherwise the cached export and OleanDigest output are reused if their recorded sha256 still holds, else exported. Every declaration is keyed, `plan` runs, every reusable theorem is turned into an axiom of the same name, universe parameters and type (`rewrite_export`), and `temp_axioms` re-checks the rewrite line by line independently: only certified theorems, never definitions, inductives or uncertified theorems. Step 1's axiom check excludes exactly those names; nanoda gets them in `permitted_axioms` with `unpermitted_axiom_hard_error: true` (now always on); leanchecker reads the same rewritten export. Path B runs only on modules whose path B key is not alive. Entries are appended once per run, after every unit, only for units that passed everything. The OleanDigest binary is compiled once per toolchain and cached by the sha256 of `lean` and the driver. Release: every node key of every unit must be alive in the ledger after the append. The run reports "certified fresh / reused by key / checked in full / path B". |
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
  because of leanchecker's prefix expansion; its key changes whenever any module of the unit changes.

## 4. Signing keys (brief item 7)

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
