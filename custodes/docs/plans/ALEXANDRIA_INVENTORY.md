# Inventory for the Cert Library of Alexandria (phase 1 and phase 3b seed), 2026-12-17

What the checkout at commit 03afa13 (branch `v018-signing`, part 1 of v0.1.8 step 4) already produces that
the Library can reuse, where it lives, what it certifies, and which rows of
`CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md` (rev. 3) it covers. Written before any Library code. Status labels as in
the other plans: an item marked "exists" was read in the source; nothing here is a new claim.

## 1. Sources the Library reads

| # | What | Where | What it certifies (and what it does not) | Plan rows covered |
| --- | --- | --- | --- | --- |
| 1 | G4 statement registry | `registry/custodes.toml` (83 entries), `registry/liorhybrid.toml` (145), `registry/physcheck.toml` (20); 248 entries in all | Per cited tag: `tag`, `decl`, `module`, `expr_hash` (kernel `Expr.hash` of the type), `deps_hash` (hash over every target definition the statement reaches, `gates/resolve_body.lean`), `pp_sha256`, pretty-printed `statement`. Certifies only that G4, at the commit the registry was seeded, resolved the tag to that statement. It records no axioms, no witness status, no commit and no scope note: those come from a live G4 or G2 run, not from the file. | 2a `search`, 2a `get` (statement and fingerprints); 3 "`get` serving a stale fingerprint" (the registry is the reference the fingerprint is compared against) |
| 2 | G4 resolver metaprogram | `gates/resolve_body.lean`, driven by `gates/g4_registry.py` | Live resolution of a tag in a built environment: fingerprints, `sat(d)` and the `_sat` witness status (`ok`, `auto`, `missing`, `type_mismatch`), witness axioms. Needs a built Lean project (seconds to minutes). | 2a `get` (witness, freshness check), 2a `cite` (phase 3) |
| 3 | G2/G4 audit metaprogram | `gates/audit_body.lean`, `gates/common.py` `run_audit` (cached in `.work/audit-*.json` by input digest) | Every non-internal constant of the target modules: name, module, kind, `collectAxioms`, unsafe/partial/implemented_by/extern flags, vacuity, `Expr.hash`, pretty-printed type. The cache files are the cheapest existing per-declaration axiom table for the project library. | 2a `get` (axioms), 2a `decls` (phase 3), 3b index (model) |
| 4 | Spec table | `python/custodes_cert/specs.py` `SPECS` (27 spec ids), `PRODUCERS` | Per spec id: field, Lean checker call, soundness lemma, Mathlib statement shape of `result`, decoder (keys and shapes), producer. Certifies nothing by itself: it is the binding between JSON data and the Lean statement. | 2b `specs`, 2b `schema` (statement shape, keys), 2b `produce` (phase 3) |
| 5 | Envelope schema | `python/custodes_cert/schema.py` (`custodes.cert/1`: canonical rationals, `checked`, `digest`) | Form only: envelope keys, field, sha256 over the canonical content, canonical rational text. Errors carry no JSON path today. | 2b `validate` (the Library adds paths by walking the decoders' failures) |
| 6 | Kernel runner | `python/custodes_cert/run.py` `run_cert` | ACCEPT only if `decide +kernel` checks the emitted file and `#print axioms result` is within {propext, Classical.choice, Quot.sound}; REJECT when the kernel refuses; ERROR otherwise. Returns `result` name, axioms, `lean_sha256`, provenance (toolchain, manifest sha256, git head). No sandbox (v0.1.8 step 6 pending). | 2b `check` |
| 7 | Rust exact re-check | `rust/custodes-check` `ExactRecheck`, reached as `custodiet --json cert recheck FILE` (`rust/custodes-cli/src/main.rs`) | Advisory independent re-check in exact arithmetic for the spec ids it covers; `Unsupported` for the rest (the basic self-test counts those as no verdict). Never a certification. | 2b `recheck` |
| 8 | Python independent re-checks | `python/check_lp.py` (F1, vertex enumeration without reading the witness for optimal and infeasible), `python/check_games.py` (F2), sympy, no shared code with `custodes_cert` | Independent re-check of corpus certificates; prints PASS/FAIL counts. Script-level, not per-call functions with structured errors. | 2b `recheck` (F1, F2 fallback when the Rust re-check reports `Unsupported`) |
| 9 | Bundled known-correct certificates | `python/custodes_cert/selftest_certs/*.json` (28, one per kind plus variants) | Each was kernel-accepted in the basic self-test (`custodiet selftest`), whose corruption families (integrity, numeric, type, encoding, shape, schema, semantic) are in `selftest.py` `variants`. | 2b `schema` (bundled valid example and the planted corruptions applied to it) |
| 10 | Corpus certificates and sidecars | `python/corpus/lp` (7 certificates), `python/corpus/games` (29); each `X.json` with `X.meta.toml` | Sidecar fields: `spec_id`, `source`, `citation_status`, `assumptions`, `claim`, `scope`, `expected`, `expected_value` (23 of 36). The sidecar is provenance text, not part of the hash, and certifies nothing; the certificate is checked by G5-style runs and `check_lp.py` / `check_games.py`. | 2a `search` (source citations), 1.5 "returned text is data" (sidecars are returned as typed string fields) |
| 11 | G5 example certificates | `python/examples/*.json` (11), target `[certs]` | G5: every one kernel-accepted and its corruptions refused (value corruptions by the kernel, structural ones before it). | 2b `check` (reference behaviour) |
| 12 | G3 export driver and scanner | `gates/replay/ExportModules.lean`, `gates/g3_replay.py` `export_modules`, `scan_export`, `check_export` | lean4export (format 3.x) of the unit's declarations with their full closure; Python checks roots present and axioms allowed; `leanchecker --from-export` and `nanoda_bin` replay the export; path B replays the .olean files. Binaries pinned in `gates/replay/binaries.toml`. | 3b "certify on first use" (the machinery), 2a `decls` (phase 3) |
| 13 | G3 roots per target | `targets/custodes.toml` `[replay] library = true, certs = true` (all `Custodes` modules plus every `[certs].dirs` certificate); `targets/physcheck.toml` `[replay] library = true` (`PhysCheck`, closure through Physlib, Mathlib and Custodes) | What a G3 run replays. | 3b seed |
| 14 | Pins | `lean/lean-toolchain` (`leanprover/lean4:v4.35.0`), `lean/lake-manifest.json` (Mathlib `56a005855ea17e0b0958f73ec801ae140b0a1679`, tag v4.35.0), `physcheck/lake-manifest.json` (Physlib `8c87bdfb015de47e82da811567aaa7a2a05353f4`), `gates/replay/binaries.toml` | Inputs to the lemma certificate reuse key. | 3b pins |
| 15 | Signing | `python/custodes_cert/sign.py` (ssh-keygen `-Y sign`/`-Y verify`, namespaces, `keys/allowed_signers`, `keys/revoked`, private key refused inside the checkout), `treehash.py` | Signature verification over exact bytes for the namespaces in `sign.NAMESPACES`. `custodes.lemmacert/1` is not among them (request to the integrating session). | 3b signed lemma certificates |
| 16 | Advanced self-test | `tools/selftest_advanced.py`, manifest `docs/explainer/claims.toml`; outputs `custodiet-selftest-advanced-report.md` and `custodiet-selftest-advanced-results.json` in `--out` (default: current directory) | A side: each count the explainer states recomputed by the re-check scripts; B side: planted faults in overlay copies (Lean data, re-check code, kernel modules, the paper, gates under G0); checkout hashed before and after. Results are per run, written outside the checkout; no committed record. | 2c `lint` (phase 3, the number comparison), section 4 measurement (task set) |
| 17 | Basic self-test results and doc numbers | `python/custodes_cert/selftest.py` (`custodiet-selftest-results.json`), `tools/doc_stats.py` | Counts the documents state, read from the last results file; stale numbers are refused. | 2c `lint` (phase 3) |
| 18 | Run reports | `python/custodes_cert/runner.py` writes `report.json` (schema `custodes.runreport/1`, signed once keys exist) and per-step results under the report directory | Per-step verdicts of a battery. G3's step result keeps only G3's printed lines. | 3b seed (the run record the seed would need) |

## 2. What does not exist yet, and what follows for the Library

1. **No G3 run record names a closure hash.** `check_export` reads the export, notes the closure size and both
   kernels' acceptance in plain text, then deletes the export (`exp.unlink()`). No hash of the exported
   closure is computed or kept, and no committed or cached record pairs a closure hash with both kernels'
   PASS. Consequence for item 4 of the brief: every constant of the seed is labelled `indexed`, and none
   `kernel+replay`, until G3 (or the Library's own replay) writes such a record. The seed code accepts a record
   of the form described in section 3 below and is tested on a planted one; it never infers `kernel+replay`
   from Mathlib's or Physlib's reputation.
2. **No declaration index of the built environment.** The audit metaprogram covers only the target's own
   modules; the Library adds a `lean --run` metaprogram over the whole imported environment (Custodes,
   Mathlib, and Physlib through `physcheck`).
3. **No structured re-check errors.** The Rust re-check returns one message string; the Python re-checks print
   counts. The Library returns the message as data and does not invent row indices it was not given.
4. **No JSON paths in validation errors.** The Library computes them itself (envelope keys, then each data key,
   then the first non-canonical leaf), reusing `schema.dec_q` and the spec decoders for the verdict.
5. **No sandbox.** `check` runs `run.run_cert` directly and says so: `sandbox: "none (v0.1.8 step 6 pending)"`.
6. **Physlib is built only in `~/custodes-local/custodes/physcheck`** (branch `release-0.1.6`), not in this
   worktree or in `~/custodes-v018`. The index reads it there, read-only, and records that path.

## 3. The G3 run record the seed accepts (proposed format)

A JSON object, file name free, under `$CUSTODES_ALEXANDRIA/g3_runs/`:
`{"schema": "custodes.g3run/1", "unit": ..., "closure_sha256": ..., "commit": ..., "leanchecker": "PASS",
"nanoda": "PASS", "decls": [...]}`. A constant is labelled `kernel+replay` only when it appears in `decls` of a
record whose `closure_sha256` equals the sha256 of an export of that closure produced now and whose two kernel
fields are both `PASS`. Producing such records from G3 itself needs a change to `gates/g3_replay.py` (not frozen,
but owned by the release gates); it is listed as a request, not made here.

## 4. Plan rows: coverage after phase 1 and the 3b seed

| Plan row | Phase | Built from | State after this work |
| --- | --- | --- | --- |
| 2a `search` | 1 | registry, corpus sidecars, `SPECS` | built |
| 2a `get` | 1 | registry; live G4 freshness when a built project is present | built (stale fingerprint reported) |
| 2a `cite`, `decls` | 3 | resolver, G3 export | not in scope |
| 2b `specs`, `schema` | 1 | `SPECS`, decoders, bundled certificates, `selftest.variants` | built |
| 2b `validate` | 1 | `schema.py`, decoders | built, JSON paths |
| 2b `recheck` | 1 | Rust `ExactRecheck` via `custodiet`; F1/F2 Python re-checks | built, trust `recheck` |
| 2b `check` | 1 | `run.run_cert` | built, trust `kernel`, no sandbox |
| 2b `produce` | 3 | `PRODUCERS` | not in scope |
| 2c `lint`, `propose` | 3 | G4, `doc_stats.py` | not in scope |
| 2d index | 3b | new metaprogram | built (`indexed`) |
| 2d certify on first use | 3b | G3 machinery | format and reuse key built; the replay call itself is the next step |
| 2d reuse, planted faults | 3b | new | built as contract tests and G0 cases |
| 3 planted faults (phase 1 and 3b rows) | 1, 3b | new gate `gates/alexandria_check.py` | built |
