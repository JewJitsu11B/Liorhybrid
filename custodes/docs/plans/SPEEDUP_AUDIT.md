# Speedup audit of the verification battery

Status: read-only investigation, 2026-12-16. Nothing was run except cheap reads (cat, grep, ls, JSON reports).
All paths are relative to `~/custodes-local/custodes` unless stated. Timings come from `/tmp/battery_f2/report.json`
(full battery, jobs 12, all 23 steps), `/tmp/battery_f2b/report.json` (7 steps, the hang) and
`custodiet-selftest-advanced-results.json` plus `custodiet-selftest-advanced-report.md` (the self-test run inside
battery_f2).

## 0. Where the wall time goes

Full battery battery_f2: 06:06:29 to 07:43:45 UTC = 5836 s. The runner runs G0 alone, then every other
non-exclusive step at once (up to `jobs`), then each exclusive step alone, then G8
(`python/custodes_cert/runner.py:797-807`). So the wall time is:

| phase | wall | what bounds it |
|---|---|---|
| wave 1: G0 | 50 s | G0 |
| wave 2: 19 steps in parallel | 2669 s | G3 (2669 s). Next longest: crosshair 674, mutmut 367, beartype 141, pytest_scripts 137, selftest 99, G5 73 |
| wave 3: selftest_advanced (exclusive) | 3114 s | its custodes gate lane: run_gates on custodes 2823 s (G3 inside it: 2673.5 s) plus physcheck 86 s |
| G8 | 1 s | |

Two facts dominate everything else:

1. **G3 on the custodes target runs twice per battery**, once as step g3 (2669 s) and once inside the advanced
   self-test (2673.5 s). Together that is 92 percent of the wall time.
2. Everything in wave 2 other than G3 is hidden under G3. Shaving pytest, beartype or mutmut saves CPU, not wall
   time, until G3 shrinks. The exception is a hang: three steps timing out at 3600 s stretch wave 2 by about 930 s.

## 1. Work done more than once per battery

| repeated work | where it runs | evidence | cost per extra copy |
|---|---|---|---|
| G3 replay of the custodes library and all 11 certificates (lake build, lean4export, leanchecker, nanoda) | step g3; self-test lane custodes via run_gates | `steps.toml:78`; `tools/selftest_advanced.py:574-579` calls `run_gates.py targets/custodes.toml`; `run_gates.py:81-88` runs G1..G7 on it | 2673 s |
| G1, G2, G4, G5, G6, G7 on custodes | steps g1..g7; self-test run_gates | same as above; self-test report table: G5 32.8 s, G6 17.7 s, G4 3.6 s | about 55 s |
| G0 (gates on their fixtures) | step g0; once per run_gates call in the self-test (custodes, physcheck, liorhybrid lanes) | `run_gates.py:80` runs `g0_meta.py` unconditionally; `selftest_advanced.py:575` calls run_gates once per target | about 35 s each, 3 extra copies |
| All gates on physcheck | twice inside the self-test: run_gates custodes follows the delegate to physcheck, then the lane runs physcheck again | `run_gates.py:42-54` (`with_delegates`), `targets/custodes.toml` `delegate = [{ prefix = "PhysCheck.", target = "physcheck.toml" }]`, `selftest_advanced.py:98` lane `("custodes", "physcheck")`; report shows G3 on physcheck inside the custodes run (53.7 s) | 86 s, on the critical lane |
| The whole pytest suite `tests/` | pytest_scripts; beartype (again under the claw, then `test_beartype_claw.py` with the claw off); mutmut (the staged subset, as its clean baseline and then per mutant) | `steps.toml:188`, `tools/beartype_step.py:265,271`, `tools/mutmut_run.sh:50` | 137 s and 141 s |
| Every `python/check_*.py` script | G6; pytest test_scripts (run and import); beartype (same tests again); self-test side A; self-test run_gates G6 | `gates/g6_python.py`, `tests/test_scripts.py:65`, `selftest_advanced.py:558-562` | small: the slowest script is 3.6 s, all 25 together about 30 s CPU |
| Certificates in `python/examples` through a Lean kernel | G3 (emit, compile, export, replay), G5 (kernel runner plus every value and structural mutation, `gates/g5_certs.py:222-239`), selftest step (1489 certificates through every layer of the Rust CLI) | as cited | deliberate: these are independent layers. Not a target for merging, see section 3 |
| mutmut mutants of gates.g8_scope | the real stage, then a second fresh stage with one assertion deleted that re-runs all 955 g8_scope mutants | `tools/mutmut_step.py:208-216` (`run_stage(FAULT_STAGE, jobs, True, [PLANT_GLOB], ...)`) | roughly 30 percent of the 367 s step |
| Unmutated control compile of each kernel-fault file | self-test side B, once per kernel mutant | `selftest_advanced.py:366` | part of 202 s kernel layer (hp2 alone 137.6 s) |

Inside G3 itself there is also redundancy: each of the 11 certificates is exported with its full closure and
replayed separately. The closures are 2390 to 22288 declarations each, 153206 in total, against 41065 for the
whole library (`/tmp/battery_f2/logs/g3.log`). Most of each closure is the same Mathlib and Custodes prefix.
Physcheck evidence suggests breadth is cheap (G3 on physcheck, a Physlib plus Mathlib closure, takes 53.7 s),
so the 2669 s is spent on a few heavy kernel reductions. G3 does not log per-unit time, so which unit holds them
is not known from the logs. Adding elapsed seconds to each `rep.note` in `check_export` (`gates/g3_replay.py:155`)
is the first, zero-risk step before choosing between the G3 options below.

## 2. What is already incremental, and what is cold on purpose

| step | state | evidence and reason |
|---|---|---|
| Lean library (`lake build`) | incremental (Lake traces). G3 and G2 call `lake build` every run and it is a no-op when nothing changed | `gates/g3_replay.py:209`, `gates/common.py:194` |
| G2 and G4 Lean audit | **already content-addressed cached** in `.work/audit-<target>-<digest>.json`; on a hit the audit and even `lake build` are skipped | `gates/common.py:167-206, 209-220, 247-248`. Self-test shows the effect: G2 0.5 s there vs 18.9 s in the battery |
| Mathlib | downloaded cache (`lake exe cache get`) | `tools/setup_env.sh:76` |
| mutmut | cold by default: `--fresh` deletes `STAGE/mutants` unless `--incremental` is passed; the planted-fault stage is always fresh | `tools/mutmut_step.py:26-27, 239`, `tools/mutmut_run.sh:44`. Stage is the fixed path `~/.cache/custodes-mutmut/stage` (`mutmut_run.sh:27`, `mutmut_step.py:54-55`); mutmut's own per-mutant results (`mutants/*.meta`) persist there but are deleted by `--fresh` |
| mypy | cold on purpose: `--no-incremental` and a cache dir in a fresh temporary directory | `tools/typecheck_step.py:131-132`. No comment states the reason; the docstring (`:7-13`) shows it: the scope evidence is the list of files mypy says it analysed in its own `-v` log, cross-checked against its count. A warm cache would let mypy skip files and break that evidence. Cost is 10 to 25 s; leave it cold |
| Pyright | no cache exists | `typecheck_step.py:160-179` |
| Clippy | cold on purpose: private `CARGO_TARGET_DIR` in a new temp dir | `rust/fixtures/clippy_step.sh:33-34`: "A private target dir so every crate is checked now and its dep-info is from this run." (A warm target dir lets cargo skip clippy on cached crates.) 7 s; leave it |
| pytest | cache provider disabled | `pyproject.toml:50` `addopts = "-p no:cacheprovider"` |
| G3 replay | always fresh: new temp dir, new processes, `leanchecker --from-export` into an empty environment | `gates/g3_replay.py:131-132, 202` |
| G0, planted faults everywhere | always cold | by design |

**A soundness problem in the existing audit cache** (`gates/common.py:167-206`), worth fixing before adding more
caches on the same pattern:

- The key covers the library `.lean` files, `lake-manifest.json`, `lakefile.toml`, the text of `lean-toolchain`
  and `audit_body.lean`. It omits the Lean binary actually resolved by elan, the compiled `.olean` files of the
  dependencies, `common.py`'s own parser, environment such as `LEAN_PATH`, and it is truncated to 96 bits.
- It lives in `.work/` inside the checkout, unsigned. Anyone who can write the checkout can compute the digest
  (the inputs are public) and drop a forged `audit-custodes-<digest>.json` with only the three standard axioms.
  G2 and G4 would then pass without running Lean, and without `lake build`. No G0 fixture covers this.

## 3. Content-addressed caches that stay sound

General rule for every cache below:

- **Key** = SHA-256 (full 256 bits) over a canonical, sorted list of `(name, sha256)` pairs of every input that can
  change the verdict: the bytes the checker actually reads, the resolved binaries of every tool (by file hash,
  not version string, since nanoda has no `--version`), the checker's own code (the gate script, `gates/common.py`,
  drivers under `gates/replay/`), the step's config section (target TOML section, steps.toml entry), relevant
  environment variables, and the cache format version.
- **Value** = the verdict plus the gate's full printed output, stored as a receipt that names the key and every
  input hash.
- A hit is reported as **REUSED (receipt id, original run id, date)**, a status distinct from PASS, as WAIVED is
  today. A reader can always see which verdicts were recomputed in this run.
- Release runs (`--no-waivers`) run fully cold, or accept only receipts signed by the release key (section 3.5).
  Superseded 19 December 2026 (A30 as amended, `docs/plans/V0.1.8_PLAN.md`): a release is warm by default and
  reuses only verified signed receipts and ledger entries; `--release --cold` is the cold release (v0.2).
- Failing verdicts are never cached (as `common.py:247` already does for the audit).

### 3.1 G3: cache the replay keyed on the export bytes (recommended)

The kernel replay verdict is a pure function of: the export file bytes, the roots and skipped-roots files, the
`leanchecker` binary, the `nanoda_bin` binary, the nanoda JSON config (`g3_replay.py:139-142`),
`ALLOWED_AXIOMS` and `scan_export` (`common.py:41`, `g3_replay.py:69-98`), and `g3_replay.py` itself.

Design: keep running `lake build` and the export (cheap compared with the replay), hash the export after any
`[replay.tamper]` rewrite (`g3_replay.py:107-112`), then look up `H(export, roots, skipped, leanchecker, nanoda_bin,
nanoda config, g3_replay.py, common.py)`. On a miss, replay exactly as today, in fresh processes. On a hit, reuse
the receipt of the earlier fresh replay of the identical bytes.

Why this is sound: the key is the exact byte string both kernels read, plus the kernels themselves. Nothing upstream
(Lean sources, Mathlib, Lake, the exporter) needs to be reasoned about, because any upstream change that matters
changes the export bytes. An exporter bug is not made worse by caching (item 1 of the v0.1.8 plan addresses it
separately). If lean4export output is not byte-deterministic the cache simply never hits; check that by hashing two
exports of the same tree once.

Effect: the self-test's copy of G3 on custodes becomes a hit in every battery (same tree, same export), and the
battery's own G3 becomes a hit whenever no Lean file, certificate, or tool changed since the last battery. Same for
liorhybrid (2082 s lane) and physcheck. Per-certificate units hit or miss independently.

A finer variant (skip the export too, key on Lake's per-module trace hashes and the olean hashes) trusts Lake's
trace bookkeeping; not recommended until the coarse cache is in place and measured.

### 3.2 Self-test reuses the battery's gate verdicts on custodes

Within one battery, the self-test's run_gates on custodes repeats g1..g7 on an identical tree. Rather than the
self-test calling `run_gates.py` on custodes, it can consume the battery's g1..g7 results of the same run (same
`run_id`), after checking that the checkout tree hash it records at start equals the tree hash the gates ran on.
`selftest_advanced.py` already snapshots the tree (`:554, :639-644`). With 3.1 in place this is almost free anyway:
run_gates on custodes would cost about 236 s (everything but G3). 3.2 additionally drops the repeated G0, G5, G6.
Keep the self-test's own side B (planted faults) entirely cold.

### 3.3 mutmut

What is unsound today: `tools/mutmut_run.sh:16` says "test-only changes are incremental". They are not, for a
cache of kill results: deleting a test assertion turns a killed mutant into a survivor (that is exactly this step's
own planted fault, `mutmut_step.py:62-65`). Reusing "killed" after a test change can hide a real survivor. The step
defaults to fresh, so this only bites if someone passes `--incremental`; the comment should be corrected.

Sound cache, coarse: key = hash of the whole staged tree (`custodes_cert/`, `gates/`, the staged `tests/`,
`pyproject.toml [tool.mutmut]`, `steps.toml`, `tools/beartype_step.py` that conftest loads) plus mutmut, Python,
pytest, coverage and libcst versions plus `tools/mutmut_equivalent.toml`. On a hit, reuse the full result table.
This hits on every battery where only Lean, docs or Rust changed.

Sound cache, per module ("mutmut only on changed modules"): a module's mutant results can be reused only if that
module's source is unchanged AND every test file is unchanged AND every other staged module that the tests or the
module import is unchanged. Because all staged tests import the package, in practice any change to `tests/` or to
a shared module (schema.py is imported by most) invalidates everything. Per-function keys using mutmut's coverage
map (which tests reach which function) would be finer, but the map comes from a full baseline run, so the saving is
smaller than it looks. Recommended: the coarse key first.

Planted fault: keep it cold, but shrink it. It only needs to show that one mutant killed in the real run survives
once the assertion is deleted. Running only the g8_scope mutants that the edited test killed in the real run (or
one pinned mutant name known to be killed only by that assertion, with a check that the name still exists) proves
the same thing and avoids re-running all 955.

### 3.4 Other candidates

- CrossHair (674 s, the next critical path once G3 is cached): key = hashes of `python/check_kan_bounds.py`,
  `python/check_verdicts.py`, `tools/crosshair_step.py`, `tools/crosshair.toml`, crosshair-tool, z3-solver and
  Python build. CrossHair is search, so a reused "not refuted" is exactly as strong as when it was produced. Keep the
  8 planted faults cold.
- Self-test kernel-fault controls (`selftest_advanced.py:366`): the unmutated control compile can be cached on
  (file bytes, toolchain binary hash, olean hashes of its imports). The mutant compile stays cold.
- G5, selftest step, Z3, Sage, Arb, Cadabra: short (2 to 99 s) and hidden under G3. Not worth a trust argument now.

### 3.5 What must stay cold, and why

- **G0 and every gate fixture**: G0 is the test of the gates; a cached G0 tests nothing. Run G0 with the cache
  disabled so the gates' real code paths run on the fixtures (otherwise a poisoned store could make a fixture pass).
- **Every planted fault** (self-test side B, clippy, beartype claw-off, mutmut, crosshair, G0 sabotages): a planted
  fault shows the checker can fail now, in this environment. It is also the canary for anything the cache key
  forgot. Caching it would remove the one signal that detects a bad key.
- **G3's replay on a miss**: always fresh processes and an empty environment, as now. The cache only ever reuses
  the verdict of such a fresh replay of the identical bytes; it never shares a warm kernel environment.
- **Release runs**: cold, or receipts signed by the release key only. Superseded 19 December 2026 (A30 as
  amended): warm by default through verified signed receipts and ledger entries; `--release --cold` for v0.2.

### 3.6 v0.1.8 signed run certificates as cache receipts

`docs/plans/V0.1.8_PLAN.md` item 3 signs every run certificate and verdict and checks the signature on read, with
the faults "a re-signed certificate with a changed verdict" and "a receipt replayed against another tree". A cache
receipt is the same object with one extra field: the cache key. If each signed verdict records the full input-hash
list from 3 (tree or export hash, tool binary hashes, checker code hashes, config hash), a later run can accept it
as a hit by recomputing the key and verifying the signature. G8 already refuses tool certificates whose file hashes
do not match the current tree (`docs/plans/TOOLS_AND_RUNNER_PLAN.md:75`), which is the same check. Two
conditions: the signing key must not be readable by the producer of the material being checked, and the receipt
must name the run that produced it so REUSED rows are traceable.

### 3.7 Cache-poisoning attacks G0 or the attack catalogue must cover

1. Forged receipt: a PASS entry written for the current key without a run (today possible for the `.work` audit
   cache). Expect: unsigned or wrongly signed receipt refused.
2. Key omission: change an input the key forgot (swap `leanchecker` or `nanoda_bin` for a binary that always
   accepts, a PATH or elan override, `LEAN_PATH`, a different `ExportModules.lean`). Expect: cache miss, then the
   fresh replay catches it. One fixture per class of input.
3. Cross-tree and cross-target replay of a valid receipt (already listed in v0.1.8). Expect: tree or export hash
   mismatch.
4. Tamper path: a fixture with `[replay.tamper]` whose untampered export has a PASS receipt. Expect: miss, because
   the hash is taken after tampering.
5. Downgrade: a receipt produced by an older, buggy gate or checker. Expect: miss, because checker code hashes are in
   the key; plus a revocation list for receipts of withdrawn versions.
6. Time of check versus use: the export file changed between hashing and replay. Expect: hash the private temp copy
   the kernels read, never a path in the checkout.
7. Reporting: a REUSED verdict shown as PASS. Expect: report, GUI and G8 keep REUSED distinct, as WAIVED.
8. Truncated keys: `common.py:174` keeps 96 bits; use the full digest.

## 4. Cheap wins with no trust argument

1. **The hang (battery_f2b).** pytest_scripts, beartype and mutmut all hit 3600 s. Evidence that all three hang on
   the first Tk test:
   - `/tmp/battery_f2b/logs/pytest_scripts.log` shows exactly 13 dots. Collection order is test_beartype_claw (8
     tests), test_cadabra_step (3), test_crosshair_step (2) = 13; the next file is `tests/test_gui.py`. In the good
     run (`/tmp/battery_f2/logs/pytest_scripts.log`) the one `s` at position 28 is test_gui's screenshot test
     (`test_gui.py:582`), consistent with test_gui occupying positions 14 to 28.
   - test_gui drives "the real Tk window on the real display (WSLg or Xvfb)" (`test_gui.py:1-2`). The fixture only
     skips on `TclError` (`:223-228`); a display that accepts a connection and then never answers blocks `tk.Tk()`
     or `master.update()` forever (`:236-244` checks its deadline only between `update()` calls).
   - beartype runs the same suite (`beartype_step.py:265`) with no subprocess timeout (`:245`); mutmut stages
     test_gui (`mutmut_run.sh:50`) and its first action is a clean run of the staged suite. The mutmut stage's
     `time.txt` is empty with mtime 01:45, the start of that wave: mutmut never finished.
   - No `pytest-timeout` and no `pytest-xdist` in the venv (only `pytest` matched).
   The other session should confirm. Fixes: probe the display in a subprocess with a 20 s timeout before `tk.Tk()`
   and skip or fail with the reason; add `faulthandler_timeout = 300` to `[tool.pytest.ini_options]` (built into
   pytest, no new pin) so a hang dumps every thread's stack into the log; give `beartype_step.run_pytest` and
   `mutmut_step.run_stage` timeouts below the runner's; give the three suite steps `timeout_s = 900` in
   steps.toml instead of the 3600 default.
2. **Do not run the same failing suite three times.** Add an optional `after = ["pytest_scripts"]` to steps.toml
   so beartype and mutmut start only once pytest_scripts has finished, and are SKIP (with the reason) if it failed or
   timed out. Same verdicts when green; one lost slot instead of three when not.
3. **Move the self-test's liorhybrid gate lane into wave 2.** It is independent of the battery's custodes gates and
   2082 s long. Run it as its own step (run_gates on liorhybrid) beside G3, and let the self-test read its result
   (`--skip-gates` exists, `selftest_advanced.py:524`). Note the self-test defaults to 24 jobs
   (`:522`); this machine is limited to 12 threads, so cap it at 12.
4. **Drop the duplicate physcheck and G0 runs inside the self-test.** Lane `("custodes", "physcheck")` re-runs
   physcheck after run_gates custodes already followed the delegate; drop `physcheck` from the lane. Pass a
   `--skip-g0` to run_gates from the self-test when the battery's G0 passed in the same run.
5. **Parallelise G3 internally.** `leanchecker` and `nanoda_bin` read the same export and are independent
   (`g3_replay.py:132, 143`): run them at the same time. The library unit and the 11 certificate units
   (`:205-260`) are independent: run them in a pool of 3 or 4 (memory: closures of 10k to 22k declarations; keep the
   40G cgroup cap). Alternatively batch the certificates into one export with `clash_free_batches` (already used for
   standalone files, `:159-178`): one replay of the union closure instead of 11 overlapping ones. Same kernels, same
   fresh processes, same verdict per batch (on a REJECT, re-run per certificate to name the culprit).
6. **CrossHair jobs.** `tools/crosshair.toml:33` runs 2 processes, one per script. One process per function (12)
   with a pool of 6 would cut the 674 s. Check first whether `per_condition_timeout` is CPU or wall seconds (the toml
   says CPU, `:30`); if wall, contention could shorten the search, so keep the pool modest.
7. **Longest-first scheduling.** `_run_wave` submits steps in file order (`runner.py:755-756`). With the default
   `jobs = 4` (`runner.py:129`) G3 (est 2600 s) waits behind G1 and G2; sort each wave by `est_s` descending.
   No effect at jobs 12.
8. **Sharding the suite.** pytest-xdist is not installed; adding it means a new pinned dependency checked by G7.
   The suite takes 137 s and is hidden under G3, so it is not worth it until G3 is cached.

## 5. Ranked table

Times are per battery, from battery_f2 (5836 s). "Cold" = a battery after Lean or certificate changes; "warm" = a
battery where nothing the key covers changed.

| rank | change | time saved | soundness risk | effort |
|---|---|---|---|---|
| 1 | G3 replay cache keyed on export bytes and kernel binaries (3.1), so the self-test's G3 on custodes is a hit | cold: about 830 s (self-test drops from 3114 to about 2290, then bound by the liorhybrid lane); warm: about 4700 s (battery G3 and all self-test G3 lanes hit; battery about 1200 s, then bound by crosshair) | needs hash key; REUSED status; G0 fixtures 3.7 | medium |
| 2 | Move the self-test's liorhybrid gate lane into wave 2 (4.3), together with rank 1 | cold: a further 1840 s (battery about 3160 s, bound by G3 then about 440 s of self-test) | none (same runs, different slot), plus the self-test reading a result from the same run | small to medium |
| 3 | Fix the Tk hang and add suite timeouts and `faulthandler_timeout` (4.1) | 930 s wall and 3 x 3600 s of slots whenever the display is wedged; diagnosis for free | none | small |
| 4 | G3 internal parallelism or certificate batching (4.5) | cold: estimated 800 to 1300 s of the 2669 s; needs per-unit timings first | none (batching: verdict per batch, re-run on failure) | small (parallel) to medium (batching) |
| 5 | `after = ["pytest_scripts"]` for beartype and mutmut (4.2) | 2 x 3600 s of slots when the suite hangs; 0 when green | none | small |
| 6 | Self-test consumes the battery's own g0..g7 verdicts for custodes, drops the second physcheck and extra G0 runs (3.2, 4.4) | about 120 s on the critical lane after rank 1; about 2900 s if done without rank 1 | needs tree-hash check (same run_id) | small |
| 7 | CrossHair one process per function, pool 6 (4.6) | about 400 s of CPU; wall only once ranks 1 and 2 land (it becomes the wave-2 bound when warm) | none, if the timeout is CPU seconds | small |
| 8 | mutmut: coarse whole-stage cache, and shrink the planted stage to the relevant mutants (3.3) | warm: 367 s CPU; cold: about 110 s CPU | cache needs hash key; planted shrink none | small to medium |
| 9 | Harden the existing `.work` audit cache: full key (Lean binary, oleans, common.py), full 256-bit digest, outside the checkout, signed (2) | none (a security fix) | fixes an existing poisoning hole | small |
| 10 | Cache self-test kernel-fault control compiles (3.4) | about 70 to 100 s | needs hash key; mutant compile stays cold | small |
| 11 | Longest-first scheduling in `_run_wave` (4.7) | 0 at jobs 12; up to a few hundred s at the default jobs 4 | none | trivial |
| 12 | Correct the comment at `tools/mutmut_run.sh:16` (test-only changes are not safely incremental) | 0 | removes a trap | trivial |

Order of work suggested: 3 (stops the bleeding), add per-unit timing to G3, then 2 and 4 (no trust change),
then 1 with the receipt format designed to become the v0.1.8 signed certificate, with the G0 cache-poisoning
fixtures of 3.7 landing in the same change.
