# Plan: the remaining tools, one step registry, a Tk runner and a CI mode (rev. 2, for 2026-12-15)

Rev. 2 folds in an independent audit of rev. 1. Its main claims were checked on this machine before adopting:
16 of 22 `check_*.py` scripts have no `__main__` guard (importing them runs them); pytest is not installed and
there is no pytest suite; there is no `rust-toolchain.toml`; the Rust `gate` command runs bare `python3`
(`rust/custodes-cli/src/main.rs:184`), not the 3.14t venv.

## 0. Decisions already made (Sam, 2026-12-14)

- GUI: a desktop window in Tk; Tk is a required dependency (Ubuntu package `python3.14-tk-nogil`, one sudo
  command, which also moves the 3.14t interpreter from 3.14.4 to 3.14.11; pins re-verified afterwards).
- SageMath: an automated workaround (micromamba, no sudo).
- Type errors and surviving mutants: fix everything before those steps can pass. No baselines.
- Type checking: **strict mode by default** for mypy and Pyright, with a toggle in the GUI menu (section 3).
  "Fix everything first" is measured in strict mode.
- Every tool on the list is incorporated. Where a tool has little to check in this codebase today, the plan
  says so and gives it the most meaningful job available (section 2), rather than a vacuous one.

## 1. Foundations (must come first; everything else depends on them)

1. **One step registry**, `steps.toml`: id, group, plain-English description, command, needs (tools), est.
   time, fixture directory. It replaces the four lists that exist now (`run_gates.py:14`, `gates/gates.toml`,
   the Rust map at `main.rs:168`, the self-test's list). The GUI, CI mode, the Rust CLI and G0 all read it.
2. **The Rust CLI runs the venv's Python**, not bare `python3` (same lookup `custodiet selftest` already uses).
3. **`__main__` guards** on the 16 scripts and a pytest wrapper per script, with the rule that every
   `PASS=` count stays byte-identical (G6 pins them). pytest is pinned into the venv.
4. **`rust-toolchain.toml`** pinning the Rust version, so a new Rust release cannot break `-D warnings`.

## 2. The tools, re-scoped by the audit

| tool | job | B fault it must catch | notes |
|---|---|---|---|
| mypy | strict type check of `python/`, `gates/`, `tools/` | a planted type error | ~80% of 574 functions are unannotated today: annotating is the bulk of "fix everything" (estimate 1 to 2 weeks with Pyright) |
| Pyright | second, independent strict checker | the same planted error | runs out of process; brings its own Node.js |
| Beartype | runtime type checks in the test suite (`beartype.claw`), never in the shipped package (`dependencies = []` stays) | a call with a wrong type raises | only as strong as the annotations; comes after the typing work |
| jaxtyping | shape annotations; the code uses lists, `Fraction` and flint matrices, not numpy, so its arrays role applies only to `check_marginal` and `check_posters` | a wrong-shaped array is refused | **decision**: keep for those two, or add a small shape checker for `fmpq_mat` and lists |
| Z3 | a third decision procedure for the certificate families it can decide: `unique_solve` (linear), `posdef` (small n, nonlinear real), Farkas and LP infeasibility | a corrupted **claim** (not witness): Z3 must disagree | inverse and det are plain arithmetic in Z3 and add nothing; nullity is awkward in SMT |
| Arb (python-flint) | rigorous enclosures where the stack reports floats: the LP cross-check in `check_marginal` and the HiGHS interval in `check_mediation_example` | a perturbed float bound falls outside its enclosure | the sharp interval [1.175, 3.350] itself is made exact by a rational LP with a dual certificate (the pattern `check_marginal` already uses); Arb covers the remaining float paths |
| Pint | units on the mediation example's inputs (hours, score points) and on any physical constant that enters | a unit mismatch raises | the only unit-bearing code today is that one synthetic example: **decision** whether to keep it that narrow |
| CrossHair | symbolic search for counterexamples against contracts written for the pure checker helpers (truncated subtraction, consistency, envelopes, `add`/`sub` on [0, inf]) | a planted off-by-one gets a counterexample | contracts must be written first; weak on `Fraction` mixed with `inf`, so concrete fallbacks are expected |
| Mutmut | mutation testing of `custodes_cert` and `gates/` (deterministic code) | a deleted assertion lowers the score | not the randomized scripts: tens of CPU-hours and meaningless survivors (`range(300)` to `301`); needs pytest; forks, so run out of the main process |
| Clippy | `cargo clippy -D warnings` on `rust/` | a lint from the default set, verified to fire (`redundant_clone` is nursery and may not) | `rustup component add clippy` |
| SageMath | independent `homology()` on the simplicial families (Smith, RP2, HP2, CP2) | a corrupted complex gives a different answer | micromamba pinned by version and sha256; environment from an explicit lockfile; called as `sage -python` with data passed as JSON, PYTHONPATH and PYTHONHOME scrubbed; never imported |
| Cadabra2 | unchanged; becomes a registry step | a wrong Wilson loop | |

Free-threading: every new import is followed by a `sys._is_gil_enabled()` check; tools that would re-enable
the GIL (CrossHair's tracer, mypyc builds of mypy) run out of process. Z3 contexts are not shared across threads.

## 2b. Scope certificates: proof that each tool was used in scope

Every tool step writes a run certificate, `custodes.toolcert/1`, next to its report. It records what the tool
was actually pointed at, so a run cannot quietly check less than it claims, check the wrong thing, or reach
into places it must stay out of.

Contents (canonical JSON, sha256 over the whole, like `custodes.cert/1`):
- `step`, `tool`, `version` (as reported by the tool), `pin` (from the registry), `interpreter` and whether the
  GIL was off;
- `command` (exact argv) and `config` (the tool's config file, hashed);
- `scope_declared`: copied from `steps.toml` (paths, globs, certificate families, exclusions);
- `scope_actual`: what the tool really processed, taken from its own output, never from the declaration:
  files with sha256 (mypy, Pyright, Clippy, Mutmut, CrossHair), certificate ids and families (Z3, SageMath,
  Arb), functions or mutants counted (Beartype, Mutmut), units checked (Pint);
- `coverage`: the numbers that make "in scope" checkable (files checked of files in scope; mutants run of
  mutants generated; families decided of families listed);
- `result`: PASS/FAIL counts and exit code.

A new gate, **G8 scope**, validates every run certificate before a run counts:
1. `scope_actual` equals `scope_declared` exactly: no file or family missing (narrowed scope), none extra
   (scope creep);
2. the out-of-scope rules hold: Beartype never in the shipped package; Mutmut never on the randomized
   scripts; Sage and CrossHair never imported into the 3.14t process; Z3 only on `unique_solve`, `posdef`,
   Farkas; jaxtyping and Pint only where the registry allows;
3. `version` equals `pin`; the interpreter is 3.14t with the GIL off (or the declared separate interpreter for
   Sage and Cadabra);
4. every file hash matches the current tree, so a certificate from an older checkout is refused as stale;
5. the certificate's own sha256 is correct.

G8 is supervised by G0 like every gate, with planted-fault fixtures: a certificate with one file dropped from
`scope_actual`, one with an extra file, a version that does not match its pin, a stale file hash, Z3 run on
an `inverse` certificate, Mutmut on `check_kan_bounds.py`, Beartype found in the wheel, a tampered sha256.
Each must be refused with its named reason. The advanced self-test and the GUI's report show, per tool,
declared scope, actual scope and coverage.

### Manual overrides for edge cases

A G8 violation can be overridden by hand, for the cases the rules did not foresee (a generated file a tool
cannot parse, a vendored module outside the type checker's reach, a family Z3 times out on). Overrides live in
`overrides.toml`, one entry per violation:

- `step` and `rule` (which G8 check), and `item`: the exact file, family or mutant it covers, never a wildcard;
- `reason`: optional, plain English; when left blank the entry records `no reason given`;
- `by` and `date`; `expires`: required, at most 90 days ahead;
- `bound_to`: the sha256 of the item at the time of the override, so a later change to that file is not
  covered automatically and the violation returns.

Rules:
- An overridden violation is reported as **WAIVED**, never as PASS. Every report, the GUI and the advanced
  self-test list each waiver with its reason and expiry at the top, next to the bottom line.
- Some checks cannot be overridden, because overriding them would turn the gate off rather than handle an
  edge case: the certificate's own sha256, file-hash staleness, the interpreter being 3.14t with the GIL off
  (except the declared separate interpreters), and anything outside G8 (kernel checks, the other gates).
- CI mode: `--no-waivers` makes any waived violation a failure (for release builds); the default accepts
  them and exits 0 with the waivers listed. The run certificate records which waivers were applied.
- The GUI shows a violation with an "Override" button: a dialog with an optional reason box and the expiry, which
  writes the entry. Overrides without a reason are marked "no reason given" in every report.

G0 fixtures for the override mechanism: an expired override, one bound to an old hash,
one naming a wildcard, one for a check that cannot be overridden, all refused; a valid one with a reason and one
without, both accepted and reported as WAIVED (the second marked "no reason given").

### Override log and hook

Every override event is logged, and the user can attach their own commands to the same events.

- **Built-in log, always on:** `.custodiet/overrides.log.jsonl`, append-only. One line per event: `created`,
  `applied` (each run that used it), `expired`, `removed`. Each line carries the time, step, rule, item, reason
  (or `no reason given`), who, expiry, the run id, and the sha256 of the previous line, so the log is a hash
  chain: an edited or deleted line breaks the chain and is detected.
- **User hook:** in `custodiet.toml`,
  ```toml
  [hooks]
  on_override = ["python tools/notify_override.py"]   # any commands; each gets the event as JSON on stdin
  hook_required = false                               # true: a failing hook fails the run (fail closed)
  hook_timeout_s = 30
  ```
  Examples it allows: post to a chat channel, open a ticket, commit the log, email a reviewer. A sample hook
  script ships in `tools/` and only appends to a second file, so it is safe to try.
- **G8 checks the log:** the hash chain is unbroken; every entry in `overrides.toml` has a `created` line; every
  waiver applied in this run has an `applied` line. A missing or broken log is a violation that cannot be
  overridden.
- **G0 fixtures:** an edited log line (chain broken), a deleted line, an override with no `created` entry, a
  failing hook with `hook_required = true` (run fails) and with `false` (run passes, the failure is reported).
- The GUI's report view has an "Override history" tab that reads the log.

## 3. The runner

- `custodiet gui` (Rust binary shells out to `python -m custodes_cert.gui`): a checkbox per registry step,
  grouped (Proof checks, Re-checks, Independent systems, Code quality, Self-tests), Select all, estimated total
  time, Run, live per-step status, the report at the end, "Save as CI config". A menu, Options, holds the
  toggle "Strict type checking (mypy, Pyright)", on by default; turning it off runs both in their default modes
  for that run only. The setting is saved in the CI config as `strict_types = true|false` (default true), and
  every report and the type checkers' scope certificates state which mode ran. A run in default mode can pass,
  but its report says plainly that it is weaker than the release standard; `--no-waivers` release runs require
  strict. Steps run as subprocesses; the
  Tk thread only reads a queue through `after()`, never touched by workers. Missing tools: greyed out with
  the reason and the setup command.
- `custodiet run --ci [--config custodiet.toml]`: never imports tkinter. Config schema: `version`, `steps`
  (ids, or `all`), `jobs`, `timeout_s`, `report_dir`. Unknown ids are an error (exit 2). Exit codes as in the
  self-tests: 0 all passed, 1 a step failed, 2 setup error, 3 passed but something skipped; SKIP never counts
  as PASS. A selection without G0 is allowed but the report says the gates themselves were not tested.
  Reports: markdown and JSON with a stated schema, in `report_dir`.
- `ci/verify.yml` (stale: Python 3.13, a `canonicalization/` path) is replaced by a workflow that runs
  `bash tools/setup_env.sh` and `custodiet run --ci`.

## 4. Order for tomorrow

1. Foundations (section 1), checking that every `PASS=` count is unchanged.
2. The run-certificate format and G8 (section 2b) with its fixtures, so every tool after this lands
   with its scope certificate from the start.
3. Clippy, Z3, SageMath, Arb (independent, can go in parallel; each lands with its fixture and scope
   certificate).
4. The registry-driven runner and CI mode; then the Tk GUI on top.
5. mypy and Pyright, the typing work across the codebase; then Beartype, CrossHair and Mutmut (they depend on
   the annotations and the pytest wrappers).
6. Advanced self-test and docs updated; a full run; the paper and the A/B report regenerated.

## 5. Open decisions for Sam

- jaxtyping: arrays only (two scripts), or also a shape checker for flint matrices and lists.
- Pint: the mediation example only, or also a unit layer for constants elsewhere in the repository.
