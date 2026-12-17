# All systems green: execution plan (2026-12-15)

Goal: every tool in the audit table reads "Integrated", each with a check that runs, a planted fault it
must catch, and a scope certificate. The design is docs/plans/TOOLS_AND_RUNNER_PLAN.md rev. 2; this file
is how it gets built.

## YOU: steps only you can run (everything else is automated)

These need sudo or your accounts, so no agent can do them. Each says what it unblocks. Run them in an
Ubuntu (WSL) terminal.

| # | when | command | why only you | unblocks |
|---|---|---|---|---|
| M1 | DONE 2026-12-15 (3.14.11, Tk 8.6, GIL off, CrossHair built) | `sudo apt-get install -y python3.14-tk-nogil python3.14-dev` | sudo | Tk for the GUI (U8) and the C headers CrossHair compiles against (U12; `/usr/include/python3.14t/Python.h` is a dangling link into `python3.14-dev`). Moves 3.14t from 3.14.4 to 3.14.11 (5 interpreter packages, measured by a simulated install); afterwards tell me and I re-run `bash tools/setup_env.sh` to re-verify the pins |
| M2 | only if missing | `sudo apt-get install -y cadabra2 libgmpxx4ldbl` | sudo | Cadabra (already installed on this machine; listed for a fresh machine) |
| M3 | at the end | say "commit" (and "push" if wanted) | your approval | CI on GitHub (`ci/verify.yml`) only runs once pushed |
| M4 | optional, at the end | `maturin publish` with your PyPI token | your token | a PyPI release with the new tools |

Nothing else needs you: Clippy (`rustup component add clippy`), micromamba and SageMath, Node for Pyright,
and every pip package are user-level installs that the setup script and agents do themselves.

## Decisions I took (change them if you disagree)

- jaxtyping: arrays in `check_marginal` and `check_posters`, plus a small shape checker for flint matrices
  and nested lists, because arrays alone would give jaxtyping two scripts to check.
- Pint: the mediation example only (the only unit-bearing code); plus a registry rule so a new
  unit-bearing script must declare units. No invented unit layer elsewhere.

## How the work is split

One writer per file. Shared files (the frozen core) are edited only by the integrator (me); a unit that
needs one changed returns a request.

**Frozen core:** `gates/common.py`, `gates/gates.toml`, `targets/*.toml`, `tools/requirements-full.txt`,
`tools/setup_env.sh`, `pyproject.toml`, `python/custodes_cert/__init__.py`, `steps.toml` (new; schema
written by the integrator before wave 1), `docs/explainer/claims.toml`, `tools/selftest_advanced.py`.

**Wave 1 (parallel, disjoint files)**

| unit | owns | delivers | acceptance (must fail on its sabotage) |
|---|---|---|---|
| U1 foundations | `python/check_*.py` (16 unguarded), `tests/` | `__main__` guards, pytest wrapper per script | every `PASS=` count byte-identical to the baseline; a planted count change fails its test |
| U2 Rust | `rust/**` | `rust-toolchain.toml`; `gate` uses the venv Python; Clippy `-D warnings` clean | a planted default-set lint fails Clippy |
| U3 scope | `gates/g9_scope.py`, `gates/fixtures/g9/`, `python/custodes_cert/toolcert.py`, `overrides.py`, `tools/notify_override.py` | toolcert format, G9, overrides, hash-chained log, hook | all G8 fixtures of plan section 2b refused with the named reason; valid waivers show WAIVED |
| U4 Z3 | `tools/independent/z3_certs.py`, its fixtures | third decision procedure on unique_solve, posdef, Farkas | a corrupted claim: Z3 disagrees |
| U5 Arb | `tools/independent/arb_enclosures.py`, `tools/independent/mediation_exact.py` | enclosures of the float paths; exact rational interval with dual certificate | a perturbed float bound falls outside |
| U6 Sage | `tools/sage/`, `tools/independent/sage_homology.py` | micromamba + pinned lockfile; homology of Smith, RP2, HP2, CP2 via `sage -python` | a corrupted complex gives a different answer |

**Wave 2 (after wave 1 is integrated)**

| unit | owns | delivers | acceptance |
|---|---|---|---|
| U7 runner | `python/custodes_cert/runner.py`, `ci/verify.yml` | `custodiet run --ci`, config schema, exit codes 0/1/2/3 | unknown step id exits 2; a failing step exits 1; SKIP never PASS |
| U8 GUI | `python/custodes_cert/gui.py` | checkboxes, Select all, strict-types toggle, Override dialog, history tab | blocked on M1; driven headless under Xvfb |
| U9a-d typing | split by directory: `custodes_cert`, `check_*` (two halves), `gates/`+`tools/` | mypy and Pyright strict, zero errors | a planted type error fails both |
| U10 shapes and units | jaxtyping and Pint annotations in the scripts named above | per the decisions above | wrong shape and unit mismatch raise |

**Wave 3 (needs annotations and the pytest wrappers)**

| unit | owns | delivers | acceptance |
|---|---|---|---|
| U11 Beartype | `tests/conftest.py` | `beartype.claw` over the test run only | a wrong-type call raises; not in the wheel |
| U12 CrossHair | contracts in helper modules, `tools/crosshair.toml` | symbolic search on the pure helpers, out of process | a planted off-by-one gets a counterexample |
| U13 Mutmut | `[tool.mutmut]` request, `tools/mutmut_run.sh` | mutation testing of `custodes_cert` and `gates/` | a deleted assertion lowers the score; zero surviving mutants (fix-everything rule) |

**Integration (me, after each wave):** apply core requests, register each unit in `steps.toml` and
`gates.toml`, run G8 and the full self-tests, then the advanced self-test (24 threads), then regenerate
the paper section and the A/B report. **The paper update is rev. 11** (Sam, 2026-12-15): change BOTH places,
the header under the title (`rev. 11 draft ... supersedes rev. 10`) and the pinning note near the end, then
check the built PDF's first page says rev. 11 before sending it.
**Also in rev. 11: renumber the gates to G0..G8** (Sam, 2026-12-15). G8 (tests the other gates, runs
first) becomes **G0**; G9 (tools used in scope, never released) becomes **G8**; G1..G7 unchanged. No alias:
`G8` now means the scope gate (an old-style `custodiet gate G8 --gates ...` call fails loudly on the wrong
arguments, it cannot silently run the wrong check). One pass, after wave 3 (gates/ is being edited until
then), in this order so no step ever sees two gates with one name:
1. `g8_meta.py` -> `g0_meta.py`, `fixtures/g8` -> `fixtures/g0`; then `g9_scope.py` -> `g8_scope.py`,
   `fixtures/g9` -> `fixtures/g8`.
2. Every reference: gates.toml, steps.toml (g0 first in the list, `run_first` stays), gate labels and messages
   inside the gates (e.g. "GATE G8 PASS", "G9:" prefixes, G0's per-gate fixture lines), run_gates.py,
   runner.py and gui.py (G9 handling of toolcerts moves to G8), overrides.py and toolcert.py if they name
   G9, tests, selftest_advanced.py, claims.toml, README, ELI15, rust/README.md, docs/SELFTEST.md, the plans,
   and the paper's gate table and text.
3. Output notes once per run: "Gates renumbered in rev. 11: G8 is now G0; G9 is now G8."
4. Done only when: G0 passes its own fixtures and supervises G1..G8 with the same fixture counts as before
   (G8 = the 24 former G9 cases); a grep for `G9`/`g9` outside historical notes finds nothing; pytest green.

## Rules every agent gets

- 3.14t with the GIL off; check `sys._is_gil_enabled()` after every new import; Sage, CrossHair, Pyright
  run out of process.
- At most 12 threads (24 only for the advanced self-test); heavy jobs under
  `systemd-run --user --scope -p MemoryMax=40G`; record peak memory.
- `PASS=` counts never change. No baselines and no ignores: fix the code.
- Progress: one line per item in `.work/partition/progress.log`; silence over 10 minutes means stuck.
- No emojis, no em dashes in anything written.

## Size

Waves 1 and 3 are hours. Wave 2's strict typing is the long pole: about 80 percent of 574 functions have no
annotations (rev. 2 estimate 1 to 2 weeks for one agent; split four ways it should be days). The mappers'
measured error counts replace this estimate below once in.

## Mapper findings (maps in .work/partition/map_dependency.md and map_tools.md)

Measured, and the changes they forced:

- Strict baseline: mypy 2265 errors (python/ 2035, gates/ 83, tools/ 147), 96 percent missing annotations,
  about 65 real-defect kinds; Pyright strict 8802, mostly knock-on "unknown type". Default modes: 42 and 154.
- Every tool has a 3.14t-safe wheel and keeps the GIL off, except CrossHair: source-only (needs M1's
  headers), and its C tracer turns the GIL back on, so it runs only in its own process. Pin it exactly
  (`==0.0.118`) or pip falls back to a broken 2022 release.
- Clippy: rustc 1.96 flags one lint (`spec.rs:234`, fixed in 0.1.3), 1.100.1 flags none. U2 pins 1.100.1 in
  a `rust-toolchain.toml` at the package root (where maturin runs), with `components = ["clippy"]`.
- Farkas and LP are NOT certificate families: `custodes.cert/1` has exactly 10 (`specs.py:514`). Farkas
  witnesses exist only inside `Marginal.lean`. So U4's Farkas job is to decide the infeasibility CLAIM itself
  from the constraint data in `Marginal.lean`, which is stronger than re-checking a witness.
- New checkers must NOT be named `python/check_*.py`: G6 runs every such file and the advanced self-test
  requires each in `claims.toml`. New checkers live in `tools/independent/`.
- About 16 places enumerate steps, not 4 (adds `selftest_advanced.py:113,342,481`, `claims.toml:15`, and
  prose "G1..G8" in `main.rs`, `setup_env.sh`, `rust/README.md`, `ELI15.md`). The integrator updates all.
- G9 plugs into G8 unchanged, as `arg = "--cert"`, `case_file = "toolcert.json"`; companion files (overrides,
  log) are found next to that file.
- Toolcerts are written by the runner from each tool step's result JSON (below), so tool units do not wait on
  U3.
- Sage: the "Smith" RP2 is a Delta-complex given by boundary matrices (Sage `ChainComplex`); HP2 facets are
  JSON; CP2 and simplicial RP2 are extracted from Lean. The CP2/HP2 facets came from Sage originally
  (`gen_projplanes.py:4-7`); Sage recomputing their homology is still independent of our homology code, and
  the report says so.
- Arb: `check_marginal` rounds an LP solution and re-checks it exactly; there is no dual certificate to copy,
  so U5 builds one.
- `check_mediation_example` loses one PASS if scipy is missing (`:115-118`); scipy is pinned, so fine.
- CrossHair targets `add`/`sub` are duplicated in `check_kan_bounds` and `check_verdicts`: contracts go on both.

## Tool step result format (frozen; every tool step prints it to the file given by `--result`)

```json
{"tool": "z3", "version": "5.5.0.0", "command": ["..."],
 "scope_actual": {"files": {"path": "sha256"}, "families": ["unique_solve"], "items": ["..."]},
 "coverage": {"checked": 12, "in_scope": 12},
 "result": {"pass": 12, "fail": 0, "exit": 0},
 "faults": [{"id": "z3_corrupt_claim", "caught": true, "why": "..."}]}
```
