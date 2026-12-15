# All systems green: execution plan (2026-12-15)

Goal: every tool in the audit table reads "Integrated", each with a check that runs, a planted fault it
must catch, and a scope certificate. The design is docs/plans/TOOLS_AND_RUNNER_PLAN.md rev. 2; this file
is how it gets built.

## YOU: steps only you can run (everything else is automated)

These need sudo or your accounts, so no agent can do them. Each says what it unblocks. Run them in an
Ubuntu (WSL) terminal.

| # | when | command | why only you | unblocks |
|---|---|---|---|---|
| M1 | now, any time | `sudo apt-get install -y python3.14-tk-nogil python3.14-dev` | sudo | Tk for the GUI (U8) and the C headers CrossHair compiles against (U12; `/usr/include/python3.14t/Python.h` is a dangling link into `python3.14-dev`). Moves 3.14t from 3.14.4 to 3.14.11 (5 interpreter packages, measured by a simulated install); afterwards tell me and I re-run `bash tools/setup_env.sh` to re-verify the pins |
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
| U5 Arb | `tools/independent/arb_enclosures.py`, `python/check_mediation_exact.py` (new) | enclosures of the float paths; exact rational interval with dual certificate | a perturbed float bound falls outside |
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
the paper section and the A/B report.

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

## Mapper findings

(filled in when the two read-only maps land)
