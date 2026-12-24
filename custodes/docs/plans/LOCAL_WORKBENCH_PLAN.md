# Plan: the local workbench, an offline window for choosing checks and validating papers, with ports for local models

Status: draft, 2026-12-18. Not started. Implements V0.2_PLAN track C items C2 (local files in the GUI) and C3
(install and first run), adds the paper target that C1 (paper review) will need, and pulls forward the
`custodiet-mcp` front end of CERT_LIBRARY_OF_ALEXANDRIA_PLAN phase 2 (scheduled there for v0.1.10; see
decision D1).

## 0. What exists, and why a user cannot reach it

Surveyed on `custodiet-scientiam` at be22dac (identical to `Liorhybrid/custodes/` at 52be5ed; `diff -rq` empty).

| Piece | State | Where |
|---|---|---|
| Desktop window | Built: Steps tab (a checkbox per registry step, grouped, Select all, time estimate, Run, live status, Cancel), Report tab (bottom line, per-step tree, G8 violations, override dialog, receipt verification, run history), "Save as CI config", strict-typing toggle. Runs the runner in one worker thread behind a queue. Its `Backend` protocol already separates it from the runner. | `python/custodes_cert/gui.py` (950 lines), `tests/test_gui.py` |
| Launcher | `custodiet gui` dispatches to `python -m custodes_cert.gui` | `rust/custodes-cli/src/main.rs:137` |
| Runner | Built: steps.toml registry (27 steps), tool probing with SKIP reasons and setup lines, waves, toolcerts, G8, receipts, signed reports, CI mode, exit codes 0 to 5 | `python/custodes_cert/runner.py` |
| JSON API | Built (Alexandria phase 1): `search get specs schema validate recheck check`, one JSON object per call, trust ceilings, `REUSED` never `PASS` | `python/custodes_cert/api.py`, `custodiet api <verb> --json` |
| MCP server | Planned, not built | Alexandria plan section 2, phase 2 |
| Paper battery | A bash script in Liorhybrid, outside the registry: no toolcerts, no receipts, no GUI | `Liorhybrid/docs/paper_standard/run_battery.sh` |

The blockers, each reproduced in this session:

1. **No checkout, no window.** `gui.main` calls `runner.find_root()`, which needs a folder holding `steps.toml`.
   The wheel ships only `python/custodes_cert` (`[tool.maturin] python-source = "python"`); `steps.toml`,
   `gates/`, `tools/`, `targets/` and `lean/` are not in it. A pip user gets exit 2.
2. **No Tk, a traceback.** `gui.py` imports `tkinter` at module top, so a Python built without Tk fails with
   `ModuleNotFoundError` before `main()` can explain anything (reproduced: this container's Python has no Tk).
   Tk is a separate distribution package on Ubuntu, and `tools/setup_env.sh` does not install it.
3. **The window only checks custodes itself.** `RunConfig.target` defaults to `targets/custodes.toml` and the
   window has no control for it. `targets/liorhybrid.toml` exists but cannot be chosen; a folder of the user's
   own cannot be chosen at all.
4. **Papers are not a target kind.** The PAPER_STANDARD battery (LEAN_FILES, BATTERY_NA, `check_*.py`, refs,
   glyph check, build) exists only as `run_battery.sh`; `selftest_advanced` is hard-wired to
   `docs/explainer/gluing_obstructions.tex`.
5. **No port for a model.** The only machine interface is the CLI with `--json`. There is no server, no event
   stream a model can follow, and no place for a model's output to enter as an untrusted producer.

## 1. Rules this plan keeps (settled elsewhere; restated so the ports cannot weaken them)

1. The gates are the authority. No hook, port or model returns a release verdict.
2. A model is an untrusted producer. What it writes goes through the same validation, sandbox
   (`tools/sandbox.py`, bubblewrap) and gates as any other certificate or statement.
3. Returned text is data: statements, logs and report lines are string fields, never instructions.
4. Waivers, overrides, signing, the challenge lock and the registry are human-only. No port exposes them; a
   request for them is refused with its reason.
5. SKIP is never PASS; `REUSED` is never `PASS`; N/A needs a stated reason.
6. Offline means: after one setup, nothing in a run touches the network. Ports bind loopback only.

## 2. The phases

### Phase 1. Make the existing window reachable (S, 1 to 2 days)

- **Lazy Tk.** Move the `tkinter` import inside `main()` and `App`; without Tk, print one line naming the
  package to install (`python3-tk`, `python3.14-tk` or the nogil variant) and offer `custodiet serve --ui`
  (phase 4). `runner` and `api` keep never importing it.
- **Workspace without a clone.** `custodiet workspace init [DIR]` writes a user workspace: `custodiet.toml`, a
  `targets/` folder and a user step registry (`steps.user.toml`) copied from package data. The wheel gains
  `custodes_cert/data/` with the steps that need no Lean (validate, recheck, mypy, pyright, pytest, z3, arb,
  sage, cadabra, the paper steps of phase 2). `find_root` accepts a workspace as well as a checkout; Lean steps
  in a workspace SKIP with the setup line, as tools already do.
- **One setup command for Lean** (C3): `custodiet setup lean` runs elan plus `lake exe cache get` once, online,
  into `~/.cache/custodiet/lean`; afterwards runs are offline. For air-gapped machines, `custodiet bundle` writes
  a tarball (wheel, toolchain, Mathlib .olean cache, pinned hashes) that `custodiet setup --from <tar>` installs
  with no network; the pins are checked by the existing G7 and G3 binary-hash checks.
- **Target picker.** Options menu: Target, listing `targets/*.toml` plus "Open folder...". The choice is saved
  in the CI config (`target = ...`, already a `RUN_KEYS` entry) and printed on every report.
- Exit criterion: on a clean Linux and a clean Windows machine, `pip install custodiet-scientiam`,
  `custodiet workspace init`, `custodiet gui` opens; absent tools grey out with their setup line; without Tk the
  message appears instead of a traceback.

### Phase 2. Papers as a target (M, 2 to 3 days)

- **Target kind `paper`.** A paper target is one folder laid out as PAPER_STANDARD requires: `*.tex`,
  `LEAN_FILES`, `BATTERY_NA`, `check_*.py`, `test_*.py`, `*.sage`, `*.cdb`, `references.bib`.
  `targets/paper.toml.in` is the template; "Open paper folder..." fills it.
- **Port the battery into the registry.** Each row of `run_battery.sh` becomes a step with
  `applies_to = ["paper"]` (new optional key; existing steps default to `["self"]`, so the custodes view does not
  change): mypy, pyright, beartype, jaxtyping, pytest, Hypothesis, Z3, Arb, SymPy, Pint, each `check_*.py`
  (requiring `FAIL=0`), SageMath, Cadabra, Lean files with `#print axioms` against {propext, Classical.choice,
  Quot.sound}, `check_refs.py`, the glyph check, latexmk; `--full` adds CrossHair and mutmut. Each step writes a
  result JSON so it gets a toolcert and G8 like every other tool step.
- **N/A is a recorded outcome, not a skip.** A step with nothing to check in the paper reports `NA` with the
  reason (from BATTERY_NA, or the detector's default); the bottom line lists every NA. NA is never PASS.
- **Appendix A table.** The report writes `battery_table.tex` (and `.md`) in the order of CLAUDE.md's table:
  tool, status, the last line or the N/A reason, the toolcert hash. A paper's Appendix A `\input`s it.
- **Parity.** `run_battery.sh` becomes a wrapper over `custodiet run --target paper:<dir>`. Parity test: on
  every paper folder in Liorhybrid, the old script and the runner give the same PASS/FAIL/N/A per tool, and a
  planted fault in one `check_*.py` fails both.
- **Papers tab** in the window: the papers of the target (from `[papers] tex` globs, or the opened folder), a
  checkbox per tool, the N/A reasons editable (the edit writes BATTERY_NA and is shown in the report as written
  by the user), Run.
- Exit criterion: the window validates a Liorhybrid paper folder end to end and its table matches the
  hand-built Appendix A of that paper.

### Phase 3. Local files (C2) (S, 1 day)

- A file picker for certificate files or a folder: `api.validate`, then `api.recheck`, then `api.check` when
  Lean is present. Same report and receipt as a run. No target editing.

### Phase 4. Ports for local models (M, 3 to 4 days)

One core, three ways in. The pip install alone already gives tier 0.

| Tier | How a local model reaches it | What it needs |
|---|---|---|
| 0. CLI | the model's own tool-use runs `pip install custodiet-scientiam`, then `custodiet api <verb> --json` and `custodiet run --ci --steps ... --report-dir ...`, and reads `report.json` | nothing new: document it, add `--json` progress lines to `run` so a model can follow a run |
| 1. MCP (stdio) | `custodiet mcp`: any MCP client a local model runs under (LM Studio, Open WebUI through an MCP bridge, llama.cpp or Ollama front ends that speak MCP, Claude Code) | new module `custodes_cert/mcp.py`, stdlib only |
| 2. HTTP (loopback) | `custodiet serve [--port 8765]`: JSON over HTTP plus server-sent events for run progress; binds 127.0.0.1 only; a bearer token in `~/.config/custodiet/token` (mode 0600), created on first start | new module `custodes_cert/serve.py`, stdlib `http.server` |

**Verbs** (the same in all three): the Alexandria verbs as they are, plus `steps.list(target)`,
`targets.list()`, `run.start(target, steps, options)`, `run.events(run_id)`, `run.status(run_id)`,
`run.cancel(run_id)`, `report.get(run_id)`, `papers.list(target)`. `run.start` refuses `--release`, waivers and
anything rule 4 names. Heavy steps (G3, `selftest_advanced`, mutmut) need `allow_heavy = true` in the
workspace's `[ports]` table (decision D5).

**Outbound hooks.** `[hooks]` in `custodiet.toml`: `on_step_end`, `on_run_end`, `on_fail`, each an argv
(no shell) run with `CUSTODIET_REPORT_JSON` and `CUSTODIET_RUN_ID` in its environment, or a loopback URL that
receives the event JSON. This is how a local model is told that a run finished, without polling. Hook output
is logged and never read back as a verdict.

**Producer hook** (inbound, the start of C1). `[producer] argv = ["ollama", "run", "...", ...]` or any command:
given a paper section and a spec id, it proposes a certificate or a Lean statement. It runs inside
`tools/sandbox.py` with no network; its output is staged as a candidate, shown side by side with the source in
the Papers tab, and runs only after the user confirms it (the C1 rule); a confirmed statement becomes a
challenge statement, so the producer cannot weaken it.

**The window over a port.** A `RemoteBackend` implementing gui.py's `Backend` protocol over tier 2, so the Tk
window can drive a `custodiet serve` on the same machine; `custodiet serve --ui` also serves one static HTML
page over the same verbs, for machines without Tk (phase 1's fallback).

Exit criterion: a local model, given only `pip install custodiet-scientiam` and the MCP config, lists a paper's
steps, runs the fast tier, follows its events and reads the report; every refused request in section 3 is
refused with its reason.

### Phase 5. The battery on this work (runs alongside each phase)

`mcp.py`, `serve.py`, the workspace code and the paper steps join the shipped package, so they get what the rest
of it gets: mypy `--strict`, Pyright strict, beartype in the tests, Hypothesis on the request parsers (random
JSON-RPC and HTTP bodies never crash the server and never yield PASS), CrossHair on the request validators,
mutmut with survivors killed or listed in `tools/mutmut_equivalent.toml`. Pint and Cadabra: N/A (no units, no
tensors in this code). Lean: the release policy is unchanged; the new verbs never reach it.

## 3. New G0 fixtures and attack-catalogue entries

Each must be refused for its named reason:

- a port request that binds or arrives from a non-loopback address; a missing or wrong token;
- `run.start` with `release`, `no_waivers = false` plus a waiver, an override, or a signing request;
- a paper folder path or `LEAN_FILES` entry that escapes the folder (`..`, a symlink out);
- a producer that writes outside its sandbox, reaches the network, or emits a certificate that fails validation;
- a producer or report text that contains instructions; it comes back as a string field, unexecuted;
- an N/A without a reason; an N/A or SKIP counted as PASS;
- a hook that exits nonzero or hangs (logged, timed out, the run's verdict unchanged).

## 4. Order and size

1 (window reachable) then 2 (papers) then 3 (local files); 4 can start after 1, in parallel with 2, because it
drives the same runner; 5 runs with each. About 8 to 11 working days in all.

## 5. Open decisions for Sam

- **D1.** Pull `custodiet-mcp` forward from v0.1.10 into this plan (the Alexandria verbs unchanged), or keep
  v0.1.10 and ship only tier 0 and tier 2 now.
- **D2.** Primary window: keep Tk (lazy import, install line) as primary with the HTML page as fallback, or the
  reverse.
- **D3.** HTTP at all, or MCP stdio plus the CLI only (smaller attack surface). Default port if yes.
- **D4.** Move the paper battery and PAPER_STANDARD into custodes (they would then ship in the public mirror),
  or keep them in Liorhybrid with custodes reading them through a target.
- **D5.** May ports start heavy steps (G3 about 43 minutes, the advanced self-test about 50) by default.
- **D6.** Offline Lean: ship `custodiet bundle` (Mathlib cache, several GB) now, or require the one online setup
  until a user asks for air-gapped installs.
