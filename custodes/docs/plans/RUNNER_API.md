# Runner API (frozen for wave 2; U7 implements it, U8 builds the GUI on it)

Module `custodes_cert.runner` (shipped package: stdlib only, Python 3.10 syntax; it needs a checkout to do
anything, and says so clearly when there is none).

```python
@dataclass(frozen=True)
class Step:            # one [[step]] of steps.toml, all keys as typed fields
    id: str; group: str; title: str; description: str; command: list[str]; needs: list[str]
    est_s: int; interpreter: str; fixtures: str | None; scope: dict[str, list[str]] | None; strict: bool
    run_first: bool    # default False; G0 has it: executed before all other selected steps
    exclusive: bool    # default False; runs alone after all other steps (except g8), one at a time
    timeout_s: int | None   # default None: the run's timeout_s; else this step's own limit
    release_arg: bool  # default False; a release run appends --release (G3: leanchecker --fresh)
# Display order (GUI, --list, reports) is the order of steps.toml, where gates are G0..G8 in number order.
# Execution order: run_first steps first (to completion), then the rest in file order, up to `jobs` at once,
# then each exclusive step alone (selftest_advanced: it brings 24 threads of its own), then g8.

@dataclass(frozen=True)
class Tool:            # one [tool.<id>]
    id: str; pin: str; version_cmd: list[str]; setup: str

@dataclass(frozen=True)
class Registry:
    steps: list[Step]; tools: dict[str, Tool]

@dataclass(frozen=True)
class ToolStatus:
    available: bool; version: str | None; reason: str; setup: str

@dataclass
class RunConfig:       # custodiet.toml, table [run], version = 1
    steps: list[str] | Literal["all"] = "all"
    jobs: int = 4                  # never above 12
    timeout_s: int = 3600
    report_dir: Path = Path("custodiet-report")
    strict_types: bool = True
    no_waivers: bool = False
    target: str = "targets/custodes.toml"

class Event(TypedDict, total=False):
    kind: Literal["start", "line", "end", "g8", "build", "done"]
    step: str
    status: Literal["PASS", "FAIL", "SKIP", "ERROR", "WAIVED", "REUSED"]
    text: str
    elapsed_s: float
# "build" (no step): before any step runs, the runner builds the outputs that the selected steps declare in
# their `builds` key in steps.toml, once each: "lean" (`lake build` in lean/) and "cli" (`cargo build --locked
# --release -p custodes-cli` in rust/). An unknown name is a config error. If a build fails, no step runs and
# every runnable step is ERROR with the reason.

@dataclass
class StepOutcome:
    step: str; status: str; elapsed_s: float; exit_code: int | None; summary: str
    toolcert: Path | None; waivers: list[dict[str, str]]
    fault: bool    # it did not run for a cause that the incident log and the pass ledger keep; not in the reports

@dataclass
class RunReport:
    outcomes: list[StepOutcome]; exit_code: int; report_md: Path; report_json: Path
    strict_types: bool; waivers: list[dict[str, str]]

def find_root(start: Path | None = None) -> Path: ...
def load_registry(root: Path) -> Registry: ...
def tool_status(reg: Registry, root: Path) -> dict[str, ToolStatus]: ...
def load_config(path: Path) -> RunConfig: ...          # unknown keys or unknown step ids: ConfigError
def save_config(path: Path, cfg: RunConfig) -> None: ... # the GUI's "Save as CI config"
def run(reg: Registry, cfg: RunConfig, root: Path, *,
        on_event: Callable[[Event], None] | None = None,
        cancel: threading.Event | None = None) -> RunReport: ...
```

Rules:
- Steps run as subprocesses, at most `jobs` at once, each with OMP/OPENBLAS/MKL_NUM_THREADS=1.
- The runner decides no verdict itself. It establishes the facts and asks the custodiet program
  (`custodes_cert/stepdecide.py`, decided by `rust/custodes-core/src/decide.rs`, proved in
  `lean/Custodes/Policy/StepStatus.lean`) for the status of each step, the exit code and the acceptance of a receipt.
  In a checkout with cargo it builds the program before the first step (`cargo build --locked --release -p
  custodes-cli`); an installation uses the one it came with. Without a usable program no step starts (exit 2, with a
  sentence that says how to get it), and no receipt is accepted.
- A step whose `needs` are missing is SKIP with the reason, never PASS.
- A record-only step (`kind = "record"`) that did not start, because its program, a build or the runner failed, is SKIP:
  any other word would say that it ran. The incident log and the pass ledger keep the cause as an error.
- Tool steps get `{result}`; the runner turns the result JSON into a `custodes.toolcert/1` with
  `toolcert.build(...)` (passing `log_head=overrides.log_head(root)`), writes it to the report dir, then runs
  G8 on it (`--no-waivers` when set). A G8 failure fails that step; waivers show as WAIVED.
- `on_event` may be called from worker threads; the GUI must only enqueue in it.
- Exit codes: 0 all passed, 1 a step failed (or, in a release run, the release was refused), 2 setup or config
  error, 3 passed but something was skipped, 4 nothing failed but a step passed only with waivers (decision 5 of
  16 December 2026: never 0), 5 every step passed or was satisfied by a verdict reused from a signed receipt (never
  0). Precedence 1, then 4, then 3, then 5. In a release run the decision is made by the
  compiled Lean program `custodes-policy` (lean/Custodes/Policy/Gate.lean): the runner refuses unless it prints
  RELEASE and its exit code agrees with the runner's; report.json gains a `policy` object.
- `--release` (command line only): the run refuses to start (exit 2) unless every gate g0 to g8 is selected and
  a smoke lane passed on exactly this tree (`--smoke-receipt FILE`, else `$CUSTODES_SMOKE_RECEIPT`, else
  `.custodiet/smoke-report/smoke.receipt.json`), and implies `--no-waivers` and strict typing; report.json records `"release": true`. A selected gate that is
  SKIP still exits 3, so a release exits 0 only if all nine gates and every other selected step pass. A warm release
  (the default; `--release --cold` is the cold one) that reused a verdict exits 5, and its decision is still RELEASE.
- Step reuse (`custodes_cert/stepreuse.py`, v0.1.9.1). A step listed in `stepreuse.SPECS`, today only `crosshair`,
  runs in a copy that holds only its named files. In a signed ordinary run its PASS goes into the pass ledger under a
  key over all its inputs. A later run with the same inputs, a warm release included, shows the step as REUSED with the
  source run and its age. The runner first has G8 judge the restored certificate, and compares the inputs once more at
  the end of the run: if one changed, the step is ERROR (SKIP if it is record-only), and the ledger stays as it was.
  - The step runs in a cold run, without a trusted signature, when an input cannot be hashed (an import hook that is not
    Python's own counts as one), and after any error while reading the ledger. A release run records no PASS.
  - A verdict other than PASS marks its inputs; when they are not known, because no copy could be made, it marks the
    whole step. The mark on the whole step is set before the step starts, so it also stays after a run that was killed.
    Nothing marked is reused until a named person lifts the mark: `python -m custodes_cert.stepreuse lift --step STEP
    [--key KEY] --by NAME --reason TEXT`, without `--key` for the whole step. Then the step has to pass afresh.
  - If the ledger holds a verdict of the step, or the mark of another run, and can take no mark of this run, the step is
    ERROR and does not run.
- A run without G0 says in the report that the gates themselves were not tested.
- Reports: `report.md` and `report.json` (schema `custodes.runreport/1`) in `report_dir`, waivers listed at the
  top next to the bottom line, strict or default typing mode stated.

CLI: `python -m custodes_cert.runner --ci [--config custodiet.toml] [--steps a,b] [--jobs N] [--no-strict]
[--no-waivers] [--release [--cold] [--checklist FILE] [--smoke-receipt FILE]] [--report-dir DIR] [--list]`; Rust: `custodiet run ...` and `custodiet gui` forward to
`custodes_cert.runner` and `custodes_cert.gui`.
