"""The release smoke lane (python/custodes_cert/smoke.py, R024, 19 Dec 2026).

Two kinds of test, each with a sabotage that must make it fail (the sabotage is a change of the code or the data under
test, made in the test, never a skipped assertion):

  * the lane itself: fail-fast, cheap-first order, every step classified, the receipt, the static checks stopping
    the lane before the runner;
  * one regression test per failure of the 19 Dec 2026 cold battery (v0182_signed3.log) that was a defect of the
    repository: the G8 scope of the beartype step, the F3b scope rule reading the self-tests' own reports, the
    suite depending on a release run's CUSTODES_COLD, the stale draft of the recap test, the mutation step's planted
    run judged by all of its mutants, and the paper's re-check count of the marginal problem."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
if sys.version_info >= (3, 11):
    import tomllib

    def toml_load(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:
    def toml_load(text: str) -> dict[str, Any]:
        raise RuntimeError(f"tests/test_smoke.py needs Python 3.11+ to read {len(text)} bytes of TOML")

from custodes_cert import runner, smoke  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------ toy checkouts

HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def step(sid: str, code: str, est: int = 1, extra: str = "") -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "toy {sid}"\n'
            f'command = {cmd}\nneeds = ["python"]\nest_s = {est}\ninterpreter = "venv"\n{extra}\n')


def checkout(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def run_toy(root: Path, jobs: int = 2, **cfg: Any) -> tuple[list[tuple[str, str, str]], float, int]:
    """(kind, step, text-or-status) of every event, the wall time and the exit code of running the toy checkout."""
    events: list[tuple[str, str, str]] = []
    lock = threading.Lock()

    def on_event(ev: runner.Event) -> None:
        with lock:
            events.append((str(ev.get("kind")), str(ev.get("step", "")), str(ev.get("status", ev.get("text", "")))))
    t0 = time.monotonic()
    rep = runner.run(runner.load_registry(root), runner.RunConfig(jobs=jobs, report_dir=root / "rep", **cfg), root,
                     on_event=on_event)
    return events, time.monotonic() - t0, rep.exit_code


FAILS = "import sys; sys.exit(1)"
SLOW = "import time; time.sleep(8)"
QUICK = "pass"


def status_of(events: list[tuple[str, str, str]], sid: str) -> str:
    return next(s for k, i, s in events if k == "end" and i == sid)


# --------------------------------------------------------------------------------------------- fail-fast

def test_a_failed_step_stops_the_run_and_names_itself(tmp_path: Path) -> None:
    body = step("bad", FAILS) + step("slow", SLOW, 5) + step("later", QUICK, 1, 'after = ["slow"]')
    events, secs, code = run_toy(checkout(tmp_path, body), fail_fast=True)
    assert code == 1
    assert secs < 6, f"the slow step ran to its end ({secs:.1f} s)"
    assert status_of(events, "bad") == "FAIL"
    assert status_of(events, "slow") == "ERROR"      # stopped while running
    assert ("start", "later", "later") not in events    # never started
    assert any(k == "done" and "1 skipped (later)" in t for k, _, t in events), events
    said = [t for k, _, t in events if k == "done" and t.startswith(smoke.FAIL_FAST)]
    assert len(said) == 1 and said[0].startswith("FAIL-FAST: bad: FAIL"), said


def test_without_fail_fast_the_same_run_goes_on_to_the_end(tmp_path: Path) -> None:
    """The sabotage of the test above: with the option off, the slow step runs its 8 s (the 94 minutes in miniature)."""
    body = step("bad", FAILS) + step("slow", SLOW, 5) + step("later", QUICK, 1, 'after = ["slow"]')
    events, secs, code = run_toy(checkout(tmp_path, body), fail_fast=False)
    assert code == 1
    assert secs >= 8
    assert status_of(events, "slow") == "PASS" and status_of(events, "later") == "PASS"
    assert not [1 for k, _, t in events if k == "done" and t.startswith(smoke.FAIL_FAST)]


def test_fail_fast_is_on_for_a_release_and_off_otherwise() -> None:
    assert smoke.fail_fast_on(runner.RunConfig(release=True))
    assert not smoke.fail_fast_on(runner.RunConfig(release=False))
    assert not smoke.fail_fast_on(runner.RunConfig(release=True, fail_fast=False))
    assert smoke.fail_fast_on(runner.RunConfig(release=False, fail_fast=True))


def test_a_failed_record_only_step_does_not_stop_the_run(tmp_path: Path) -> None:
    body = step("rec", FAILS, 1, 'kind = "record"') + step("slow", "import time; time.sleep(1)", 5)
    events, _, code = run_toy(checkout(tmp_path, body), fail_fast=True)
    assert status_of(events, "slow") == "PASS"
    assert status_of(events, "rec") == "FAIL" and code == 0   # recorded, never deciding
    assert not [1 for k, _, t in events if k == "done" and t.startswith(smoke.FAIL_FAST)]


def test_the_cli_takes_the_option(tmp_path: Path) -> None:
    r = subprocess.run([sys.executable, "-m", "custodes_cert.runner", "--help"],
                       capture_output=True, text=True, cwd=REPO, check=False,
                       env={**os.environ, "PYTHONPATH": str(REPO / "python")})
    assert "--fail-fast" in r.stdout and "--no-fail-fast" in r.stdout, r.stdout + r.stderr


# --------------------------------------------------------------------------------------------- cheap first

def steps_of(spec: list[tuple[str, int, bool]]) -> list[runner.Step]:
    return [runner.Step(id=i, group="g", title=i, description=i, command=["x"], needs=[], est_s=e, interpreter="venv",
                        fixtures=None, scope=None, strict=False, run_first=rf) for i, e, rf in spec]


def test_cheap_steps_start_before_any_long_one_under_fail_fast() -> None:
    steps = steps_of([("huge", 3000, False), ("g0", 175, True), ("mid", 400, False), ("long", 700, False),
                      ("tiny", 5, False)])
    cheap = [s.id for s in runner.schedule_order(steps, True)]
    assert cheap == ["g0", "mid", "tiny", "huge", "long"], cheap
    assert [s.id for s in runner.schedule_order(steps, False)][:3] == ["g0", "huge", "long"]   # the sabotage: old order


def test_the_shipped_registry_lists_and_schedules_cheap_steps_first() -> None:
    reg = runner.load_registry(REPO)
    assert smoke.ordering_problems(reg.steps) == []
    late = [s.id for s in reg.steps if s.est_s > smoke.CHEAP_LIMIT_S]
    assert late == ["g3", "pytest_lean", "mutmut", "selftest_advanced", "crosshair"], late


def test_ordering_check_catches_a_long_step_listed_before_a_cheap_one() -> None:
    reg = runner.load_registry(REPO)
    steps = list(reg.steps)
    cross = next(s for s in steps if s.id == "crosshair")
    steps.remove(cross)
    steps.insert(steps.index(next(s for s in steps if s.id == "pytest_scripts")), cross)   # the old place, roughly
    problems = smoke.ordering_problems(steps)
    assert problems and "crosshair" in problems[0], problems


# --------------------------------------------------------------------------------------- classification

def test_every_shipped_step_is_classified_once() -> None:
    ids = [s.id for s in runner.load_registry(REPO).steps]
    assert smoke.classification_problems(ids) == []


def test_a_new_step_without_a_cheap_form_is_refused() -> None:
    ids = [s.id for s in runner.load_registry(REPO).steps]
    assert any("brand_new" in p for p in smoke.classification_problems([*ids, "brand_new"]))
    assert any("not a step" in p for p in smoke.classification_problems([i for i in ids if i != "attacks"]))
    twice = [p for p in smoke.classification_problems(ids) if "twice" in p]
    assert twice == []


# ------------------------------------------------------------------------------------- the lane and its receipt

def git_checkout(tmp: Path) -> Path:
    root = tmp / "gitco"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + step("g1", QUICK), encoding="utf-8")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x"]):
        subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    return root


def patch_lane(mp: pytest.MonkeyPatch, *, scope: list[str]) -> list[str]:
    """The lane on a toy checkout: classification and order pass, the claims pass, the scope check answers `scope`,
    the runner is replaced by a recorder (it must not be reached when a static check fails)."""
    called: list[str] = []
    def no_problems(*a: object, **k: object) -> list[str]:
        return []

    def claims_ok(*a: object, **k: object) -> tuple[list[str], str]:
        return [], "claims"

    def scope_says(*a: object, **k: object) -> tuple[list[str], str]:
        return scope, "scope"

    def mutation_ok(*a: object, **k: object) -> tuple[str, str]:
        return "PASS", "mutation"
    mp.setattr(smoke, "classification_problems", no_problems)
    mp.setattr(smoke, "ordering_problems", no_problems)
    mp.setattr(smoke, "claims_problems", claims_ok)
    mp.setattr(smoke, "generated_problems", claims_ok)
    mp.setattr(smoke, "scope_problems", scope_says)
    mp.setattr(smoke, "scope_registry_problems", claims_ok)
    mp.setattr(smoke, "import_closure_problems", claims_ok)
    mp.setattr(smoke, "mutation_stage_problems", claims_ok)
    mp.setattr(smoke, "equivalence_problems", claims_ok)
    mp.setattr(smoke, "_extra_mutation", mutation_ok)

    def fake_run(reg: object, cfg: object, root: object, **kw: object) -> runner.RunReport:
        called.append("run")
        out = [runner.StepOutcome("g1", "PASS", 1.0, 0, "ok", None, [])]
        return runner.RunReport(out, 0, Path("r.md"), Path("r.json"), True, [])
    mp.setattr(runner, "run", fake_run)
    return called


def test_a_failed_static_check_stops_the_lane_before_the_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = git_checkout(tmp_path)
    called = patch_lane(monkeypatch, scope=["scope_extra x.py: not declared"])
    doc, code = smoke.run_lane(root, tmp_path / "rep", log=lambda s: None)
    assert code == 1 and doc["verdict"] == "FAIL"
    assert doc["first_failure"]["check"] == "scope"
    assert called == [], "the runner started although a static check had failed"
    assert [c["verdict"] for c in doc["checks"] if c["id"] == "claims"] == ["SKIP"]


STATIC_CHECKS = (("classification", "classification_problems"), ("order", "ordering_problems"),
                 ("generated", "generated_problems"), ("scope_registry", "scope_registry_problems"),
                 ("scope_imports", "import_closure_problems"), ("scope", "scope_problems"),
                 ("mutation_stage", "mutation_stage_problems"), ("equivalence_list", "equivalence_problems"),
                 ("claims", "claims_problems"))


@pytest.mark.parametrize(("cid", "function"), STATIC_CHECKS)
def test_every_static_check_runs_in_the_lane_and_stops_it(cid: str, function: str, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The lane runs exactly these static checks, in this order; a problem of any one is the lane's first failure and
    the runner does not start; one that raises is an ERROR. A check whose line is taken out of run_lane fails here."""
    root = git_checkout(tmp_path)
    called = patch_lane(monkeypatch, scope=[])
    says: list[str] = ["a stale thing"]
    as_list = cid in ("classification", "order")

    def finds(*a: object, **k: object) -> object:
        return says if as_list else (says, "")
    monkeypatch.setattr(smoke, function, finds)
    doc, code = smoke.run_lane(root, tmp_path / "rep", log=lambda s: None)
    assert [c["id"] for c in doc["checks"] if c["kind"] == "static"] == [i for i, _ in STATIC_CHECKS]
    assert code == 1 and doc["first_failure"] == {"check": cid, "why": "a stale thing"} and called == []

    def crashes(*a: object, **k: object) -> object:
        raise OSError("no such tool")
    monkeypatch.setattr(smoke, function, crashes)
    doc, code = smoke.run_lane(root, tmp_path / "rep2", log=lambda s: None)
    assert code == 1 and doc["first_failure"] == {"check": cid, "why": "OSError: no such tool"} and called == []


def test_the_receipt_names_many_problems_and_counts_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two modules with stale entries are about ten problems of 110 characters; six and 600 characters were kept, and
    nothing said that more existed."""
    problems = [f"equivalent entry custodes_cert.specs.x_f__mutmut_{i}: its diff no longer matches the mutant (ids shifted)"
                for i in range(100)]
    root = git_checkout(tmp_path)
    patch_lane(monkeypatch, scope=problems[:20])
    doc, _ = smoke.run_lane(root, tmp_path / "rep", log=lambda s: None)
    assert doc["first_failure"] == {"check": "scope", "why": "; ".join(problems[:20])}
    text = smoke.problem_text(problems)
    shown = text.count("equivalent entry")
    assert 20 < shown < 100 and len(text) <= smoke.PROBLEM_CHARS
    assert text == "; ".join(problems[:shown]) + f"; and {100 - shown} more, 100 in all (not shown here)"
    assert smoke.problem_text(["x" * 9000, "y"]).endswith("x; and 1 more, 2 in all (not shown here)")
    assert smoke.problem_text(["one"]) == "one"


@pytest.mark.parametrize("function", ["mutation_stage_problems", "equivalence_problems"])
def test_a_failed_staging_is_the_problem_reported(function: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A staging that fails, or does not end, is reported as such by both checks that stage, not as what follows from
    an empty stage. At the time limit every process of the staging is stopped, so its folder stays deleted."""
    root = tmp_path / "root"
    (root / "tools").mkdir(parents=True)
    shutil.copy2(REPO / "tools" / "mutmut_step.py", root / "tools")
    shutil.copy2(REPO / "steps.toml", root)
    script = root / "tools" / "mutmut_run.sh"
    script.write_text("echo first\necho no space left >&2\nexit 3\n", encoding="utf-8")
    check = getattr(smoke, function)
    assert check(root) == (["staging failed (exit 3): no space left"], "")

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    script.write_text('( while :; do mkdir -p "$2/late"; sleep 0.05; done ) &\nwait\n', encoding="utf-8")
    assert check(root, timeout_s=1) == (["staging failed: it did not end within 1 s"], "")
    time.sleep(0.3)
    assert list(temp.iterdir()) == []


def test_a_stale_generated_file_is_found_in_seconds_not_after_the_suite(tmp_path: Path) -> None:
    """The first end-to-end run of this lane found a stale FEATURES_AND_FIXTURES.md only after ten minutes, as a failed
    suite test; the generators' own check commands answer in seconds."""
    root = git_checkout(tmp_path)
    (root / "tools").mkdir()
    (root / "gen.py").write_text("x = 1\n", encoding="utf-8")
    spec = ('[[generated]]\nname = "demo"\npaths = ["x"]\ngenerate = ["{python}", "gen.py"]\n'
            'check = ["{python}", "-c", "import sys; sys.exit(%d)"]\nrequires = "gen.py"\n')
    (root / "tools" / "generated.toml").write_text(spec % 0, encoding="utf-8")
    assert smoke.generated_problems(root) == ([], "1 generated sets sound")
    (root / "tools" / "generated.toml").write_text(spec % 1, encoding="utf-8")   # the sabotage: the file is stale
    problems, _ = smoke.generated_problems(root)
    assert len(problems) == 1 and problems[0].startswith("demo: stale")
    (root / "gen.py").unlink()   # an entry whose generator is absent in a checkout is skipped, as git_maint does
    assert smoke.generated_problems(root) == ([], "0 generated sets sound")


def test_a_passing_lane_writes_a_receipt_a_launch_accepts_for_that_tree_only(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    root = git_checkout(tmp_path)
    called = patch_lane(monkeypatch, scope=[])
    doc, code = smoke.run_lane(root, tmp_path / "rep", log=lambda s: None)
    assert code == 0 and doc["verdict"] == "PASS" and called == ["run"], doc["first_failure"]
    on_disk = cast("dict[str, Any]", json.loads((tmp_path / "rep" / smoke.RECEIPT_NAME).read_text(encoding="utf-8")))
    assert on_disk == doc and doc["schema"] == "custodes.smoke/1"
    assert {s["id"] for s in doc["step_list"]} == {"g1"}
    assert smoke.receipt_problem(doc, root) is None
    # sabotage 1: another tree
    (root / "changed.txt").write_text("x", encoding="utf-8")
    assert "another tree" in (smoke.receipt_problem(doc, root) or "")
    (root / "changed.txt").unlink()
    # sabotage 2: an edited receipt
    forged = dict(doc, verdict="PASS", wall_s=1.0)
    assert "digest" in (smoke.receipt_problem(forged, root) or "")
    # sabotage 3: a failed lane is never acceptable
    failed = dict(doc, verdict="FAIL")
    failed["digest"] = hashlib.sha256(canonical({k: v for k, v in failed.items() if k != "digest"}).encode()).hexdigest()
    assert "did not pass" in (smoke.receipt_problem(failed, root) or "")


def test_a_lane_over_its_time_budget_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = git_checkout(tmp_path)
    patch_lane(monkeypatch, scope=[])
    monkeypatch.setattr(smoke, "BUDGET_S", -1)
    doc, code = smoke.run_lane(root, tmp_path / "rep", log=lambda s: None)
    assert code == 1 and doc["first_failure"]["check"] == "wall_time"


# ------------------------------------------------------- regressions of the 19 Dec 2026 battery (lane side)
# The repository defects themselves are covered by tests/test_rehearsal_defects.py (PR 132).

def test_scope_check_finds_a_decorated_file_the_registry_does_not_declare(tmp_path: Path) -> None:
    """G8 scope_extra: keycompat.py, lakepkgs.py, reuseforecast.py, g7_pins.py and key_screen.py were decorated by the
    claw but not declared (82 of 77). The shipped registry declares them; the registry of 569375b did not."""
    problems, _ = smoke.scope_problems(REPO)
    assert problems == [], problems
    reg = toml_load((REPO / "steps.toml").read_text(encoding="utf-8"))
    bear = next(s for s in reg["step"] if s["id"] == "beartype")
    five = ["gates/g7_pins.py", "python/custodes_cert/keycompat.py", "python/custodes_cert/lakepkgs.py",
            "python/custodes_cert/reuseforecast.py", "tools/key_screen.py"]
    assert set(five) <= set(bear["scope"]["paths"])
    lines = (REPO / "steps.toml").read_text(encoding="utf-8").splitlines(keepends=True)
    at = next(i for i, ln in enumerate(lines) if ln.startswith('scope = { paths = ["gates/attacks.py"'))
    for f in five:
        assert f'"{f}", ' in lines[at]
        lines[at] = lines[at].replace(f'"{f}", ', "", 1)   # the sabotage: the registry of 569375b
    stale = tmp_path / "steps.toml"
    stale.write_text("".join(lines), encoding="utf-8")
    found, _ = smoke.scope_problems(REPO, registry=stale)
    assert {x.split()[1].rstrip(":") for x in found} == set(five), found


def _beartype_scope_line(tmp_path: Path, old: str, new: str) -> Path:
    """A copy of steps.toml with `old` replaced by `new` on the beartype scope line (which must hold `old`)."""
    lines = (REPO / "steps.toml").read_text(encoding="utf-8").splitlines(keepends=True)
    at = next(i for i, ln in enumerate(lines) if ln.startswith('scope = { paths = ["gates/attacks.py"'))
    assert old in lines[at], old
    lines[at] = lines[at].replace(old, new, 1)
    out = tmp_path / "steps.toml"
    out.write_text("".join(lines), encoding="utf-8")
    return out


def test_registry_scope_check_catches_a_family_written_into_paths_and_a_missing_family(tmp_path: Path) -> None:
    """Smoke run-9b26c801df: `runtime_types` sat in the beartype scope paths with no families declared, and G8 refused
    the certificate (scope_missing) after 15 minutes of beartype tests. Both halves are found here in seconds."""
    problems, _ = smoke.scope_registry_problems(REPO)
    assert problems == [], problems
    in_paths = _beartype_scope_line(tmp_path, '"tools/doc_stats.py", ', '"runtime_types", "tools/doc_stats.py", ')
    found, _ = smoke.scope_registry_problems(REPO, registry=in_paths)
    assert [x.split()[:2] for x in found] == [["scope_missing", "runtime_types:"]], found
    no_family = _beartype_scope_line(tmp_path, ', families = ["runtime_types"]', "")
    found, _ = smoke.scope_registry_problems(REPO, registry=no_family)
    assert [x.split()[0] for x in found] == ["scope_family"], found


def test_import_closure_check_finds_an_imported_module_the_registry_does_not_declare(tmp_path: Path) -> None:
    """A claw-package module the suite reaches by imports (inside functions too) and the scope omits is scope creep for
    G8. tools/doc_stats.py is imported by name by its tests; leave it out of the registry and the check names it."""
    problems, _ = smoke.import_closure_problems(REPO)
    assert problems == [], problems
    stale = _beartype_scope_line(tmp_path, '"tools/doc_stats.py", ', "")
    found, _ = smoke.import_closure_problems(REPO, registry=stale)
    assert [x.split()[1].rstrip(":") for x in found] == ["tools/doc_stats.py"], found


def test_the_papers_marginal_count_is_the_re_checks_count() -> None:
    """The paper said 358 re-checks for the marginal problem; check_marginal.py says 423 since the family of v0.1.8.1
    step 11 (tests/baseline_counts.json, recorded 17 Dec 2026). The claim is defined as that script's PASS count."""
    problems, _ = smoke.claims_problems(REPO)
    assert problems == [], problems
    tex = (REPO / "docs" / "explainer" / "gluing_obstructions.tex").read_text(encoding="utf-8")
    assert "A re-check (423 checks) repeats each certificate" in tex
    stale = tex.replace("A re-check (423 checks)", "A re-check (358 checks)")
    found, _ = smoke.claims_problems(REPO, tex=stale)
    assert any("marginal" in p and "358" in p for p in found), found


def test_the_reduced_mutation_run_judges_the_same_mutants_as_the_planted_fault() -> None:
    """The full g8_scope glob (996 mutants) took 847 s and broke the 15 minute promise; the lane runs the planted
    fault's own mutants. If the step's glob moves, the lane's must move with it."""
    spec = importlib.util.spec_from_file_location("mutmut_step_for_smoke", REPO / "tools" / "mutmut_step.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert smoke.MUTATION_GLOB == mod.PLANT_GLOB


def test_the_mutation_log_is_not_under_the_folder_the_runner_clears(tmp_path: Path) -> None:
    """Run 3 of this lane lost its mutation verdict ('did not run') because the log lived in logs/, which the runner
    empties when it starts, and reading the log raised in the mutation thread."""
    seen: list[Path] = []
    commands: list[list[str]] = []
    work: list[Path] = []

    class Done:
        def wait(self, timeout: float) -> int:
            return 0

    def fake_popen(cmd: list[str], **kw: Any) -> Done:
        seen.append(Path(kw["stdout"].name))
        commands.append(cmd)
        work.append(Path(cmd[cmd.index("--work") + 1]))
        assert work[0].is_dir()
        return Done()

    old = subprocess.Popen
    subprocess.Popen = fake_popen  # type: ignore[misc, assignment]
    try:
        verdict, _ = smoke._extra_mutation(REPO, tmp_path, 2, threading.Event())  # pyright: ignore[reportPrivateUsage]
    finally:
        subprocess.Popen = old  # type: ignore[misc]
    assert verdict == "PASS" and seen and seen[0].parent.name == "results"
    # the arrangement for time leaves the check whole: the planted fault is not skipped, and the stages' folder is removed
    assert "--no-fault" not in commands[0] and commands[0][-2:] == ["--only", smoke.MUTATION_GLOB]
    assert {"--side-by-side", "--plant-one-file"} <= set(commands[0])
    assert not work[0].exists()


def mutation_checkout(tmp: Path) -> Path:
    """A copy of what tools/mutmut_run.sh stages from, outside the checkout, to weaken at will."""
    root = tmp / "root"
    (root / "tools").mkdir(parents=True)
    (root / "python").mkdir()
    shutil.copytree(REPO / "python" / "custodes_cert", root / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    shutil.copytree(REPO / "gates", root / "gates", ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    shutil.copytree(REPO / "tests", root / "tests", ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__", "fixtures"))
    for name in ("pyproject.toml", "steps.toml"):
        shutil.copy2(REPO / name, root / name)
    for name in ("mutmut_run.sh", "beartype_step.py", "sabotage_tmp.py"):
        shutil.copy2(REPO / "tools" / name, root / "tools" / name)
    return root


def test_the_mutation_stage_collects(tmp_path: Path) -> None:
    """The 0.1.8.3 smoke lane lost its mutation verdict twice ("12 of 12 mutants not checked", 330 to 530 s): the
    stage tools/mutmut_run.sh builds did not hold tests/ci_needs.toml (read by tests/conftest.py at collection) nor
    tests/release_checklist_helper.py (imported by test_runner.py), so every pytest run of the stage failed to
    collect and mutmut checked nothing. The lane now collects the
    staged tests in seconds. The sabotage: the same stage built by a copy of the script that leaves the file out."""
    problems, detail = smoke.mutation_stage_problems(REPO)
    assert problems == [] and detail.endswith("staged tests collect"), problems
    root = mutation_checkout(tmp_path)
    assert smoke.mutation_stage_problems(root)[0] == []   # the copy stages the same way
    script = root / "tools" / "mutmut_run.sh"
    text = script.read_text(encoding="utf-8")
    assert "ci_needs.toml release_checklist_helper.py test_runner.py" in text
    script.write_text(text.replace("ci_needs.toml release_checklist_helper.py test_runner.py", "release_checklist_helper.py test_runner.py"),
                      encoding="utf-8")
    found, _ = smoke.mutation_stage_problems(root)
    assert len(found) == 1 and "cannot be collected" in found[0] and "ci_needs.toml" in found[0], found
    script.write_text(text.replace("ci_needs.toml release_checklist_helper.py test_runner.py", "ci_needs.toml test_runner.py"),
                      encoding="utf-8")   # the second sabotage: test_runner.py's own helper is not staged
    found, _ = smoke.mutation_stage_problems(root)
    assert len(found) == 1 and "release_checklist_helper" in found[0], found


def rewritten(stage: Path) -> list[str]:
    """The files mutmut would rewrite in this stage, by its own configuration, read there."""
    code = ("import json; from mutmut.configuration import config; from mutmut.utils.file_utils import walk_source_files; "
            "print(json.dumps(sorted(str(p) for p in walk_source_files() if config().should_mutate(p))))")
    c = subprocess.run([sys.executable, "-c", code], cwd=stage, capture_output=True, text=True, check=False,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert c.returncode == 0, c.stderr
    return cast("list[str]", json.loads(c.stdout.splitlines()[-1]))


def test_the_lanes_main_run_rewrites_every_file_the_battery_rewrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A module can work as written and break once mutmut has rewritten it (a test of a function's default values, of its
    recursion depth, of the module's own list of functions). The battery's step stops there, because every staged test runs
    once on the rewritten files. The lane's main run must rewrite the same files: limited to the one file of its 12
    mutants, it missed 5 of 5 planted cases (22 Dec 2026). Both commands run here as they are, up to the start of mutmut."""
    monkeypatch.setenv("CUSTODES_PY", sys.executable)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    step = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_smoke")
    found: dict[str, list[str]] = {}

    def stage_only(cmd: list[str], cwd: Path | None = None, **_: object) -> subprocess.CompletedProcess[str]:
        staging = cmd[0] == "bash"   # tools/mutmut_run.sh; it then leaves no results.txt, so the step ends with exit 2
        r = subprocess.run([*cmd, "--stage-only"] if staging else cmd, cwd=cwd, capture_output=True, text=True, check=False)
        if staging:
            stage = Path(cmd[cmd.index("--stage") + 1])
            found[stage.name] = rewritten(stage)
        return r

    def in_process(cmd: list[str], root: Path, report_dir: Path, cancel: threading.Event) -> tuple[str, str]:
        return str(step.main(cmd[2:])), ""
    monkeypatch.setattr(step, "subprocess", SimpleNamespace(run=stage_only))
    monkeypatch.setattr(smoke, "_mutation_process", in_process)
    assert smoke._extra_mutation(REPO, tmp_path, 2, threading.Event())[0] == "2"  # pyright: ignore[reportPrivateUsage]
    lane, found = found, {}
    assert sorted(lane) == ["stage", "stage_fault"]
    steps = toml_load((REPO / "steps.toml").read_text(encoding="utf-8"))["step"]
    battery = next(s["command"] for s in steps if s["id"] == "mutmut")
    assert step.main([str(tmp_path / "r.json") if x == "{result}" else x for x in battery[2:]]) == 2
    assert lane["stage"] == found["stage"] and len(lane["stage"]) > 50
    assert lane["stage_fault"] == ["gates/g8_scope.py"]   # the planted run may be limited: the main run is beside it


def test_mutate_limits_the_mutants_to_one_file_and_keeps_every_test(tmp_path: Path) -> None:
    """tools/mutmut_run.sh --mutate, the planted run's: the same tests are staged and mutmut's own configuration, read in
    the stage, mutates that file and no other. A name that is not a staged file is refused, not read as "nothing"."""
    script = str(REPO / "tools" / "mutmut_run.sh")
    env = {**os.environ, "CUSTODES_PY": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
    mutated: dict[str, list[str]] = {}
    tests: dict[str, dict[str, str]] = {}
    for name, extra in (("all", []), ("one", ["--mutate", "gates/g8_scope.py"])):
        stage = tmp_path / name
        r = subprocess.run(["bash", script, "--stage", str(stage), "--stage-only", *extra], capture_output=True, text=True,
                           env=env, check=False)
        assert r.returncode == 0, r.stdout + r.stderr
        mutated[name] = rewritten(stage)
        tests[name] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (stage / "mutants" / "tests").iterdir()
                       if p.is_file()}
    assert mutated["one"] == ["gates/g8_scope.py"] and len(mutated["all"]) > 50
    assert tests["one"] == tests["all"] and len(tests["all"]) > 10
    r = subprocess.run(["bash", script, "--stage", str(tmp_path / "x"), "--stage-only", "--mutate", "gates/g8_scop.py"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 2 and "gates/g8_scop.py is not a staged file" in r.stderr
    # a stage kept from a limited run: mutmut would take the files it copied there for unchanged and never mutate them
    earlier = tmp_path / "one" / "mutants" / "earlier"
    earlier.touch()
    for extra, kept in ((["--mutate", "gates/g8_scope.py"], True), ([], False)):
        subprocess.run(["bash", script, "--stage", str(tmp_path / "one"), "--stage-only", *extra], capture_output=True,
                       env=env, check=True)
        assert earlier.exists() is kept


# ------------------------------------------------------------------- the equivalence list against the code (static)

def equivalence_checkout(tmp: Path, modules: list[str], entries: list[tuple[str, str]]) -> Path:
    """mutation_checkout with the mutation step limited to `modules` and only `entries` (id, diff) in the list."""
    root = mutation_checkout(tmp)
    shutil.copy2(REPO / "tools" / "mutmut_step.py", root / "tools" / "mutmut_step.py")
    command = json.dumps(["{python}", "tools/mutmut_step.py", "--only", *[f"{m}.*" for m in modules]])
    (root / "steps.toml").write_text(HEAD + f'[[step]]\nid = "mutmut"\ncommand = {command}\n', encoding="utf-8")
    write_entries(root, entries)
    return root


def write_entries(root: Path, entries: list[tuple[str, str]]) -> None:
    (root / "tools" / "mutmut_equivalent.toml").write_text("".join(
        f"[[mutant]]\nid = {json.dumps(i, ensure_ascii=False)}\ndiff = {json.dumps(d, ensure_ascii=False)}\n"
        f'reason = "a reason long enough for the list"\n\n' for i, d in entries), encoding="utf-8")


def listed(module: str) -> list[tuple[str, str]]:
    """The shipped entries of one module, as (id, diff)."""
    doc = toml_load((REPO / "tools" / "mutmut_equivalent.toml").read_text(encoding="utf-8"))
    return [(m["id"], m["diff"]) for m in doc["mutant"] if m["id"].startswith(module + ".")]


def test_the_shipped_equivalence_list_matches_the_code() -> None:
    """Every entry of tools/mutmut_equivalent.toml names a mutant of the current code, with its diff. When this fails,
    a mutated module changed: renumber the named entries, or drop them, after checking their reason again."""
    problems, detail = smoke.equivalence_problems(REPO)
    assert problems == [], problems
    n = len(toml_load((REPO / "tools" / "mutmut_equivalent.toml").read_text(encoding="utf-8"))["mutant"])
    assert detail.startswith(f"{n} of {n} equivalence entries match"), detail


def test_a_stale_equivalence_entry_is_named(tmp_path: Path) -> None:
    """A clean list passes and the check writes nothing into the checkout. A shifted id, an altered diff, a mutant that
    is gone and an entry outside the step's scope are each named. The sabotage: with the comparison of the step
    removed, the same list would pass, so this test would fail."""
    gen, red = listed("custodes_cert.gen"), listed("custodes_cert.reduce")
    assert len(gen) >= 3 and len(red) >= 2
    root = equivalence_checkout(tmp_path, ["custodes_cert.gen", "custodes_cert.reduce"], gen + red)

    def files() -> dict[str, tuple[int, int]]:
        return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
                for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    before = files()
    problems, detail = smoke.equivalence_problems(root)
    assert problems == [] and detail.startswith(f"{len(gen + red)} of {len(gen + red)} "), (problems, detail)
    assert files() == before

    stem, _, number = gen[0][0].rpartition("_")
    shifted = f"{stem}_{int(number) + 1}"                       # an id that exists, of another mutant
    altered = red[0][1].replace("+", "+ x", 1) if red[0][1].lstrip().startswith("+") else red[0][1].rstrip() + "x"
    gone = gen[1][0].rpartition("_")[0] + "_99999"
    outside = "custodes_cert.schema.x_canonical__mutmut_4"
    write_entries(root, [(shifted, gen[0][1]), gen[2], (red[0][0], altered), red[1], (gone, gen[1][1]), (outside, "- a\n+ b")])
    problems, detail = smoke.equivalence_problems(root)
    assert sorted(problems) == sorted([
        f"equivalent entry {shifted}: its diff no longer matches the mutant (ids shifted)",
        f"equivalent entry {red[0][0]}: its diff no longer matches the mutant (ids shifted)",
        f"equivalent entry {gone} names no mutant of the current code (stale: ids shifted, or the mutant is gone)",
        f"equivalent entry {outside} is outside the step's scope, so no run judges it"]), problems

    script = root / "tools" / "mutmut_step.py"
    text = script.read_text(encoding="utf-8")
    for old in ("        if got != want:\n", "        if mid not in survivors:\n", "        if failed:\n"):
        assert text.count(old) == 1
        text = text.replace(old, "        if False:\n")
    script.write_text(text, encoding="utf-8")
    problems, _ = smoke.equivalence_problems(root)
    assert problems == [f"equivalent entry {outside} is outside the step's scope, so no run judges it"], problems


def test_the_stale_entries_of_22_december_are_refused(tmp_path: Path) -> None:
    """Record run-be69ffa0fc: the list written for custodes_cert.specs before QDet.intlist gained _lshape. Its five
    entries, as they were in commit b7775c6, against the current specs.py: each is named."""
    call = "return self._intlist_piv({}, n, Atz, dA, Mz, mu, Uz, nu, dz, dd, sw)"
    line = ("lines += [f\"def mu : List \u2115 := {{mu}}\".replace({}, {}), "
            "f\"def nu : List \u2115 := {{nu}}\".replace({}, {}),")
    q, e = "\"'\"", '""'
    stale = {65: (call.format("d"), call.format("None")),
             117: (line.format(q, e, q, e), line.format("\"XX'XX\"", e, q, e)),
             118: (line.format(q, e, q, e), line.format(q, '"XXXX"', q, e)),
             123: (line.format(q, e, q, e), line.format(q, e, "\"XX'XX\"", e)),
             124: (line.format(q, e, q, e), line.format(q, e, q, '"XXXX"'))}
    ids = {n: f"custodes_cert.specs.x\u01c1QDet\u01c1intlist__mutmut_{n}" for n in stale}
    root = equivalence_checkout(tmp_path, ["custodes_cert.specs"], [(ids[n], f"- {a}\n+ {b}") for n, (a, b) in stale.items()])
    problems, _ = smoke.equivalence_problems(root)
    assert len(problems) == 5 and all(any(f"{i}:" in p or f"{i} " in p for p in problems) for i in ids.values()), problems


def test_a_failing_mutant_generator_is_a_problem_never_a_pass(tmp_path: Path) -> None:
    """A module mutmut cannot parse, a generator that crashes, one that prints nothing, and a step with no --only list:
    each is a problem that names the module, and no entry of that module counts as matched."""
    gen, red = listed("custodes_cert.gen"), listed("custodes_cert.reduce")
    root = equivalence_checkout(tmp_path, ["custodes_cert.gen", "custodes_cert.reduce"], gen + red)
    source = root / "python" / "custodes_cert" / "gen.py"
    good = source.read_text(encoding="utf-8")
    source.write_text(good + "\ndef broken(:\n", encoding="utf-8")
    problems, detail = smoke.equivalence_problems(root)
    assert len(problems) == 1 and problems[0].startswith("custodes_cert.gen: the mutant generator failed"), problems
    assert detail.startswith(f"{len(red)} of {len(gen + red)} "), detail
    source.write_text(good, encoding="utf-8")

    script = root / "tools" / "mutmut_step.py"
    text = script.read_text(encoding="utf-8")
    call = "res = create_file_mutants(path)\n"
    assert text.count(call) == 1
    killed = "import os; os.kill(os.getpid(), 9)\n"        # an end by a signal that writes no memory dump, unlike os.abort()
    for crash, why in ((killed, "failed (exit -9)"), ("sys.exit(0)\n", "printed no list of mutants")):
        script.write_text(text.replace(call, crash), encoding="utf-8")
        problems, detail = smoke.equivalence_problems(root)
        assert len(problems) == 2 and detail.startswith("0 of "), (problems, detail)
        for module, problem in zip(("custodes_cert.gen", "custodes_cert.reduce"), problems):
            assert problem.startswith(f"{module}: the mutant generator ") and why in problem, problem

    script.write_text(text, encoding="utf-8")
    (root / "steps.toml").write_text(HEAD + '[[step]]\nid = "mutmut"\ncommand = ["x"]\n', encoding="utf-8")
    assert "--only list" in smoke.equivalence_problems(root)[0][0]
