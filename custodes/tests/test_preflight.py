"""The preflight (python/custodes_cert/preflight.py, v0.1.8.1 step 1): each check on a planted setup error and on
a good setup, the runner's refusal (exit 2, named reason, no step started), the battery lock, and a sabotage of
every check caught by G0 (each refusal disabled in a copy of the code under custodes_sabotage_tmp; G0 on that
check's planted case must then reject)."""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import membudget, runner, timings  # noqa: E402
from gates import preflight_check as harness  # noqa: E402
from gates.common import toml_loads  # noqa: E402

FIXTURES = REPO / "gates" / "fixtures" / "preflight"
CASES = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())


def case(name: str) -> dict[str, object]:
    return dict(toml_loads((FIXTURES / name / "case.toml").read_text(encoding="utf-8"))["case"])


def expect(name: str) -> list[str]:
    return (FIXTURES / name / "expect").read_text(encoding="utf-8").splitlines()


def run_case(name: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> pf.Check:
    k = case(name)
    monkeypatch.setenv("CUSTODES_BUDGET_DIR", str(tmp / "budget"))
    c = pf.Check(str(k["check"]))
    work = tmp / "work"
    work.mkdir()
    saved = dict(os.environ)    # the harness sets CUSTODES_POOL_GB for its own (one-case) process
    try:
        harness.CHECKS[str(k["check"])](c, k, work)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return c


# ------------------------------------------------------------------------------------- every check, both ways

NEEDS_LEAN = ("real", "binary", "g3_built", "g3_stale", "g3_export", "toolchain_real", "g3_all")
# The harness checks (gates/preflight_check.py) that start lake, lean or elan on a planted case: the pinned-binary
# check (`elan which`, `lake env`), the G3 build and export probes, the real G3 checks, and the toolchain check on
# the real toolchain (its planted cases use fake lean and lake scripts). Their tests carry the lean_kernel marker.
LEAN_CHECKS = ("binaries", "g3-build", "g3-export", "g3-all")


def runs_lean(name: str) -> bool:
    k = case(name)
    return str(k["check"]) in LEAN_CHECKS or (k["check"] == "toolchain" and bool(k.get("real")))


def lean_marks(runs: bool) -> list[pytest.MarkDecorator]:
    return [pytest.mark.lean_kernel] if runs else []


def test_lean_cases_are_the_skipped_ones() -> None:
    """The cases marked lean_kernel (by the check they run) are exactly those skipped without lake (by name)."""
    assert [n for n in CASES if runs_lean(n)] == [n for n in CASES if any(t in n for t in NEEDS_LEAN)]


@pytest.mark.parametrize("name", [pytest.param(n, marks=lean_marks(runs_lean(n))) for n in CASES])
def test_check_on_its_case(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each planted case is refused with exactly its named reason (as the first finding); each pass case passes."""
    if any(t in name for t in NEEDS_LEAN) and shutil.which("lake", path=pf.run_env()["PATH"]) is None:
        pytest.skip("needs the Lean toolchain")
    c = run_case(name, tmp_path, monkeypatch)
    exp = expect(name)
    if exp[0] == "pass":
        assert c.ok, c.findings
    else:
        assert c.findings, f"{name}: not refused"
        assert any(exp[1] in f for f in c.findings), (exp[1], c.findings)
        assert all(re.match(r"^(preflight( G3)?|HOLD): ", f) for f in c.findings), c.findings


def test_every_reason_has_a_planted_case() -> None:
    reasons = [v for k, v in vars(pf).items() if re.fullmatch(r"[RG]_[A-Z_0-9]+", k) and isinstance(v, str)]
    planted = "\n".join(expect(n)[1] for n in CASES if expect(n)[0] == "fail")
    missing = [r for r in reasons if r not in planted]
    assert not missing, missing
    assert len(reasons) == len(SABOTAGE)


# ------------------------------------------------------------------------------------- the scope sentence (v0.1.9 step 13a)

RELABELINGS = ("This is about the stated table of relabelings only: it does not say what the sign means, that any community reads it "
               "so, or why.")
GAME = "This is about the stated game only: it does not say what a message means, that any speaker plays it so, or why."
NUMBERS = ("This is about the stated numbers only: a textbook or constructed instance, no result of any paper and no statement about "
           "people.")
PAYOFFS = "This is about the stated payoffs only: a textbook or constructed game, no statement about animals, people or traffic."
RULE = ("This is about the stated numbers and the stated rule only: it does not say that the technique works or that it does not "
        "work.")
CHAIN = "This is about the stated numbers only: a constructed chain of three stages, no statement about any program, device or image."
TABLE = {"readings": RELABELINGS, "histories": RELABELINGS, "signaling": GAME, "heldout": NUMBERS, "evolution": PAYOFFS, "exposure": RULE,
         "imaging_budget": CHAIN}


def side(scope: object) -> str:
    return f"claim = 'planted'\nscope = {json.dumps(scope)}\n"


def sidecar_check(tmp: Path, k: dict[str, object], module: ModuleType = pf) -> pf.Check:
    """The check of `module` on the planted corpus of the harness, changed as the case `k` says."""
    work = tmp / "planted"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    c = pf.Check("sidecar-scope")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pf, "check_sidecar_scope", module.check_sidecar_scope)      # the harness calls it by this module
        harness.CHECKS["sidecar-scope"](c, dict(k), work)
    return c


G = "readings/good.meta.toml"
# what is changed in the planted corpus -> what the one finding says
SCOPE_REFUSED: dict[str, tuple[dict[str, object], str]] = {
    "another text": ({"files": {G: side("Three readings only.")}}, f"{G} has a `scope` that does not begin with"),
    "not first": ({"files": {G: side(f"One table. {RELABELINGS}")}}, "character 1 is"),
    "a blank before it": ({"files": {G: side(f" {RELABELINGS}")}}, "character 1 is ' ' (U+0020) in place of 'T'"),
    "one character": ({"files": {G: side(RELABELINGS.replace("why.", "why,"))}}, f"character {len(RELABELINGS)} is ',' (U+002C) in place of '.'"),
    "another case": ({"files": {G: side(RELABELINGS.replace("This", "this"))}}, "character 1 is 't' (U+0074)"),
    "a no-break space": ({"files": {G: side(RELABELINGS.replace("This is", "This\u00a0is"))}}, "character 5 is '\\xa0' (U+00A0) in place of ' '"),
    "two spaces": ({"files": {G: side(RELABELINGS.replace("This is", "This  is"))}}, "character 6 is ' ' (U+0020) in place of 'i'"),
    "a line break": ({"files": {G: side(RELABELINGS.replace("This is", "This\nis"))}}, "character 5 is '\\n' (U+000A)"),
    "cut short": ({"files": {G: side(RELABELINGS[:-1])}}, f"character {len(RELABELINGS)} is the end in place of '.'"),
    "the sentence of another folder": ({"files": {G: side(GAME)}}, f"{G} has a `scope` that does not begin with"),
    "no scope": ({"files": {G: "claim = 'planted'\n"}}, f"{G} has no `scope`"),
    "scope in a table": ({"files": {G: f"[more]\n{side(RELABELINGS)}"}}, f"{G} has no `scope`"),
    "a list": ({"files": {G: side([RELABELINGS])}}, f"{G} has a `scope` that is no text"),
    "a number": ({"files": {G: side(5)}}, f"{G} has a `scope` that is no text (5)"),
    "empty scope": ({"files": {G: side("")}}, "character 1 is the end in place of 'T'"),
    "no TOML": ({"files": {G: f"scope = {RELABELINGS}\n"}}, f"{G} cannot be read (TOMLDecodeError"),
    "two scopes": ({"files": {G: side(RELABELINGS) + "scope = 'x'\n"}}, f"{G} cannot be read (TOMLDecodeError"),
    "a certificate alone": ({"files": {"signaling/new.json": "{}"}}, "signaling/new.json is a certificate without a sidecar"),
    "its sidecar gone": ({"remove": ["signaling/good.meta.toml"], "files": {"signaling/other.meta.toml": side(GAME)}},
                         "signaling/good.json is a certificate without a sidecar"),
    "a second sidecar": ({"files": {"readings/new.meta.toml": side("Other.")}}, "readings/new.meta.toml has a `scope` that does not begin"),
    "a sidecar in a folder of the folder": ({"files": {"readings/more/x.meta.toml": side("Other.")}}, "readings/more/x.meta.toml has a `scope`"),
    "an empty folder": ({"remove": ["histories/good.json", "histories/good.meta.toml"]}, "the folder histories of the corpus holds no sidecar"),
    "a missing folder": ({"remove": ["histories"]}, "the folder histories of the corpus does not exist"),
    "a file in its place": ({"remove": ["histories"], "files": {"histories": "x"}}, "the folder histories of the corpus does not exist"),
}


def test_the_table_of_scope_sentences_is_as_agreed() -> None:
    assert pf.SCOPE_SENTENCES == TABLE
    decl = toml_loads((REPO / "gates" / "g8_family_scope.toml").read_text(encoding="utf-8"))["library_family"]
    about_meaning = {f["recheck"] for f in decl if f.get("scope_rule") == "structure-not-meaning"}
    assert about_meaning <= {f"python/check_{folder}.py" for folder in pf.SCOPE_SENTENCES}, "a family about signs has no row in the table"


def test_a_corpus_in_order_passes_and_this_checkout_too(tmp_path: Path) -> None:
    c = sidecar_check(tmp_path, {})
    assert c.ok and c.notes == ["7 sidecars in 7 folders read for their scope sentence"], c
    c = sidecar_check(tmp_path, {"files": {G: side(RELABELINGS)}})      # the sentence alone
    assert c.ok, c.findings
    c = sidecar_check(tmp_path, {"real": True})
    n = sum(len(list((REPO / "python" / "corpus" / f).glob("*.meta.toml"))) for f in pf.SCOPE_SENTENCES)
    assert c.ok and n >= 59 and c.notes == [f"{n} sidecars in 7 folders read for their scope sentence"], c


@pytest.mark.parametrize("folder", TABLE)
def test_a_changed_first_sentence_is_refused_in_every_folder(folder: str, tmp_path: Path) -> None:
    """On a copy of this checkout's corpus: one letter of the sentence changed in one sidecar, and nothing else is reported."""
    for name in TABLE:
        shutil.copytree(REPO / "python" / "corpus" / name, tmp_path / name, ignore=shutil.ignore_patterns("*_sabotage_tmp*"))
    target = min((tmp_path / folder).glob("*.meta.toml"))
    text = target.read_text(encoding="utf-8")
    assert text.count("This is about the stated") == 1
    target.write_text(text.replace("This is about the stated", "This is about a stated"), encoding="utf-8")
    c = pf.Check("sidecar-scope")
    pf.check_sidecar_scope(c, tmp_path)
    assert len(c.findings) == 1, c.findings
    assert c.findings[0].startswith(f"{pf.R_SCOPE_SENTENCE}: {folder}/{target.name} has a `scope` that does not begin with"), c.findings


@pytest.mark.parametrize("what", SCOPE_REFUSED)
def test_a_sidecar_without_its_sentence_is_refused(what: str, tmp_path: Path) -> None:
    change, said = SCOPE_REFUSED[what]
    c = sidecar_check(tmp_path, change)
    assert len(c.findings) == 1 and c.findings[0].startswith(f"{pf.R_SCOPE_SENTENCE}: ") and said in c.findings[0], c.findings


def test_a_sidecar_that_is_no_utf8_or_no_file_is_refused(tmp_path: Path) -> None:
    for folder in pf.SCOPE_SENTENCES:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.meta.toml").write_text(side(pf.SCOPE_SENTENCES[folder]), encoding="utf-8")
    (tmp_path / "readings" / "a.meta.toml").write_bytes(b"scope = '\xff'\n")
    (tmp_path / "histories" / "b.meta.toml").mkdir()
    (tmp_path / "signaling" / "c.meta.toml").symlink_to(tmp_path / "nowhere")
    c = pf.Check("sidecar-scope")
    pf.check_sidecar_scope(c, tmp_path)
    assert [x.split(": ", 2)[2].split(":")[0] for x in c.findings] == [
        "readings/a.meta.toml cannot be read (UnicodeDecodeError", "histories/b.meta.toml cannot be read (IsADirectoryError",
        "signaling/c.meta.toml cannot be read (FileNotFoundError"], c.findings


def test_a_linked_folder_is_read_where_it_leads(tmp_path: Path) -> None:
    corpus, away = tmp_path / "corpus", tmp_path / "away"
    for base, folders in ((corpus, tuple(f for f in TABLE if f != "readings")), (away, ("readings", "more"))):
        for folder in folders:
            (base / folder).mkdir(parents=True)
            (base / folder / "a.meta.toml").write_text(side(pf.SCOPE_SENTENCES.get(folder, RELABELINGS)), encoding="utf-8")

    def findings() -> list[str]:
        c = pf.Check("sidecar-scope")
        pf.check_sidecar_scope(c, corpus)
        return [x.split(": ", 2)[2] for x in c.findings]
    link = corpus / "readings"
    link.symlink_to(away / "readings", target_is_directory=True)
    assert findings() == []
    (away / "readings" / "a.meta.toml").write_text(side("Other."), encoding="utf-8")
    assert len(findings()) == 1 and findings()[0].startswith("readings/a.meta.toml has a `scope`")
    link.unlink()
    link.symlink_to(tmp_path / "nowhere", target_is_directory=True)
    assert findings() == ["the folder readings of the corpus does not exist"]
    (corpus / "histories" / "more").symlink_to(away / "more", target_is_directory=True)
    assert findings()[1:] == ["histories/more is a link to a folder; its sidecars are not read"]


@pytest.fixture
def no_toolchain(monkeypatch: pytest.MonkeyPatch) -> None:
    """The general checks without the two that start lean, lake or elan."""
    def nothing(*_args: object) -> None:
        return None
    for name in ("check_toolchain", "check_binaries"):
        monkeypatch.setattr(pf, name, nothing)


@pytest.mark.usefixtures("no_toolchain")
def test_a_run_outside_a_checkout_is_not_refused_for_a_scope_sentence(tmp_path: Path) -> None:
    c = sidecar_check(tmp_path, {"corpus": False})
    assert c.ok and len(c.notes) == 1 and "not a checkout of the corpus" in c.notes[0], c
    for root, refused in ((tmp_path / "project", False), (tmp_path / "renamed", True)):
        (root / "python" / ("corpus" if refused else "src")).mkdir(parents=True)
        checks = {x.name: x for x in pf.general_checks(pf.RunPlan(root=root))}
        assert bool([f for x in checks.values() for f in x.findings if f.startswith(pf.R_SCOPE_SENTENCE)]) == refused == (
            not checks["sidecar scope"].ok), checks["sidecar scope"]


# what is taken out of the check -> text replaced, replacement, the row that a check without it no longer refuses
SCOPE_WEAK: dict[str, tuple[str, str, str]] = {
    "the comparison": ("if scope.startswith(sentence):", "if True:", "another text"),
    "that it comes first": ("if scope.startswith(sentence):", "if sentence in scope:", "not first"),
    "every character": ("if scope.startswith(sentence):", "if scope.split()[:9] == sentence.split()[:9]:", "one character"),
    "the kind of space": ("if scope.startswith(sentence):", "if ' '.join(scope.split()).startswith(sentence):", "a no-break space"),
    "a missing key": ('return "has no `scope`"', 'return ""', "no scope"),
    "no text": ('return f"has a `scope` that is no text ({scope!r})"', 'return ""', "a list"),
    "what cannot be read": ('return f"cannot be read ({type(e).__name__}: {e})"', 'return ""', "no TOML"),
    "certificates": ('sorted(d.rglob("*.json"))', "[]", "a certificate alone"),
    "folders without a sidecar": ("        if not found:\n", "        if False:\n", "an empty folder"),
    "missing folders": ("        if not found:\n", "        if not found and d.is_dir():\n", "a missing folder"),
    "folders of a folder": ('d.rglob("*.meta.toml")', 'd.glob("*.meta.toml")', "a sidecar in a folder of the folder"),
    "the folder's own sentence": ("_scope_problem(p, sentence)", "min((_scope_problem(p, x) for x in sentences.values()), key=len)",
                                  "the sentence of another folder"),
}


@pytest.mark.parametrize("what", SCOPE_WEAK)
def test_a_weakened_scope_check_is_caught(what: str, tmp_path: Path) -> None:
    old, new, row = SCOPE_WEAK[what]
    real = REPO / "python" / "custodes_cert" / "preflight.py"
    src = real.read_text(encoding="utf-8")
    assert src.count(old) == 1, (src.count(old), old)
    name = f"custodes_cert.preflight_{os.getpid()}_sabotage_tmp"      # in the package by name, for its relative imports
    sab = tmp_path / "preflight_sabotage_tmp.py"
    sab.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, sab)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        assert not sidecar_check(tmp_path, SCOPE_REFUSED[row][0]).ok
        assert sidecar_check(tmp_path, SCOPE_REFUSED[row][0], mod).ok, f"no row notices a check without {what}"
        assert sidecar_check(tmp_path, {}, mod).ok
    finally:
        del sys.modules[name]
        sab.unlink()


@pytest.mark.usefixtures("no_toolchain")
def test_a_preflight_that_leaves_the_scope_check_out_is_caught(tmp_path: Path) -> None:
    """The general checks run it, on the corpus of the run's root."""
    names = [x.name for x in pf.general_checks(pf.RunPlan(root=tmp_path))]
    assert names.count("sidecar scope") == 1 and names.index("sidecar scope") < names.index("git maintenance")


def test_timed_turns_a_crash_into_a_refusal() -> None:
    def boom(c: pf.Check) -> None:
        raise OSError("no such file")
    c = pf.timed("toolchain", boom)
    assert not c.ok and c.findings[0].startswith("preflight: toolchain could not run: OSError")


def test_result_lines_and_json() -> None:
    a, b = pf.Check("x"), pf.Check("y")
    b.fail(pf.R_DISK, "1 GB free")
    r = pf.Result([a, b])
    assert not r.ok and r.first_reason() == "preflight: disk short: 1 GB free"
    assert r.summary() == "PREFLIGHT REFUSED 1/2 checks; first: preflight: disk short: 1 GB free"
    assert json.loads(json.dumps(r.as_json()))["checks"][1]["ok"] is False


def test_forbidden_flags_exact_tokens() -> None:
    assert pf.forbidden_in(["--fresh", "x"]) == ["--fresh"]
    assert pf.forbidden_in(["--fresh-closure=1"]) == ["--fresh-closure=1"]
    assert pf.forbidden_in(["--freshness", "fresh", "--no-fresh"]) == []


def test_run_variant_matches_the_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    led = tmp_path / "l.jsonl"
    monkeypatch.setenv("CUSTODES_TIMINGS", str(led))
    o = runner.StepOutcome("g3", "PASS", 1.0, 0, "", None, [])
    for release, jobs in ((True, 4), (False, 1), (False, 4), (True, 1)):
        runner._record_timings([o], release, jobs, "r")   # pyright: ignore[reportPrivateUsage]
        assert timings.load(led)[-1]["variant"] == pf.run_variant(release, jobs)


def test_estimate_finish_in_arizona_time(tmp_path: Path) -> None:
    led = tmp_path / "l.jsonl"
    for secs in (100.0, 200.0, 300.0):
        timings.record(timings.Run("step:g3", "jobs=4", secs, 0), led)
    timings.record(timings.Run("step:g3", "jobs=4", 99999.0, 2), led)    # a killed run never enters the average
    c = pf.Check("e")
    pf.check_g3_estimate(c, harness.settings({"timeout_s": 250}, tmp_path), led, now=0.0)
    assert c.notes[0] == "estimate 200 s (3-run average of step:g3 [jobs=4]); expected finish 1969-12-31 17:03 MST"
    assert c.ok
    c2 = pf.Check("e")
    pf.check_g3_estimate(c2, harness.settings({"timeout_s": 150}, tmp_path), led, now=0.0)
    assert c2.findings == ["preflight G3: estimate exceeds budget: the estimate of 200 s exceeds the G3 time "
                           "limit of 150 s"]


def test_unit_memory_unrecorded_gets_default_cap_and_is_reported(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_POOL_GB", "64")   # the pool, not this machine's RAM (a CI runner has 16 GB)
    c = pf.Check("m")
    pf.check_g3_memory(c, harness.settings({"units": ["library", "cert a.json"]}, tmp_path), tmp_path / "none.jsonl")
    assert c.ok and "no recorded peak for 8 unit/process pair(s); default caps" in c.notes[0]


def test_memory_queue_is_noted_not_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_POOL_GB", "64")
    monkeypatch.setenv("CUSTODES_BUDGET_DIR", str(tmp_path))
    start = membudget._start_time(os.getpid())   # pyright: ignore[reportPrivateUsage]
    st = {"schema": "custodes.budget/1", "waiting": [],
          "granted": [{"id": "x", "pid": os.getpid(), "start": start, "gb": 40,
                       "prio": 1, "since": int(time.time()), "label": "other"}]}
    (tmp_path / "state.json").write_text(json.dumps(st), encoding="utf-8")
    c = pf.Check("m")
    pf.check_memory(c, 40)
    assert c.ok and "will wait in the queue, never start short" in c.notes[0]


@pytest.mark.lean_kernel
def test_cli_checks_the_job_command(capsys: pytest.CaptureFixture[str]) -> None:
    """`-- COMMAND` (as tools/timed.sh --preflight passes it): a forbidden flag in it refuses with exit 2."""
    if shutil.which("lake", path=pf.run_env()["PATH"]) is None:
        pytest.skip("needs the Lean toolchain")
    assert pf.main(["--root", str(REPO), "--no-lock", "--", "echo", "--fresh-closure"]) == 2
    assert "preflight: forbidden flag: the command passes --fresh-closure" in capsys.readouterr().out
    assert pf.main(["--root", str(REPO), "--no-lock", "--budget-gb", "100000", "--", "true"]) == 2
    assert pf.R_MEMORY in capsys.readouterr().out


def test_top_prefixes_cover_every_module() -> None:
    mods = ["Custodes", "Custodes.A", "Custodes.A.B", "Other.X", "Other.Y"]
    assert pf.top_prefixes(mods) == ["Custodes", "Other.X", "Other.Y"]


# ------------------------------------------------------------------------------------------------ the runner

HEAD = ('schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n'
        'setup = "x"\n\n')


def step(sid: str, code: str, extra: str = "") -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "d"\ncommand = {cmd}\n'
            f'needs = ["python"]\nest_s = 1\ninterpreter = "venv"\n{extra}\n')


PRE = step("preflight", "pass", "run_first = true\ntimeout_s = 60")
LOCK_PROBE = ("import fcntl,sys,pathlib; f=open(pathlib.Path('.custodiet/battery.lock'),'a')\n"
              "try:\n fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); print('LOCK FREE')\n"
              "except BlockingIOError:\n print('LOCK HELD')\n"
              "pathlib.Path('ran').write_text('x')")


def co(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def go(root: Path, *args: str) -> int:
    return runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep"), *args])


def passing(monkeypatch: pytest.MonkeyPatch) -> list[pf.RunPlan]:
    seen: list[pf.RunPlan] = []

    def fake(p: pf.RunPlan) -> list[pf.Check]:
        seen.append(p)
        return [pf.Check("toolchain")]
    monkeypatch.setattr(pf, "general_checks", fake)
    return seen


def test_runner_refuses_heavy_run_when_preflight_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A checkout with no lean/ fails the toolchain check: exit 2, the named reason, and no step ran."""
    root = co(tmp_path, PRE + step("heavy", LOCK_PROBE, "exclusive = true"))
    assert go(root) == 2
    err = capsys.readouterr().err
    assert "preflight refused the run before any step started" in err
    assert "preflight: toolchain could not run" in err
    assert not (root / "ran").exists()


def test_runner_auto_adds_preflight_for_a_heavy_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = passing(monkeypatch)
    root = co(tmp_path, PRE + step("heavy", LOCK_PROBE, "exclusive = true") + step("light", "pass"))
    assert go(root, "--steps", "heavy") == 0
    assert len(seen) == 1 and [s.id for s in seen[0].steps] == ["heavy"] and seen[0].lock_held
    rep = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    assert [(s["step"], s["status"]) for s in rep["steps"]] == [("preflight", "PASS"), ("heavy", "PASS")]
    assert "PREFLIGHT PASS 1/1 checks" in (root / "rep" / "logs" / "preflight.log").read_text(encoding="utf-8")
    assert "LOCK HELD" in (root / "rep" / "logs" / "heavy.log").read_text(encoding="utf-8")


def test_runner_light_selection_skips_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = passing(monkeypatch)
    root = co(tmp_path, PRE + step("light", "pass"))
    assert go(root, "--steps", "light") == 0 and seen == []


def test_runner_refuses_when_another_battery_holds_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    passing(monkeypatch)
    root = co(tmp_path, PRE + step("heavy", LOCK_PROBE, "exclusive = true"))
    pf.lock_path(root).parent.mkdir()
    with pf.lock_path(root).open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert go(root) == 2
    assert pf.R_LOCKED in capsys.readouterr().err and not (root / "ran").exists()


def test_runner_preflight_sees_forbidden_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """The real flag check on the run's own step commands (the other general checks stubbed to pass)."""
    real = pf.general_checks

    def only_flags(p: pf.RunPlan) -> list[pf.Check]:
        return [c for c in real(p) if c.name == "flags"]
    monkeypatch.setattr(pf, "general_checks", only_flags)
    body = PRE + step("heavy", "pass", "exclusive = true").replace('"pass"]', '"pass", "--fresh-closure"]')
    root = co(tmp_path, body)
    assert go(root) == 2
    assert "preflight: forbidden flag: step heavy passes --fresh-closure" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------- g3_replay.py

def test_g3_replay_runs_its_preflight_before_any_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    from gates import g3_replay
    from gates.common import GateError, Report
    fixture = next((REPO / "gates" / "fixtures" / "g3").glob("*/target.toml"))
    rep = Report("G3")
    g3_replay.run_preflight(fixture, ["--target", str(fixture)], False, False, rep)
    assert rep.notes == ["preflight: skipped for a fixture target (gates/fixtures)"]

    def stale(s: pf.G3Settings, env: object = None, ledger: object = None) -> list[pf.Check]:
        c = pf.Check("g3-build")
        c.fail(pf.G_STALE, "planted")
        return [c]
    monkeypatch.setattr(pf, "g3_checks", stale)
    real = REPO / "targets" / "custodes.toml"
    with pytest.raises(GateError, match="^preflight refused the G3 run before any unit: preflight G3: stale build"):
        g3_replay.run_preflight(real, ["--target", str(real)], False, False, Report("G3"))


# ------------------------------------------------------------------------------------------------- sabotage

SABOTAGE = {   # reason constant -> the planted case that must be caught once that refusal is disabled
    "R_TOOLCHAIN": "fail_toolchain_version", "R_TOOL_MISSING": "fail_toolchain_no_lake",
    "R_PYTHON": "fail_toolchain_python", "R_UNPINNED": "fail_binary_unpinned", "R_HASH": "fail_binary_hash",
    "R_SHADOW": "fail_binary_shadow", "R_KEY_MISSING": "fail_key_missing", "R_KEY_MODE": "fail_key_mode",
    "R_KEY_HEADER": "fail_key_header", "R_NAMESPACE": "fail_key_namespace",
    "R_RELEASE_SIGNER": "fail_release_signer", "R_TREE_HASH": "fail_tree_no_git",
    "R_GENERATED": "fail_tree_generated_dirty",
    "R_REPORT_LEFT": "fail_tree_report_left", "R_LOCKED": "fail_tree_locked", "R_DISK": "fail_disk_short",
    "R_MEMORY": "fail_memory_over_pool", "R_TIMEOUT": "fail_timeout_undeclared", "R_FLAG": "fail_flag_fresh_closure",
    "R_NOT_COLD": "fail_release_not_cold", "G_STALE": "fail_g3_stale_build",
    "G_EXPORT_DIR": "fail_g3_export_unwritable", "G_FORMAT": "fail_g3_export_format",
    "G_UNIT_MEMORY": "fail_g3_unit_memory", "G_KERNEL": "fail_g3_threads", "G_COVERAGE": "fail_g3_orphan_olean",
    "G_MODE": "fail_g3_mode_fresh_closure", "G_ESTIMATE": "fail_g3_estimate",
    "R_PIN_MISSING": "fail_pin_missing", "R_PIN_MALFORMED": "fail_pin_malformed",
    "R_PIN_WRITABLE": "fail_pin_writable", "R_PIN_INSIDE": "fail_pin_inside_checkout",
    "R_PIN_DIFFERS": "fail_pin_attacker_signers",
    "R_SETUP": "fail_setup_physcheck_missing",   # v0.1.8.1 release fix
    "R_HOLD": "fail_disk_hold",                  # the disk hold (owner, 19 Dec 2026)
    "R_SSH_KEYGEN": "fail_ssh_keygen_untrusted",  # pinning audit item 5
    "R_SCOPE_SENTENCE": "fail_sidecar_scope_missing",   # v0.1.9 step 13a
    "R_DOCS": "fail_docs_stale",   # v0.1.9.1: stale counts, an older version named as the current one
}


def sabotaged_tree(tmp: Path, const: str | None, fail_case: str) -> Path:
    """A copy of the gate code and the package under custodes_sabotage_tmp, with every refusal for `const`
    disabled (None: an unaltered copy, the control), and a fixture folder of the planted case plus one pass case."""
    top = tmp / "custodes_sabotage_tmp"
    (top / "gates" / "replay").mkdir(parents=True)
    for f in ("__init__.py", "common.py", "g0_meta.py", "preflight_check.py"):
        if (REPO / "gates" / f).exists():
            shutil.copy(REPO / "gates" / f, top / "gates" / f)
    shutil.copy(REPO / "gates" / "replay" / "binaries.toml", top / "gates" / "replay" / "binaries.toml")
    shutil.copytree(REPO / "python" / "custodes_cert", top / "python" / "custodes_cert",
                    ignore=shutil.ignore_patterns("*_sabotage_tmp*", "__pycache__"))
    (top / "lean").symlink_to(REPO / "lean")
    src = (top / "python" / "custodes_cert" / "preflight.py").read_text(encoding="utf-8")
    if const is not None:
        pat = f"c.fail({const},"
        assert pat in src, pat
        src = src.replace(pat, f"(lambda *_: None)({const},")
        (top / "python" / "custodes_cert" / "preflight.py").write_text(src, encoding="utf-8")
    fx = top / "gates" / "fixtures" / "preflight"
    for name in (fail_case, "pass_disk"):
        shutil.copytree(FIXTURES / name, fx / name)
    (top / "gates" / "gates.toml").write_text(
        '[[gate]]\nid = "PREFLIGHT"\nscript = "preflight_check.py"\nfixtures = "fixtures/preflight"\n'
        'arg = "--case"\ncase_file = "case.toml"\n', encoding="utf-8")
    return top


def g0(top: Path) -> subprocess.CompletedProcess[str]:
    env = pf.run_env()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, str(top / "gates" / "g0_meta.py"), "--gates",
                           str(top / "gates" / "gates.toml")], capture_output=True, text=True, timeout=600,
                          env=env, check=False)


@pytest.mark.lean_kernel
def test_leanexport_without_a_pin_is_refused(tmp_path: Path) -> None:
    """leanexport is pinned like the kernels (v0.1.8.1 step 8): a pin file without it refuses as not pinned."""
    if shutil.which("lake", path=pf.run_env()["PATH"]) is None:
        pytest.skip("needs the Lean toolchain")
    pins = REPO / "gates" / "replay" / "binaries.toml"
    text = pins.read_text(encoding="utf-8")
    assert "\nleanexport = " in text
    planted = tmp_path / "binaries.toml"
    planted.write_text("\n".join(x for x in text.splitlines() if not x.startswith("leanexport = ")) + "\n",
                       encoding="utf-8")
    c = pf.Check("binaries")
    pf.check_binaries(c, REPO / "lean", planted, pf.run_env())
    assert [f for f in c.findings if f.startswith(pf.R_UNPINNED)] and "leanexport" in " ".join(c.findings), c.findings


@pytest.mark.lean_kernel
def test_sabotage_unpinning_leanexport_is_caught_by_g0(tmp_path: Path) -> None:
    """Drop leanexport from PINNED again (the state before step 8): the planted hash case must be caught."""
    if shutil.which("lake", path=pf.run_env()["PATH"]) is None:
        pytest.skip("needs the Lean toolchain")
    case = "fail_binary_hash_leanexport"
    control = g0(sabotaged_tree(tmp_path / "control", None, case))
    assert control.returncode == 0, control.stdout[-800:]
    top = sabotaged_tree(tmp_path / "sabotaged", None, case)
    p = top / "python" / "custodes_cert" / "preflight.py"
    src = p.read_text(encoding="utf-8")
    old = 'PINNED = ("lean", "leanchecker", "nanoda_bin", "leanexport")'
    assert src.count(old) == 1
    p.write_text(src.replace(old, 'PINNED = ("lean", "leanchecker", "nanoda_bin")'), encoding="utf-8")
    try:
        r = g0(top)
        assert r.returncode == 1 and f"PREFLIGHT fixture {case}:" in r.stdout, r.stdout[-800:]
    finally:
        shutil.rmtree(top)


@pytest.mark.parametrize("const", [pytest.param(c, marks=lean_marks(runs_lean(SABOTAGE[c])))
                                   for c in sorted(SABOTAGE)])
def test_sabotage_of_each_check_is_caught_by_g0(const: str, tmp_path: Path) -> None:
    if const.startswith("G_") or const in ("R_TOOLCHAIN", "R_UNPINNED", "R_HASH", "R_SHADOW"):
        if shutil.which("lake", path=pf.run_env()["PATH"]) is None:
            pytest.skip("needs the Lean toolchain")
    fail_case = SABOTAGE[const]
    control = g0(sabotaged_tree(tmp_path / "control", None, fail_case))
    assert control.returncode == 0, control.stdout[-800:]
    top = sabotaged_tree(tmp_path / "sabotaged", const, fail_case)
    try:
        r = g0(top)
        assert r.returncode == 1, r.stdout[-800:]
        assert f"PREFLIGHT fixture {fail_case}:" in r.stdout, r.stdout[-800:]
    finally:
        shutil.rmtree(top)


def test_pass_ledger_namespace_probed_exactly_when_g3_records() -> None:
    """Wave 3 integration: the preflight probes custodes.passledger/1 when G3 will record to the pass ledger (a G3
    run that is neither a release nor cold), and only then."""
    assert pf.signing_kinds(True, False, {}) == pf.RUN_KINDS + pf.G3_KINDS + pf.LEDGER_KINDS
    assert "passledger" not in pf.signing_kinds(True, True, {})                       # release: cold
    assert "passledger" not in pf.signing_kinds(True, False, {"CUSTODES_COLD": "1"})  # cold run
    assert pf.signing_kinds(False, False, {}) == pf.RUN_KINDS                          # no G3


def test_a_release_asks_whether_the_documents_are_current(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check belongs to every release run, and to no other: a battery on a branch may state older numbers."""
    def named(name: str, _fn: object) -> pf.Check:
        return pf.Check(name)
    monkeypatch.setattr(pf, "timed", named)
    asked = {rel: [c.name for c in pf.general_checks(pf.RunPlan(root=tmp_path, release=rel))] for rel in (True, False)}
    assert "documents" in asked[True] and "documents" not in asked[False]
