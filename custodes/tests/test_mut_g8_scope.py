"""Mutation-killing tests for gates/g8_scope.py:check (tools/mutmut_run.sh, 'gates.g8_scope.*').

G8 is otherwise exercised only through subprocesses (tests/test_runner.py), which mutmut cannot attribute
to a test, so its mutants had no test at all. These call `check` in-process on a tiny self-contained root
and pin the exact violation (rule and message) for each rule a Mutmut certificate can break.

The assertion marked PLANTED-FAULT ANCHOR (the exact text of match()'s refusal below Python 3.13) is the one
tools/mutmut_step.py deletes in its planted check. No other test reaches that refusal, so without it the
mutants that rewrite the message (GateError(None), the XX...XX string) must survive."""
from __future__ import annotations

import codecs
import hashlib
import re
import sys
from pathlib import Path, PosixPath
from typing import ClassVar

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import toolcert  # noqa: E402
from gates import g8_scope  # noqa: E402
from gates.common import GateError  # noqa: E402

STEPS = """schema = "custodes.steps/1"

[tool.mutmut]
pin = "3.10.0"

[[step]]
id = "mutmut"
interpreter = "venv"
scope = { paths = ["gates/*.py", "python/custodes_cert/*.py"], families = ["mutation"] }
"""


def tree(tmp: Path) -> Path:
    root = tmp / "root"
    for rel, body in (("gates/a.py", "A = 1\n"), ("gates/b.py", "B = 2\n"),
                      ("python/custodes_cert/c.py", "C = 3\n"), ("python/check_x.py", "X = 4\n")):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (root / "steps.toml").write_text(STEPS, encoding="utf-8")
    return root


def h(root: Path, rel: str) -> str:
    return hashlib.sha256((root / rel).read_bytes()).hexdigest()


def cert(root: Path, files: list[str] | None = None, checked: int = 4, in_scope: int = 4,
         version: str = "3.10.0", interpreter: str = "venv", gil_off: bool = True,
         families: list[str] | None = None) -> dict[str, object]:
    fs = files if files is not None else ["gates/a.py", "gates/b.py", "python/custodes_cert/c.py"]
    step = {"id": "mutmut", "interpreter": "venv",
            "scope": {"paths": ["gates/*.py", "python/custodes_cert/*.py"], "families": ["mutation"]}}
    result = {"tool": "mutmut", "version": version, "command": ["x"],
              "scope_actual": {"files": {f: h(root, f) for f in fs},
                               "families": families if families is not None else ["mutation"]},
              "coverage": {"checked": checked, "in_scope": in_scope},
              "result": {"pass": checked, "fail": in_scope - checked, "exit": 0}}
    c = toolcert.build(step, result, interpreter=interpreter, gil_off=gil_off, waivers=[], pin="3.10.0",
                       run_id="r1", time="2026-01-01T00:00:00+00:00", config={}, log_head="")
    c["sha256"] = toolcert.digest(c)
    return c


def by_rule(vs: list[g8_scope.V], rule: str) -> list[str]:
    return [v.msg for v in vs if v.rule == rule]


def test_clean_mutmut_certificate_has_no_violation(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert g8_scope.check(cert(root), root) == []


def test_coverage_short(tmp_path: Path) -> None:
    root = tree(tmp_path)
    vs = g8_scope.check(cert(root, checked=3), root)
    assert by_rule(vs, "coverage") == ["checked 3 of 4 in scope"]
    assert [v.item for v in vs] == ["coverage"]
    assert vs[0].value == '{"checked":3,"in_scope":4}'


def test_scope_missing_and_extra(tmp_path: Path) -> None:
    root = tree(tmp_path)
    vs = g8_scope.check(cert(root, files=["gates/a.py", "python/custodes_cert/c.py", "python/check_x.py"]), root)
    assert [(v.rule, v.item, v.msg) for v in vs] == [
        ("scope_missing", "gates/b.py", "declared in scope but not processed (narrowed scope)"),
        ("scope_extra", "python/check_x.py", "processed but not declared (scope creep)"),
        ("out_of_scope", "python/check_x.py", "Mutmut run on a randomized script"),
    ]


def test_family_missing_and_extra(tmp_path: Path) -> None:
    root = tree(tmp_path)
    vs = g8_scope.check(cert(root, families=["other"]), root)
    assert [(v.rule, v.item, v.msg, v.value) for v in vs] == [
        ("scope_missing", "mutation", "family declared in scope but not processed (narrowed scope)",
         "families:mutation"),
        ("scope_extra", "other", "family processed but not declared (scope creep)", "families:other"),
    ]


def test_version_interpreter_gil(tmp_path: Path) -> None:
    root = tree(tmp_path)
    vs = g8_scope.check(cert(root, version="3.9.0"), root)
    assert [(v.rule, v.item, v.msg, v.value) for v in vs] == [
        ("version_pin", "mutmut", "Mutmut version 3.9.0 does not equal pin 3.10.0", "mutmut@3.9.0")]
    vs = g8_scope.check(cert(root, gil_off=False), root)
    assert [(v.rule, v.msg) for v in vs] == [
        ("interpreter", "the GIL was on; the 3.14t venv must run with the GIL off")]
    vs = g8_scope.check(cert(root, interpreter="sage"), root)
    assert [(v.rule, v.item, v.msg) for v in vs] == [
        ("interpreter", "mutmut", "certificate interpreter 'sage' differs from steps.toml's 'venv'"),
        ("interpreter", "mutmut", "interpreter 'sage'; Mutmut must run on the 3.14t venv")]


def test_stale_and_tampered(tmp_path: Path) -> None:
    root = tree(tmp_path)
    c = cert(root)
    (root / "gates" / "a.py").write_text("A = 99\n", encoding="utf-8")
    assert [(v.rule, v.item, v.msg) for v in g8_scope.check(c, root)] == [
        ("stale_hash", "gates/a.py", "sha256 in the certificate does not match the current tree (stale certificate)")]
    c["version"] = "3.10.0 "
    vs = g8_scope.check(c, root)
    assert vs[0].rule == "sha256" and vs[0].item == "toolcert.json"
    assert vs[0].msg == "certificate sha256 does not match its canonical content (tampered)"


# ---------- every rule of `check`, on generic certificates (any tool) ----------

def generic(root: Path, tool: str, files: list[str], *, step: str = "s", pin: str = "1",
            version: str = "1", interpreter: str = "venv", gil_off: bool = True,
            declared: dict[str, object] | None = None, actual_extra: dict[str, object] | None = None,
            ) -> dict[str, object]:
    scope = declared if declared is not None else {"paths": files}
    result = {"tool": tool, "version": version, "command": ["x"],
              "scope_actual": {"files": {f: h(root, f) if (root / f).is_file() else "0" * 64 for f in files},
                               **(actual_extra or {})},
              "coverage": {"checked": 1, "in_scope": 1}, "result": {"pass": 1, "fail": 0, "exit": 0}}
    c = toolcert.build({"id": step, "interpreter": interpreter, "scope": scope}, result, interpreter=interpreter,
                       gil_off=gil_off, waivers=[], pin=pin, run_id="r1", time="2026-01-01T00:00:00+00:00",
                       config={}, log_head="")
    c["sha256"] = toolcert.digest(c)
    return c


def registry(root: Path, tool: str, pin: str | None, scope: str, interpreter: str = "venv", step: str = "s") -> None:
    head = f'[tool.{tool}]\npin = "{pin}"\n\n' if pin is not None else ""
    (root / "steps.toml").write_text(f'{head}[[step]]\nid = "{step}"\ninterpreter = "{interpreter}"\n'
                                     f"scope = {scope}\n", encoding="utf-8")


def rows(vs: list[g8_scope.V]) -> list[tuple[str, str, str, str | None]]:
    return [(v.rule, v.item, v.msg, v.value) for v in vs]


def test_registry_rules(tmp_path: Path) -> None:
    root = tree(tmp_path)
    c = generic(root, "mypy", ["gates/a.py"])
    (root / "steps.toml").unlink()
    assert rows(g8_scope.check(c, root)) == [
        ("registry", "steps.toml", "no step registry at the root; the declared scope cannot be checked", None)]
    registry(root, "mypy", "1", '{ paths = ["gates/a.py"] }', step="other")
    assert rows(g8_scope.check(c, root)) == [("registry", "s", "step is not in steps.toml", None)]
    registry(root, "mypy", "1", '{ paths = ["gates/b.py"] }')
    assert rows(g8_scope.check(c, root)) == [
        ("registry", "s", "scope_declared differs from the scope in steps.toml", None)]
    registry(root, "mypy", "1", '{ paths = ["gates/a.py"] }', interpreter="node")
    assert rows(g8_scope.check(c, root)) == [
        ("interpreter", "s", "certificate interpreter 'venv' differs from steps.toml's 'node'", None)]
    registry(root, "mypy", None, '{ paths = ["gates/a.py"] }')
    assert rows(g8_scope.check(c, root)) == [("registry", "mypy", "steps.toml has no [tool.mypy] pin", None)]
    registry(root, "mypy", "2", '{ paths = ["gates/a.py"] }')
    assert rows(g8_scope.check(c, root)) == [
        ("registry", "mypy", "certificate pin 1 differs from steps.toml's 2", None)]
    registry(root, "mypy", "1", '{ paths = ["gates/a.py"] }')
    assert g8_scope.check(c, root) == []


def test_unmatched_pattern_and_items(tmp_path: Path) -> None:
    root = tree(tmp_path)
    decl: dict[str, object] = {"paths": ["gates/a.py", "nope/*.py"], "items": ["i1", "i2"]}
    registry(root, "z3", "1", '{ paths = ["gates/a.py", "nope/*.py"], items = ["i1", "i2"] }')
    c = generic(root, "z3", ["gates/a.py"], declared=decl, actual_extra={"items": ["i2", "i3"]})
    assert rows(g8_scope.check(c, root)) == [
        ("scope_missing", "nope/*.py", "declared path matches no file in the tree", "paths:nope/*.py"),
        ("scope_missing", "i1", "item declared in scope but not processed (narrowed scope)", "items:i1"),
        ("scope_extra", "i3", "item processed but not declared (scope creep)", "items:i3")]


def test_z3_families(tmp_path: Path) -> None:
    root = tree(tmp_path)
    fams = ["farkas", "inverse", "posdef", "unique_solve"]
    registry(root, "z3", "1", '{ paths = ["gates/a.py"], families = ["farkas", "inverse", "posdef", "unique_solve"] }')
    c = generic(root, "z3", ["gates/a.py"], declared={"paths": ["gates/a.py"], "families": fams},
                actual_extra={"families": fams})
    assert rows(g8_scope.check(c, root)) == [
        ("out_of_scope", "inverse", "Z3 run on family inverse; Z3 is allowed only on f0, farkas, games, imaging, lp, moderation, posdef, sat, unique_solve, voting",
         "families:inverse")]


def test_mutmut_outside_custodes_cert_and_gates(tmp_path: Path) -> None:
    root = tree(tmp_path)
    (root / "tools").mkdir()
    (root / "tools" / "t.py").write_text("T = 1\n", encoding="utf-8")
    registry(root, "mutmut", "1", '{ paths = ["tools/t.py", "gates/a.py", "python/check_x.py"] }')
    c = generic(root, "mutmut", ["tools/t.py", "gates/a.py", "python/check_x.py"])
    assert rows(g8_scope.check(c, root)) == [
        ("out_of_scope", "python/check_x.py", "Mutmut run on a randomized script", None),
        ("out_of_scope", "tools/t.py", "Mutmut run outside custodes_cert and gates", None)]


def test_allow_only_tools(tmp_path: Path) -> None:
    root = tree(tmp_path)
    for tool, ok in (("jaxtyping", "python/check_marginal.py"), ("pint", "python/check_mediation_example.py")):
        (root / ok).write_text("X = 1\n", encoding="utf-8")
        registry(root, tool, "1", f'{{ paths = ["{ok}", "gates/a.py"] }}')
        c = generic(root, tool, [ok, "gates/a.py"])
        allowed = ", ".join(g8_scope.ALLOW_ONLY[tool])
        name = g8_scope.NAMES[tool]
        assert rows(g8_scope.check(c, root)) == [
            ("out_of_scope", "gates/a.py", f"{name} is allowed only on {allowed}", None)]
    assert g8_scope.ALLOW_ONLY == {"jaxtyping": ("python/check_marginal.py", "python/check_posters.py"),
                                   "pint": ("python/check_mediation_example.py",)}


def test_beartype_in_the_shipped_package(tmp_path: Path) -> None:
    root = tree(tmp_path)
    pkg = root / "python" / "custodes_cert"
    (pkg / "d.py").write_text("from beartype.claw import beartype_this_package\n", encoding="utf-8")
    (pkg / "e.py").write_text("def broken(:\n", encoding="utf-8")
    (pkg / "f.py").write_text("from . import c\nimport beartypes\n", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\ndependencies = ["Beartype>=0.1"]\n[project.optional-dependencies]\nx = ["beartype"]\n'
        '[tool.maturin]\npython-source = "python"\nmodule-name = "custodes_cert"\n', encoding="utf-8")
    registry(root, "beartype", "1", '{ paths = ["gates/a.py"] }')
    c = generic(root, "beartype", ["gates/a.py"])
    assert rows(g8_scope.check(c, root)) == [
        ("out_of_scope", "pyproject.toml", "Beartype in the shipped package: dependency 'Beartype>=0.1'", None),
        ("out_of_scope", "pyproject.toml", "Beartype in the shipped package: dependency 'beartype'", None),
        ("out_of_scope", "python/custodes_cert/d.py",
         "Beartype in the shipped package: this file imports beartype", None),
        ("out_of_scope", "python/custodes_cert/e.py", "shipped file does not parse; cannot rule out Beartype", None)]


def test_imports_beartype(tmp_path: Path) -> None:
    cases = {"import beartype\n": True, "import os, beartype.door\n": True, "from beartype import x\n": True,
             "from beartype.door import is_bearable\n": True, "import beartypes\n": False,
             "from . import beartype\n": False, "x = 'import beartype'\n": False, "def f(:\n": None,
             "from .beartype import x\n": True}   # relative module named beartype: refused (fail closed)
    for i, (src, want) in enumerate(cases.items()):
        p = tmp_path / f"m{i}.py"
        p.write_text(src, encoding="utf-8")
        assert g8_scope.imports_beartype(p) is want, src
    p = tmp_path / "bin.py"
    p.write_bytes(b"\xff\xfe\x00")
    assert g8_scope.imports_beartype(p) is None


def test_shipped_files(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert g8_scope.shipped_files(root) == []                                   # no pyproject
    (root / "pyproject.toml").write_text("[tool.other]\n", encoding="utf-8")
    assert g8_scope.shipped_files(root) == []                                   # no maturin table
    (root / "pyproject.toml").write_text('[tool.maturin]\nmodule-name = "nope"\n', encoding="utf-8")
    assert g8_scope.shipped_files(root) == []                                   # package dir missing
    (root / "pyproject.toml").write_text('[tool.maturin]\npython-source = "python"\nmodule-name = "custodes_cert"\n',
                                         encoding="utf-8")
    sub = root / "python" / "custodes_cert" / "sub"
    sub.mkdir()
    (sub / "z.py").write_text("Z = 1\n", encoding="utf-8")
    assert g8_scope.shipped_files(root) == [root / "python/custodes_cert/c.py", sub / "z.py"]
    (root / "pyproject.toml").write_text('[tool.maturin]\nmodule-name = "gates"\n', encoding="utf-8")
    assert g8_scope.shipped_files(root) == [root / "gates/a.py", root / "gates/b.py"]   # python-source "."


def test_separate_interpreters(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert g8_scope.SEPARATE == {"sage": {"sage"}, "crosshair": {"subprocess"}, "cadabra": {"cadabra"},
                                 "clippy": {"cargo"}, "pyright": {"node"}}
    registry(root, "sage", "1", '{ paths = ["gates/a.py"] }', interpreter="venv")
    c = generic(root, "sage", ["gates/a.py"])
    assert rows(g8_scope.check(c, root)) == [
        ("interpreter", "sage", "Sage ran in interpreter 'venv'; it must run in ['sage'], never imported into "
                                "the 3.14t process", None)]
    registry(root, "sage", "1", '{ paths = ["gates/a.py"] }', interpreter="sage")
    assert g8_scope.check(generic(root, "sage", ["gates/a.py"], interpreter="sage", gil_off=False), root) == []
    registry(root, "pint", "1", '{ paths = ["python/check_x.py"] }', interpreter="venv")
    (root / "python" / "check_mediation_example.py").write_text("M = 1\n", encoding="utf-8")
    registry(root, "pint", "1", '{ paths = ["python/check_mediation_example.py"] }')
    c = generic(root, "pint", ["python/check_mediation_example.py"], gil_off=False)
    assert rows(g8_scope.check(c, root)) == [
        ("interpreter", "pint", "the GIL was on; the 3.14t venv must run with the GIL off", None)]


def test_stale_paths(tmp_path: Path) -> None:
    root = tree(tmp_path)
    registry(root, "mypy", "1", '{ paths = ["gates/a.py"] }')
    c = generic(root, "mypy", ["gates/a.py"])
    files = c["scope_actual"]
    assert isinstance(files, dict)
    files["files"] = {"gates/a.py": h(root, "gates/a.py"), "gates/gone.py": "0" * 64, "/etc/x.py": "0" * 64,
                      "../x.py": "0" * 64}
    c["sha256"] = toolcert.digest(c)
    got = [r for r in rows(g8_scope.check(c, root)) if r[0] == "stale_hash"]
    assert got == [
        ("stale_hash", "../x.py", "path is absolute or leaves the root", None),
        ("stale_hash", "/etc/x.py", "path is absolute or leaves the root", None),
        ("stale_hash", "gates/gone.py", "file in the certificate is missing from the current tree (stale certificate)",
         None)]


def test_helpers(tmp_path: Path) -> None:
    assert g8_scope.match("gates/a.py", "gates/*.py") and not g8_scope.match("gates/x/a.py", "gates/a.py")
    assert g8_scope.match("gates/x/y/a.py", "gates/**") and g8_scope.match("gates/a.py", "gates/**/*.py")
    assert not g8_scope.match("python/a.py", "gates/**")
    assert g8_scope.safe_rel(tmp_path, "a/b.py") == tmp_path / "a/b.py"
    assert g8_scope.safe_rel(tmp_path, "") is None and g8_scope.safe_rel(tmp_path, "/a") is None
    assert g8_scope.safe_rel(tmp_path, "a/../b") is None
    root = tree(tmp_path)
    (root / "gates" / "sub").mkdir()
    (root / "gates" / "sub" / "s.py").write_text("S = 1\n", encoding="utf-8")
    assert g8_scope.declared_files(root, {"paths": ["gates/**/*.py"], "exclude": ["gates/sub/**"]}) == \
        {"gates/a.py", "gates/b.py"}
    assert g8_scope.declared_files(root, {"paths": ["gates"]}) == set()          # a directory is not a file
    assert g8_scope.declared_files(root, {}) == set()
    assert g8_scope.unmatched_patterns(root, {"paths": ["gates/*.py", "gates", "x/*.py"]}) == ["gates", "x/*.py"]
    assert g8_scope.unmatched_patterns(root, {}) == []
    assert g8_scope.find_root(root / "gates" / "sub") == root
    (root / "steps.toml").unlink()
    (root / "custodiet.toml").write_text("", encoding="utf-8")
    assert g8_scope.find_root(root / "gates") == root
    assert g8_scope.MUTMUT_ALLOWED == ("python/custodes_cert/**", "gates/**")
    assert g8_scope.RANDOMIZED == ("python/check_*.py",)
    assert g8_scope.Z3_FAMILIES == {"unique_solve", "posdef", "farkas", "lp", "games", "moderation", "voting", "sat", "f0",
                                    "imaging"}
    assert g8_scope.V("r", "i", "m").line("st") == "[st] r i: m"


# ---------- defaults, fallbacks and refusals ----------

def test_match_needs_python_3_13(monkeypatch: pytest.MonkeyPatch) -> None:
    # 3.13 already has PurePosixPath.full_match; an older interpreter fails closed with this exact message
    monkeypatch.setattr(sys, "version_info", (3, 13, 0, "final", 0))
    ok = g8_scope.match("gates/x/a.py", "gates/**")
    monkeypatch.setattr(sys, "version_info", (3, 12, 9, "final", 0))
    with pytest.raises(GateError) as ei:
        g8_scope.match("gates/x/a.py", "gates/**")
    plain = g8_scope.match("gates/a.py", "gates/*.py")   # no "**": fnmatch, any version
    monkeypatch.undo()
    assert ok and plain
    assert str(ei.value) == "pattern 'gates/**' needs PurePosixPath.full_match (Python 3.13+)"   # PLANTED-FAULT ANCHOR


def test_find_root_refusal(tmp_path: Path) -> None:
    start = tmp_path / "nothing" / "here"
    start.mkdir(parents=True)
    with pytest.raises(GateError, match="^" + re.escape(f"no steps.toml or custodiet.toml at or above {start}") + "$"):
        g8_scope.find_root(start)


def test_shipped_files_without_a_tool_table(tmp_path: Path) -> None:
    root = tree(tmp_path)
    (root / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    assert g8_scope.shipped_files(root) == []


class SpyPath(PosixPath):
    """A real Path whose read_text records the encoding it was asked for."""
    seen: ClassVar[list[str | None]] = []

    def read_text(self, encoding: str | None = None, errors: str | None = None) -> str:
        SpyPath.seen.append(encoding)
        return super().read_text(encoding=encoding, errors=errors)


def test_imports_beartype_reads_utf8_whatever_the_locale(tmp_path: Path) -> None:
    p = SpyPath(tmp_path / "m.py")
    p.write_text("import beartype\n", encoding="utf-8")
    SpyPath.seen.clear()
    assert g8_scope.imports_beartype(p) is True
    assert len(SpyPath.seen) == 1
    enc = SpyPath.seen[0]
    assert enc is not None and codecs.lookup(enc).name == "utf-8"


def test_tool_without_a_display_name(tmp_path: Path) -> None:
    root = tree(tmp_path)
    registry(root, "mypy", "1", '{ paths = ["gates/a.py"] }')
    assert "mypy" not in g8_scope.NAMES
    c = generic(root, "mypy", ["gates/a.py"], version="2")
    assert rows(g8_scope.check(c, root)) == [
        ("version_pin", "mypy", "mypy version 2 does not equal pin 1", "mypy@2")]
    c = generic(root, "mypy", ["gates/a.py"], interpreter="node")
    registry(root, "mypy", "1", '{ paths = ["gates/a.py"] }', interpreter="node")
    assert rows(g8_scope.check(c, root)) == [
        ("interpreter", "mypy", "interpreter 'node'; mypy must run on the 3.14t venv", None)]


def test_registry_step_without_a_scope(tmp_path: Path) -> None:
    root = tree(tmp_path)
    (root / "steps.toml").write_text('[tool.mypy]\npin = "1"\n\n[[step]]\nid = "s"\ninterpreter = "venv"\n',
                                     encoding="utf-8")
    c = generic(root, "mypy", [], declared={})
    assert c["scope_declared"] == {}
    assert g8_scope.check(c, root) == []


def test_scope_actual_without_families_or_items(tmp_path: Path) -> None:
    # a certificate read from disk need not carry the optional keys; check() must treat them as empty
    root = tree(tmp_path)
    registry(root, "z3", "1", '{ paths = ["gates/a.py"] }')
    c = generic(root, "z3", ["gates/a.py"])
    act = c["scope_actual"]
    assert isinstance(act, dict)
    del act["families"], act["items"]
    c["sha256"] = toolcert.digest(c)
    assert g8_scope.check(c, root) == []


def test_beartype_pyproject_without_project_or_dependencies(tmp_path: Path) -> None:
    root = tree(tmp_path)
    registry(root, "beartype", "1", '{ paths = ["gates/a.py"] }')
    c = generic(root, "beartype", ["gates/a.py"])
    for body in ("[tool.other]\n", '[project]\nname = "x"\n', '[project]\ndependencies = ["numpy"]\n',
                 '[project]\n[project.optional-dependencies]\nx = ["numpy"]\n'):
        (root / "pyproject.toml").write_text(body, encoding="utf-8")
        assert g8_scope.check(c, root) == [], body
