"""Two static checks of the advanced self-test's inputs. Both defects cost a full run on 22 December 2026: a planted
fault whose text was no longer in the paper, and a Cadabra launcher that saw only its own checkout's sympy.

And the self-test's reading of the Rust re-check (repair A3 of step AR): a wrong certificate it accepts and a correct
one it contradicts are problems, whatever the family of the certificate; a missing re-check is not."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:   # the type target is 3.10 (pyproject); the tests run on 3.14t
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError("tomllib needs Python 3.11 or later")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import selftest, specs  # noqa: E402

analyse = selftest._analyse  # pyright: ignore[reportPrivateUsage]
report = selftest._report  # pyright: ignore[reportPrivateUsage]


def missing_sites(root: Path) -> list[str]:
    """The planted faults of the manifest whose text is not in the file they change."""
    man = toml_loads((root / "docs" / "explainer" / "claims.toml").read_text(encoding="utf-8"))
    return [m["id"] for m in man["mutant"] if "find" in m and "file" in m
            and m["find"] not in (root / m["file"]).read_text(encoding="utf-8")]


def test_every_planted_fault_has_its_site() -> None:
    assert missing_sites(ROOT) == []


def test_a_stale_site_is_named(tmp_path: Path) -> None:
    d = tmp_path / "docs" / "explainer"
    d.mkdir(parents=True)
    (d / "p.tex").write_text("14,832 checks", encoding="utf-8")
    entry = '[[mutant]]\nid = "{}"\nfile = "docs/explainer/p.tex"\nfind = "{}"\n'
    (d / "claims.toml").write_text(entry.format("current", "14,832") + entry.format("stale", "14,767"),
                                   encoding="utf-8")
    assert missing_sites(tmp_path) == ["stale"]


@pytest.mark.parametrize("where", ["checkout", "shared", "none"])
def test_cadabra_launcher_finds_sympy(tmp_path: Path, where: str) -> None:
    """The launcher uses the checkout's sympy, else the shared one, and installs only when neither exists."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("needs bash")
    here, cache, bin_ = tmp_path / "cadabra", tmp_path / "cache", tmp_path / "bin"
    for d in (here, cache, bin_):
        d.mkdir()
    text = (ROOT / "cadabra" / "run.sh").read_text(encoding="utf-8")
    assert text.count("exec env -i PATH=/usr/bin:/bin") == 1
    (here / "run.sh").write_text(text.replace("exec env -i PATH=/usr/bin:/bin", "exec echo"), encoding="utf-8")
    (bin_ / "python3.12").write_text('#!/bin/sh\necho "install $*"\n', encoding="utf-8")
    (bin_ / "python3.12").chmod(0o755)
    own, shared = here / ".py312", cache / "custodes" / "cadabra-py312"
    if where != "none":
        (shared / "sympy").mkdir(parents=True)
    if where == "checkout":
        (own / "sympy").mkdir(parents=True)
    env = {**os.environ, "XDG_CACHE_HOME": str(cache), "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run([bash, str(here / "run.sh")], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert f"CADABRA_SYMPY={shared if where == 'shared' else own} " in r.stdout
    assert ("install" in r.stdout) == (where == "none")


KERNEL: selftest.KernelInfo = {"ran": True, "why": "stand-in"}
NONE_FOR_IT = "no Rust re-check for Q.inverse"


def one(family: str, should_accept: bool, exit_code: int, msg: str) -> selftest.Result:
    """One certificate as the self-test holds it: validate and check behave as designed, the re-check as given."""
    designed: selftest.LayerOut = {"exit": 0 if should_accept else 1, "msg": ""}
    return {"cert": "inverse", "spec_id": "Q.inverse", "family": family, "label": "planted",
            "should_accept": should_accept, "why_true": "planted" if should_accept and family != "A" else None,
            "layers": {"validate": designed, "recheck": {"exit": exit_code, "msg": msg}, "check": designed}}


@pytest.mark.parametrize("family, should_accept, exit_code, msg, expected, got", [
    ("numeric", False, 0, "PASS", "refuse", "accept"),       # wrong certificates the re-check accepts
    ("semantic", False, 0, "PASS", "refuse", "accept"),
    ("integrity", False, 0, "PASS", "refuse", "accept"),
    ("A", True, 1, "not_inverse: row 0", "accept or no verdict", "contradicted"),        # correct ones it contradicts
    ("numeric", True, 1, "not_inverse: row 0", "accept or no verdict", "contradicted"),
    ("semantic", True, 1, "not_inverse: row 0", "accept or no verdict", "contradicted"),
    ("A", True, 1, NONE_FOR_IT, "accept or no verdict", "contradicted"),     # exit 1 decides, whatever the text says
    ("A", True, 2, "schema: missing key B", "accept or no verdict", "not decided (exit 2)"),   # refused by form
    ("numeric", True, 2, "timeout", "accept or no verdict", "not decided (exit 2)"),
    ("A", True, 101, "thread 'main' panicked", "accept or no verdict", "not decided (exit 101)"),
    ("semantic", True, -9, "", "accept or no verdict", "not decided (exit -9)"),               # killed
])
def test_a_wrong_recheck_answer_is_a_problem(family: str, should_accept: bool, exit_code: int, msg: str,
                                             expected: str, got: str) -> None:
    summary, problems, _ = analyse([one(family, should_accept, exit_code, msg)], selftest.LAYERS, [], KERNEL, 0.0)
    assert problems == [{"where": "recheck", "cert": "inverse", "label": "planted", "family": family,
                         "expected": expected, "got": got, "why": msg}]
    assert not summary["passed"] and summary["bottom_line"].startswith("SELFTEST FAIL: 1 result(s)")


@pytest.mark.parametrize("family, should_accept, exit_code, msg, no_verdict", [
    ("numeric", False, 1, "not_inverse: row 0", 0),          # exit 1 and exit 2 are refusals of a wrong certificate
    ("schema", False, 2, "schema: missing key B", 0),
    ("numeric", False, 2, NONE_FOR_IT, 1),                   # an older program: no verdict, never a problem
    ("A", True, 2, NONE_FOR_IT, 1),
    ("numeric", True, 2, NONE_FOR_IT, 1),
    ("A", True, 0, "PASS", 0),
    ("numeric", True, 0, "PASS", 0),
])
def test_a_designed_recheck_answer_is_no_problem(family: str, should_accept: bool, exit_code: int, msg: str,
                                                 no_verdict: int) -> None:
    summary, problems, _ = analyse([one(family, should_accept, exit_code, msg)], selftest.LAYERS, [], KERNEL, 0.0)
    assert problems == [] and summary["passed"]
    assert summary["layers"]["recheck"]["no_verdict"] == no_verdict


@pytest.mark.parametrize("wrong_exit, true_exit, code, named", [
    (1, 0, 0, None),
    (0, 0, 1, "| numeric wrong | refuse | accept |"),
    (1, 1, 1, "| numeric true | accept or no verdict | contradicted |"),
])
def test_the_selftest_fails_on_a_planted_recheck_answer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_exit: int, true_exit: int, code: int,
        named: str | None) -> None:
    """The whole self-test, two variants per certificate (a wrong one and one that stays true) and a stand-in for the
    program under test: for one certificate its re-check answers as planted, for all others as designed."""
    planted = sorted(selftest.CERTS.glob("*.json"))[0].stem

    def installed(exe: str) -> list[selftest.EnvRow]:
        return [{"check": "bundled known-correct certificates", "ok": True, "detail": exe}]

    def two(cert: selftest.Cert) -> list[tuple[str, str, selftest.Cert]]:
        return [("numeric", f"numeric {kind}", {**cert, "planted": kind}) for kind in ("wrong", "true")]

    def truth(cert: str, label: str) -> str | None:
        return f"{cert}: planted" if label == "numeric true" else None

    def program(exe: str, root: str | None, layer: str, path: Path) -> selftest.LayerOut:
        kind = json.loads(path.read_text(encoding="utf-8")).get("planted")
        if layer == "recheck" and path.name.startswith(f"{planted}__") and kind is not None:
            return {"exit": wrong_exit if kind == "wrong" else true_exit, "msg": "planted answer"}
        return {"exit": 1 if kind == "wrong" else 0, "msg": "as designed"}

    replaced: dict[str, Callable[..., object]] = {
        "variants": two, "_run": program, "_env_checks": installed, "still_true": truth}
    for name, fn in replaced.items():
        monkeypatch.setattr(selftest, name, fn)
    assert selftest.main(["--exe", "stand-in", "--no-kernel", "--quiet", "--out", str(tmp_path)]) == code
    text = (tmp_path / "custodiet-selftest-report.md").read_text(encoding="utf-8")
    rows = [ln for ln in text.splitlines() if ln.startswith("| recheck |") and "planted answer" in ln]
    assert rows == ([] if named is None else [f"| recheck | {planted} {named} planted answer |"])


def test_the_report_says_what_the_recheck_covers() -> None:
    """The report says that the re-check covers every certificate kind: the Rust table has the registry's kinds."""
    r = one("A", True, 0, "PASS")
    summary, problems, by_design = analyse([r], selftest.LAYERS, [], KERNEL, 0.0)
    text = report([r], selftest.LAYERS, summary, problems, by_design, [], "stand-in")
    assert "It covers every certificate kind and is advisory: only the Lean kernel decides." in text
    assert "or a correct one it contradicts or fails to decide, is a result that did not match the design" in text
    table = (ROOT / "rust" / "custodes-check" / "src" / "recheck.rs").read_text(encoding="utf-8")
    table = table[table.index("pub const RECHECKED"):]
    assert set(re.findall(r'\("([^"]+)", ', table[:table.index("\n];")])) == set(specs.SPECS)
