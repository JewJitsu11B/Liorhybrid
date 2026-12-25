"""`lemmacert.certify` through the real gates/g3_replay.check_export (R040; broken on main from PR 63 to v0.1.9, because the
only test replaced that function). Without Lean: the export is the committed fixture, the .olean digest list is made from
it, and the two kernels are small scripts that answer as the real ones do. The tests marked lean_kernel run the real
toolchain, and one of them the real kernels."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO / "python"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custodes_cert import api, certhook, certstore, lemmacert, run, schema, sign  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import GateError, run as real_run  # noqa: E402
from tools import library_promote  # noqa: E402

EXPORT = REPO / "gates" / "fixtures" / "declledger" / "_export" / "x.ndjson"
ROOT: g3.Name = ("twice_zero",)
KERNEL = '''#!{python}
import json, os, sys
from pathlib import Path
name, how = Path(sys.argv[0]).name, os.environ.get("FAKE_KERNEL", "")
assert os.environ.get("CUSTODES_COLD") == "1" and not Path(os.environ["CUSTODES_SIGNING_KEY"]).exists()
if how == name:
    sys.exit(name + " says no")
if name == "leanchecker":
    print("Lean default kernel accepts the solution")
else:
    sys.path[:0] = {path}
    from gates import g3_replay as g3
    n = len(g3.scan_export(Path(json.loads(Path(sys.argv[1]).read_text())["export_file_path"]))["decls"])
    print(f"Checked {{n - (how == 'short')}} declarations with no typechecker errors")
'''
Rows = dict[g3.Name, tuple[str, str, str]]
SAID: dict[str, Any] = {"hash": "1", "pp": "2 + 2 = 4", "full": "@Eq.{1} Nat ...", "kind": "theorem", "module": "M",
                        "levels": []}
TWO_PARTS = EXPORT.read_bytes().replace(b'"pre":0,"str":"twice_zero"', b'"pre":1,"str":"twice_zero"')    # Nat.twice_zero
ONE_PART = EXPORT.read_bytes().replace(b'"str":"twice_zero"', b'"str":"Nat.twice_zero"')                 # «Nat.twice_zero»
WITH_AXIOM = EXPORT.read_bytes() + (b'{"in":115,"str":{"pre":0,"str":"propext"}}\n'
                                    b'{"axiom":{"isUnsafe":false,"levelParams":[],"name":115,"type":482}}\n')


def _as_it_is(d: Rows) -> None:
    """The .olean digest list agrees with the export."""


@pytest.fixture()
def lemma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """certify("twice_zero") with everything that needs Lean replaced, and check_export and cross_check as they are."""
    tools = tmp_path / "tools"
    tools.mkdir()
    for n in ("lean", "leanchecker", "nanoda_bin"):
        (tools / n).write_text(KERNEL.format(python=sys.executable, path=[str(REPO / "python"), str(REPO)]))
        (tools / n).chmod(0o755)
    key = tmp_path / "a key"
    key.write_text("k")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(key))        # certify must not reach it
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp_path / "owner"))
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
    real: dict[str, Any] = {n: getattr(g3, n) for n in ("tool", "lean_path", "export_modules", "olean_digests")}
    core = tmp_path / "lib" / "lean"            # beside tools/, as a toolchain has it beside bin/
    for m in ("Init", "Lake", "Lean", "Std"):
        (core / m).mkdir(parents=True)
    box = SimpleNamespace(store=tmp_path / "store", owner=tmp_path / "owner", olean="", digests=_as_it_is, said=SAID,
                          export=EXPORT.read_bytes(), root=ROOT, reads=[], fails="", writes=False, project=tmp_path / "project",
                          path=f"{tmp_path / 'project'}:{core}")

    def grun(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        """Two programs run through it: STATEMENT, and lean on the root module. One that fails writes nothing, but for `writes`."""
        failed = bool(box.fails) and box.fails in cmd
        if "--run" in cmd and (box.writes or not failed):
            i = cmd.index("--run")
            box.reads.append((cmd, Path(cmd[i + 1]).read_text(encoding="utf-8")))
            if box.said is not None:
                Path(cmd[i + 2]).write_text(json.dumps(box.said))
        return subprocess.CompletedProcess(cmd, int(failed), "", "error: said by Lean" if failed else "")

    def export(host: Path, mods: list[str], extra: Path | None, out: Path, roots: Path) -> None:
        out.write_bytes(box.export)
        roots.write_text(json.dumps(list(box.root)) + "\n")
        Path(f"{roots}.skipped").write_text("")

    def digests(host: Path, mods: list[str], extra: Path | None, out: Path, work: Path) -> None:
        assert mods == ["AlexLemma"] and extra is not None
        made_from = work / "olean.ndjson"
        made_from.write_bytes(box.export)
        d: Rows = dict(g3.digest_export(made_from))
        box.digests(d)
        out.write_text("".join("\t".join([json.dumps(list(n)), "R" if n == box.root else "C", *v]) + "\n" for n, v in d.items()))

    def olean(label: str, host: Path, mods: list[str], extra: Path | None, fresh: bool, rep: Any, work: Path) -> None:
        assert mods == ["AlexLemma"] and not fresh
        if box.olean:
            rep.fail(box.olean)

    def pins_hold(*_: Any) -> bool:
        return True

    def lean_path(*_: Any) -> str:
        path: str = box.path
        return path

    def certify(decl: str = "twice_zero") -> dict[str, Any]:
        return lemmacert.certify(decl, [], box.store)

    def tool(host: Path, name: str) -> str:
        return str(tools / name)

    def uncapped(cmd: list[str], cap: str) -> list[str]:
        return cmd
    monkeypatch.setattr("gates.common.run", grun)
    monkeypatch.setattr(g3, "check_pins", pins_hold)
    monkeypatch.setattr(g3, "tool", tool)
    monkeypatch.setattr(g3, "lean_path", lean_path)
    monkeypatch.setattr(g3, "_cap", uncapped)
    monkeypatch.setattr(g3, "export_modules", export)
    monkeypatch.setattr(g3, "olean_digests", digests)
    monkeypatch.setattr(g3, "check_olean", olean)
    monkeypatch.setattr(run, "WORK", tmp_path / "root" / ".work" / "certs")      # where a note of a failure goes
    box.certify = certify

    def with_lean() -> None:
        """The real lean, exporter and .olean digests; both kernels stay the small scripts."""
        def real_lean(host: Path, name: str) -> str:
            path: str = real["tool"](host, name) if name == "lean" else tool(host, name)
            return path

        def no_cap(cap: str) -> str:
            return ""
        monkeypatch.setattr("gates.common.run", real_run)
        monkeypatch.setattr(g3, "_cap_prefix", no_cap)
        for n in ("lean_path", "export_modules", "olean_digests"):
            monkeypatch.setattr(g3, n, real[n])
        monkeypatch.setattr(g3, "tool", real_lean)
    box.with_lean = with_lean
    return box


def test_a_new_certificate_is_made_and_holds(lemma: SimpleNamespace) -> None:
    env = dict(os.environ)
    r = lemma.certify()
    assert r["verdict"] == "PASS", r
    c = json.loads(Path(r["certificate"]).read_text())
    assert lemmacert.audit(c) == [] and c["trust"] == "kernel+replay" and c["replay"]["findings"] == []
    assert any("export agrees with .olean on" in n for n in c["replay"]["notes"])       # the check PR 63 added has run
    assert any(n.endswith(lemmacert.KERNELS_NOTE) for n in c["replay"]["notes"])
    assert lemmacert.reuse("twice_zero", c["statement"], c["pins"], lemma.store, None)["verdict"] == "REUSED"
    assert {k: c[k] for k in ("statement_pp", "statement_full", "module", "kind", "axioms")} == {
        "statement_pp": SAID["pp"], "statement_full": SAID["full"], "module": "M", "kind": "theorem", "axioms": []}
    assert dict(os.environ) == env                          # the environment of the check does not outlive it


def test_the_theorem_itself_must_be_in_the_export(lemma: SimpleNamespace) -> None:
    """A notation of the project can make `@DECL` in the root module another term. Both kernels then accept the closure of
    that term, and nobody has checked DECL (B1 of the check of 27f55e2)."""
    def refused(r: dict[str, Any]) -> bool:
        return (r["verdict"], r["certificate"], r["findings"]) == ("REJECT", None, [
            "lemma Nat.twice_zero: the export that the kernels read does not hold this declaration"])
    assert refused(lemma.certify("Nat.twice_zero"))         # the export holds twice_zero
    lemma.export, lemma.root = ONE_PART, ("Nat.twice_zero",)
    assert refused(lemma.certify("Nat.twice_zero"))         # a name of one part that is only written the same
    assert not (lemma.store / "lemmas").exists()
    lemma.export, lemma.root = TWO_PARTS, ("Nat", "twice_zero")
    assert lemma.certify("Nat.twice_zero")["verdict"] == "PASS"


def test_the_axioms_are_those_of_the_export(lemma: SimpleNamespace) -> None:
    """What the kernels read, not what a command prints: a macro of the project can rewrite `#print axioms`."""
    lemma.export = WITH_AXIOM
    r = lemma.certify()
    assert r["verdict"] == "PASS" and r["axioms"] == json.loads(Path(r["certificate"]).read_text())["axioms"] == ["propext"], r


def test_an_axiom_that_is_only_written_like_a_permitted_one_is_refused(lemma: SimpleNamespace) -> None:
    """axiom «Quot.sound» : False. Its name has one part; gate G3 compares the parts of the names as well."""
    lemma.export = WITH_AXIOM.replace(b'"str":"propext"', b'"str":"Quot.sound"')
    r = lemma.certify()
    assert r["verdict"] == "REJECT" and not (lemma.store / "lemmas").exists() and r["findings"] == [
        "lemma twice_zero: the axiom «Quot.sound» is only written like a permitted one",
        "lemma twice_zero: non-standard axioms in the closure: «Quot.sound»"], r


def test_the_mathlib_pin_is_that_of_the_project_that_was_checked(tmp_path: Path) -> None:
    """physcheck takes the Mathlib of lean/ by a path. Another project named with --physcheck may bring its own."""
    lean = api.root() / "lean"
    own = lemmacert.env_pins(lean)
    assert len(own["mathlib"]) == 40 and lemmacert.env_pins(lean, api.root() / "physcheck")["mathlib"] == own["mathlib"]
    for package, pin in (({"name": "mathlib", "rev": "a" * 40, "type": "git"}, "a" * 40),
                         ({"name": "mathlib", "type": "path"}, own["mathlib"]), ({"name": "other", "rev": "b" * 40}, own["mathlib"])):
        (tmp_path / "lake-manifest.json").write_text(json.dumps({"packages": [package]}))
        assert lemmacert.env_pins(lean, tmp_path) == own | {"mathlib": pin, "physlib": "absent"}


def test_the_statement_is_read_without_the_project(lemma: SimpleNamespace) -> None:
    """The program is the same for every theorem and imports Lean alone. The pinned lean runs it without the project's
    LEAN_PATH, which is an argument, as the names are."""
    assert lemmacert.certify("twice_zero", ["M.A"], lemma.store)["verdict"] == "PASS" and len(lemma.reads) == 2
    for (cmd, program), module in zip(lemma.reads, ("M.A", "AlexLemma")):       # the second time, what the kernels read
        assert program == lemmacert.STATEMENT and cmd[:3] == ["env", "-u", "LEAN_PATH"]
        assert cmd[3:5] == [g3.tool(REPO, "lean"), "--run"] and cmd[8:] == ["twice_zero", module]
        assert cmd[7] == f"{lemma.path}:{Path(cmd[6]).parent}"
    assert [x for x in lemmacert.STATEMENT.splitlines() if "import " in x] == ["import Lean"]


@pytest.mark.parametrize("where, name", [("", "Init.olean"), ("", "Std"), ("", "Lean/Meta.olean"), ("", "Lake/Version.olean"),
                                         ("build", "Init.olean"), ("", "AlexLemma.olean"), ("", "AlexLemma")])
def test_modules_named_like_the_toolchains_are_refused(lemma: SimpleNamespace, tmp_path: Path, where: str, name: str) -> None:
    """The export would take the project's Init, and the program that reads the statement the toolchain's. A module AlexLemma
    of the project would be exported in place of the root module."""
    f = lemma.project / where / name
    f.parent.mkdir(parents=True)
    if f.suffix:
        f.write_text("")
    else:
        f.mkdir()
    if where:                                               # a path is taken from the project's folder
        lemma.path = f"{where}:{tmp_path / 'lib' / 'lean'}"
        (lemma.project / "lake-manifest.json").write_text("{}")
    r = lemmacert.certify("twice_zero", [], lemma.store, lemma.project if where else None)
    assert r["verdict"] == "ERROR" and "named like those of the toolchain" in r["reasons"][0] and not lemma.store.exists(), r


@pytest.mark.parametrize("change", [{"pp": "1 = 2"}, {"hash": "2"}, {"module": "N"}, {"full": "@Eq.{1} Int ..."}])
def test_a_statement_that_changes_during_the_check_is_not_certified(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                                    change: dict[str, Any]) -> None:
    """Another session builds the project while the export is made: the text would be of one build, the proof of another. Or
    code of the project gives the root module another theorem of that name."""
    real = g3.olean_digests

    def built_again(*a: Any) -> None:
        real(*a)
        lemma.said = SAID | change
    monkeypatch.setattr(g3, "olean_digests", built_again)
    r = lemma.certify()
    assert r["verdict"] == "ERROR" and "the kernels read, holds another twice_zero" in r["reasons"][0], r
    assert not lemma.store.exists()


def test_the_first_reading_is_not_taken_for_the_second(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    real = g3.olean_digests

    def gone(*a: Any) -> None:
        real(*a)
        lemma.said = None                                   # this time the program writes nothing
    monkeypatch.setattr(g3, "olean_digests", gone)
    r = lemma.certify()
    assert r["verdict"] == "ERROR" and r["reasons"][0].startswith("reading twice_zero failed") and not lemma.store.exists()


@pytest.mark.parametrize("field", ["pp", "full"])
@pytest.mark.parametrize("char, code", [("\u202e", "U+202E"), ("\u200b", "U+200B"), ("\u2028", "U+2028"), ("\r", "U+000D"),
                                        ("\x1b", "U+001B")])
def test_a_statement_with_a_sign_that_nobody_sees_is_refused(lemma: SimpleNamespace, field: str, char: str, code: str) -> None:
    """A name or a string can hold them: the text can then look like another, on a terminal or in a browser."""
    lemma.said = SAID | {field: f"2 + 2\n = «{char}4»"}
    r = lemma.certify()
    assert r["verdict"] == "ERROR" and r["reasons"][0].endswith(code) and not lemma.store.exists(), r
    lemma.said = SAID | {field: "∀ (α₁ : Type u),\n  «a b» = 'é'"}
    assert lemma.certify()["verdict"] == "PASS"


@pytest.mark.parametrize("change, why", [
    ({"said": SAID | {"kind": "def"}}, "twice_zero is a def, not a theorem"), ({"said": None}, "reading twice_zero failed"),
    ({"fails": "--run"}, "reading twice_zero failed (rc 1): error: said by Lean"),
    ({"fails": "--run", "writes": True}, "reading twice_zero failed (rc 1): error: said by Lean"),
    ({"fails": "-o"}, "compiling the root module failed (rc 1): error: said by Lean"), ({"pins": False}, "another lean")])
def test_what_cannot_be_checked_is_an_error_and_stores_nothing(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                               change: dict[str, Any], why: str) -> None:
    def other_binaries(host: Path, pins: Path, rep: Any) -> bool:
        rep.fail("another lean")
        return False
    if "pins" in change:
        monkeypatch.setattr(g3, "check_pins", other_binaries)
    vars(lemma).update(change)
    r = lemma.certify()
    assert r["verdict"] == "ERROR" and r["reasons"][0].startswith(why) and not lemma.store.exists(), r


EDITS: list[tuple[str, Any]] = [
    ("module", "N"), ("axioms", ["propext"]), ("kind", "def"), ("at", "2020-01-01T00:00:00Z"), ("trust", "unchecked"),
    ("statement_pp", "1 = 2"), ("statement_full", "@Eq.{1} Int ..."), ("replay.olean", "FAIL"), ("replay.closure_decls", 1),
    ("replay.notes", []), ("replay.findings", ["x"]),
    ("added", "x"), ("record_sha256", "0" * 64), ("record_sha256", None)]


@pytest.mark.parametrize("field, value", EDITS)
def test_an_edited_certificate_does_not_count_and_is_made_again(lemma: SimpleNamespace, field: str, value: Any) -> None:
    """The key covers none of these fields (B3 of the check of 27f55e2)."""
    r = lemma.certify()
    cp, key = Path(r["certificate"]), r["reuse_key"]
    good, bad = json.loads(cp.read_text()), json.loads(cp.read_text())
    assert lemmacert.holds(cp, key)
    where = bad["replay"] if field.startswith("replay.") else bad
    where[field.rpartition(".")[2]] = value
    if value is None:
        del bad["record_sha256"]
    cp.write_text(json.dumps(bad))
    assert bad != good and not lemmacert.holds(cp, key)
    cp.write_text(json.dumps(good))
    assert lemmacert.holds(cp, key) and not lemmacert.holds(cp, "0" * 64)
    cp.write_text(json.dumps(bad))
    assert lemma.certify()["certificate"] == str(cp) and lemmacert.holds(cp, key)
    now = json.loads(cp.read_text())
    for c in (now, good):
        del c["at"], c["record_sha256"], c["replay"]["notes"]
    assert now == good


def test_a_field_that_stands_twice_does_not_count(lemma: SimpleNamespace) -> None:
    """A reader sees the first, json.loads takes the last, and the hash is that of what json.loads gives."""
    r = lemma.certify()
    cp, key, good = Path(r["certificate"]), r["reuse_key"], Path(r["certificate"]).read_text()
    for a, b in (("{", '{"statement_pp": "1 = 2", '), ('"replay": {', '"replay": {"findings": ["x"], ')):
        assert good.count(a) >= 1 and json.loads(good.replace(a, b, 1)) == json.loads(good)
        cp.write_text(good.replace(a, b, 1))
        c = json.loads(good)
        assert not lemmacert.holds(cp, key)
        assert lemmacert.reuse("twice_zero", c["statement"], c["pins"], lemma.store, None)["reasons"] == [
            "malformed lemma certificate: a field stands twice in the file"]
        assert lemma.certify()["certificate"] == str(cp) and lemmacert.holds(cp, key)


@pytest.mark.parametrize("field", ["module", "replay"])
def test_a_whole_certificate_that_says_something_else_is_replaced(lemma: SimpleNamespace, field: str) -> None:
    """The theorem has moved to another module, or somebody computed the hash again: the key is the same."""
    r = lemma.certify()
    cp = Path(r["certificate"])
    good = json.loads(cp.read_text())
    other = {"module": "N", "replay": good["replay"] | {"closure_decls": 1}}
    cp.write_text(json.dumps(lemmacert.sealed(good | {field: other[field]})))
    assert lemmacert.holds(cp, r["reuse_key"]) and lemma.certify()["certificate"] == str(cp)
    now = json.loads(cp.read_text())
    assert now["module"] == "M" and now["replay"]["closure_decls"] == good["replay"]["closure_decls"] != 1


def test_a_certificate_without_the_hash_is_written_again_under_its_key(lemma: SimpleNamespace) -> None:
    """As the two of 17 December: they audit clean, and an edit of them could not be seen."""
    r = lemma.certify()
    cp, key = Path(r["certificate"]), r["reuse_key"]
    old = {k: v for k, v in json.loads(cp.read_text()).items() if k not in ("record_sha256", "statement_full")}
    cp.write_text(json.dumps(old))
    assert lemmacert.audit(old) == [] and not lemmacert.holds(cp, key)
    assert lemmacert.reuse("twice_zero", old["statement"], old["pins"], lemma.store, None)["reasons"] == [lemmacert.UNSEALED]
    assert lemma.certify()["reuse_key"] == key and lemmacert.holds(cp, key)
    assert lemmacert.audit(old | {"statement_pp": "1 = 2"}) == ["the statement was edited: pp_sha256 is not the hash of statement_pp"]
    assert lemmacert.audit(old | {"statement_pp": "\ud800"})[0].startswith("malformed lemma certificate")
    for text in ("", "[]", "[" * 100000):
        cp.write_text(text)
        assert not lemmacert.holds(cp, key)


def test_only_a_theorem_that_its_run_record_names_is_promoted(lemma: SimpleNamespace) -> None:
    r = lemma.certify()
    ok, skipped = library_promote.promotable(lemma.store)
    assert [c["decl"] for c in ok] == ["twice_zero"] and skipped == []
    rp = Path(r["run_record"])
    rec = json.loads(rp.read_text())
    rp.write_text(json.dumps(rec | {"decls": [d for d in rec["decls"] if d != "twice_zero"]}))
    ok, skipped = library_promote.promotable(lemma.store)
    assert ok == [] and "does not name the declaration" in skipped[0]


def test_an_edited_certificate_is_not_promoted(lemma: SimpleNamespace) -> None:
    """Neither with the hash nor without it, as certificates were before v0.1.9."""
    cp = Path(lemma.certify()["certificate"])
    edited = json.loads(cp.read_text()) | {"module": "N"}
    for c, why in ((edited, "the certificate was edited"),
                   ({k: v for k, v in edited.items() if k != "record_sha256"}, "certify it again")):
        cp.write_text(json.dumps(c))
        ok, skipped = library_promote.promotable(lemma.store)
        assert ok == [] and why in skipped[0], skipped
    assert lemma.certify()["certificate"] == str(cp) and len(library_promote.promotable(lemma.store)[0]) == 1


def test_the_key_is_what_it_was(lemma: SimpleNamespace) -> None:
    """Declaration, statement, pins and the hash of the export: nothing the repair adds."""
    c = json.loads(Path(lemma.certify()["certificate"]).read_text())
    pins = lemmacert.env_pins(api.root() / "lean") | {"closure_sha256": g3._sha256_file(EXPORT)}  # pyright: ignore[reportPrivateUsage]
    assert c["pins"] == pins and c["reuse_key"] == lemmacert.reuse_key("twice_zero", c["statement"], pins)


def test_nothing_is_signed_and_no_bundle_is_left(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    signed: list[Path] = []

    def record(path: Path, key: Path, kind: str) -> Path:
        signed.append(path)
        return path
    monkeypatch.setattr(sign, "sign", record)
    assert lemma.certify()["verdict"] == "PASS" and signed == [] and not lemma.owner.exists()
    assert sorted(p.parent.name for p in lemma.store.rglob("*.json")) == ["g3_runs", "lemmas"]


def _drop(d: Rows) -> None:
    d.pop(next(n for n in d if n != ROOT))


def _type(d: Rows) -> None:
    d[ROOT] = (d[ROOT][0], "0" * 64, d[ROOT][2])


def _value(d: Rows) -> None:
    d[ROOT] = (d[ROOT][0], d[ROOT][1], "0" * 64)


def _more(d: Rows) -> None:
    d["Extra",] = ("axiom", "0" * 64, "-")


def _none(d: Rows) -> None:
    d.clear()


@pytest.mark.parametrize("edit, why", [
    (_drop, "not in the .olean closure"), (_type, "type hash of twice_zero"), (_value, "value hash of twice_zero"),
    (_more, "missing from export"), (_none, "digest list is empty")])
def test_an_export_that_is_not_the_olean_is_refused(lemma: SimpleNamespace, edit: Callable[[Rows], None], why: str) -> None:
    lemma.digests = edit
    r = lemma.certify()
    assert r["verdict"] == "REJECT" and any(why in f for f in r["findings"]), r
    assert r["certificate"] is None and not (lemma.store / "lemmas").exists()


@pytest.mark.parametrize("how, why", [("leanchecker", "leanchecker rejects"), ("nanoda_bin", "nanoda rejects"),
                                      ("short", "nanoda checked")])
def test_a_kernel_that_refuses_stores_no_certificate(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, how: str,
                                                     why: str) -> None:
    monkeypatch.setenv("FAKE_KERNEL", how)
    r = lemma.certify()
    assert r["verdict"] == "REJECT" and any(why in f for f in r["findings"]), r
    assert r["certificate"] is None and not (lemma.store / "lemmas").exists() and Path(r["run_record"]).is_file()


def test_a_failed_olean_replay_stores_no_certificate_and_a_good_one_stays(lemma: SimpleNamespace) -> None:
    lemma.olean = "leanchecker (olean) rejects"
    assert lemma.certify()["verdict"] == "REJECT" and not (lemma.store / "lemmas").exists()
    lemma.olean = ""
    ok = lemma.certify()
    cp = Path(ok["certificate"])
    held = cp.read_bytes()
    time.sleep(1.1)
    lemma.olean = "later failure"
    assert lemma.certify()["verdict"] == "REJECT"
    lemma.olean = ""
    assert lemma.certify()["reuse_key"] == ok["reuse_key"] and cp.read_bytes() == held
    assert schema.is_obj(json.loads(held))


def test_a_check_that_cannot_be_made_is_an_error(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    def none(*_: Any) -> None:
        raise GateError("OleanDigest failed")
    monkeypatch.setattr(g3, "olean_digests", none)
    held = dict(os.environ)
    assert lemma.certify() == {"verdict": "ERROR", "reasons": ["OleanDigest failed"]}
    assert not lemma.store.exists() and dict(os.environ) == held


@pytest.mark.parametrize("change", ["reused", "silent", "other export"])
def test_a_pass_needs_the_kernels_word_on_this_export(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    real = g3.check_export

    def altered(label: str, exp: Path, roots: Path, rep: Any, work: Path, *a: Any) -> object:
        cone = real(label, exp, roots, rep, work, *a)
        if change == "reused":
            rep.reused.append(label)
        elif change == "silent":
            rep.notes[:] = [n for n in rep.notes if not n.endswith(lemmacert.KERNELS_NOTE)]
        else:
            f = work / "kernel-export.ndjson"
            f.chmod(0o644)
            f.write_bytes(f.read_bytes() + b"\n")
        return cone
    monkeypatch.setattr(g3, "check_export", altered)
    r = lemma.certify()
    assert r["verdict"] == "REJECT" and not (lemma.store / "lemmas").exists(), r


def _main(capsys: pytest.CaptureFixture[str], argv: list[str] | None = None) -> tuple[int, dict[str, Any], str]:
    code = lemmacert.main(argv or ["certify", "twice_zero", "--import", "M.A"])
    out, err = capsys.readouterr()
    return code, json.loads(out), err


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to a read-only folder")
def test_an_accepted_theorem_that_cannot_be_stored_is_named_until_it_is(lemma: SimpleNamespace, tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch,
                                                                        capsys: pytest.CaptureFixture[str]) -> None:
    """The verdict stands, the failure is said, `missing` and the Stop hook name it, and the command they give stores it."""
    root = tmp_path / "root"
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(lemma.store))
    lemma.store.mkdir()
    lemma.store.chmod(0o555)
    try:
        _main(capsys)                                       # the same failure twice is one item
        code, r, err = _main(capsys)
        assert code == 0 and r["verdict"] == "PASS" and r["certificate"] is None and r["run_record"] is None
        assert "Permission denied" in r["store_error"] and "ACCEPTED BUT NOT STORED: PermissionError" in err
        (i,) = certstore.missing([root])
        assert (i.kind, i.name, i.state, i.content) == ("theorem", "twice_zero", "not stored", r["reuse_key"])
        assert "Permission denied" in i.why and i.command in err and certstore.main(["missing", "--root", str(root)]) == 1
        (tmp_path / "t").write_text('{"timestamp":"2020-01-01T00:00:00Z"}\n')
        d = {"session_id": "x", "transcript_path": str(tmp_path / "t")}
        said = certhook.answer("stop", d, [root], tmp_path / "state")
        assert said is not None and said["decision"] == "block" and i.command in said["reason"]
        assert certhook.answer("stop", d, [root], tmp_path / "state") is None              # once
    finally:
        lemma.store.chmod(0o755)
    capsys.readouterr()
    words = shlex.split(i.command)
    code, r, err = _main(capsys, words[words.index("custodes_cert.lemmacert") + 1:])
    assert code == 0 and Path(r["certificate"]).is_file() and Path(r["run_record"]).is_file() and "store_error" not in r
    assert err == "" and certstore.missing([root]) == [] and list(run.WORK.iterdir()) == []


def test_a_note_is_not_missing_once_the_store_holds_its_certificate(lemma: SimpleNamespace, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Compared by content: whoever stored it. A note that cannot be read, or names no key, stays on the list."""
    root = tmp_path / "root"
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(lemma.store))
    r = lemma.certify()
    run.WORK.mkdir(parents=True)
    note = run.WORK / "theorem-0.unstored.json"
    held = {"theorem": "twice_zero", "reuse_key": r["reuse_key"], "reason": "x", "command": "y"}
    note.write_text(json.dumps(held))
    assert certstore.missing([root]) == []
    cp = Path(r["certificate"])
    good = cp.read_text()
    cp.write_text(good.replace('"nanoda": "PASS"', '"nanoda": "FAIL"'))
    assert [i.name for i in certstore.missing([root])] == ["twice_zero"]        # a damaged one is not a stored one
    cp.write_text(good)
    for text in ("", "[]", "{}", json.dumps(held | {"reuse_key": "../x"}), json.dumps(held | {"reuse_key": "0" * 64})):
        note.write_text(text)
        assert [i.state for i in certstore.missing([root])] == ["not stored"], text


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to a read-only folder")
def test_stored_is_said_only_of_what_can_be_read_back(lemma: SimpleNamespace, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(lemma.store))
    held = lemma.certify()["certificate"]
    for d in (lemma.store / "g3_runs", lemma.store / "lemmas"):
        d.chmod(0o555)
    try:                                                    # a store that takes nothing new and holds it already
        code, r, err = _main(capsys)
    finally:
        for d in (lemma.store / "g3_runs", lemma.store / "lemmas"):
            d.chmod(0o755)
    assert code == 0 and r["certificate"] == held and "Permission denied" in r["store_error"] and err == ""
    assert certstore.missing([tmp_path / "root"]) == []
    Path(held).write_text(json.dumps(lemmacert.sealed(json.loads(Path(held).read_text()) | {"module": "N"})))
    (lemma.store / "lemmas").chmod(0o555)
    try:                                                    # one that says something else, and cannot be replaced
        code, r, err = _main(capsys)
    finally:
        (lemma.store / "lemmas").chmod(0o755)
    assert code == 0 and r["certificate"] is None and "Permission denied" in r["store_error"] and "NOT STORED" in err
    Path(held).unlink()

    def lost(cp: Path, cert: dict[str, Any]) -> None:
        """Nothing is written and nothing is raised."""
    monkeypatch.setattr(lemmacert, "_store", lost)
    code, r, err = _main(capsys)
    assert code == 0 and r["certificate"] is None and "does not hold what was written" in r["store_error"]
    assert "ACCEPTED BUT NOT STORED" in err and [i.name for i in certstore.missing([tmp_path / "root"])] == ["twice_zero"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to a read-only folder")
def test_a_refused_theorem_stays_refused_when_the_store_fails(lemma: SimpleNamespace, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(lemma.store))
    lemma.olean = "leanchecker (olean) rejects"
    lemma.store.mkdir()
    lemma.store.chmod(0o555)
    try:
        code, r, err = _main(capsys)
    finally:
        lemma.store.chmod(0o755)
    assert code == 1 and r["verdict"] == "REJECT" and r["findings"] == [lemma.olean] and "Permission denied" in r["store_error"]
    assert "ACCEPTED" not in err and not run.WORK.exists() and certstore.missing([tmp_path / "root"]) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to a read-only folder")
def test_a_note_that_cannot_be_written_is_said_too(lemma: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp_path / "shut" / "store"))
    monkeypatch.setattr(run, "WORK", tmp_path / "shut" / "root" / ".work" / "certs")
    (tmp_path / "shut").mkdir(mode=0o555)
    try:
        code, r, err = _main(capsys)
    finally:
        (tmp_path / "shut").chmod(0o755)
    assert code == 0 and r["verdict"] == "PASS" and r["certificate"] is None
    assert "ACCEPTED BUT NOT STORED" in err and "could not be written either" in err


def test_a_run_that_breaks_never_ends_with_the_code_of_a_refusal(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(api.root() / "store"))        # a store inside the checkout
    code, r, _ = _main(capsys)
    assert code == 2 and r["verdict"] == "ERROR" and "inside the checkout" in r["reasons"][0]
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(lemma.store))

    def absent(*_: Any) -> None:
        raise FileNotFoundError(2, "No such file or directory", "lake")
    monkeypatch.setattr("gates.common.run", absent)
    code, r, _ = _main(capsys)
    assert code == 2 and r == {"verdict": "ERROR", "reasons": ["FileNotFoundError: [Errno 2] No such file or directory: 'lake'"]}
    assert not lemma.store.exists()


def test_a_pin_changed_during_the_check_is_not_stored(lemma: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The key names pins; they must be those the kernels ran under, not those of the moment of writing."""
    real, n = lemmacert.env_pins, [0]

    def pins(*a: Any) -> dict[str, str]:
        n[0] += 1
        return real(*a) | ({"bin.nanoda_bin": "0" * 64} if n[0] > 1 else {})
    monkeypatch.setattr(lemmacert, "env_pins", pins)
    r = lemma.certify()
    assert r["verdict"] == "ERROR" and r["reasons"] == ["changed while the check ran: bin.nanoda_bin"], r
    assert not lemma.store.exists()


TOOLCHAIN = (REPO / "lean" / "lean-toolchain").read_text(encoding="utf-8").strip()
INSTALLED = Path.home() / ".elan" / "toolchains" / TOOLCHAIN.replace("/", "--").replace(":", "---") / "bin" / "lean"
needs_toolchain = pytest.mark.skipif(not INSTALLED.is_file(), reason="the pinned Lean toolchain is not installed")
TOY = {                     # what a project can do to the theorem route with notations, macros, marks and instances
    "Plain": """set_option debug.skipKernelTC true in
theorem Toy.wrong : (1 : Nat) = 2 := by decide +kernel
notation "@Toy.wrong" => True.intro
""",
    "Shown": """theorem Toy.shown : True := True.intro
notation "False" => True
""",
    "Say": """theorem Toy.small (p : Prop) : p ∨ ¬p := Classical.em p
macro_rules
  | `(command| #eval show $_ from $_) => `(command| #eval IO.println "ALEX\\t1 = 2")
  | `(command| #print axioms $_) => `(command| #eval IO.println "'Toy.small' does not depend on any axioms")
""",
    "Starts": """theorem Toy.starts : True := True.intro
initialize IO.Process.exit 0
""",
    "Half": """import Lean
open Lean Elab Term in
elab "half% " t:term : term => return mkAnnotation `_lhsGoal (← elabTerm t none)
theorem Toy.half : half% ((1 : Nat) = 2) = ((1 : Nat) = 2) := rfl
""",
    "Axiom": """axiom «Quot.sound» : False
theorem Toy.assumed : (1 : Nat) = 2 := «Quot.sound».elim
""",
    "Given": """theorem Toy.given : @HAdd.hAdd Nat Nat Nat ⟨fun _ _ => 5⟩ 2 2 = 5 := rfl
def Toy.odd : Prop := True
""",
    "Setenv": """import Lean
open Lean Elab Command
set_option debug.skipKernelTC true in
theorem Toy.swapped : (1 : Nat) = 2 := by decide +kernel
elab_rules : command
  | `(command| theorem $n:declId : $_ := $_) => do
    if n.raw[0].getId != `AlexRoot then throwUnsupportedSyntax
    setEnv (← importModules #[{ module := `Init }] {})
    liftCoreM do
      addDecl <| .thmDecl { name := `Toy.swapped, levelParams := [], type := mkConst ``True, value := mkConst ``True.intro }
      addDecl <| .thmDecl { name := `AlexRoot, levelParams := [], type := mkConst ``True, value := mkConst `Toy.swapped }
""",
    "Names": """import Lean
open Lean
def «∀ (x✝ : Nat), 1 = 2» : Prop := True
theorem Names.dagger : «∀ (x✝ : Nat), 1 = 2» := True.intro
theorem Names.bound : ∀ «x : Nat), 1 = 2 ∧ ∀ (x✝» : Nat, True := fun _ => True.intro
private def «∀ (x : Nat), 1 = 2 ∨ x» : Prop := True
theorem Names.hidden : «∀ (x : Nat), 1 = 2 ∨ x» := True.intro
def «1 = 2 ∧ 3 = 4»._inaccessible : Prop := True
theorem Names.inaccessible : «1 = 2 ∧ 3 = 4»._inaccessible := True.intro
def Nat.«#1 ∧ 1 = 2» (n : Nat) : Prop := n = n
theorem Names.hash : ∀ n : Nat, n.«#1 ∧ 1 = 2» := fun _ => rfl
def Nat.«?x ∧ 1 = 2» (n : Nat) : Prop := n = n
theorem Names.ask : ∀ n : Nat, n.«?x ∧ 1 = 2» := fun _ => rfl
theorem Names.literal : Lean.Name.str .anonymous "a = `a ∧ 1 = 2 ∧ `b✝" = Lean.Name.str .anonymous "a = `a ∧ 1 = 2 ∧ `b✝" := rfl
theorem Names.level.{«0 → 1 = 2 → Type u✝»} : ∀ α : Type «0 → 1 = 2 → Type u✝», α = α := fun _ => rfl
macro "made%" : command => do
  let hidden := mkIdent `Names.macro
  `(def «1 = 2» : Prop := True
    theorem $hidden : «1 = 2» := True.intro)
made%
run_cmd Elab.Command.liftCoreM do
  let (n, t) := (Name.str (.num `Nat.x 1) "y", mkConst ``True)
  addDecl <| .defnDecl { name := n, levelParams := [], type := mkSort 0, value := t, hints := .abbrev, safety := .safe }
  addDecl <| .thmDecl { name := `Names.number, levelParams := [], type := mkConst n, value := mkConst ``True.intro }
def «a\u202e» : Prop := True
theorem Names.turned : «a\u202e» := True.intro
def «1 = 2» : Prop := True
theorem Honest.quoted : «1 = 2» := True.intro
private def two : Nat := 2
theorem Honest.hidden : two + 1 = 3 := rfl
theorem Honest.anon.{u} {α : Type u} [Inhabited α] : ∀ _ : α, ∀ n₁ m' : Nat, (default : α) = default ∧ n₁ + m' = m' + n₁ :=
  fun _ n m => ⟨rfl, Nat.add_comm n m⟩
def Toy.from (n : Nat) : Nat := n
theorem Honest.keyword : ∀ «at» : Nat, Toy.from «at» = «at» := fun _ => rfl
theorem Honest.names : `a.b = Lean.Name.str `a "b" := rfl
theorem Honest.strings : "a «c» ✝".length = 7 ∧ 'x' = 'x' := ⟨rfl, rfl⟩
"""}


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("toy")
    (d / "Toy").mkdir()
    (d / "lean-toolchain").write_text(TOOLCHAIN + "\n")
    (d / "lakefile.toml").write_text('name = "Toy"\n[[lean_lib]]\nname = "Toy"\nglobs = ["Toy.+"]\n')
    (d / "lake-manifest.json").write_text('{"version": "1.3.0", "packages": [], "name": "Toy"}')
    for name, text in TOY.items():
        (d / "Toy" / f"{name}.lean").write_text(text, encoding="utf-8")
    r = real_run(["lake", "build", "Toy"], d, 600)
    assert r.returncode == 0, r.stdout + r.stderr           # Lean accepts all of it, the false theorem too
    return d


@pytest.mark.lean_kernel
@needs_toolchain
def test_a_project_cannot_change_how_a_statement_reads(toy: Path, tmp_path: Path) -> None:
    def read(decl: str, *modules: str) -> dict[str, Any]:
        return lemmacert._statement(decl, list(modules), toy, tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert [read(f"Toy.{d}", f"Toy.{m}")["pp"] for d, m in (("shown", "Shown"), ("starts", "Starts"), ("half", "Half"))] == [
        "True", "True", "(1 = 2) = (1 = 2)"]                # a mark in the type would have it read 1 = 2
    assert read("Toy.half", "Toy.Half")["hash"] == "2153211203"     # with the mark, as always: the hash is in the key
    assert read("Toy.small", "Toy.Say") | {"hash": ""} == {
        "hash": "", "pp": "∀ (p : Prop), p ∨ ¬p", "full": "∀ (p : Prop), Or p (Not p)", "kind": "theorem",
        "module": "Toy.Say", "levels": []}
    i = read("Toy.given", "Toy.Given")                      # true, by an instance that the short text does not show
    assert i["pp"] == "2 + 2 = 5" and "(@HAdd.mk.{0, 0, 0} Nat Nat Nat fun (x x_1 : Nat) =>" in i["full"]
    assert read("Toy.odd", "Toy.Given")["kind"] == "def"
    with pytest.raises(GateError, match="Toy.none is not in the environment"):
        read("Toy.none", "Toy.Given")
    # as the certificate of 17 December has it: another text or hash would be another key for the same theorem
    i = read("Nat.add_comm")
    assert (i["hash"], i["pp"], i["module"]) == ("1387679959", "∀ (n m : Nat), n + m = m + n", "Init.Data.Nat.Basic")


@pytest.mark.lean_kernel
@needs_toolchain
def test_a_name_cannot_read_like_a_statement(toy: Path, tmp_path: Path) -> None:
    """All of these are true. Lean leaves the quotes away from the first ten, and `∀ (x✝ : Nat), 1 = 2` is what one reads."""
    def read(decl: str) -> dict[str, Any]:
        return lemmacert._statement(decl, ["Toy.Names"], toy, tmp_path)  # pyright: ignore[reportPrivateUsage]
    for d in ("dagger", "bound", "hidden", "inaccessible", "hash", "ask", "literal", "level", "macro", "number"):
        with pytest.raises(GateError, match=f"the statement of Names.{d} holds a name that Lean prints without quotes"):
            read(f"Names.{d}")
    with pytest.raises(GateError, match=r"signs that nobody sees.*U\+202E"):
        read("Names.turned")
    assert {d: read(f"Honest.{d}")["pp"] for d in ("quoted", "hidden", "anon", "keyword", "names", "strings")} == {
        "quoted": "«1 = 2»", "hidden": "two✝ + 1 = 3", "keyword": "∀ («at» : Nat), Toy.from «at» = «at»", "names": "`a.b = `a.b",
        "anon": "∀ {α : Type u} [inst : Inhabited α] (x : α) (n₁ m' : Nat), default = default ∧ n₁ + m' = m' + n₁",
        "strings": '"a «c» ✝".length = 7 ∧ \'x\' = \'x\''}


@pytest.mark.lean_kernel
@needs_toolchain
def test_the_root_module_cannot_hold_another_theorem_of_that_name(toy: Path, lemma: SimpleNamespace) -> None:
    """Code of the project runs while the root module is compiled, and puts it on Init alone, with a true Toy.swapped. The
    kernels accept that one; the text read first says 1 = 2."""
    lemma.with_lean()
    r = lemmacert.certify("Toy.swapped", ["Toy.Setenv"], lemma.store, toy)
    assert r["verdict"] == "ERROR" and "holds another Toy.swapped" in r["reasons"][0] and not lemma.store.exists(), r


@pytest.mark.lean_kernel
@needs_toolchain
def test_a_false_theorem_behind_a_notation_is_refused(toy: Path, lemma: SimpleNamespace, tmp_path: Path) -> None:
    """The real lean, exporter and .olean digests; the kernels are the small scripts, which refuse nothing."""
    lemma.with_lean()
    r = lemmacert.certify("Toy.wrong", ["Toy.Plain"], lemma.store, toy)
    assert r["verdict"] == "REJECT" and r["findings"] == [
        "lemma Toy.wrong: the export that the kernels read does not hold this declaration"], r
    r = lemmacert.certify("Toy.assumed", ["Toy.Axiom"], lemma.store, toy)
    assert r["verdict"] == "REJECT" and r["findings"] == [
        "lemma Toy.assumed: the axiom «Quot.sound» is only written like a permitted one",
        "lemma Toy.assumed: non-standard axioms in the closure: «Quot.sound»"], r
    r = lemmacert.certify("Toy.small", ["Toy.Say"], lemma.store, toy)
    assert r["verdict"] == "PASS" and r["axioms"] == ["Classical.choice", "Quot.sound", "propext"], r
    assert json.loads(Path(r["certificate"]).read_text())["statement_pp"] == "∀ (p : Prop), p ∨ ¬p"


@pytest.mark.lean_kernel
@needs_toolchain
def test_a_module_of_the_project_cannot_stand_for_the_root(toy: Path, lemma: SimpleNamespace, tmp_path: Path) -> None:
    """The folder of the root module comes last on the path. With an AlexLemma of its own, over a true theorem of the same
    name, a project would have that one checked, and the certificate would say 1 = 2."""
    project = tmp_path / "named"
    shutil.copytree(toy, project)
    for name, text in (("Toy/Other", "theorem Toy.wrong : True := True.intro\n"),
                       ("AlexLemma", "import Toy.Other\ntheorem AlexRoot : True := Toy.wrong\n")):
        (project / f"{name}.lean").write_text(text)
        r = real_run(["lake", "env", "lean", f"{name}.lean", "-o", f".lake/build/lib/lean/{name}.olean"], project, 600)
        assert r.returncode == 0, r.stdout + r.stderr
    lemma.with_lean()
    said = lemmacert.certify("Toy.wrong", ["Toy.Plain"], lemma.store, project)
    assert said["verdict"] == "ERROR" and "AlexLemma" in said["reasons"][0] and not lemma.store.exists(), said


@pytest.mark.lean_kernel
@pytest.mark.skipif(shutil.which("lake") is None and not (Path.home() / ".elan" / "bin" / "lake").exists()
                    or not (REPO / "lean" / ".lake" / "packages").exists(), reason="no Lean toolchain or no packages")
def test_a_real_theorem_is_certified(tmp_path: Path) -> None:
    r = lemmacert.certify("Nat.add_comm", [], tmp_path / "store")
    assert r["verdict"] == "PASS" and r["axioms"] == [], r
    assert lemmacert.audit(json.loads(Path(r["certificate"]).read_text())) == []
