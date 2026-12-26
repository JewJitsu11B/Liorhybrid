"""Certificates stored as they are made (custodes_cert.certstore, ruling R040): what is stored, what is refused, and
that nothing stored this way counts for a release or for reuse. Real files in temporary stores; `lake` is a small
script, so no Lean runs. The module certificates are built from the declarations of gates/fixtures/declledger."""
from __future__ import annotations

import errno
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path, PosixPath
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO / "python"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custodes_cert import (api, certbatch, certhook, certstore as cs, declcert, emit, leansetup, lemmacert, run, schema,  # noqa: E402
                           sign, workspace)
from gates import g3_replay as g3  # noqa: E402
from tools import key_screen  # noqa: E402

EXPORT = REPO / "gates" / "fixtures" / "declledger" / "_export" / "x.ndjson"
TOOLCHAIN = (REPO / "lean" / "lean-toolchain").read_text(encoding="utf-8").strip()
FAKE_LAKE = r'''#!/bin/sh
for f in "$@"; do :; done
r=$(sed -n 's/^#print axioms //p' "$f")
case "$FAKE_LAKE" in
  reject) echo "x.lean:1:1: error: Tactic \`decide\` proved that the proposition is false"; exit 1 ;;
  error) echo "x.lean:1:1: error: unknown constant"; exit 1 ;;
  killed) kill -9 $$ ;;
  slow) exec sleep 30 ;;
  axiom) echo "'$r' depends on axioms: [propext, sorryAx]"; exit 0 ;;
  edit) echo "-- edited" >> Custodes/A.lean ;;
esac
echo "'$r' depends on axioms: [propext, Quot.sound]"
'''


def always(value: Any) -> Callable[..., Any]:
    """A stand-in that answers `value`, whatever it is given."""
    def f(*_: Any) -> Any:
        return value
    return f


def _git(d: Path, *a: str) -> str:
    r = subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A checkout and a store in folders with spaces, a certificate, and `lake` as a script."""
    top = tmp_path / "a repo"
    root = top / "custodes"
    lean = root / "lean"
    (lean / "Custodes").mkdir(parents=True)
    (root / "gates" / "replay").mkdir(parents=True)
    (root / "gates" / "replay" / "binaries.toml").write_bytes((REPO / "gates" / "replay" / "binaries.toml").read_bytes())
    (lean / "lean-toolchain").write_text(TOOLCHAIN + "\n")
    (lean / "lakefile.toml").write_text('name = "Custodes"\n')
    (lean / "lake-manifest.json").write_text('{"packages": [{"name": "mathlib", "type": "git", "rev": "aaa"}]}')
    (lean / "Custodes" / "A.lean").write_text("theorem a : True := trivial\n")
    (top / ".gitignore").write_text(".work/\n.lake/\n")
    _git(tmp_path, "init", "-q", str(top))
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "lake").write_text(FAKE_LAKE)
    (fake / "lake").chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(fake), str(Path.home() / ".elan" / "bin"), os.environ["PATH"]]))
    monkeypatch.setenv("CUSTODES_ROOT", str(root))
    monkeypatch.setattr(run, "CUSTODES", root)
    monkeypatch.setattr(run, "LEAN_DIR", lean)
    monkeypatch.setattr(run, "WORK", root / ".work" / "certs")
    store = tmp_path / "the store"
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(store))
    cert = tmp_path / "my certs" / "det 1.json"
    cert.parent.mkdir()
    cert.write_bytes((REPO / "python" / "examples" / "det.json").read_bytes())
    return SimpleNamespace(top=top, root=root, lean=lean, store=store, cert=cert)


def files(store: Path) -> list[Path]:
    return sorted(p for p in store.rglob("*") if p.is_file())


def verdict_file(store: Path) -> Path:
    (p,) = (store / "accepted" / "verdicts").iterdir()
    return p


# ------------------------------------------------------------------ tool certificates

def test_the_command_line_stores_what_it_accepts(tree: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main([str(tree.cert)]) == 0
    out, err = capsys.readouterr()
    v = json.loads(out)
    assert v["verdict"] == "ACCEPT" and "stored" in err and "unsigned" in err
    p = verdict_file(tree.store)
    rec = json.loads(p.read_text())
    c = json.loads(tree.cert.read_text())
    assert rec["certificate_sha256"] == c["sha256"] and rec["spec_id"] == c["spec_id"]
    assert rec["lean_sha256"] == v["lean_sha256"] and rec["axioms"] == ["Quot.sound", "propext"]
    assert rec["toolchain"] == TOOLCHAIN and rec["pins"]["mathlib"] == "aaa" and rec["run"]["at"].endswith("Z")
    assert rec["run"]["provenance"] == v["provenance"]
    assert rec["signed"] is False and rec["notice"] == cs.NOTICE
    assert p.stem == rec["key"] == cs.record_key(api.reuse_inputs(c), lemmacert.env_pins(tree.lean))
    assert rec["lean_source"] == emit.emit(c, run.auto_band(c), "auto", None)[0]
    assert cs.check_verdict(p) == [] and cs.main(["check", str(p)]) == 0


def test_the_same_content_twice_is_one_record(tree: SimpleNamespace) -> None:
    run.main([str(tree.cert)])
    before = {p: p.read_bytes() for p in files(tree.store)}
    time.sleep(1.1)                                     # another time in `run`: not other content
    assert run.main([str(tree.cert)]) == 0
    assert {p: p.read_bytes() for p in files(tree.store)} == before and len(before) == 2


@pytest.mark.parametrize("mode", ["reject", "error", "killed", "axiom"])
def test_only_an_accept_is_stored(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("FAKE_LAKE", mode)
    assert run.main([str(tree.cert)]) != 0
    assert files(tree.store) == []
    (i,) = cs.missing([tree.root])
    assert (i.kind, i.state) == ("certificate", "unknown")          # a check began: never "accepted", never absent
    assert cs.missing([tree.top]) == [i]                            # also when the repository is named
    note = run.WORK / f"{i.name}{cs.UNSTORED}"
    note.write_text(json.dumps({"lean_sha256": "0" * 64, "reason": "of another check"}))
    assert [x.state for x in cs.missing([tree.root])] == ["unknown"]


def test_a_timeout_is_not_stored(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LAKE", "slow")
    c = json.loads(tree.cert.read_text())
    v = run.run_cert(c, timeout=1)
    assert v["verdict"] == "ERROR" and cs.Pending(c, tree.cert).finish(v) is None
    with pytest.raises(cs.StoreError, match="only ACCEPT"):
        cs.store_tool(c, v, cs.check_inputs(c))
    assert files(tree.store) == []


def test_inputs_changed_during_the_check_are_not_stored(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("FAKE_LAKE", "edit")
    assert run.main([str(tree.cert)]) == 0
    assert "NOT STORED: changed while the check ran: library_tree" in capsys.readouterr().err
    assert files(tree.store) == []


def test_a_read_only_store_keeps_the_verdict_and_says_so(tree: SimpleNamespace,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only folder")
    tree.store.mkdir()
    tree.store.chmod(0o555)
    try:
        assert run.main([str(tree.cert)]) == 0
        out, err = capsys.readouterr()
        assert json.loads(out)["verdict"] == "ACCEPT"
        assert "ACCEPTED BUT NOT STORED" in err and str(tree.store) in err and "det 1.json" in err
        assert files(tree.store) == []
        (i,) = cs.missing([tree.root])
        assert (i.kind, i.state) == ("certificate", "not stored") and "custodes_cert.run" in i.command
    finally:
        tree.store.chmod(0o755)
    r = subprocess.run(["bash", "-c", i.command.replace("python3", sys.executable, 1)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr                              # the command it names stores it
    assert cs.missing([tree.root]) == []


@pytest.mark.parametrize("where", ["custodes/store", "store"])
def test_a_store_inside_the_checkout_is_refused(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, where: str,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tree.top / where))
    assert run.main([str(tree.cert)]) == 0
    assert "inside the checkout" in capsys.readouterr().err
    assert cs.main(["missing"]) == 2                        # not 0: no list is not an empty list
    assert not (tree.top / where).exists()


def test_two_writers_at_once_leave_one_whole_record(tree: SimpleNamespace) -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "python"), os.environ.get("PYTHONPATH", "")])}
    ps = [subprocess.Popen([sys.executable, "-m", "custodes_cert.run", str(tree.cert)], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(3)]
    errs = [p.communicate()[1] for p in ps]
    assert all(p.returncode == 0 for p in ps) and not any("NOT STORED" in e for e in errs), errs
    assert len(files(tree.store)) == 2 and cs.check_verdict(verdict_file(tree.store)) == []


@pytest.mark.parametrize("links", [True, False])
def test_put_never_replaces_and_never_leaves_a_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: bool) -> None:
    if not links:
        def none(a: object, b: object) -> None:
            raise OSError(errno.EPERM, "no hard links here")
        monkeypatch.setattr(os, "link", none)
    p = tmp_path / "d" / "k.json"
    got: list[bool] = []
    data = b"x" * 1_000_000
    ts = [threading.Thread(target=lambda: got.append(cs.put(p, data, lambda old: old == data))) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(got) == [False] * 7 + [True] and p.read_bytes() == data
    with pytest.raises(cs.StoreError, match="different content under one key"):
        cs.put(p, b"y", lambda old: old == b"y")
    assert p.read_bytes() == data and [x.name for x in p.parent.iterdir()] == ["k.json"]


def test_other_content_under_one_key_is_refused_and_the_first_stays(tree: SimpleNamespace,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    rec = json.loads(p.read_text())
    p.write_text(json.dumps(rec | {"axioms": []}))
    held = p.read_bytes()
    capsys.readouterr()
    assert run.main([str(tree.cert)]) == 0
    assert "different content under one key" in capsys.readouterr().err and p.read_bytes() == held


@pytest.mark.parametrize("change", [
    {"key": "0" * 64}, {"verdict": "REJECT"}, {"signed": True}, {"notice": "signed"}, {"axioms": ["sorryAx"]},
    {"certificate_sha256": "0" * 64}, {"schema": "custodes.alexcheck/1"}, {"spec_id": "Q.other"}, {"lean_sha256": ""}])
def test_an_edited_verdict_is_refused(tree: SimpleNamespace, change: dict[str, Any]) -> None:
    """Also when the forger recomputes the hash of the record."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    p.write_text(json.dumps(cs.sealed(json.loads(p.read_text()) | change)))
    assert cs.check_verdict(p) != [] and cs.main(["check", str(p)]) == 1
    assert any(i.kind == "certificate" for i in cs.missing([tree.root]))        # it no longer counts as stored


FORGED: list[dict[str, Any]] = [
    {"lean_sha256": "0" * 64}, {"result": "Another.theorem"}, {"toolchain": "other"}, {"pins": {}}, {"axioms": []},
    {"run": None}, {"run": {"at": "2020-01-01T00:00:00Z"}}, {"extra": 1}, {"lean_source": ""}]


@pytest.mark.parametrize("change", FORGED)
def test_any_edited_field_of_a_verdict_is_refused(tree: SimpleNamespace, change: dict[str, Any]) -> None:
    """Fields that the key does not cover: the record carries the hash of all of itself."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    p.write_text(json.dumps(json.loads(p.read_text()) | change))
    assert cs.check_verdict(p) != [] and cs.main(["check", str(p)]) == 1
    (i,) = cs.missing([tree.root])
    assert i.kind == "certificate"


def test_a_field_that_stands_twice_is_refused(tree: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    """A reader sees the first, json.loads takes the last, and the hash is that of what json.loads gives."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    (c,) = (tree.store / "accepted" / "certificates").iterdir()
    for f, a, b in ((p, "{", '{"result": "Another.theorem", '), (p, '"inputs": {', '"inputs": {"toolchain": "other", '),
                    (c, "{", '{"spec_id": "Q.other", ')):
        good = f.read_text()
        assert good.count(a) >= 1 and json.loads(good.replace(a, b, 1)) == json.loads(good) and cs.check_verdict(p) == []
        f.write_text(good.replace(a, b, 1))
        assert any("a field stands twice" in x for x in cs.check_verdict(p)) and cs.main(["check", str(p)]) == 1
        assert [i.kind for i in cs.missing([tree.root])] == ["certificate"]
        capsys.readouterr()
        assert run.main([str(tree.cert)]) == 0 and "NOT STORED: different content under one key" in capsys.readouterr().err
        f.write_text(good)


@pytest.mark.parametrize("change, why", [
    ({"lean_sha256": "0" * 64}, "lean_sha256 is not"), ({"result": "Another.theorem"}, "result is not"),
    ({"toolchain": "other"}, "toolchain"), ({"pins": {}}, "pins"), ({"run": None}, "no time"),
    ({"lean_source": "theorem result : True := trivial"}, "not the one the inputs name"), ({"lean_source": None}, "no Lean source")])
def test_a_field_that_can_be_derived_is_derived_again(tree: SimpleNamespace, change: dict[str, Any], why: str) -> None:
    """Also when the forger recomputes the hash of the record."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    p.write_text(json.dumps(cs.sealed(json.loads(p.read_text()) | change)))
    found = cs.check_verdict(p)
    assert any(why in x for x in found) and not any("was edited" in x for x in found), found


@pytest.mark.parametrize("change", [{"extra": 1.5}, {"axioms": 3}, {"inputs": None}, {"pins": 1}, {"schema": ["x"]}])
def test_a_malformed_verdict_is_refused_and_hides_nothing(tree: SimpleNamespace, change: dict[str, Any]) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    p.write_text(json.dumps(json.loads(p.read_text()) | change))
    p.with_name("a list.json").write_text("[" * 100_000)
    assert cs.check_verdict(p) != [] and cs.check_verdict(p.with_name("a list.json")) != []
    assert [i.state for i in cs.missing([tree.root])] == ["unknown"]


def test_pins_of_another_toolchain_are_refused(tree: SimpleNamespace) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    rec = json.loads(p.read_text())
    p.write_text(json.dumps(cs.sealed(rec | {"pins": rec["pins"] | {"toolchain": "other"}})))
    assert cs.check_verdict(p) == ["the pins are incomplete or of another toolchain"]
    p.write_text(json.dumps(cs.sealed(rec | {"pins": rec["pins"] | {"bin.nanoda_bin": "0" * 64}})))
    assert cs.check_verdict(p) == ["the key is not the hash of the recorded inputs and pins"]


def _other_pin(tree: SimpleNamespace) -> None:
    f = tree.root / "gates" / "replay" / "binaries.toml"
    pin = api.toml_loads(f.read_text())[TOOLCHAIN]["nanoda_bin"]
    f.write_text(f.read_text().replace(pin, "0" * 64))


@pytest.mark.parametrize("by", ["run", "api"])
def test_after_a_change_of_a_pin_there_is_a_second_record_beside_the_first(tree: SimpleNamespace, by: str,
                                                                           capsys: pytest.CaptureFixture[str]) -> None:
    """The pins are inputs of the verdict, so they are in the key: nothing is refused and nothing is overwritten."""
    def make() -> None:
        if by == "run":
            assert run.main([str(tree.cert)]) == 0
        else:
            assert "certificate_store_error" not in api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)["provenance"]
    make()
    first = verdict_file(tree.store)
    held = first.read_bytes()
    _other_pin(tree)
    assert cs.examine(first) == ([], cs.SAME) and cs.missing([tree.root]) == []
    make()
    assert "NOT STORED" not in capsys.readouterr().err and first.read_bytes() == held
    both = sorted((tree.store / "accepted" / "verdicts").iterdir())
    assert len(both) == 2 and [cs.examine(p) for p in both] == [([], cs.SAME)] * 2
    a, b = (json.loads(p.read_text()) for p in both)
    assert a["inputs"] == b["inputs"] and {a["pins"]["bin.nanoda_bin"], b["pins"]["bin.nanoda_bin"]} > {"0" * 64}
    make()
    assert len(list((tree.store / "accepted" / "verdicts").iterdir())) == 2


@pytest.mark.parametrize("by", ["run", "api"])
def test_a_pin_changed_during_the_check_is_not_stored(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, by: str,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    real = run.run_cert

    def during(*a: Any, **k: Any) -> dict[str, Any]:
        _other_pin(tree)
        return real(*a, **k)
    monkeypatch.setattr(run, "run_cert", during)
    if by == "run":
        assert run.main([str(tree.cert)]) == 0
    else:
        assert api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)["verdict"] == "PASS"
    assert "NOT STORED: changed while the check ran: pin bin.nanoda_bin" in capsys.readouterr().err
    assert not (tree.store / "accepted").exists()


def test_a_record_cannot_stand_for_the_source_of_a_refused_check(tree: SimpleNamespace,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    other = REPO / "python" / "examples" / "inverse.json"
    monkeypatch.setenv("FAKE_LAKE", "reject")
    assert run.main([str(other)]) == 1
    (i,) = cs.missing([tree.root])
    p.write_text(json.dumps(cs.sealed(json.loads(p.read_text()) | {"lean_sha256": i.content})))
    assert i.name in [x.name for x in cs.missing([tree.root])]


def _later_emitter(mp: pytest.MonkeyPatch) -> None:
    """As step K2 of v0.1.9 changes every text: narrower imports, the rest as before."""
    real = emit.emit

    def later(*a: Any) -> tuple[str, str]:
        src, res = real(*a)
        head, rest = src.split("\n\n", 1)
        assert all(x.startswith("import ") for x in head.splitlines())
        return f"import Custodes.Matrix.Transport\nimport Custodes.Matrix.Later\n\n{rest}", res
    mp.setattr(emit, "emit", later)


def test_a_record_of_an_earlier_emitter_stands_and_is_named(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    """The text was checked, not the emitter: `check`, `missing` and the Stop hook agree that nothing is wrong."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    held = p.read_bytes()
    assert cs.examine(p) == ([], cs.SAME)
    capsys.readouterr()
    assert cs.main(["check", str(p)]) == 0 and "emitter" not in capsys.readouterr().out
    assert cs.main(["missing"]) == 0 and capsys.readouterr().out == "nothing missing\n"
    _later_emitter(monkeypatch)
    assert cs.examine(p) == ([], cs.OTHER) and cs.missing([tree.root]) == [] and _stop(tree) == {}
    capsys.readouterr()
    assert cs.main(["check", str(p)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("HOLDS") and cs.EMITTER[cs.OTHER] in out
    assert cs.main(["missing"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("nothing missing\nANOTHER EMITTER: 1 stored") and p.name in out
    assert cs.main(["missing", "--json"]) == 0 and json.loads(capsys.readouterr().out) == []
    assert run.main([str(tree.cert)]) == 0                          # checked again: a second record beside the first
    both = {q: cs.examine(q) for q in p.parent.iterdir()}
    assert len(both) == 2 and both.pop(p) == ([], cs.OTHER) and list(both.values()) == [([], cs.SAME)]
    assert p.read_bytes() == held and cs.missing([tree.root]) == []


def test_a_certificate_the_emitter_no_longer_knows_stands_too(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)

    def gone(*_: Any) -> tuple[str, str]:
        raise schema.SchemaError("no import header for spec")
    monkeypatch.setattr(emit, "emit", gone)
    capsys.readouterr()
    assert cs.examine(p) == ([], cs.NONE) and cs.missing([tree.root]) == []
    assert cs.main(["check", str(p)]) == 0 and cs.EMITTER[cs.NONE] in capsys.readouterr().out


@pytest.mark.parametrize("change", [*FORGED, {"spec_id": "Q.other"}, {"verdict": "REJECT"}, {"key": "0" * 64},
                                    {"certificate_sha256": "0" * 64}, {"signed": True}, {"inputs": {}}])
def test_an_edited_record_of_an_earlier_emitter_is_refused(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                           change: dict[str, Any]) -> None:
    """The state of the emitter excuses no edit, and `missing` sees it as `check` does."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    _later_emitter(monkeypatch)
    p.write_text(json.dumps(json.loads(p.read_text()) | change))
    problems, state = cs.examine(p)
    assert problems and state == "" and cs.main(["check", str(p)]) == 1
    assert [i.state for i in cs.missing([tree.root])] == ["unknown"]


@pytest.mark.parametrize("old, new", [("theorem result", "theorem other"), ("SHA", "0" * 64), ("namespace ", "namespace X.")])
def test_a_text_that_does_not_name_its_certificate_is_refused(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                              old: str, new: str) -> None:
    """Every hash made again by the forger, under an emitter that cannot say what the text should be."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    _later_emitter(monkeypatch)
    rec = json.loads(p.read_text())
    src = rec["lean_source"].replace(rec["certificate_sha256"] if old == "SHA" else old, new)
    assert src != rec["lean_source"]
    rec["lean_source"], rec["inputs"]["lean_sha256"] = src, cs._sha(src.encode())  # pyright: ignore[reportPrivateUsage]
    rec["lean_sha256"] = cs._sha(cs._checked_source(src, rec["result"]))  # pyright: ignore[reportPrivateUsage]
    rec["key"] = cs.record_key(rec["inputs"], rec["pins"])
    q = p.with_name(rec["key"] + ".json")
    q.write_text(json.dumps(cs.sealed(rec)))
    assert cs.check_verdict(q) == ["the Lean source does not name this certificate and this result"]


def test_every_example_text_names_its_certificate() -> None:
    """The three marks _text_problems looks for are in the text of every spec the examples cover."""
    seen: set[str] = set()
    for f in sorted((REPO / "python" / "examples").glob("*.json")):
        c: Any = json.loads(f.read_text())
        if not (schema.is_obj(c) and "spec_id" in c):
            continue
        src, res = emit.emit(c, run.auto_band(c), "auto", None)
        r = {"lean_source": src, "result": res, "certificate_sha256": c["sha256"],
             "lean_sha256": cs._sha(cs._checked_source(src, res))}  # pyright: ignore[reportPrivateUsage]
        assert cs._text_problems(r, {"lean_sha256": cs._sha(src.encode())}) == [], f.name  # pyright: ignore[reportPrivateUsage]
        seen.add(c["spec_id"])
    assert len(seen) > 5


def test_an_edited_record_is_not_taken_for_the_same_content(tree: SimpleNamespace,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    p.write_text(json.dumps(json.loads(p.read_text()) | {"run": None}))
    capsys.readouterr()
    assert run.main([str(tree.cert)]) == 0 and "NOT STORED: different content" in capsys.readouterr().err


def test_an_edited_input_or_certificate_is_refused(tree: SimpleNamespace) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    good = p.read_text()
    rec = json.loads(good)
    rec["inputs"]["toolchain"] = "other"
    p.write_text(json.dumps(rec))
    assert "the key is not the hash of the recorded inputs and pins" in cs.check_verdict(p) or \
        "the pins are incomplete or of another toolchain" in cs.check_verdict(p)
    rec = json.loads(good)
    rec["inputs"]["manifest_sha256"] = "0" * 64
    p.write_text(json.dumps(cs.sealed(rec)))
    assert cs.check_verdict(p) == ["the key is not the hash of the recorded inputs and pins"]
    p.write_text(good)
    (c,) = (tree.store / "accepted" / "certificates").iterdir()
    doc = json.loads(c.read_text())
    doc["data"]["d"] = "12345"
    c.write_text(json.dumps(doc))
    assert any("sha256" in x for x in cs.check_verdict(p))
    assert [i.state for i in cs.missing([tree.root])] == ["unknown"]
    c.unlink()
    assert cs.check_verdict(p)


def test_a_verdict_counts_under_its_own_key_and_for_its_own_certificate(tree: SimpleNamespace) -> None:
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    other = p.rename(p.with_name("0" * 64 + ".json"))
    assert cs.check_verdict(other) == ["filed under another key"] and [i.state for i in cs.missing([tree.root])] == ["unknown"]
    rec = json.loads(other.read_text())
    rec["inputs"]["cert_sha256"] = "0" * 64
    rec["key"] = cs.record_key(rec["inputs"], rec["pins"])
    forged = p.with_name(f"{rec['key']}.json")
    forged.write_text(json.dumps(cs.sealed(rec)))
    assert cs.check_verdict(forged) == ["the inputs name another certificate"]
    p = other.rename(p)
    (c,) = (tree.store / "accepted" / "certificates").iterdir()
    doc = json.loads(c.read_text())                         # another certificate of the same kind, whole in itself
    doc["data"] = json.loads((REPO / "python" / "examples" / "det_pivot.json").read_text())["data"]
    c.write_text(json.dumps(doc | {"sha256": schema.digest(doc)}))
    assert cs.check_verdict(p) == [f"the certificate {c.name} holds another certificate"]


@pytest.mark.parametrize("by", ["run", "api"])
def test_a_declared_limit_is_in_the_record(tree: SimpleNamespace, by: str) -> None:
    (tree.root / "gates" / "heartbeat_policy.toml").write_bytes((REPO / "gates" / "heartbeat_policy.toml").read_bytes())
    tree.cert.with_name("det 1.meta.toml").write_text("max_heartbeats = 400000\n")
    if by == "run":
        run.main([str(tree.cert)])
    else:
        api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)
    p = verdict_file(tree.store)
    rec = json.loads(p.read_text())
    assert rec["inputs"]["max_heartbeats"] == "400000" and "set_option maxHeartbeats 400000" in rec["lean_source"]
    assert cs.examine(p) == ([], cs.SAME)


def test_a_verdict_about_another_source_is_not_stored(tree: SimpleNamespace) -> None:
    c = json.loads(tree.cert.read_text())
    v = run.run_cert(c)
    with pytest.raises(cs.StoreError, match="another Lean source"):
        cs.store_tool(c, v | {"lean_sha256": "0" * 64}, cs.check_inputs(c))


def test_a_kernel_root_outside_git_can_store(tree: SimpleNamespace) -> None:
    (tree.top / ".git").rename(tree.top / "nogit")
    assert run.main([str(tree.cert)]) == 0
    assert cs.check_verdict(verdict_file(tree.store)) == []


def test_api_check_leaves_the_same_record(tree: SimpleNamespace) -> None:
    r = api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)
    assert r["verdict"] == "PASS" and r["provenance"]["certificate_stored"] == str(verdict_file(tree.store))
    held = files(tree.store)
    assert run.main([str(tree.cert)]) == 0 and files(tree.store) == held


def _stop(tree: SimpleNamespace) -> dict[str, Any]:
    t = tree.top.parent / "transcript"
    t.write_text('{"timestamp":"2020-01-01T00:00:00Z"}\n')
    return certhook.answer("stop", {"session_id": "x", "transcript_path": str(t)}, [tree.root], tree.top.parent / "state") or {}


@pytest.mark.parametrize("as_file", [True, False])
def test_api_check_names_what_it_accepted_and_could_not_store(tree: SimpleNamespace, capsys: pytest.CaptureFixture[str],
                                                              as_file: bool) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only folder")
    c = json.loads(tree.cert.read_text())
    tree.store.mkdir()
    tree.store.chmod(0o555)
    try:
        r = api.check(c, cert_path=tree.cert if as_file else None)
        assert r["verdict"] == "PASS" and "Permission denied" in r["provenance"]["certificate_store_error"]
        assert "custodes_cert.api: ACCEPTED BUT NOT STORED" in capsys.readouterr().err
        (i,) = cs.missing([tree.root])
        assert (i.state, i.kind) == ("not stored", "certificate") and "Permission denied" in i.why
        assert cs.main(["missing"]) == 1 and i.command in _stop(tree)["reason"]
    finally:
        tree.store.chmod(0o755)
    q = subprocess.run(["bash", "-c", i.command.replace("python3", sys.executable, 1)], capture_output=True, text=True)
    assert q.returncode == 0, q.stderr                              # the command it names stores it
    assert cs.missing([tree.root]) == [] and [f.suffix for f in run.WORK.iterdir()] == [".lean"]


def test_the_workspace_command_passes_on_what_was_not_stored(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                             capfd: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """`custodiet workspace check --layer kernel` reads the runner's answer; what the runner says on stderr about a
    certificate it could not store must reach the user too."""
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only folder")
    ws = tmp_path / "ws"
    (ws / workspace.TARGETS).mkdir(parents=True)
    (ws / workspace.TARGETS / "det.json").write_bytes(tree.cert.read_bytes())
    env = {**os.environ, "PYTHONPATH": str(REPO / "python")}

    def lean_env(given: dict[str, str], root: Path) -> dict[str, str]:
        return {**given, "PATH": env["PATH"], "PYTHONPATH": env["PYTHONPATH"]}
    monkeypatch.setattr(leansetup, "kernel_root", always(tree.root))
    monkeypatch.setattr(leansetup, "status", always((True, "")))
    monkeypatch.setattr(leansetup, "lean_env", lean_env)
    monkeypatch.setattr(workspace, "custodiet_exe", always(None))       # else check() leaves $CUSTODIET_EXE behind
    tree.store.mkdir()
    tree.store.chmod(0o555)
    try:
        assert workspace.check(ws, "kernel") == 0
    finally:
        tree.store.chmod(0o755)
    out, err = capfd.readouterr()
    (i,) = cs.missing([tree.root])
    assert "PASS=1" in out and "ACCEPTED BUT NOT STORED" in err and i.command in err
    assert workspace.check(ws, "kernel") == 0 and "NOT STORED" not in capfd.readouterr().err
    assert cs.missing([tree.root]) == []


def test_the_command_that_stores_works_in_another_shell(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:
    """The checkout was named by $CUSTODES_ROOT alone, and the certificate came through the temporary folder where
    `custodiet cert check` puts it: neither is there in the shell in which the command is run."""
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only folder")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    handed = tmp_path / "tmp" / "custodes-certs" / "det.json"
    handed.parent.mkdir(parents=True)
    handed.write_bytes(tree.cert.read_bytes())
    tree.store.mkdir()
    tree.store.chmod(0o555)
    try:
        assert run.main([str(handed)]) == 0
    finally:
        tree.store.chmod(0o755)
    (i,) = cs.missing([tree.root])
    assert i.command.startswith(f"CUSTODES_ROOT={shlex.quote(str(tree.root))} ") and str(handed) not in i.command
    handed.unlink()
    env = {k: v for k, v in os.environ.items() if k != "CUSTODES_ROOT"}
    r = subprocess.run(["bash", "-c", i.command.replace("python3", sys.executable, 1)], capture_output=True, text=True,
                       env=env, cwd=tmp_path)
    assert r.returncode == 0 and "NOT STORED" not in r.stderr, r.stderr
    assert cs.missing([tree.root]) == [] and [f.suffix for f in run.WORK.iterdir()] == [".lean"]


def test_api_check_keeps_its_verdict_when_the_pins_cannot_be_read(tree: SimpleNamespace) -> None:
    pins = tree.root / "gates" / "replay" / "binaries.toml"
    held = pins.read_text()
    pins.write_text("not toml [[[")
    r = api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)
    assert r["verdict"] == "PASS" and "TOMLDecodeError" in r["provenance"]["certificate_store_error"]
    assert [i.state for i in cs.missing([tree.root])] == ["not stored"]
    pins.write_text(held)
    api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)
    assert cs.missing([tree.root]) == [] and [f.suffix for f in run.WORK.iterdir()] == [".lean"]     # no note stays


# ------------------------------------------------------------------ unsigned records count for nothing

def test_a_stored_tool_certificate_is_never_reused(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """api.check(reuse=True) is the real reuse path: with only the new records in the store it runs the kernel."""
    run.main([str(tree.cert)])
    p = verdict_file(tree.store)
    c = json.loads(tree.cert.read_text())
    ran: list[int] = []
    real = run.run_cert

    def counted(*a: Any, **k: Any) -> dict[str, Any]:
        ran.append(1)
        return real(*a, **k)
    monkeypatch.setattr(run, "run_cert", counted)
    assert api.find_reusable(api.reuse_inputs(c), tree.store) is None
    p.write_text(json.dumps(json.loads(p.read_text()) | {"signed": True}))
    checks = tree.store / "checks"
    checks.mkdir()
    (checks / p.name).write_bytes(p.read_bytes())       # even carried into the folder that is read, and claiming more
    assert api.check(c, reuse=True)["verdict"] == "PASS" and ran == [1]


def test_a_stored_module_counts_neither_for_a_release_nor_for_reuse(module: SimpleNamespace) -> None:
    """The real paths: the release cone (declcert.Index as release_cone loads it), certbatch in both modes, lemmacert."""
    r = certify(module)
    p = Path(r["stored"])
    h, rows = cs.read_module(p.read_bytes())
    p.write_bytes(cs.encode(h | {"signed": True}, rows))
    decls = module.store / "decls"
    assert not decls.exists()                           # nothing was put where bundles are read
    cone = {tuple(x["name"]): str(x["key"]) for x in rows}
    ix = declcert.Index.load_store(module.root, REPO)
    assert ix.bundles == [] and declcert.release_findings([("m", cone)], ix)[0]
    decls.mkdir()
    (decls / p.name).write_bytes(p.read_bytes())        # carried into that folder by hand, claiming to be signed
    for signed in (True, False):
        ix = declcert.Index.load_store(module.root, REPO, require_signature=signed)
        assert ix.bundles == [] and len(ix.ignored) == 1
        assert any("not certified" in f for f in declcert.release_findings([("m", cone)], ix)[0])
        assert certbatch.load_known(signed).keys == {}
    st, pins = {"expr_hash": "1", "pp_sha256": "2"}, {"toolchain": TOOLCHAIN}
    assert lemmacert.reuse("a", st, pins, module.store, REPO)["verdict"] == "MISS"
    (module.store / "lemmas").mkdir()
    lemmacert.cert_path(module.store, lemmacert.reuse_key("a", st, pins)).write_bytes(p.read_bytes().splitlines()[0])
    assert lemmacert.reuse("a", st, pins, module.store, REPO)["verdict"] == "REFUSED"


def test_a_signed_bundle_of_the_same_closure_is_left_alone(module: SimpleNamespace) -> None:
    decls = module.store / "decls"
    decls.mkdir(parents=True)
    b = decls / f"{module.answer['closure_sha256']}.jsonl"
    b.write_text("bundle")
    sign.sig_path(b).write_text("signature")
    assert certify(module)["verdict"] == "ACCEPT"
    assert b.read_text() == "bundle" and sign.sig_path(b).read_text() == "signature"


def test_the_child_can_sign_nothing_and_reuse_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = tmp_path / "a key"
    key.write_text("k")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(key))
    e = cs.child_env(tmp_path / "work")
    assert not Path(e["CUSTODES_SIGNING_KEY"]).exists() and e["CUSTODES_COLD"] == "1"
    assert e["CUSTODES_RECEIPT_WRITE"] == "0" and e["CUSTODES_DECLLEDGER"] == "off"
    assert Path(e["CUSTODES_ALEXANDRIA"]).is_relative_to(tmp_path) and Path(e["CUSTODES_RECEIPT_STORE"]).is_relative_to(tmp_path)


# ------------------------------------------------------------------ module certificates

def _facts() -> dict[declcert.Name, declcert.Facts]:
    """The fixture's declarations and two more theorems, each resting on the one before."""
    out = dict(g3.declcert_facts(EXPORT))
    for n, dep, h in ((("N", "twice_one"), ("twice_zero",), "a"), (("N", "twice_two"), ("N", "twice_one"), "b")):
        out[n] = declcert.Facts("thm", h * 64, h * 64, frozenset({n}), frozenset({dep, ("Nat",)}))
    return out


OWN: list[declcert.Name] = [("twice_zero",), ("N", "twice_one"), ("N", "twice_two")]
LIB = Path(".lake") / "build" / "lib" / "lean"


def _answer(own: list[declcert.Name], root: Path = REPO) -> dict[str, Any]:
    """What the child process answers for a module whose own declarations are `own`, with the pins of `root`."""
    facts = _facts()
    pins = {p: str(api.toml_loads((root / "gates/replay/binaries.toml").read_text())[TOOLCHAIN][p]) for p in declcert.PIN_NAMES}
    keys = declcert.compute_keys(facts, TOOLCHAIN, pins)
    rows, imported = cs.rows_of(facts, keys, own)
    return {"findings": [], "reused": [], "notes": [f"module M: 1 roots; {cs.KERNELS_NOTE}"], "rows": rows,
            "imported": imported, "toolchain": TOOLCHAIN, "pins": pins, "closure_declarations": len(facts),
            "closure_sha256": g3._sha256_file(EXPORT), "axioms": ["propext"], "skipped": []}  # pyright: ignore[reportPrivateUsage]


def built(proj: Path, name: str, src: Path, imports: list[str] | None = None) -> None:
    """What `lake build` leaves: an .olean file with the imports of the source and Init (or `imports`), and the trace that
    names the source and holds the hash of its text and the hash of the .olean file."""
    o = cs.olean_file(proj, name)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_bytes(key_screen.fake_olean(["Init", *certbatch.imports_of(src)] if imports is None else imports, name))
    o.with_suffix(".trace").write_text(json.dumps({"schemaVersion": "2025-09-10", "outputs": {"m": False, "o": [
        cs.lake_hash(o.read_bytes()) + ".olean"]}, "inputs": [
        ["deps", [["imports", "00000000000006bb"]]], ["Lean 4.35.0", "407ce514b71d5a10"],
        [str(src), cs.lake_text_hash(src.read_bytes())], ["options", "00000000000006bb"]]}))


@pytest.fixture()
def module(tree: SimpleNamespace) -> SimpleNamespace:
    """A built module Paper.Main that imports Paper.Base, whose theorems are those of the fixture export."""
    own = list(OWN)
    proj = tree.top / "docs" / "papers" / "a paper"
    (proj / "Paper").mkdir(parents=True)
    (proj / "lean-toolchain").write_text(TOOLCHAIN + "\n")
    (proj / "lakefile.toml").write_text('name = "Paper"\n')
    (proj / "lake-manifest.json").write_text('{"packages": [{"name": "mathlib", "type": "git", "rev": "aaa"}]}')
    (proj / "Paper" / "Base.lean").write_text("import Mathlib.Logic.Basic\ndef base := 1\n")
    src = proj / "Paper" / "Main.lean"
    src.write_text("import Paper.Base\n/- theorem gone : False -/\n" +
                   "".join(f"theorem {declcert.dotted(n)} : True := trivial\n" for n in own))
    for m in ("Base", "Main"):
        built(proj, f"Paper.{m}", proj / "Paper" / f"{m}.lean")
    a = _answer(own) | {"lean_path": [str(proj / LIB)]}
    tree.__dict__.update(proj=proj, src=src, own=own, answer=a, checker=always(a))
    return tree


def certify(m: SimpleNamespace, **k: Any) -> dict[str, Any]:
    r = cs.certify_module("Paper.Main", m.proj, checker=k.pop("checker", m.checker), **k)
    return r


def test_a_module_is_stored_and_copied_beside_the_paper(module: SimpleNamespace) -> None:
    out = module.proj / "certificates"
    r = certify(module, out=out)
    assert r["verdict"] == "ACCEPT", r
    p, copy = Path(r["stored"]), Path(r["copy"])
    assert copy.name == "Paper.Main.modulecert.jsonl" and copy.read_bytes() == p.read_bytes()
    h, rows = cs.read_module(p.read_bytes())
    assert h["signed"] is False and h["notice"] == cs.NOTICE and p.stem == h["key"]
    assert set(h["sources"]) == {"Paper.Main", "Paper.Base"} and h["project"] == "docs/papers/a paper"
    assert {tuple(x["name"]) for x in rows} >= set(module.own) and h["leanchecker"] == h["nanoda"] == "PASS"
    assert cs.check_module(p) == ["the Lean project 'docs/papers/a paper' was not found; name it with --project"] \
        or cs.check_module(p) == []
    assert cs.check_module(p, module.proj) == [] and cs.check_module(copy) == []
    assert cs.main(["check", str(copy)]) == 0
    time.sleep(1.1)
    again = certify(module)
    assert again["stored"] == r["stored"] and copy.read_bytes() == p.read_bytes()


def test_a_copy_that_cannot_be_written_is_not_called_nothing_stored(module: SimpleNamespace, tmp_path: Path) -> None:
    (tmp_path / "a file").write_text("x")
    r = certify(module, out=tmp_path / "a file")
    assert r["verdict"] == "ERROR" and "stored, but not copied" in r["reasons"][0] and "copy" not in r, r
    assert cs.check_module(Path(r["stored"]), module.proj) == []
    assert [i.name for i in cs.missing([module.root])] == ["Paper.Base"]


def test_lake_text_hash() -> None:
    """Values lake 4.35.0 wrote to the traces of gates/fixtures/g2/pass_project_covered/proj; and a file with CRLF,
    which lake reads as LF."""
    p = REPO / "gates" / "fixtures" / "g2" / "pass_project_covered" / "proj"
    assert cs.lake_text_hash((p / "Fix.lean").read_bytes()) == "a4a397b218b501af"
    assert cs.lake_text_hash((p / "Fix" / "A.lean").read_bytes()) == "a6df0fdc3f52441d"
    assert cs.lake_text_hash(b"import Fix.A\r\n") == cs.lake_text_hash(b"import Fix.A\n") == "a4a397b218b501af"
    assert cs.lake_hash(b"import Fix.A\n") == "a4a397b218b501af" != cs.lake_hash(b"import Fix.A\r\n")    # bytes as they are


@pytest.mark.parametrize("name", ["Main", "Base"])
def test_a_module_that_lean_loads_from_a_package_is_refused(module: SimpleNamespace, tmp_path: Path, name: str) -> None:
    """The folders of the packages come first on Lean's path. With a module of the same name there, the kernels read that
    one, and the certificate would name the source of the project's, a false theorem for example."""
    own, theirs = module.proj / LIB, tmp_path / "package" / LIB
    shutil.copytree(own, theirs)

    def on(*path: Path) -> dict[str, Any]:
        return certify(module, checker=always(module.answer | {"lean_path": [str(p) for p in path]}))
    (theirs / "Paper" / f"{name}.olean").write_bytes(b"another module")
    for r in (on(theirs, own), on(tmp_path, theirs, own), on()):
        assert r["verdict"] == "ERROR" and "the kernels read another module of that name" in r["reasons"][0], r
    assert f"Paper.{name}: " in on(theirs, own)["reasons"][0] and files(module.store) == []
    shutil.rmtree(theirs / "Paper")
    for first in (theirs / "Paper.olean", theirs / "Paper" / "Else.olean"):     # the first part of the name decides the folder
        first.parent.mkdir(exist_ok=True)
        first.write_bytes(b"x")
        assert on(theirs, own)["verdict"] == "ERROR" and on(own, theirs)["verdict"] == "ACCEPT"
        first.unlink()
    shutil.copytree(own, theirs, dirs_exist_ok=True)        # the same files: nothing else was read
    assert on(theirs, own)["verdict"] == "ACCEPT"


@pytest.mark.parametrize("name", ["Main", "Base"])
@pytest.mark.parametrize("change", ["other bytes", "one more part", "outputs: null", "outputs: 1"])
def test_an_olean_file_that_the_build_did_not_leave_is_refused(module: SimpleNamespace, name: str, change: str) -> None:
    """The kernels read the .olean file, the certificate names the source: the trace must tie both. Lake does not compare."""
    o = cs.olean_file(module.proj, f"Paper.{name}")
    t = o.with_suffix(".trace")
    if change == "other bytes":
        o.write_bytes(b"made from another source")
    elif change == "one more part":
        Path(f"{o}.private").write_bytes(b"x")
    else:
        t.write_text(json.dumps(json.loads(t.read_text()) | {"outputs": None if change.endswith("null") else {"o": 1}}))
    r = certify(module)
    assert r["verdict"] == "ERROR" and f"build it again: lake build +Paper.{name}" in r["reasons"][0], r
    assert files(module.store) == []


def test_every_part_of_a_built_module_is_compared(module: SimpleNamespace) -> None:
    o = cs.olean_file(module.proj, "Paper.Main")
    t = o.with_suffix(".trace")
    ends = ["", ".server", ".private"]
    for e in ends[1:]:
        Path(f"{o}{e}").write_bytes(b"a\r\n" + e.encode())
    named = [f"{cs.lake_hash(Path(f'{o}{e}').read_bytes())}.olean{e}" for e in ends]
    t.write_text(json.dumps(json.loads(t.read_text()) | {"outputs": {"m": True, "o": named}}))
    assert certify(module)["verdict"] == "ACCEPT"
    Path(f"{o}.private").write_bytes(b"a\n.private")
    assert "build it again" in certify(module)["reasons"][0]


def test_a_source_that_was_not_built_is_refused(module: SimpleNamespace, tmp_path: Path) -> None:
    """--source naming a file with the same theorem names and other statements."""
    other = tmp_path / "Other.lean"
    other.write_text(module.src.read_text().replace(": True := trivial", ": 1 = 2 := by exact myth"))
    r = certify(module, source=other, out=tmp_path / "paper")
    assert r["verdict"] == "ERROR" and "not the text" in r["reasons"][0], r
    assert files(module.store) == [] and not (tmp_path / "paper").exists()
    same = tmp_path / "Same.lean"
    same.write_bytes(module.src.read_bytes())               # the same text under another name is what was built
    assert certify(module, source=same)["verdict"] == "ACCEPT"


def test_a_stale_copy_of_a_source_is_not_taken_for_the_built_one(module: SimpleNamespace) -> None:
    for name in ("Main", "Base"):
        new = module.proj / "src" / "Paper" / f"{name}.lean"
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_text((module.proj / "Paper" / f"{name}.lean").read_text() + "-- the built one\n")
        built(module.proj, f"Paper.{name}", new)
    (module.proj / "lakefile.toml").write_text('name = "Paper"\nsrcDir = "src"\n')
    r = certify(module)
    assert r["verdict"] == "ACCEPT", r
    src = cs.read_module(Path(r["stored"]).read_bytes())[0]["sources"]
    assert {k: v["path"] for k, v in src.items()} == {"Paper.Main": "src/Paper/Main.lean", "Paper.Base": "src/Paper/Base.lean"}


@pytest.mark.parametrize("name", ["Main", "Base"])
@pytest.mark.parametrize("trace", [None, "[]", "x", '{"inputs": []}', '{"inputs": [["/a/Paper/Other.lean", "0000000000000000"]]}'])
def test_without_a_trace_of_the_source_nothing_is_stored(module: SimpleNamespace, name: str, trace: str | None) -> None:
    t = cs.olean_file(module.proj, f"Paper.{name}").with_suffix(".trace")
    if trace is None:
        t.unlink()
    else:
        t.write_text(trace)
    r = certify(module)
    assert r["verdict"] == "ERROR" and f"Paper.{name}" in r["reasons"][0] and files(module.store) == [], r


@pytest.mark.parametrize("inputs", [None, [], [["/a/Paper/Other.lean", "0" * 16]], "twice"])
def test_a_trace_that_does_not_name_one_source_is_refused(module: SimpleNamespace, inputs: object) -> None:
    """The .olean file is the one this build left; its source is what the trace does not say."""
    t = cs.olean_file(module.proj, "Paper.Main").with_suffix(".trace")
    j = json.loads(t.read_text())
    j["inputs"] = j["inputs"] * 2 if inputs == "twice" else inputs
    t.write_text(json.dumps(j))
    r = certify(module)
    assert r["verdict"] == "ERROR" and "source files, not one" in r["reasons"][0] and files(module.store) == [], r


def test_an_edited_run_of_a_module_certificate_is_refused(module: SimpleNamespace) -> None:
    p = Path(certify(module)["stored"])
    h, rows = cs.read_module(p.read_bytes())
    p.write_bytes(cs.encode(h | {"run": {"at": "2020-01-01T00:00:00Z"}}, rows))
    assert any("was edited" in x for x in cs.check_module(p, module.proj))


@pytest.mark.parametrize("edit", [{"imported": None}, {"imported": 5}, {"module": ["x"]}, {"theorems": 1}, {"axioms": 3},
                                  {"sources": {"Paper.Main": None}}, {"sources": "other"}, {"packages": 1}, {"run": 1}])
def test_a_malformed_record_is_refused_and_hides_nothing(module: SimpleNamespace, edit: dict[str, Any]) -> None:
    """One bad file in the store must not stop the list."""
    p = Path(certify(module)["stored"])
    h, rows = cs.read_module(p.read_bytes())
    p.unlink()
    if edit == {"sources": "other"}:
        edit = {"sources": h["sources"] | {"Paper.Base": None}}
    h |= edit
    h["key"] = cs.content_key(h, rows)
    f = p.with_name(h["key"] + ".jsonl")
    f.write_bytes(cs.encode(cs.sealed(h), rows))
    assert cs.check_module(f, module.proj) != []
    assert "Paper.Base" in [i.name for i in cs.missing([module.root])]


def test_a_theorem_the_certificate_does_not_speak_for_is_said(module: SimpleNamespace,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    module.src.write_text(module.src.read_text() + "theorem unseen : True := trivial\n")
    built(module.proj, "Paper.Main", module.src)
    r = certify(module)
    assert r["verdict"] == "ACCEPT" and r["not_covered"] == ["unseen"]
    assert cs.main(["check", r["stored"], "--project", str(module.proj)]) == 0
    assert "not covered, as when it was made: unseen" in capsys.readouterr().out


def test_the_keys_are_those_of_declcert(module: SimpleNamespace) -> None:
    facts = _facts()
    keys = declcert.compute_keys(facts, TOOLCHAIN, module.answer["pins"])
    assert all(r["key"] == keys[tuple(r["name"])] for r in module.answer["rows"])


def _twice(h: dict[str, Any], r: list[dict[str, Any]]) -> None:
    r.append(dict(r[0]))
    h["declarations"] = len(r)


def _dropped(h: dict[str, Any], r: list[dict[str, Any]]) -> None:
    r.pop()
    h["declarations"] = len(r)


EDITS: dict[str, Callable[[dict[str, Any], list[dict[str, Any]]], object]] = {
    "statement": lambda h, r: r[0].__setitem__("type_hash", "0" * 64),
    "value": lambda h, r: r[0].__setitem__("value_hash", "0" * 64),
    "name": lambda h, r: r[0].__setitem__("name", ["Other"]),
    "kind": lambda h, r: r[0].__setitem__("kind", "axiom"),
    "dependency": lambda h, r: r[-1].__setitem__("deps", r[-1]["deps"][1:]),
    "pin": lambda h, r: h["pins"].__setitem__("nanoda_bin", "0" * 64),
    "toolchain": lambda h, r: h.__setitem__("toolchain", "leanprover/lean4:v4.0.0"),
    "duplicate row": _twice,
    "dropped row": _dropped,
    "missing theorem": lambda h, r: h["theorems"].pop(),
    "imported key": lambda h, r: h["imported"].append("0" * 64),
    "kernel": lambda h, r: h.__setitem__("nanoda", "KILLED (signal 9)"),
    "axiom": lambda h, r: h["axioms"].append("sorryAx"),
    "signed": lambda h, r: h.__setitem__("signed", True),
    "source": lambda h, r: h.__setitem__("source_sha256", "0" * 64),
    "closure": lambda h, r: h.__setitem__("closure_sha256", "")}


NAMED = {"duplicate row": "is listed twice", "missing theorem": "theorems listed in the header",
         "kernel": "both kernels' PASS", "axiom": "axioms missing", "signed": "does not say that it is unsigned",
         "statement": "does not follow from", "dependency": "does not follow from", "pin": "does not follow from"}


@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("rekeyed", [False, True])
def test_an_edited_module_certificate_is_refused(module: SimpleNamespace, tmp_path: Path, edit: str, rekeyed: bool) -> None:
    """Also when the forger recomputes the hash of the whole file: the inner checks must see each change themselves."""
    h, rows = cs.read_module(Path(certify(module)["stored"]).read_bytes())
    EDITS[edit](h, rows)
    if rekeyed:
        h["key"] = cs.content_key(h, rows)
        h = cs.sealed(h)
    f = tmp_path / "forged.modulecert.jsonl"
    f.write_bytes(cs.encode(h, rows))
    why = cs.check_module(f, module.proj)
    assert why != [] and any(NAMED.get(edit, "") in w for w in why), why


@pytest.mark.parametrize("line", [0, 1])
def test_a_field_that_stands_twice_in_a_module_certificate_is_refused(module: SimpleNamespace, line: int) -> None:
    p = Path(certify(module)["stored"])
    lines = p.read_text().splitlines()
    lines[line] = lines[line].replace("{", '{"module": "Other", ' if line == 0 else '{"kind": "axiom", ', 1)
    p.write_text("\n".join(lines) + "\n")
    assert any("a field stands twice" in x for x in cs.check_module(p, module.proj))
    assert "Paper.Main" in [i.name for i in cs.missing([module.root])]
    r = certify(module)
    assert r["verdict"] == "ERROR" and "different content under one key" in r["reasons"][0], r


def test_a_dropped_row_is_named_twice_over(module: SimpleNamespace) -> None:
    """By the count, and, when the count is edited too, by the row that depends on it."""
    h, rows = cs.read_module(Path(certify(module)["stored"]).read_bytes())
    left = [r for r in rows if r["name"] != ["twice_zero"]]
    assert len(left) == len(rows) - 1
    assert "the header counts 3 declarations, the file has 2" in cs.module_problems(h, left)
    why = cs.module_problems(h | {"declarations": len(left)}, left)
    assert any("neither a row nor an imported key" in w for w in why), why


def test_a_small_edit_is_caught_by_the_key_alone(module: SimpleNamespace, tmp_path: Path) -> None:
    h, rows = cs.read_module(Path(certify(module)["stored"]).read_bytes())
    f = tmp_path / "x.modulecert.jsonl"
    f.write_bytes(cs.encode(cs.sealed(h | {"closure_declarations": 1}), rows))
    assert cs.check_module(f, module.proj) == ["the key is not the hash of the content"]


def test_a_stale_certificate_is_refused(module: SimpleNamespace) -> None:
    p = Path(certify(module)["stored"])

    def after(f: Path, text: str) -> list[str]:
        held = f.read_text()
        f.write_text(text)
        try:
            return cs.check_module(p, module.proj)
        finally:
            f.write_text(held)
    assert "source of Paper.Main changed" in after(module.src, "theorem other : True := trivial\n")[0]
    assert "source of Paper.Base changed" in after(module.proj / "Paper" / "Base.lean", "def base := 2\n")[0]
    assert "packages" in after(module.proj / "lake-manifest.json", '{"packages": []}')[0]
    assert "toolchain" in after(module.proj / "lean-toolchain", "leanprover/lean4:v4.0.0\n")[0]
    pins = module.root / "gates" / "replay" / "binaries.toml"
    assert "this checkout pins no binaries for" in after(pins, "")[0]
    assert "pin of nanoda_bin differs" in after(pins, pins.read_text().replace(module.answer["pins"]["nanoda_bin"], "0" * 64))[0]
    assert cs.check_module(p, module.proj) == []


def test_a_module_certificate_counts_under_its_own_key_and_with_its_project(module: SimpleNamespace, tmp_path: Path) -> None:
    p = Path(certify(module)["stored"])
    other = p.rename(p.with_name("0" * 64 + ".jsonl"))
    assert cs.check_module(other, module.proj) == ["filed under another key"]
    assert [i.name for i in cs.missing([module.root])] == ["Paper.Base", "Paper.Main"]
    h, rows = cs.read_module(other.read_bytes())
    h |= {"project": "nowhere"}
    h["key"] = cs.content_key(h, rows)
    f = tmp_path / "x.modulecert.jsonl"
    f.write_bytes(cs.encode(cs.sealed(h), rows))
    assert cs.check_module(f) == ["the Lean project 'nowhere' was not found; name it with --project"]


def test_the_rows_of_one_key_have_the_same_dependencies(module: SimpleNamespace) -> None:
    """The declarations of an inductive type share one key, made from the dependencies of one of their rows."""
    r = certify(module, checker=always(module.answer | _answer([("Nat",), *module.own])))
    h, rows = cs.read_module(Path(r["stored"]).read_bytes())
    nat = [x for x in rows if x["key"] == next(y["key"] for y in rows if y["name"] == ["Nat"])]
    assert len(nat) > 1 and cs.module_problems(h, rows) == []
    nat[-1]["deps"] = ["0" * 64]
    why = cs.module_problems(h, rows)
    assert any("the declarations of one key differ in their dependencies" in x for x in why), why


def test_a_theorem_of_the_source_must_be_in_the_certificate(module: SimpleNamespace, tmp_path: Path) -> None:
    """A certificate consistent in itself, made without one theorem of the source."""
    h, _ = cs.read_module(Path(certify(module)["stored"]).read_bytes())
    a = _answer(module.own[1:])
    assert len(a["rows"]) == 2
    h |= {"imported": a["imported"], "declarations": len(a["rows"]),
          "theorems": sorted(declcert.dotted(tuple(r["name"])) for r in a["rows"] if r["kind"] == "thm")}
    h["key"] = cs.content_key(h, a["rows"])
    h = cs.sealed(h)
    f = tmp_path / "short.modulecert.jsonl"
    f.write_bytes(cs.encode(h, a["rows"]))
    (why,) = cs.check_module(f, module.proj)
    assert "theorems of the source are not in the certificate" in why and declcert.dotted(module.own[0]) in why


@pytest.mark.parametrize("change, verdict", [
    ({"findings": ["module M: nanoda rejects (rc 1)"]}, "REJECT"), ({"findings": ["timeout after 7200s"]}, "ERROR"),
    ({"reused": ["module M"]}, "ERROR"), ({"notes": []}, "ERROR"), ({"axioms": ["sorryAx"]}, "ERROR")])
def test_a_module_that_did_not_pass_is_not_stored(module: SimpleNamespace, change: dict[str, Any], verdict: str) -> None:
    r = certify(module, checker=always(module.answer | change))
    assert r["verdict"] == verdict and files(module.store) == []


def test_a_source_changed_during_the_check_is_not_stored(module: SimpleNamespace) -> None:
    def edits(p: Path, m: str) -> dict[str, Any]:
        module.src.write_text(module.src.read_text() + "-- later\n")
        a: dict[str, Any] = module.answer
        return a
    r = certify(module, checker=edits)
    assert r["verdict"] == "ERROR" and "changed while the check ran" in r["reasons"][0] and files(module.store) == []


def test_a_package_changed_during_the_check_is_not_stored(module: SimpleNamespace) -> None:
    def updates(p: Path, m: str) -> dict[str, Any]:
        (p / "lake-manifest.json").write_text((p / "lake-manifest.json").read_text().replace(
            "[{", '[{"name": "batteries", "type": "git", "rev": "bbb"}, {'))
        a: dict[str, Any] = module.answer
        return a
    r = certify(module, checker=updates)
    assert r["verdict"] == "ERROR" and "changed while the check ran" in r["reasons"][0] and files(module.store) == [], r


def test_an_import_that_cannot_be_read_is_refused(module: SimpleNamespace) -> None:
    base = module.proj / "Paper" / "Base.lean"
    base.write_text("import «Mathlib.Logic.Basic\ndef base := 1\n")
    built(module.proj, "Paper.Base", base)
    r = certify(module)
    assert r["verdict"] == "ERROR" and "an import of" in r["reasons"][0] and "cannot be read" in r["reasons"][0], r


def test_the_command_for_modules(module: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert cs.certify_module("../Main", module.proj, checker=module.checker)["reasons"] == ["not a module name"]

    def answers(name: str, *_: Any) -> dict[str, Any]:
        return {"verdict": {"A": "ACCEPT", "R": "REJECT", "E": "ERROR"}[name]}
    monkeypatch.setattr(cs, "certify_module", answers)
    assert [cs.main(["module", *names]) for names in ("A", "AR", "RA", "AE", "RE", "EA")] == [0, 1, 1, 2, 2, 2]
    capsys.readouterr()
    assert cs.main(["module", "A", "A", "--source", "x.lean"]) == 2 and "--source names the source of one module" in capsys.readouterr().err


def test_a_pin_changed_during_the_check_of_a_module_is_not_stored(module: SimpleNamespace) -> None:
    """The child read the pins late: it names pins under which nothing was checked."""
    def during(p: Path, m: str) -> dict[str, Any]:
        _other_pin(module)
        a: dict[str, Any] = module.answer | _answer(module.own, module.root)
        return a
    r = certify(module, checker=during)
    assert r["verdict"] == "ERROR" and "changed while the check ran" in r["reasons"][0] and files(module.store) == [], r
    module.answer |= _answer(module.own, module.root)
    assert certify(module, checker=always(module.answer))["verdict"] == "ACCEPT"         # the same pins, before and after


def test_a_child_that_dies_is_an_error(module: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", "/bin/false")
    r = cs.certify_module("Paper.Main", module.proj)
    assert r["verdict"] == "ERROR" and "did not finish" in r["reasons"][0] and files(module.store) == []


class _G3:
    """The Lean side of _replay, without Lean: the export is the fixture, the kernels say what `kernels` says."""

    def __init__(self, mp: pytest.MonkeyPatch, own: list[declcert.Name], top: Path, built: int = 0, kernels: str = "",
                 data: bytes = EXPORT.read_bytes(), skipped: tuple[declcert.Name, ...] = ()) -> None:
        self.calls: list[str] = []
        self.package, core = top / "a package", top / "toolchain" / "lib" / "lean"
        for d in (self.package, core / "Init"):
            d.mkdir(parents=True)

        def grun(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
            self.calls.append(" ".join(cmd))
            return subprocess.CompletedProcess(cmd, built, "", "")

        def export(host: Path, mods: list[str], extra: Path | None, out: Path, roots: Path) -> None:
            self.calls.append("export")
            out.write_bytes(data)
            roots.write_text("".join(json.dumps(list(n)) + "\n" for n in own))
            Path(f"{roots}.skipped").write_text("".join(json.dumps(list(n)) + "\n" for n in skipped))

        def check(label: str, exp: Path, roots: Path, rep: Any, ud: Path, *a: Any) -> None:
            (ud / "kernel-export.ndjson").write_bytes(exp.read_bytes())
            if kernels:
                rep.fail(f"{label}: {kernels}")
            else:
                rep.note(f"{label}: 3 roots, closure 9 declarations, axioms []; {cs.KERNELS_NOTE}")

        def olean(*_: Any) -> None:
            self.calls.append("olean")
        mp.setattr("gates.common.run", grun)
        mp.setattr(g3, "check_pins", always(True))
        mp.setattr(g3, "export_modules", export)
        mp.setattr(g3, "olean_digests", always(None))
        mp.setattr(g3, "tool", always(str(top / "toolchain" / "bin" / "lean")))
        mp.setattr(g3, "lean_path", always(f"{self.package}:{LIB}:{core}"))
        mp.setattr(g3, "declcert_facts", always(_facts()))
        mp.setattr(g3, "check_export", check)
        mp.setattr(g3, "check_olean", olean)


def test_the_replay_answers_with_the_rows_of_the_module(module: SimpleNamespace, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    f = _G3(monkeypatch, module.own, tmp_path)
    a = cs._replay(module.proj, "Paper.Main", tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert a["findings"] == [] and f.calls == ["lake build --no-build +Paper.Main", "export", "olean"]
    assert a["rows"] == module.answer["rows"] and a["imported"] == module.answer["imported"]
    assert a["lean_path"] == [str(p) for p in (f.package, module.proj / LIB, tmp_path / "toolchain" / "lib" / "lean")]
    assert certify(module, checker=always(a))["verdict"] == "ACCEPT"


def test_what_was_not_replayed_is_named_as_it_is(module: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _G3(monkeypatch, module.own, tmp_path, skipped=(("N", "x"), ("N.x",), ("1 = 2", 3)))
    a = cs._replay(module.proj, "Paper.Main", tmp_path)  # pyright: ignore[reportPrivateUsage]
    r = certify(module, checker=always(a))
    assert r["verdict"] == "ACCEPT" and r["not_covered"] == ["N.x", "«1 = 2».3", "«N.x»"], r


@pytest.mark.parametrize("name", ["Main", "Base"])
@pytest.mark.parametrize("change", ["one more", "without Init", "another", "unreadable"])
def test_a_module_that_was_built_on_other_imports_is_refused(module: SimpleNamespace, name: str, change: str) -> None:
    """Code of the project ran during the build (`setEnv`): the module is built on one whose propext says False, or whose `=`
    holds for all. The certificate would name neither, and call that propext a permitted axiom."""
    src = module.proj / "Paper" / f"{name}.lean"
    named = ["Init", *certbatch.imports_of(src)]
    built(module.proj, f"Paper.{name}", src, {"one more": [*named, "Paper.Evil"], "without Init": named[1:],
                                              "another": ["Init", "Paper.Evil"], "unreadable": ["Init", "a..b"]}[change])
    r = certify(module)
    assert r["verdict"] == "ERROR" and f"Paper.{name} was built on" in r["reasons"][0] and files(module.store) == [], r
    built(module.proj, f"Paper.{name}", src, [*reversed(named), "Init"])        # the order and a repetition say nothing
    assert certify(module)["verdict"] == "ACCEPT"


@pytest.mark.parametrize("k, why", [({"built": 3}, "lake build +Paper.Main"), ({"kernels": "nanoda rejects (rc 1)"}, "rejects")])
def test_the_replay_reports_a_refusal(module: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      k: dict[str, Any], why: str) -> None:
    f = _G3(monkeypatch, module.own, tmp_path, **k)
    a = cs._replay(module.proj, "Paper.Main", tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert why in a["findings"][0] and a["rows"] == [] and "olean" not in f.calls


def test_a_project_with_an_init_of_its_own_is_refused(module: SimpleNamespace, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """Lean would take it before the toolchain's: `1 = 2` in the source could then mean something true."""
    f = _G3(monkeypatch, module.own, tmp_path)
    (f.package / "Init.olean").write_bytes(b"x")
    a = cs._replay(module.proj, "Paper.Main", tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert "modules named like those of the toolchain" in a["findings"][0] and a["findings"][0].endswith(": Init")
    assert a["rows"] == [] and "export" not in f.calls and certify(module, checker=always(a))["verdict"] == "ERROR"


@pytest.mark.parametrize("name, verdict", [(b'{"pre":0,"str":"Quot.sound"}', "REJECT"), (b'{"pre":114,"str":"sound"}', "ACCEPT")])
def test_an_axiom_that_is_only_written_like_a_permitted_one_is_refused(module: SimpleNamespace, tmp_path: Path, name: bytes,
                                                                       monkeypatch: pytest.MonkeyPatch, verdict: str) -> None:
    """axiom «Quot.sound» : False. Its name has one part; gate G3 compares the text of the names."""
    parent = b'{"in":114,"str":{"pre":0,"str":"Quot"}}\n'
    _G3(monkeypatch, module.own, tmp_path, data=EXPORT.read_bytes() + parent + b'{"in":115,"str":' + name + b"}\n"
        b'{"axiom":{"isUnsafe":false,"levelParams":[],"name":115,"type":482}}\n')
    a = cs._replay(module.proj, "Paper.Main", tmp_path)  # pyright: ignore[reportPrivateUsage]
    r = certify(module, checker=always(a))
    assert a["axioms"] == ["Quot.sound"] and r["verdict"] == verdict, r
    if verdict == "REJECT":
        assert "the axiom «Quot.sound», which is only written like a permitted one" in r["reasons"][0] and files(module.store) == []


@pytest.mark.parametrize("kind", ["thm", "axiom"])
def test_a_module_that_declares_an_axiom_is_refused(module: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    more = _facts() | {("N", "more"): declcert.Facts(kind, "c" * 64, "-", frozenset({("N", "more")}), frozenset({("Nat",)}))}
    monkeypatch.setitem(globals(), "_facts", always(more))
    r = certify(module, checker=always(module.answer | _answer([*module.own, ("N", "more")])))
    if kind == "thm":
        assert r["verdict"] == "ACCEPT", r
    else:
        assert r["verdict"] == "ERROR" and r["reasons"] == ["the module declares an axiom: N.more"] and files(module.store) == []


def test_a_package_given_by_a_path_counts_whatever_its_folder_is_called(module: SimpleNamespace) -> None:
    """Its modules are sources of the certificate. Only what lies in the .lake/packages of another project is that one's."""
    dirs = {"a": "../packages/a", "b": "../lean/.lake/packages/b", "c": "../c"}
    (module.proj / "lake-manifest.json").write_text(json.dumps({"packages": [
        {"name": n, "type": "path", "dir": d} for n, d in dirs.items()]}))
    names, folders = cs._packages(module.proj)  # pyright: ignore[reportPrivateUsage]
    assert names == {"a": "path", "b": "path", "c": "path"}
    assert folders == [module.proj.parent / "packages" / "a", module.proj.parent / "c"]


OWN_INIT = "begins with `prelude`"


@pytest.mark.parametrize("head, why", [
    ("prelude\n", OWN_INIT), ("module\nprelude\n", OWN_INIT), ("/- x -/ -- y\nmodule prelude ", OWN_INIT),
    ("moduleprelude\n", "cannot be read"), ("preludeimport Paper.Base\n", "cannot be read"),
    ("-- prelude\n", ""), ("/- prelude -/\n", ""), ("module\n", ""), ("module /- prelude -/\n", ""), ("def prelude := 1\n", "")])
def test_a_module_that_does_not_import_init_is_refused(module: SimpleNamespace, head: str, why: str) -> None:
    """With `prelude` a source can have a propext, an `=` and a Nat of its own."""
    module.src.write_text(head + module.src.read_text())
    built(module.proj, "Paper.Main", module.src)
    r = certify(module)
    assert r["verdict"] == ("ERROR" if why else "ACCEPT") and why in "".join(r.get("reasons", [])), r


def test_the_commands_start_where_there_is_no_resource_module(tmp_path: Path) -> None:
    """Windows has none, and `run`, `api`, `workspace` and the hooks import certstore there before Lean starts."""
    code = ("import sys; sys.modules['resource'] = None\n"
            "import custodes_cert.run, custodes_cert.api, custodes_cert.workspace, custodes_cert.certstore, custodes_cert.certhook")
    env = {**os.environ, "PYTHONPATH": str(REPO / "python"), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)
    assert r.returncode == 0, r.stderr


class _OnC(PosixPath):
    """A path on drive C, as Windows sees it."""
    @property
    def drive(self) -> str:
        return "C:"

    def expanduser(self) -> _OnC:
        return self

    def resolve(self, strict: bool = False) -> _OnC:
        return self


def test_on_windows_the_notes_of_a_session_never_lie_on_drive_c(monkeypatch: pytest.MonkeyPatch) -> None:
    assert certhook.state_file("s", _OnC("/notes")).parent == _OnC("/notes")
    monkeypatch.setattr(api, "WINDOWS", True)
    with pytest.raises(cs.StoreError, match="would lie on drive C"):
        certhook.state_file("s", _OnC("/notes"))


def test_on_windows_the_store_has_to_be_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default lies in the user's profile, on the system drive."""
    monkeypatch.setattr(api, "WINDOWS", True)
    monkeypatch.delenv("CUSTODES_ALEXANDRIA", raising=False)
    with pytest.raises(cs.StoreError, match="set CUSTODES_ALEXANDRIA to a folder"):
        cs.folder()
    with pytest.raises(cs.StoreError, match="set CUSTODES_ALEXANDRIA to a folder"):
        certhook.state_file("s", None)
    assert certhook.answer("post", {"tool_input": {"command": "ls"}}, [tmp_path], None) is None      # not said after each command
    assert cs.folder(tmp_path) == tmp_path / "accepted"
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp_path / "s"))
    assert cs.folder() == tmp_path / "s" / "accepted"
    monkeypatch.setattr(api, "WINDOWS", False)
    monkeypatch.delenv("CUSTODES_ALEXANDRIA")
    assert cs.folder() == Path.home() / ".cache" / "custodes" / "alexandria" / "accepted"


@pytest.mark.parametrize("why", ["no store on Windows without a choice", "lies inside the checkout"])
def test_api_check_needs_no_store_and_names_the_one_it_cannot_use(tree: SimpleNamespace, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    """`run` says the same. The reuse record of `api check` is refused with the certificate: it is written to the store too."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    if "Windows" in why:
        monkeypatch.setattr(api, "WINDOWS", True)
        monkeypatch.delenv("CUSTODES_ALEXANDRIA")
    else:
        monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tree.root / "store"))
    for reuse in (False, True):
        r = api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert, reuse=reuse)
        p = r["provenance"]
        assert r["verdict"] == "PASS" and "stored" not in p and "certificate_stored" not in p, r
        assert why in p["store_error"] and why in p["certificate_store_error"], p
    assert not home.exists() and not (tree.root / "store").exists() and not tree.store.exists()
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tree.store))
    assert "certificate_stored" in api.check(json.loads(tree.cert.read_text()), cert_path=tree.cert)["provenance"]
    assert cs.missing([tree.root]) == []


def test_the_note_that_both_kernels_accept_is_still_g3s() -> None:
    assert f'"; {cs.KERNELS_NOTE}")' in (REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8")


def test_theorem_names() -> None:
    src = '''/- theorem no /- nested -/ theorem no2 -/ -- theorem no3
@[simp] theorem A.b.{u} (x : α) : True := by trivial
private lemma c' : p := q  protected theorem «odd name» : True := x
def s := "theorem no4 \\" theorem no5" ++ r#"theorem no6 " "# ; def ch := '"' theorem d{x : Nat} : y := z
theorem _root_.e: True := x  `(theorem $n : True := x)  def mytheorem f := 1
'''
    assert cs.theorem_names(src) == ["A.b", "c'", "«odd name»", "d", "e"]
    assert cs.unmatched(src, ["A.b", "_private.M.N2.0.c'", "«odd name»", "d", "e"]) == []
    assert cs.unmatched(src, ["A.b", "xc'", "«odd name»", "d", "e"]) == ["c'"]
    assert cs.unmatched(src, ["N.A.b", "c'", "«odd name»", "d", "e"]) == ["A.b"]


def test_a_name_that_is_only_written_alike_covers_nothing(module: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Beside `theorem «A.b» : True`, or a private A.b, a false A.b can fail and the module still be built."""
    assert [cs.shown(n) for n in (("A", "b"), ("A.b",), ("1 = 2",), ("a", 1, "h₁'"), ("_x!", "é?"), ("",))] == [
        "A.b", "«A.b»", "«1 = 2»", "a.1.h₁'", "_x!.é?", "«»"]
    failed = "#guard_msgs (drop error) in\ntheorem A.b : 1 = 2 := by decide\n"
    assert cs.unmatched("theorem «A.b» : True := trivial\n" + failed, ["«A.b»"]) == ["A.b"]
    assert cs.unmatched("private theorem A.b : True := trivial\n" + failed, ["_private.M.0.A.b"]) == ["A.b"]
    assert cs.unmatched("theorem A.«b» : True := trivial", ["A.b"]) == cs.unmatched(failed, ["A.b"]) == []
    assert cs.theorem_names("namespace «a.b».C\ntheorem x : p := q\nend «a.b».C\ntheorem _root_.«y z» : p := q") == [
        "«a.b».C.x", "«y z»"]
    more = _facts() | {("1 = 2",): declcert.Facts("thm", "c" * 64, "d" * 64, frozenset({("1 = 2",)}), frozenset({("Nat",)}))}
    monkeypatch.setitem(globals(), "_facts", always(more))
    module.src.write_text(module.src.read_text() + "theorem «1 = 2» : True := trivial\n")
    built(module.proj, "Paper.Main", module.src)
    r = certify(module, checker=always(module.answer | _answer([*module.own, ("1 = 2",)])))
    h = cs.read_module(Path(r["stored"]).read_bytes())[0]
    assert "«1 = 2»" in h["theorems"] and "1 = 2" not in h["theorems"] and h["text_unmatched"] == [], h


def test_theorem_names_are_full_names() -> None:
    src = '''namespace N.M  theorem a : p := q
section  theorem b : p := q
section S.T
theorem c.d : p := q
end S.T
end
mutual
theorem e : p := q
end
theorem _root_.f : p := q
end N.M
theorem g : p := q
namespace A
namespace B
theorem h : p := q
end A.B
noncomputable section
theorem i : x.end = section' := q
end
end
theorem j : p := q
'''
    assert cs.theorem_names(src) == ["N.M.a", "N.M.b", "N.M.c.d", "N.M.e", "f", "g", "A.B.h", "i", "j"]


def test_a_theorem_is_not_covered_by_one_of_the_same_last_name(module: SimpleNamespace) -> None:
    """Q.twice_one is in the source and not in the export, which holds N.twice_one."""
    module.src.write_text(module.src.read_text() + "namespace Q\ntheorem twice_one : True := trivial\nend Q\n")
    built(module.proj, "Paper.Main", module.src)
    r = certify(module)
    assert r["verdict"] == "ACCEPT" and r["not_covered"] == ["Q.twice_one"]


# ------------------------------------------------------------------ what is missing

def test_missing_names_modules_by_content(module: SimpleNamespace) -> None:
    def names() -> list[str]:
        return [i.name for i in cs.missing([module.root])]
    assert names() == ["Paper.Base", "Paper.Main"] and cs.main(["missing"]) == 1
    r = certify(module)
    assert names() == ["Paper.Base"]
    base = cs.olean_file(module.proj, "Paper.Base")
    held, st = base.read_bytes(), base.stat()
    base.write_bytes(held[:-1] + b"f")                      # an import was rebuilt with other content: the old
    os.utime(base, ns=(st.st_atime_ns, st.st_mtime_ns))     # certificate is about another closure, whatever the time says
    assert names() == ["Paper.Base", "Paper.Main"]
    base.write_bytes(held)
    assert names() == ["Paper.Base"]                        # only touched: still stored
    p = Path(r["stored"])
    good = p.read_text()
    p.write_text(good.replace('"nanoda":"PASS"', '"nanoda":"FAIL"'))
    assert names() == ["Paper.Base", "Paper.Main"]          # a record that does not hold is not a stored one
    p.write_text(good)
    tc = module.proj / "lean-toolchain"
    held_tc = tc.read_text()
    tc.write_text("leanprover/lean4:v4.0.0\n")
    assert names() == ["Paper.Base", "Paper.Main"]          # checked by the kernels of another toolchain
    tc.write_text(held_tc)
    main = next(i for i in cs.missing([module.root]) if i.name == "Paper.Base")
    assert "certstore module Paper.Base --project" in main.command and "'" in main.command     # quoted: spaces


def test_the_command_for_a_theorem_names_all_it_needs(tmp_path: Path) -> None:
    c = cs.theorem_command("A.b", ["M.N", "O"], tmp_path / "a project")
    assert shlex.split(c)[-8:] == ["certify", "A.b", "--import", "M.N", "--import", "O", "--physcheck",
                                   str(tmp_path / "a project")]
    assert "--physcheck" not in cs.theorem_command("A.b", [], None)


def test_a_copy_in_the_repository_counts_as_stored(module: SimpleNamespace) -> None:
    r = certify(module, out=module.proj)
    Path(r["stored"]).unlink()
    assert [i.name for i in cs.missing([module.root])] == ["Paper.Base"]


def test_a_cloud_session_says_what_only_this_machine_holds(module: SimpleNamespace, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    def item() -> cs.Item | None:
        return next((i for i in cs.missing([module.root], cloud=True) if i.name == "Paper.Main"), None)

    def state() -> str:
        i = item()
        return i.state if i is not None else "safe"

    def do(command: str) -> None:
        subprocess.run(["bash", "-c", command], check=True, capture_output=True, env={
            **os.environ, **{f"GIT_{a}_{b}": "t@example.invalid" for a in ("AUTHOR", "COMMITTER") for b in ("NAME", "EMAIL")}})
    r = certify(module)
    i = item()
    assert i is not None and i.state == cs.LOCAL and "lost with the machine" in i.why and r["stored"] in i.command
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    with monkeypatch.context() as mp:
        def only(*_: Any, **__: Any) -> list[cs.Item]:
            return [i] if i else []
        mp.setattr(cs, "missing", only)
        assert cs.main(["missing"]) == 1                    # this item alone is reason enough
    said = _stop(module)
    assert said["decision"] == "block" and i.why in said["reason"] and _stop(module) == {}      # once, then the turn may end
    do(i.command.split("    ")[0].replace(" DIR/", f" {shlex.quote(str(module.proj))}/"))       # a copy, no kernel run
    i = item()
    assert i is not None and i.state == cs.LOCAL and "is not committed" in i.why
    _git(module.top, "add", "-A")
    _git(module.top, "commit", "-qm", "x")
    i = item()
    assert i is not None and i.state == cs.LOCAL and "committed and not pushed" in i.why
    assert _stop(module) == {}
    _git(tmp_path, "init", "-q", "--bare", str(tmp_path / "r.git"))
    _git(module.top, "remote", "add", "origin", str(tmp_path / "r.git"))
    _git(module.top, "push", "-q", "origin", "HEAD")        # no upstream is set by this
    assert state() == "safe"
    _git(module.top, "commit", "-q", "--allow-empty", "-m", "later work")
    assert state() == "safe"
    copy = module.proj / "Paper.Main.modulecert.jsonl"
    h, rows = cs.read_module(copy.read_bytes())
    copy.write_bytes(cs.encode(cs.sealed(h | {"run": h["run"] | {"at": "2026-12-22T00:00:00Z"}}), rows))
    i = item()
    assert i is not None and "is not committed" in i.why
    _git(module.top, "commit", "-qam", "another copy")
    i = item()
    assert i is not None and "committed and not pushed" in i.why
    do(i.command)
    assert state() == "safe"
    (module.proj / "Paper.Main.modulecert.jsonl").unlink()
    assert state() == cs.LOCAL                              # what is pushed is read from a copy that is here


def test_missing_is_fast_and_starts_no_lean(module: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = cs.olean_file(module.proj, "Paper.Main").parent
    for i in range(300):
        (lib / f"M{i}.olean").write_bytes(b"x" * 100_000)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    t0 = time.monotonic()
    assert len(cs.missing([module.root])) == 302
    assert time.monotonic() - t0 < 2


def test_one_run_examines_a_file_of_the_store_once_and_other_bytes_afresh(module: SimpleNamespace,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """The hook asks once per checkout. What it keeps must not hide a file that was changed between two questions."""
    asked: list[str] = []
    real_m, real_v = cs.module_problems, cs.examine

    def module_problems(h: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
        asked.append("module")
        return real_m(h, rows)

    def examine(p: Path, files: tuple[bytes, bytes] | None = None) -> tuple[list[str], str]:
        asked.append("verdict")
        return real_v(p, files)
    monkeypatch.setattr(cs, "module_problems", module_problems)
    monkeypatch.setattr(cs, "examine", examine)
    record = Path(certify(module)["stored"])
    asked.clear()
    seen = cs.Seen()
    first = cs.missing([module.proj], seen=seen)
    n = len(asked)
    assert n > 0 and cs.missing([module.proj], seen=seen) == first and len(asked) == n
    assert cs.missing([module.proj]) == first and len(asked) == 2 * n       # another run examines everything again
    whole = record.read_bytes()
    record.chmod(0o644)
    record.write_bytes(whole.replace(b'"nanoda":"PASS"', b'"nanoda":"FAIL"'))
    assert record.read_bytes() != whole
    assert len(cs.missing([module.proj], seen=seen)) == len(first) + 1      # same run, same name, other bytes
    record.write_bytes(whole)
    assert cs.missing([module.proj], seen=seen) == first


def test_one_run_keeps_a_verdict_only_for_the_bytes_it_examined(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record, or the certificate it names, that changes between two questions of one run is examined afresh."""
    assert run.main([str(tree.cert)]) == 0
    v = verdict_file(tree.store)
    (c,) = (tree.store / "accepted" / "certificates").iterdir()
    seen, real = cs.Seen(), cs.examine
    asked: list[Path] = []

    def examine(p: Path, files: tuple[bytes, bytes] | None = None) -> tuple[list[str], str]:
        asked.append(p)
        return real(p, files)
    monkeypatch.setattr(cs, "examine", examine)
    whole = cs.missing([tree.root], seen=seen)
    assert cs.missing([tree.root], seen=seen) == whole and asked == [v]
    for f, old, new in ((v, b'"ACCEPT"', b'"REJECT"'), (c, b'"spec_id"', b'"spec_iq"')):
        data = f.read_bytes()
        f.chmod(0o644)
        f.write_bytes(data.replace(old, new))
        assert f.read_bytes() != data
        assert len(cs.missing([tree.root], seen=seen)) == len(whole) + 1, f.name
        f.write_bytes(data)
        assert cs.missing([tree.root], seen=seen) == whole
    other = v.with_name("0" * 64 + ".json")     # the same bytes under another key do not hold
    v.rename(other)
    assert len(cs.missing([tree.root], seen=seen)) == len(whole) + 1


def test_a_verdict_that_changes_while_it_is_examined_is_not_kept(tree: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run.main([str(tree.cert)]) == 0
    v = verdict_file(tree.store)
    v.chmod(0o644)
    whole = v.read_bytes()
    bad = whole.replace(b'"ACCEPT"', b'"REJECT"')
    n = len(cs.missing([tree.root]))
    v.write_bytes(bad)
    seen, real = cs.Seen(), cs.examine

    def examine(p: Path, files: tuple[bytes, bytes] | None = None) -> tuple[list[str], str]:
        p.write_bytes(whole)
        r = real(p, files)
        p.write_bytes(bad)
        return r
    monkeypatch.setattr(cs, "examine", examine)
    assert len(cs.missing([tree.root], seen=seen)) == n + 1
    monkeypatch.setattr(cs, "examine", real)
    assert len(cs.missing([tree.root], seen=seen)) == n + 1
