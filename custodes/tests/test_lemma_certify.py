"""`lemmacert.certify` through the real gates/g3_replay.check_export (R040; broken on main from PR 63 to v0.1.9, because the
only test replaced that function). Without Lean: the export is the committed fixture, the .olean digest list is made from
it, and the two kernels are small scripts that answer as the real ones do. One test runs the real toolchain."""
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
from gates.common import GateError  # noqa: E402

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
    box = SimpleNamespace(store=tmp_path / "store", owner=tmp_path / "owner", olean="", digests=_as_it_is)

    def grun(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        info = json.dumps({"hash": "1", "pp": "True", "kind": "theorem", "module": "M", "levels": []})
        return subprocess.CompletedProcess(cmd, 0, f"ALEX\t{info}\n'twice_zero' does not depend on any axioms\n", "")

    def export(host: Path, mods: list[str], extra: Path | None, out: Path, roots: Path) -> None:
        out.write_bytes(EXPORT.read_bytes())
        roots.write_text(json.dumps(list(ROOT)) + "\n")
        Path(f"{roots}.skipped").write_text("")

    def digests(host: Path, mods: list[str], extra: Path | None, out: Path, work: Path) -> None:
        assert mods == ["AlexLemma"] and extra is not None
        d: Rows = dict(g3.digest_export(EXPORT))
        box.digests(d)
        out.write_text("".join("\t".join([json.dumps(list(n)), "R" if n == ROOT else "C", *v]) + "\n" for n, v in d.items()))

    def olean(label: str, host: Path, mods: list[str], extra: Path | None, fresh: bool, rep: Any, work: Path) -> None:
        assert mods == ["AlexLemma"] and not fresh
        if box.olean:
            rep.fail(box.olean)

    def pins_hold(*_: Any) -> bool:
        return True

    def tool(host: Path, name: str) -> str:
        return str(tools / name)

    def uncapped(cmd: list[str], cap: str) -> list[str]:
        return cmd
    monkeypatch.setattr("gates.common.run", grun)
    monkeypatch.setattr(g3, "check_pins", pins_hold)
    monkeypatch.setattr(g3, "tool", tool)
    monkeypatch.setattr(g3, "_cap", uncapped)
    monkeypatch.setattr(g3, "export_modules", export)
    monkeypatch.setattr(g3, "olean_digests", digests)
    monkeypatch.setattr(g3, "check_olean", olean)
    monkeypatch.setattr(run, "WORK", tmp_path / "root" / ".work" / "certs")      # where a note of a failure goes
    box.certify = lambda: lemmacert.certify("twice_zero", [], box.store)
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
    assert dict(os.environ) == env                          # the environment of the check does not outlive it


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


@pytest.mark.lean_kernel
@pytest.mark.skipif(shutil.which("lake") is None and not (Path.home() / ".elan" / "bin" / "lake").exists()
                    or not (REPO / "lean" / ".lake" / "packages").exists(), reason="no Lean toolchain or no packages")
def test_a_real_theorem_is_certified(tmp_path: Path) -> None:
    r = lemmacert.certify("Nat.add_comm", [], tmp_path / "store")
    assert r["verdict"] == "PASS" and r["axioms"] == [], r
    assert lemmacert.audit(json.loads(Path(r["certificate"]).read_text())) == []
