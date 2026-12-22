"""`lemmacert.certify` through the real gates/g3_replay.check_export (R040; broken on main from PR 63 to v0.1.9, because the
only test replaced that function). Without Lean: the export is the committed fixture, the .olean digest list is made from
it, and the two kernels are small scripts that answer as the real ones do. One test runs the real toolchain."""
from __future__ import annotations

import json
import os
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

from custodes_cert import api, lemmacert, schema, sign  # noqa: E402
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


@pytest.mark.lean_kernel
@pytest.mark.skipif(shutil.which("lake") is None and not (Path.home() / ".elan" / "bin" / "lake").exists()
                    or not (REPO / "lean" / ".lake" / "packages").exists(), reason="no Lean toolchain or no packages")
def test_a_real_theorem_is_certified(tmp_path: Path) -> None:
    r = lemmacert.certify("Nat.add_comm", [], tmp_path / "store")
    assert r["verdict"] == "PASS" and r["axioms"] == [], r
    assert lemmacert.audit(json.loads(Path(r["certificate"]).read_text())) == []
