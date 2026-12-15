"""Mutation-killing tests for gates/g9_scope.py:gate, the part `check` does not cover (override waivers, the
override log, hooks, the certificate's time and structure, the command line).

G8 runs every G9 fixture case as a subprocess (`g9_scope.py --cert <case>/toolcert.json`), which mutmut cannot
attribute to a test, so gate()'s mutants had no test. Here each case of gates/fixtures/g9 runs in-process
the way gates/common.py:main_wrapper runs it (GateError is exit 2; any other exception fails the test), with
the judgement G8 applies (the exit code matches the case's `expect`, fail = 1 and pass = 0, and every
expected line appears in the output), and with its whole output pinned by GOLDEN: sha256 of
"exit <code>\\n" + output, the case directory written as <case>. A mutant that changes any message, not
only the expected substrings, is caught. Regenerate GOLDEN only for an intended change of G9's output.

The remaining tests build variants of the fixture cases in tmp_path: command-line flags, an unreadable and
a malformed certificate, the future-time rule under a frozen clock, several violations in one run, and an
override that matches nothing."""
from __future__ import annotations

import datetime
import hashlib
import json
import shutil
import sys
import types
from pathlib import Path
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import overrides as ov, toolcert  # noqa: E402
from gates import g9_scope  # noqa: E402
from gates.common import GateError  # noqa: E402

CASES = REPO / "gates" / "fixtures" / "g9"

GOLDEN: dict[str, str] = {
    "fail_beartype_in_wheel": "85a4268b1242f67495318740535830b54a6556c67f9f850796c079f0cee26334",
    "fail_hook_required_fails": "736662914440e7e6783f1cc9e71441eb702414e808af92808bf9390aeb788d5d",
    "fail_log_deleted_line": "25bfea25359c125b6395c05cdd727cb3d1eb068f502898724015e6e226596a70",
    "fail_log_edited_line": "664de1e4b214777858cc93f977fccc5815fd853c84532c84b79175a5bcf357b9",
    "fail_log_last_line_deleted": "34274f04fe2157e77a4c5ba6e830ea7a5edcceaad17143edfaa06d84eff49d26",
    "fail_mutmut_on_kan_bounds": "1086d884260ea48f4b6e65f39baab04ed0a5faff1f6cd0ea802e446049b7d2dc",
    "fail_override_expired": "67feb06b76e89b7f1518877413720f1e1c2b214b90264daf394d294d255842bf",
    "fail_override_no_created_entry": "5049b0c1c8a7d662afdcc99fbf15f30c3282c8a5ded739c29ceae36b89bbe32c",
    "fail_override_non_overridable": "dc7e5c79cdb6c8a3d9cd5ef267d7b45a291b9a7672d31b1d65199147618b500a",
    "fail_override_old_hash": "170b568624fe583e2311463bdd13b5d2d47502c7b9a4f1cfcd270ea48ae465b9",
    "fail_override_too_long": "aac8e42bcbd2f077fadab6eefba1bf1040cd2ea9faf96f561cafce7844da3c26",
    "fail_override_wildcard": "6087ab7024fab4c36a4bd47b8abe7d0227f13c28b4b6ad79096658cdb14a02c8",
    "fail_sage_in_venv": "874edc821f86028fe839240269a6ace520032d14561999b99bc4865efcfc1fc8",
    "fail_scope_declared_file_missing": "98b41a169b8435ba7fa0dbebd07de035b2a7cbe6b9e0ca2257730cb4827c4081",
    "fail_scope_dropped_family": "3c6a65f4214cc5837769c0732b78538a545c3f1a407fec05f4c153c1f7e66d9a",
    "fail_scope_dropped_file": "0ad054f4d48c7bd61423445d75af0b7c9111059cf2264bd3a15e99823feeef4b",
    "fail_scope_extra_file": "22bc40fa7cf77992d8cc7a5947dda55fc6a12774215f4a5c2c40267e855a314e",
    "fail_stale_file_hash": "f8a27593a599acfc7eb4570eb83d415c901b1e62596ed9118b8ff0662d0197e4",
    "fail_tampered_sha256": "a0ae079d69ad6eadb0bce91d72cde99a95c1a04dc273a04ea2742e8d4433ad61",
    "fail_version_not_pin": "ec32f36b601ad9544142cfef96ef9d125f80b0939621e396455638a56cb7d219",
    "fail_z3_on_inverse": "1a51cd50def300e34f666363472358a5e49ee73b3d5cee57712ea4dad19d775e",
    "pass_clean": "092e0600d5edfb3bc0269a9231e75e03ff8cc0695d30364efc11e0751e6a49a7",
    "pass_hook_not_required_fails": "be0b5108c21243de34a81203fa8d2c358becf23f3ad82c99c39a16446c8c7dc5",
    "pass_override_no_reason": "cb271c78eb75a4e60196d2333434798eec59ee49e592f3516100053a0cfae4bf",
    "pass_override_with_reason": "f139344ebd3cf6d676435b58a75f7e8dfbc8eb799dcf65ac41a513313fc9a83d",
}


def case_dirs() -> list[str]:
    return sorted(p.name for p in CASES.iterdir() if p.is_dir() and not p.name.startswith("_")) \
        if CASES.is_dir() else []


Run = tuple[int, str]


def run_gate(argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Run:
    monkeypatch.setattr(sys, "argv", ["g9_scope.py", *argv])
    try:
        code = g9_scope.gate()
    except GateError as e:
        print(f"ERROR G9: {e}")
        code = 2
    out = capsys.readouterr()
    return code, out.out + out.err


@pytest.mark.parametrize("name", case_dirs())
def test_fixture_case_in_process(name: str, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    case = CASES / name
    exp = (case / "expect").read_text(encoding="utf-8").splitlines()
    assert exp and exp[0] in ("fail", "pass")
    code, out = run_gate(["--cert", str(case / "toolcert.json")], monkeypatch, capsys)
    assert code == (1 if exp[0] == "fail" else 0), out
    for line in exp[1:]:
        assert not line or line in out, (line, out)
    text = f"exit {code}\n" + out.replace(str(case), "<case>")
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name], text


def test_golden_covers_every_case() -> None:
    names = case_dirs()
    assert set(GOLDEN) == set(names)
    assert any(n.startswith("fail_") for n in names) and any(n.startswith("pass_") for n in names)


# ---------- variants built in tmp_path ----------

def clone(name: str, tmp: Path) -> Path:
    dst = tmp / name
    shutil.copytree(CASES / name, dst)
    return dst


def recert(root: Path, **changes: object) -> Path:
    """Rewrite root/toolcert.json with `changes` and a correct sha256 (so only the changed rule fires)."""
    p = root / "toolcert.json"
    raw: object = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    c: dict[str, object] = {str(k): v for k, v in cast("dict[object, object]", raw).items()}
    c.update(changes)
    c["sha256"] = toolcert.digest(c)
    p.write_text(json.dumps(c), encoding="utf-8")
    return p


def fails(out: str) -> list[str]:
    return [ln[len("FAIL  G9: "):] for ln in out.splitlines() if ln.startswith("FAIL  G9: ")]


def notes(out: str) -> list[str]:
    return [ln[len("NOTE  G9: "):] for ln in out.splitlines() if ln.startswith("NOTE  G9: ")]


def test_cert_is_required(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["g9_scope.py"])
    with pytest.raises(SystemExit) as ei:
        g9_scope.gate()
    assert ei.value.code == 2
    assert "the following arguments are required: --cert" in capsys.readouterr().err


def test_root_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # the certificate outside its root: only --root can find steps.toml
    root = clone("pass_clean", tmp_path)
    away = tmp_path / "away"
    away.mkdir()
    shutil.move(root / "toolcert.json", away / "toolcert.json")
    code, out = run_gate(["--cert", str(away / "toolcert.json"), "--root", str(root)], monkeypatch, capsys)
    assert (code, fails(out)) == (0, []), out


def test_no_waivers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    case = CASES / "pass_override_with_reason"
    code, out = run_gate(["--cert", str(case / "toolcert.json"), "--no-waivers"], monkeypatch, capsys)
    assert code == 1
    assert fails(out) == ["[z3_certs] scope_extra src/skip_gen.py: processed but not declared (scope creep); "
                          "waived, and --no-waivers refuses waivers"]
    assert "WAIVED G9: [z3_certs] scope_extra src/skip_gen.py" in out and "WAIVERS G9" not in out


def test_unreadable_certificate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_clean", tmp_path)
    cert = root / "toolcert.json"
    cert.write_text("{", encoding="utf-8")
    with pytest.raises(toolcert.ToolcertError) as ei:
        toolcert.load(cert)
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert (code, out) == (2, f"ERROR G9: {ei.value}\n")
    assert str(ei.value).startswith(f"cannot read tool certificate {cert}: ")


def test_malformed_certificate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_clean", tmp_path)
    (root / "toolcert.json").write_text('{"schema": "custodes.toolcert/1"}', encoding="utf-8")
    probs = toolcert.structure_problems(toolcert.load(root / "toolcert.json"))
    assert probs
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1
    assert fails(out) == [f"schema: {p}" for p in probs]
    assert notes(out) == []


FROZEN = datetime.datetime(2026, 12, 15, 12, 0, tzinfo=datetime.timezone.utc)


def frozen_now(tz: datetime.tzinfo | None = None) -> datetime.datetime:
    return FROZEN if tz is not None else FROZEN.replace(tzinfo=None)


@pytest.mark.parametrize(("time", "future"), [
    ("2026-12-15T12:00:00+00:00", False),     # now
    ("2026-12-15T12:05:00+00:00", False),     # exactly the 5 minutes of slack
    ("2026-12-15T12:05:01+00:00", True),      # one second past it
    ("2026-12-15T12:05:01", True),            # no zone: read as UTC
    ("2026-12-15T12:04:59", False),
    ("2026-12-15T22:03:00+10:00", False),     # 12:03 UTC: the zone is honoured, not replaced
])
def test_future_time(time: str, future: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_clean", tmp_path)
    cert = recert(root, time=time)
    fake = types.SimpleNamespace(
        datetime=types.SimpleNamespace(fromisoformat=datetime.datetime.fromisoformat, now=frozen_now),
        timezone=datetime.timezone, timedelta=datetime.timedelta)
    monkeypatch.setattr(g9_scope, "dt", fake)
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    want = [f"[z3_certs] schema time: certificate time {time} is in the future"] if future else []
    assert (code, fails(out)) == (1 if future else 0, want), out


def test_several_violations_all_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_clean", tmp_path)
    cert = recert(root, version="4.0", coverage={"checked": 3, "in_scope": 4})
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert code == 1
    assert fails(out) == ["[z3_certs] coverage coverage: checked 3 of 4 in scope",
                          "[z3_certs] version_pin z3: Z3 version 4.0 does not equal pin 4.15.4.0"]
    # a non-overridable violation first (tampered: sha256 no longer matches), then an overridable one
    c = json.loads(cert.read_text(encoding="utf-8"))
    c["run_id"] = "tampered"
    cert.write_text(json.dumps(c), encoding="utf-8")
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert fails(out) == ["[z3_certs] sha256 toolcert.json: certificate sha256 does not match its canonical "
                          "content (tampered)",
                          "[z3_certs] coverage coverage: checked 3 of 4 in scope",
                          "[z3_certs] version_pin z3: Z3 version 4.0 does not equal pin 4.15.4.0"]


UNUSED = """
[[override]]
step = "z3_certs"
rule = "scope_missing"
item = "src/solve.py"
reason = "matches nothing"
by = "fixture"
date = 2026-12-14
expires = 2027-02-01
bound_to = "{h}"

[[override]]
step = "other_step"
rule = "scope_extra"
item = "src/solve.py"
reason = "another step"
by = "fixture"
date = 2026-12-14
expires = 2027-02-01
bound_to = "{h}"
"""


def test_unused_override_is_noted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_override_with_reason", tmp_path)
    h = hashlib.sha256((root / "src" / "solve.py").read_bytes()).hexdigest()
    with (root / "overrides.toml").open("a", encoding="utf-8") as f:
        f.write(UNUSED.format(h=h))
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1
    assert [n for n in notes(out) if "unused" in n] == [
        "override for scope_missing src/solve.py matched no violation (unused)"]
    assert fails(out) == [
        "log: override z3_certs scope_missing src/solve.py has no `created` line in the log (cannot be overridden)",
        "log: override other_step scope_extra src/solve.py has no `created` line in the log (cannot be overridden)"]


# ---------- overrides on non-file and missing items, the log, hooks ----------

OVERRIDE = """
[[override]]
step = "z3_certs"
rule = "{rule}"
item = "{item}"
reason = "variant"
by = "fixture"
date = 2026-12-14
expires = 2027-02-01
bound_to = "{h}"
"""


def add_override(root: Path, rule: str, item: str, h: str) -> None:
    with (root / "overrides.toml").open("a", encoding="utf-8") as f:
        f.write(OVERRIDE.format(rule=rule, item=item, h=h))


def test_waiver_on_a_non_file_item(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    # an extra family is a non-file item: the override binds to the value "families:farkas", not a file
    root = clone("pass_clean", tmp_path)
    cert = recert(root, scope_actual={**cast("dict[str, object]", json.loads(
        (root / "toolcert.json").read_text(encoding="utf-8"))["scope_actual"]),
        "families": ["unique_solve", "posdef", "farkas"]})
    add_override(root, "scope_extra", "farkas", ov.item_digest(root, "farkas", value="families:farkas"))
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert "WAIVED G9: [z3_certs] scope_extra farkas: family processed but not declared (scope creep)" in out
    assert not [f for f in fails(out) if "override refused" in f], out
    assert code == 1   # the log has no `created` and `applied` lines for it


def test_override_on_a_missing_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_clean", tmp_path)
    sa = cast("dict[str, object]", json.loads((root / "toolcert.json").read_text(encoding="utf-8"))["scope_actual"])
    files = {**cast("dict[str, str]", sa["files"]), "src/gone.py": "0" * 64}
    cert = recert(root, scope_actual={**sa, "files": files}, coverage={"checked": 5, "in_scope": 5})
    add_override(root, "scope_extra", "src/gone.py", "0" * 64)
    with pytest.raises(ov.OverrideError) as ei:
        ov.item_digest(root, "src/gone.py")
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert code == 1
    assert fails(out)[:2] == [
        f"[z3_certs] scope_extra src/gone.py: processed but not declared (scope creep); override refused: {ei.value}",
        "[z3_certs] stale_hash src/gone.py: file in the certificate is missing from the current tree (stale "
        "certificate)"]


def test_log_line_that_is_not_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_override_with_reason", tmp_path)
    with ov.log_path(root).open("a", encoding="utf-8") as f:
        f.write("not json\n")
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1
    assert fails(out) == ["log: log line 3 is not JSON (cannot be overridden)"]


def test_overrides_without_a_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    # an override exists but waives nothing, and there is no log at all
    root = clone("pass_clean", tmp_path)
    add_override(root, "scope_missing", "src/solve.py",
                 hashlib.sha256((root / "src" / "solve.py").read_bytes()).hexdigest())
    assert not ov.log_path(root).exists()
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1
    assert fails(out) == [
        "log: .custodiet/overrides.log.jsonl is missing but overrides exist (cannot be overridden)",
        "log: override z3_certs scope_missing src/solve.py has no `created` line in the log (cannot be overridden)"]


def set_hook_required(root: Path, old: str, new: str) -> None:
    p = root / "custodiet.toml"
    text = p.read_text(encoding="utf-8")
    assert text.count(f"hook_required = {old}") == 1
    p.write_text(text.replace(f"hook_required = {old}", f"hook_required = {new}"), encoding="utf-8")


HOOK_LINE = ("hook failed on applied scope_extra src/skip_gen.py: '{python} -c \"import sys; print(\\'hook down\\', "
             "file=sys.stderr); sys.exit(3)\"' exit 3: hook down")


def test_hook_required_by_custodiet_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    # the log line says not required; custodiet.toml now says required: fatal
    root = clone("pass_hook_not_required_fails", tmp_path)
    set_hook_required(root, "false", "true")
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert (code, fails(out)) == (1, [f"hook: {HOOK_LINE} (hook_required = true)"]), out


def test_hook_required_by_the_log_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    # custodiet.toml now says not required; the log line recorded required: still fatal
    root = clone("fail_hook_required_fails", tmp_path)
    set_hook_required(root, "true", "false")
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert (code, fails(out)) == (1, [f"hook: {HOOK_LINE} (hook_required = true)"]), out


def test_invalid_hooks_table_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_hook_not_required_fails", tmp_path)
    set_hook_required(root, "false", '"maybe"')
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1
    assert fails(out) == ["hook: custodiet.toml [hooks] invalid: [hooks] hook_required must be true or false",
                          f"hook: {HOOK_LINE} (hook_required = true)"]


def test_hook_detail_lists_only_failed_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_hook_not_required_fails", tmp_path)
    lp = ov.log_path(root)
    raw = lp.read_text(encoding="utf-8").splitlines()
    last = cast("dict[str, object]", json.loads(raw[-1]))
    assert last["event"] == "applied"
    last["hook"] = [{"command": "ok-hook", "detail": "exit 0", "ok": True},
                    {"command": "a", "detail": "exit 1: x", "ok": False},
                    {"command": "b", "detail": "exit 2: y", "ok": False}]
    last["sha256"] = ov.line_digest(last)
    lp.write_text("\n".join([*raw[:-1], json.dumps(last)]) + "\n", encoding="utf-8")
    cert = recert(root, log_head=last["sha256"])
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert (code, fails(out)) == (0, []), out
    assert "hook failed on applied scope_extra src/skip_gen.py: 'a' exit 1: x; 'b' exit 2: y " \
           "(hook_required = false, reported, not fatal)" in notes(out)


def test_certificate_without_families(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    # families is optional in a certificate on disk (structure_problems does not require it)
    root = clone("pass_clean", tmp_path)
    sa = cast("dict[str, object]", json.loads((root / "toolcert.json").read_text(encoding="utf-8"))["scope_actual"])
    cert = recert(root, scope_actual={"files": sa["files"]})
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert notes(out) == ["z3_certs: tool z3 4.15.4.0, 2 files, families [], coverage 4/4"]
    assert code == 1 and len(fails(out)) == 2   # the two declared families were not processed
