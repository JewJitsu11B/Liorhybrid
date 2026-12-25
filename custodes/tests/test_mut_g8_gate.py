"""Mutation-killing tests for gates/g8_scope.py:gate, the part `check` does not cover (override waivers, the
override log, hooks, the certificate's time and structure, the command line).

G0 runs every G8 fixture case as a subprocess (`g8_scope.py --cert <case>/toolcert.json`), which mutmut cannot
attribute to a test, so gate()'s mutants had no test. Here each case of gates/fixtures/g8 runs in-process
the way gates/common.py:main_wrapper runs it (GateError is exit 2; any other exception fails the test), with
the judgement G0 applies (the exit code matches the case's `expect`, fail = 1 and pass = 0, and every
expected line appears in the output), and with its whole output pinned by GOLDEN: sha256 of
"exit <code>\\n" + output, the case directory written as <case>. A mutant that changes any message, not
only the expected substrings, is caught. Regenerate GOLDEN only for an intended change of G8's output.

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
from custodes_cert import overrides as ov, receipt, sign, toolcert  # noqa: E402
from gates import g8_scope  # noqa: E402
from gates.common import GateError  # noqa: E402

CASES = REPO / "gates" / "fixtures" / "g8"

GOLDEN: dict[str, str] = {
    "fail_beartype_in_wheel": "87dcd03a5ac1506ee176719995a3d8f9bd47ca0ce6cb4fe4ca2bda9133a44791",
    "fail_beartype_scope_creep": "c9cadb854b53555b8ba8f33b5ddb06ce65d35e5ce68ac639d20431fab41c5455",
    "fail_hook_required_fails": "8f383f76f198d13ea8db5201a17fe6b0b1c7b61b0f67213d0270311f43acabd9",
    "fail_log_deleted_line": "0f1d2b72f16226ee10ac13c7cbf0c327d36570eef63b32d0763479d7483b74b9",
    "fail_log_edited_line": "068484e887c1a5a3115c33cba56fda60d688c65494f91253055a0e02bcd1741a",
    "fail_log_last_line_deleted": "a3c0b6e49db7f81830d1f9241df856757fb6b5145935e1e6090a4e1cba04f099",
    "fail_log_rebuilt_after_receipt": "c0478c419def3bf85035ad293e7c1ca3b3c7c083f28a5d63ceb0e9b1437eeba3",
    "fail_mutmut_on_kan_bounds": "53cda16b677372e05d5fe829425458d0a58077cef5cb1cd65de7fe09dac95dd0",
    "fail_override_expired": "df1ac820d9ca852e2e47b6b904ccb42b9144ecf0a6f83d594de601eeb12ea560",
    "fail_override_no_created_entry": "5143351c3680848a57aedd1812a226173b65feb05dc6c47a2c4a4b5f8700e3aa",
    "fail_override_non_overridable": "e80fb1eb75cfe36069c2278dc7d78776152333b51a81cb0cf30f9bbe787ce7a9",
    "fail_override_old_hash": "702225c20ec2bc8b78dd4394ad5e21e9e05b7b2472c9e5a1f7722b8a85953122",
    "fail_override_too_long": "4a4204dd563c54cd1dc531e0917c2a3979b38816248ead2071b1fd02909d8a62",
    "fail_override_wildcard": "540ee2500fa8c0063ecbe129ab396311a9aa8d1303b81ebbde3859ea16fd0d0f",
    "fail_sage_in_venv": "3f365b4fbcd4cc9ec17ac030edd46a816364f3f0f0d68b4fac81f8765e1febdb",
    "fail_scope_declared_file_missing": "f0fe7aae21e41acfc533aef4a3e4fa9cc6a786ab54c254bc1b7ee0996128f5b9",
    "fail_scope_dropped_family": "54d249db872f33acbd882def1877a38158f4a905c0ca67a4819b780f13e9ee7c",
    "fail_scope_dropped_file": "73c0154c2b71e687dc90e06c2ff0a69d07eb18d610822bb32233546e76dd7a88",
    "fail_scope_extra_file": "9958b850401a0143343a032a2b428cc06561a022d97fd67e37c661c9d065e0fe",
    "fail_sig_foreign_key": "ea7716ef4fe355516e955b7c4e31def1abab7b44cc9a9a6d616eb3ead63823f9",
    "fail_sig_missing": "041cd1c0cfdc49ef9af04700c3f5e621bbc1ebd33ed1a4972bbde9c38142eb12",
    "fail_sig_namespace": "fb651bbc1036d8384d448a8183775af7d5ba1b4ce2c297884fd56010d19274fd",
    "fail_sig_owner_key": "ea7716ef4fe355516e955b7c4e31def1abab7b44cc9a9a6d616eb3ead63823f9",
    "fail_sig_stale": "ea7716ef4fe355516e955b7c4e31def1abab7b44cc9a9a6d616eb3ead63823f9",
    "fail_stale_file_hash": "17eb6c6b27485e5464baf9295a997ecfa4a14d48762edbed35c6ac17c442e64f",
    "fail_tampered_sha256": "5fcdcfe94b457b3628f4f9a10cdd65f5e2c6d3c3db916697d9c759a55652419e",
    "fail_version_not_pin": "c322b46162e35c8d68395f0e2ed4b3493b69e31ec401045622a8e7ae11385509",
    "fail_z3_on_inverse": "f162e9c55018bd9702ea31178010c01b1908798f865aeb40188fdfa9f11e5633",
    "pass_clean": "76f36fe96dbef6a3336e8fad0677be02d63d011b6448dd8c98f7a8c9b9494432",
    "pass_hook_not_required_fails": "51c7d5b234eb191cb01ea41d29bd5baa258c6a7fb1f913fccacb7ff0e8101977",
    "pass_override_no_reason": "cafff43246556e42386c404edb4448110955e33a1f6152c75c6d24726e8ed0cf",
    "pass_override_with_reason": "caf70012f16ab46ba49510118b621de0143ca7ed291d72514ea8b0d08dbe6c81",
    "pass_signed": "8064700868afea23a1f6bf998e5f6b478c4bb91b7f8c4147c0f46fd11c049346",
    "pass_signed_receipt": "3874c3200330b42f84136d56f09488f82325d9910912315dbcd14c99e8fe394f",
}


def case_dirs() -> list[str]:
    return sorted(p.name for p in CASES.iterdir() if p.is_dir() and not p.name.startswith("_")) \
        if CASES.is_dir() else []


Run = tuple[int, str]


def run_gate(argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Run:
    monkeypatch.setattr(sys, "argv", ["g8_scope.py", *argv])
    try:
        code = g8_scope.gate()
    except GateError as e:
        print(f"ERROR G8: {e}")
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
    return [ln[len("FAIL  G8: "):] for ln in out.splitlines() if ln.startswith("FAIL  G8: ")]


def notes(out: str) -> list[str]:
    return [ln[len("NOTE  G8: "):] for ln in out.splitlines() if ln.startswith("NOTE  G8: ")]


def test_cert_is_required(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["g8_scope.py"])
    with pytest.raises(SystemExit) as ei:
        g8_scope.gate()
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
    assert "WAIVED G8: [z3_certs] scope_extra src/skip_gen.py" in out and "WAIVERS G8" not in out


def test_unreadable_certificate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                capsys: pytest.CaptureFixture[str]) -> None:
    root = clone("pass_clean", tmp_path)
    cert = root / "toolcert.json"
    cert.write_text("{", encoding="utf-8")
    with pytest.raises(toolcert.ToolcertError) as ei:
        toolcert.load(cert)
    code, out = run_gate(["--cert", str(cert)], monkeypatch, capsys)
    assert (code, out) == (2, f"ERROR G8: {ei.value}\n")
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
    assert notes(out) == [unsigned_note(root)]


def test_a_reused_step_s_certificate_names_its_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """Item U: the tool did not run in this run, and G8's output says which run it was and when. No such line for a
    step that ran (the golden outputs)."""
    root = clone("pass_clean", tmp_path)
    cert = toolcert.load(root / "toolcert.json")
    recert(root, result={**cert["result"], "reused_from": {"run": "abc", "date": "2026-12-24T14:57:00Z"}})
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert (code, fails(out)) == (0, []), out
    line = f"{cert['step']}: REUSED, not run: the result is of run abc, 2026-12-24T14:57:00Z"
    assert notes(out).count(line) == 1 and notes(out)[-1] == line, out


def unsigned_note(root: Path) -> str:
    """The note G8 gives a checkout without keys/allowed_signers (v0.1.8 step 4)."""
    return f"signing not enabled: no keys/allowed_signers in {root.name} (v0.1.8 step 4)"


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
    monkeypatch.setattr(g8_scope, "dt", fake)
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
    assert "WAIVED G8: [z3_certs] scope_extra farkas: family processed but not declared (scope creep)" in out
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
    assert notes(out) == [unsigned_note(root), "z3_certs: tool z3 4.15.4.0, 2 files, families [], coverage 4/4"]
    assert code == 1 and len(fails(out)) == 2   # the two declared families were not processed


# ---------- step 4 signature paths (mutants found surviving in the v0.1.8 final battery) ----------

def test_signing_tool_error_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    """A SignError (no ssh-keygen, a timeout) is a gate error carrying its own message, never a blank one."""
    root = clone("pass_signed_receipt", tmp_path)

    def broken(*_a: object, **_k: object) -> object:
        raise sign.SignError("ssh-keygen not found (test)")
    monkeypatch.setattr(sign, "verify", broken)
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 2
    assert "ERROR G8: ssh-keygen not found (test)" in out, out


def test_latest_receipt_with_a_bad_signature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    """The latest receipt's bytes changed after signing: a log finding naming the receipt and the reason."""
    root = clone("pass_signed_receipt", tmp_path)
    latest = root / ".custodiet" / "receipt.json"
    latest.write_bytes(latest.read_bytes() + b" ")
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1, out
    got = [f for f in fails(out) if f.startswith("log: latest receipt .custodiet/receipt.json: ")]
    assert got and got[0].endswith("(cannot be overridden)") and "signature" in got[0], out


def test_latest_receipt_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    """A correctly signed latest receipt that cannot be read is a finding, never a silent pass."""
    root = clone("pass_signed_receipt", tmp_path)

    def unreadable(*_a: object, **_k: object) -> object:
        raise ValueError("truncated (test)")
    monkeypatch.setattr(receipt, "load", unreadable)
    code, out = run_gate(["--cert", str(root / "toolcert.json")], monkeypatch, capsys)
    assert code == 1, out
    assert "log: latest receipt unreadable: truncated (test) (cannot be overridden)" in fails(out), out
