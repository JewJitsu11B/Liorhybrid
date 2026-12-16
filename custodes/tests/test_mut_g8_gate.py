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
from custodes_cert import overrides as ov, toolcert  # noqa: E402
from gates import g8_scope  # noqa: E402
from gates.common import GateError  # noqa: E402

CASES = REPO / "gates" / "fixtures" / "g8"

GOLDEN: dict[str, str] = {
    "fail_beartype_in_wheel": "fc69bb1371ae821e5c300f367c7b9e61510c1ee40d0766eca7212964f72e21b6",
    "fail_hook_required_fails": "3494da2a9d963fd2c75e98f0ccf20a47ea25ecac6d30d8b60219aa4348ac1d21",
    "fail_log_deleted_line": "d51ae45bf8cf69cc74922eea48eec934cafd6d78593ef4b6c73e8339f74f9719",
    "fail_log_edited_line": "e93d15d26aaf8786ae9f99a30124cbccc9adfc02cc11f65a5be26504215c261c",
    "fail_log_last_line_deleted": "9ec36860c3253b019f0c6edb0ee88dbf0412ea72d301930ed7b3edb5241c0675",
    "fail_mutmut_on_kan_bounds": "5da877ff74010cafedee0eef05003796ecb507b5c65e694721fe4cf8e93821c7",
    "fail_override_expired": "ef366c267c5540c6060f42c3788bc344d7f7c46da4da3b03dbef57e7bf0e5771",
    "fail_override_no_created_entry": "0affca1b5f9409a11b0291ef565cc04e69c13526c358fb5af8966adae8d0d9ff",
    "fail_override_non_overridable": "337feebcc596f0656267d06cf1e59cca564bce6f20cb7aa7c736d8fd3459bfa6",
    "fail_override_old_hash": "b976519339f9eb9be10e40936ef4969f360cd5382ff1650cebc6b9932fd244a8",
    "fail_override_too_long": "17eab15f02e70df683bc96c0d2758e4019e7b466e12a29e048ff04bbf3b3b5aa",
    "fail_override_wildcard": "9ab320f4c18271378ebd312c883cde0cdbd019d5934611d04a012d40c0f1777a",
    "fail_sage_in_venv": "3b70281e1db6766f1ac9e548c08fc1baab779b97a78b9ccd5d34544ee83a6b76",
    "fail_scope_declared_file_missing": "c59bc867e2a1b5085e23394bb843971569872b4b90dff19c17af30fcdc894a76",
    "fail_scope_dropped_family": "b6c0f99d11da4b6b7817c26a0642237b88a81c4f02ddad2aa66c1e243387e941",
    "fail_scope_dropped_file": "bddd62fa4ae3f4c520846fb8f4c7b144c73fe6c4a9f04396eac85e2aaf6872f0",
    "fail_scope_extra_file": "078a36d203def4b9bdbcaeb19c87a44cbee6d6074d268e39a01aa46fd482defd",
    "fail_stale_file_hash": "887acc368d7a43e7eba4ab3c1d326dc8f770d8245a3b87cbde3896a3ca61b440",
    "fail_tampered_sha256": "0f7c46d0fe02796f4f20992e19ebcb599f647963463fc93207ff39c970351990",
    "fail_version_not_pin": "91913cfb3b35684780ae83c31b21b15d7d9215074927fd8c5932bae31a4b8457",
    "fail_z3_on_inverse": "225045069e1cb789bdc4ace3d29c972ff758485eb9be56ea42e91310d12b5c9d",
    "pass_clean": "c2c6782cda16593e5be1db376733d2524678cd805592cbffc5679f038291726f",
    "pass_hook_not_required_fails": "8d3108018884267f25dd21b4d11fdc130bfe6bc169d6187fee6d59d5c1357343",
    "pass_override_no_reason": "081c10842e5f94ec248ac5a6f7c63ebd457ea47765f0f2a3539f217048d8eac9",
    "pass_override_with_reason": "51e6a8769b1fac581508d38615fbfff889dfd539d5441ef49474a5067dc05251",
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
    assert notes(out) == ["z3_certs: tool z3 4.15.4.0, 2 files, families [], coverage 4/4"]
    assert code == 1 and len(fails(out)) == 2   # the two declared families were not processed
