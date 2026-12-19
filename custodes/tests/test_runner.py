"""Tests of custodes_cert.runner (docs/plans/RUNNER_API.md) on tiny fake registries in tmp dirs.

Each fake checkout is a folder with its own steps.toml whose steps are one-line Python commands, so the
tests take seconds and never run the real (slow) steps. The G8 tests use the real gates/g8_scope.py."""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner  # noqa: E402
from tests import release_checklist_helper as rch  # noqa: E402  (Phase 0 item 3: launch checklist)

G8 = REPO / "gates" / "g8_scope.py"
HEAD = 'schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n' \
       'setup = "bash tools/setup_env.sh"\n\n'


def step(sid: str, code: str, needs: str = '["python"]', extra: str = "", group: str = "Re-checks") -> str:
    cmd = json.dumps(["{python}", "-c", code])
    return (f'[[step]]\nid = "{sid}"\ngroup = "{group}"\ntitle = "{sid}"\ndescription = "test step {sid}"\n'
            f"command = {cmd}\nneeds = {needs}\nest_s = 1\ninterpreter = \"venv\"\n{extra}\n")


def checkout(tmp: Path, body: str) -> Path:
    root = tmp / "co"
    root.mkdir()
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def signing(tmp: Path, root: Path, mp: pytest.MonkeyPatch, principal: str = "battery@test") -> Path:
    """Enable signing for `root`: a throwaway key outside it, its public half in keys/allowed_signers under
    `principal` (a release run needs release@author, A4)."""
    import subprocess
    if not (root / ".git").exists():
        subprocess.run(["git", "init", "-q", str(root)], check=True)   # the receipt's tree hash needs git
    key = tmp / "throwaway_battery"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(key)], check=True,
                   stdin=subprocess.DEVNULL)
    pub = " ".join(key.with_name(key.name + ".pub").read_text().split()[:2])
    (root / "keys").mkdir(exist_ok=True)
    (root / "keys" / "allowed_signers").write_text(
        f'{principal} namespaces="custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1" {pub}\n')
    mp.setenv("CUSTODES_SIGNING_KEY", str(key))
    if principal == "release@author":   # a release run also needs the key's fingerprint pinned outside root
        rch.provide(tmp, mp)            # and a valid launch checklist (Phase 0 item 3)
        pins = tmp / "pins"
        pins.mkdir(mode=0o700, exist_ok=True)
        fpr = subprocess.run(["ssh-keygen", "-lf", str(key.with_name(key.name + ".pub"))], capture_output=True,
                             text=True, check=True).stdout.split()[1]
        (pins / "release.fpr").write_text(fpr + "\n", encoding="utf-8")
        (pins / "release.fpr").chmod(0o644)   # owner-writable only, whatever the umask (a 002 umask gives 664)
        mp.setenv("CUSTODES_RELEASE_FPR", str(pins / "release.fpr"))
    return key


def go(root: Path, *args: str) -> int:
    return runner.main(["--ci", "--root", str(root), "--report-dir", str(root / "rep"), *args])


def obj(v: object) -> dict[str, object]:
    assert isinstance(v, dict)
    return {str(k): x for k, x in cast("dict[object, object]", v).items()}


def objs(v: object) -> list[dict[str, object]]:
    assert isinstance(v, list)
    return [obj(x) for x in cast("list[object]", v)]


def report(root: Path) -> dict[str, object]:
    raw: object = json.loads((root / "rep" / "report.json").read_text(encoding="utf-8"))
    return obj(raw)


def statuses(root: Path) -> dict[str, str]:
    return {str(s["step"]): str(s["status"]) for s in objs(report(root)["steps"])}


# ------------------------------------------------------------------------------------------ exit codes

def test_unknown_step_id_exits_2(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass"))
    assert go(root, "--steps", "a,nope") == 2
    assert not (root / "rep" / "report.json").exists()


def test_unknown_config_key_or_step_exits_2(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass"))
    cfg = root / "custodiet.toml"
    cfg.write_text("[run]\nversion = 1\nsteps = [\"a\"]\nspeed = 11\n", encoding="utf-8")
    assert go(root, "--config", str(cfg)) == 2
    cfg.write_text("[run]\nversion = 1\nsteps = [\"zzz\"]\n", encoding="utf-8")
    assert go(root, "--config", str(cfg)) == 2
    cfg.write_text("[run]\nversion = 2\n", encoding="utf-8")
    assert go(root, "--config", str(cfg)) == 2


def test_all_pass_exits_0_and_says_gates_not_tested(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "print('ok a')") + step("b", "print('ok b')"))
    assert go(root) == 0
    assert statuses(root) == {"a": "PASS", "b": "PASS"}
    rep = report(root)
    assert rep["schema"] == "custodes.runreport/1" and rep["exit_code"] == 0
    assert rep["gates_tested"] is False and rep["typing_mode"] == "strict"
    md = (root / "rep" / "report.md").read_text(encoding="utf-8")
    assert "gates themselves were not tested" in md and "Typing mode: strict" in md


def test_failing_step_exits_1(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("good", "pass") + step("bad", "raise SystemExit(1)"))
    assert go(root) == 1
    assert statuses(root) == {"good": "PASS", "bad": "FAIL"}


def test_crashing_step_is_error_not_pass(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("crash", "raise SystemExit(7)"))
    assert go(root) == 1
    assert statuses(root) == {"crash": "ERROR"}


def test_missing_tool_is_skip_with_setup_and_exits_3(tmp_path: Path) -> None:
    body = ('[tool.ghost]\npin = "1"\nversion_cmd = ["custodes-no-such-tool-xyz", "--version"]\n'
            'setup = "apt-get install ghost"\n\n' + step("a", "pass") + step("g", "pass", '["python", "ghost"]'))
    root = checkout(tmp_path, body)
    assert go(root) == 3
    assert statuses(root) == {"a": "PASS", "g": "SKIP"}
    g = next(s for s in objs(report(root)["steps"]) if s["step"] == "g")
    assert "ghost" in str(g["summary"]) and "apt-get install ghost" in str(g["summary"])
    assert "PASSED WITH SKIPS" in str(report(root)["bottom_line"])


# ------------------------------------------------------------------------------ environment, ordering

def test_placeholders_and_single_thread_blas(tmp_path: Path) -> None:
    code = ("import os, sys; print('ROOT={root}'); print('TARGET={target}'); "
            "print('BLAS=' + ','.join(os.environ[v] for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', "
            "'MKL_NUM_THREADS')))")
    root = checkout(tmp_path, step("env", code))
    assert go(root) == 0
    log = (root / "rep" / "logs" / "env.log").read_text(encoding="utf-8")
    assert f"ROOT={root.resolve()}" in log
    assert f"TARGET={root.resolve() / 'targets' / 'custodes.toml'}" in log
    assert "BLAS=1,1,1" in log


def test_run_first_step_listed_last_starts_first(tmp_path: Path) -> None:
    """run_first (G0) starts first, and since v0.1.8.2 (F5) the others start beside it instead of after it."""
    body = (step("a", "print('a')") + step("b", "print('b')") + step("c", "print('c')")
            + step("late", "import time; time.sleep(0.5)", extra="run_first = true"))
    root = checkout(tmp_path, body)
    reg = runner.load_registry(root)
    assert [s.id for s in reg.steps] == ["a", "b", "c", "late"]   # display order = file order
    order: list[tuple[str, str]] = []
    lock = threading.Lock()

    def on_event(ev: runner.Event) -> None:
        if ev.get("kind") in ("start", "end"):
            with lock:
                order.append((str(ev.get("kind")), str(ev.get("step"))))

    rep = runner.run(reg, runner.RunConfig(jobs=4, report_dir=root / "rep"), root, on_event=on_event)
    assert rep.exit_code == 0
    assert order[0] == ("start", "late"), order
    assert order.index(("start", "a")) < order.index(("end", "late")), order
    assert [o.step for o in rep.outcomes] == ["a", "b", "c", "late"]


def test_exclusive_step_runs_alone_after_the_rest(tmp_path: Path) -> None:
    # "solo" is listed first; it must start only after every other step has ended, and nothing may
    # start while it runs (the advanced self-test brings its own 24 threads)
    body = (step("solo", "import time; time.sleep(0.3)", extra="exclusive = true")
            + step("a", "import time; time.sleep(0.3)") + step("b", "import time; time.sleep(0.3)"))
    root = checkout(tmp_path, body)
    reg = runner.load_registry(root)
    order: list[tuple[str, str]] = []
    lock = threading.Lock()

    def on_event(ev: runner.Event) -> None:
        if ev.get("kind") in ("start", "end"):
            with lock:
                order.append((str(ev.get("kind")), str(ev.get("step"))))

    rep = runner.run(reg, runner.RunConfig(jobs=4, report_dir=root / "rep"), root, on_event=on_event)
    assert rep.exit_code == 0
    assert order[-2:] == [("start", "solo"), ("end", "solo")], order
    assert [o.step for o in rep.outcomes] == ["solo", "a", "b"]   # reports keep file order


def test_step_timeout_overrides_the_run_default(tmp_path: Path) -> None:
    # run default 1 s; "long" has its own 30 s and must finish, "short" keeps the default and must time out
    body = (step("long", "import time; time.sleep(2)", extra="timeout_s = 30")
            + step("short", "import time; time.sleep(2)"))
    root = checkout(tmp_path, body)
    rep = runner.run(runner.load_registry(root), runner.RunConfig(jobs=2, timeout_s=1, report_dir=root / "rep"), root)
    st = {o.step: o for o in rep.outcomes}
    assert st["long"].status == "PASS", st["long"]
    assert st["short"].status == "ERROR" and "timeout after 1 s" in st["short"].summary, st["short"]


def test_step_timeout_must_be_positive(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass", extra="timeout_s = 0"))
    with pytest.raises(runner.ConfigError, match="timeout_s must be positive"):
        runner.load_registry(root)


def test_jobs_capped_at_12(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass"))
    runner.run(runner.load_registry(root), runner.RunConfig(jobs=50, report_dir=root / "rep"), root)
    cfg = report(root)["config"]
    assert isinstance(cfg, dict) and cfg["jobs"] == 12


def test_timeout_and_cancel_are_errors(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("slow", "import time; time.sleep(60)"))
    reg = runner.load_registry(root)
    rep = runner.run(reg, runner.RunConfig(timeout_s=1, report_dir=root / "rep"), root)
    assert rep.exit_code == 1 and rep.outcomes[0].status == "ERROR" and "timeout after" in rep.outcomes[0].summary
    cancel = threading.Event()

    def on_event(ev: runner.Event) -> None:
        if ev.get("kind") == "start":
            cancel.set()

    rep = runner.run(reg, runner.RunConfig(report_dir=root / "rep"), root, on_event=on_event, cancel=cancel)
    assert rep.outcomes[0].status == "ERROR" and "cancelled" in rep.outcomes[0].summary
    assert rep.outcomes[0].elapsed_s < 30


def test_no_waivers_requires_strict(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass"))
    assert go(root, "--no-waivers", "--no-strict") == 2


def test_release_run_refuses_unless_every_gate_is_selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = checkout(tmp_path, "".join(step(f"g{i}", "pass") for i in range(9)) + step("extra", "pass"))
    assert go(root, "--release") == 2                                               # signing not enabled
    signing(tmp_path, root, monkeypatch, "release@author")
    assert go(root, "--release", "--steps", "g0,g1,g2,g3,g4,g5,g6,g7") == 2      # g8 missing
    assert go(root, "--release", "--steps", "g1,g2,g3,g4,g5,g6,g7,g8,extra") == 2   # g0 missing
    assert go(root, "--release", "--steps", "extra") == 2
    assert go(root, "--release", "--no-strict") == 2                               # still needs strict
    assert go(root, "--steps", "extra") == 0                                        # not a release: allowed
    # selection accepted; g8 has no tool certificate to check (SKIP), and this fake checkout has no compiled
    # release policy, so the release is refused (fail closed): exit 1, never 3 or 0
    assert go(root, "--release") == 1
    doc = obj(json.loads((root / "rep" / "report.json").read_text(encoding="utf-8")))
    assert doc["release"] is True and doc["no_waivers"] is True and doc["exit_code"] == 1
    policy = obj(doc["policy"])
    assert policy["decision"] == "REFUSE" and "not built" in str(policy["detail"])
    assert str(doc["bottom_line"]).startswith("RELEASE REFUSED by the Lean policy")
    reg = runner.load_registry(root)
    with pytest.raises(runner.ConfigError, match="refuses waivers"):
        runner.run(reg, runner.RunConfig(release=True, report_dir=root / "rep2"), root)


def test_no_strict_is_passed_to_strict_steps_and_reported(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("tc", "import sys; print('ARGS', sys.argv[1:])", extra="strict = true"))
    assert go(root, "--no-strict") == 0
    assert "--no-strict" in (root / "rep" / "logs" / "tc.log").read_text(encoding="utf-8")
    assert report(root)["typing_mode"] == "default"
    assert "weaker than the release standard" in (root / "rep" / "report.md").read_text(encoding="utf-8")


def test_release_arg_is_appended_only_in_release_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """G3 declares release_arg = true: a release run gives it --release (leanchecker --fresh), no other run does."""
    echo = "import sys; print('ARGS', sys.argv[1:])"
    body = "".join(step(f"g{i}", echo, extra="release_arg = true" if i == 3 else "") for i in range(9))
    root = checkout(tmp_path, body)
    assert go(root) == 3                         # g8 has no certificate to check: SKIP
    assert "--release" not in (root / "rep" / "logs" / "g3.log").read_text(encoding="utf-8")
    signing(tmp_path, root, monkeypatch, "release@author")
    assert go(root, "--release") == 1             # no compiled release policy in this fake checkout
    assert "ARGS ['--release']" in (root / "rep" / "logs" / "g3.log").read_text(encoding="utf-8")
    assert "--release" not in (root / "rep" / "logs" / "g2.log").read_text(encoding="utf-8")
    (tmp_path / "b").mkdir()
    bad = checkout(tmp_path / "b", step("x", "pass", extra='release_arg = "yes"'))
    with pytest.raises(runner.ConfigError, match="release_arg"):
        runner.load_registry(bad)


def test_signing_once_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without keys/allowed_signers nothing is signed and the report says so; with it, report.json is signed
    and verifies; with it but no usable key, the run is refused before any step."""
    root = checkout(tmp_path, step("a", "pass"))
    assert go(root) == 0
    assert not (root / "rep" / "report.json.sig").exists()
    assert "Signing is not enabled" in (root / "rep" / "report.md").read_text(encoding="utf-8")
    signing(tmp_path, root, monkeypatch)
    assert go(root) == 0
    sys.path.insert(0, str(REPO / "python"))
    from custodes_cert import sign
    v = sign.verify(root / "rep" / "report.json", root, "runreport")
    assert v.ok and v.principal == "battery@test", v.reason
    assert not sign.verify(root / "rep" / "report.json", root, "toolcert").ok
    from custodes_cert import receipt
    rp = root / "rep" / "receipt.json"
    assert receipt.problems(rp, root, report_json=root / "rep" / "report.json") == []
    rec = obj(json.loads(rp.read_text(encoding="utf-8")))
    assert rec["signer"] == "battery@test" and rec["exit_code"] == 0 and rec["tree_hash"] == rec["tree_hash_start"]
    assert (root / ".custodiet" / "receipt.json.sig").is_file()
    assert receipt.main(["--root", str(root), "verify", str(root / "rep")]) == 0
    (root / "new_file.txt").write_text("x", encoding="utf-8")             # the tree moves on: A13 for this run
    assert any("receipt tree hash mismatch" in p for p in receipt.problems(rp, root))
    assert receipt.main(["--root", str(root), "verify", str(root / "rep")]) == 1
    (root / "new_file.txt").unlink()
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(tmp_path / "absent"))
    assert go(root) == 2
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(root / "keys" / "allowed_signers"))   # inside the checkout
    assert go(root) == 2


def test_config_round_trip_keeps_other_tables(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass") + step("b", "pass"))
    cfg_path = root / "custodiet.toml"
    cfg_path.write_text("[hooks]\nhook_required = false\n\n[run]\nversion = 1\njobs = 2\n", encoding="utf-8")
    runner.save_config(cfg_path, runner.RunConfig(steps=["b"], jobs=3, strict_types=False))
    text = cfg_path.read_text(encoding="utf-8")
    assert "[hooks]" in text and text.count("[run]") == 1
    cfg = runner.load_config(cfg_path)
    assert cfg.steps == ["b"] and cfg.jobs == 3 and cfg.strict_types is False


# --------------------------------------------------------------------------------------- tool steps + G8

def tool_checkout(tmp: Path, extra_file: bool) -> Path:
    """A checkout with one tool step whose scope is data/in.txt. With extra_file the tool reports one file
    outside its declared scope, which G8 must refuse (scope_extra)."""
    files = '{"data/in.txt": h("data/in.txt")' + (', "data/out.txt": h("data/out.txt")' if extra_file else "") + "}"
    code = ("import hashlib, json, sys; h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest(); "
            "json.dump({'tool': 'faketool', 'version': '1.0', 'command': sys.argv, "
            f"'scope_actual': {{'files': {files}}}, 'coverage': {{'checked': 1, 'in_scope': 1}}, "
            "'result': {'pass': 1, 'fail': 0, 'exit': 0}, 'faults': [], 'gil_off': True}, "
            "open(sys.argv[1], 'w'))")
    g8 = json.dumps(["{python}", str(G8), "--cert", "{cert}"])
    body = ('[tool.faketool]\npin = "1.0"\nversion_cmd = ["{python}", "-c", "print(1.0)"]\nsetup = "none"\n\n'
            '[[step]]\nid = "fake"\ngroup = "Independent systems"\ntitle = "fake tool"\ndescription = "d"\n'
            f'command = {json.dumps(["{python}", "-c", code, "{result}"])}\nneeds = ["python", "faketool"]\n'
            'est_s = 1\ninterpreter = "venv"\nscope = { paths = ["data/in.txt"] }\n\n'
            '[[step]]\nid = "g8"\ngroup = "Proof checks"\ntitle = "G8"\ndescription = "d"\n'
            f'command = {g8}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n')
    root = checkout(tmp, body)
    (root / "data").mkdir()
    (root / "data" / "in.txt").write_text("in\n", encoding="utf-8")
    (root / "data" / "out.txt").write_text("out\n", encoding="utf-8")
    return root


def test_tool_step_in_scope_is_certified_and_passes_g8(tmp_path: Path) -> None:
    root = tool_checkout(tmp_path, extra_file=False)
    lines: list[str] = []
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root,
                     on_event=lambda ev: lines.append(str(ev.get("text"))) if ev.get("kind") == "g8" else None)
    assert {o.step: o.status for o in rep.outcomes} == {"fake": "PASS", "g8": "PASS"}, rep.outcomes
    cert_path = rep.outcomes[0].toolcert
    assert cert_path is not None and cert_path.is_file()
    cert: object = json.loads(cert_path.read_text(encoding="utf-8"))
    assert isinstance(cert, dict) and cert["schema"] == "custodes.toolcert/1" and cert["pin"] == "1.0"
    assert any("GATE G8 PASS" in x for x in lines), lines


def test_g8_refused_toolcert_fails_its_step(tmp_path: Path) -> None:
    root = tool_checkout(tmp_path, extra_file=True)
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root)
    st = {o.step: o for o in rep.outcomes}
    assert st["fake"].status == "FAIL" and "G8 refused" in st["fake"].summary
    assert "scope_extra" in st["fake"].summary
    assert st["g8"].status == "FAIL" and rep.exit_code == 1


def test_g8_step_without_certificates_is_skip_never_pass(tmp_path: Path) -> None:
    root = tool_checkout(tmp_path, extra_file=False)
    assert go(root, "--steps", "g8") == 3
    assert statuses(root) == {"g8": "SKIP"}


def test_no_checkout_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(runner.CheckoutError, match="needs a checkout"):
        runner.find_root(tmp_path)
    assert runner.main(["--ci", "--root", str(tmp_path)]) == 2


def test_override_is_waived_listed_at_top_and_refused_by_no_waivers(tmp_path: Path) -> None:
    import datetime as dt
    import hashlib

    from custodes_cert import overrides
    root = tool_checkout(tmp_path, extra_file=True)
    today = dt.date.today()
    bound = hashlib.sha256((root / "data" / "out.txt").read_bytes()).hexdigest()
    overrides.create(root, overrides.Override("fake", "scope_extra", "data/out.txt", "generated file", "test",
                                              today, today + dt.timedelta(days=30), bound))
    reg = runner.load_registry(root)
    rep = runner.run(reg, runner.RunConfig(steps=["fake"], report_dir=root / "rep"), root)
    assert rep.exit_code == 4 and rep.outcomes[0].status == "WAIVED", rep.outcomes   # decision 5: never 0
    assert [(w["rule"], w["item"]) for w in rep.waivers] == [("scope_extra", "data/out.txt")]
    md = (root / "rep" / "report.md").read_text(encoding="utf-8").splitlines()
    assert md[2].startswith("**Bottom line:") and md[4].startswith("**Waivers: 1") and "generated file" in md[5]
    applied = [x for x in overrides.read_log(root)[0] if x.get("event") == "applied"]
    assert len(applied) == 1
    cert_path = rep.outcomes[0].toolcert
    assert cert_path is not None
    cert = obj(json.loads(cert_path.read_text(encoding="utf-8")))
    assert [(w["rule"], w["item"]) for w in objs(cert["waivers"])] == [("scope_extra", "data/out.txt")]
    rep = runner.run(reg, runner.RunConfig(steps=["fake"], no_waivers=True, report_dir=root / "rep"), root)
    assert rep.exit_code == 1 and rep.outcomes[0].status == "FAIL"


def test_user_tool_dirs_appended_once_and_only_if_present(tmp_path: Path) -> None:
    (tmp_path / ".elan" / "bin").mkdir(parents=True)
    elan, cargo = str(tmp_path / ".elan" / "bin"), str(tmp_path / ".cargo" / "bin")
    got = runner.with_user_tool_dirs("/usr/bin:/bin", tmp_path)
    assert got.split(os.pathsep) == ["/usr/bin", "/bin", elan]          # appended last; .cargo/bin absent, so skipped
    assert runner.with_user_tool_dirs(got, tmp_path) == got            # never added twice
    assert runner.with_user_tool_dirs(f"{elan}:/usr/bin", tmp_path).split(os.pathsep) == [elan, "/usr/bin"]
    (tmp_path / ".cargo" / "bin").mkdir(parents=True)
    assert runner.with_user_tool_dirs("", tmp_path).split(os.pathsep) == [elan, cargo]


# ------------------------------------------------------------------------------ build before any step

LEAN_TOOL = '[tool.lean]\npin = "1"\nversion_cmd = ["{python}", "-c", "print(1)"]\nsetup = "elan"\n\n'


def fake_lake(tmp: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int) -> Path:
    """A `lake` on PATH that writes a marker (the time it ran) and exits with exit_code."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    marker = tmp / "built"
    lake = bin_dir / "lake"
    lake.write_text(f"#!/bin/sh\necho built > {marker}\necho 'lake says no' >&2\nexit {exit_code}\n", encoding="utf-8")
    lake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return marker


def lean_checkout(tmp: Path, body: str) -> Path:
    root = checkout(tmp, LEAN_TOOL + body)
    (root / "lean").mkdir()
    (root / "lean" / "lakefile.lean").write_text("-- fake\n", encoding="utf-8")
    return root


def test_lean_library_built_before_any_step_reads_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = fake_lake(tmp_path, monkeypatch, 0)
    seen = f"import pathlib, sys; sys.exit(0 if pathlib.Path({str(marker)!r}).exists() else 1)"
    root = lean_checkout(tmp_path, step("a", seen, '["python", "lean"]', 'builds = ["lean"]')
                         + step("b", seen, extra='builds = ["lean"]'))
    assert go(root) == 0
    assert statuses(root) == {"a": "PASS", "b": "PASS"}


def test_no_build_when_no_step_needs_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = fake_lake(tmp_path, monkeypatch, 0)
    root = lean_checkout(tmp_path, step("a", "pass", '["python", "lean"]'))   # needs lean, reads no build
    assert go(root) == 0
    assert not marker.exists()


def test_unknown_build_is_a_config_error(tmp_path: Path) -> None:
    root = checkout(tmp_path, step("a", "pass", extra='builds = ["docs"]'))
    assert go(root) == 2


def test_failed_build_runs_no_step_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_lake(tmp_path, monkeypatch, 1)
    ran = tmp_path / "ran"
    root = lean_checkout(tmp_path, step("a", f"open({str(ran)!r}, 'w')", '["python", "lean"]', 'builds = ["lean"]')
                         + step("b", "pass"))
    assert go(root) != 0
    assert statuses(root) == {"a": "ERROR", "b": "ERROR"}
    assert not ran.exists()
    a = next(x for x in objs(report(root)["steps"]) if x["step"] == "a")
    assert "build failed" in str(a["summary"]) and "exited 1" in str(a["summary"]) and "lake says no" in str(a["summary"])


# ------------------------------------------------------- wave 3 integration: pass ledger and receipt step kinds

def test_signed_run_records_step_verdicts_in_the_pass_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Integration request 7: a signed, non-release run records each step verdict (PASS, FAIL, TIMEOUT) in the pass
    ledger under runner:<step>; the receipt lists each step's kind; a release run and a cold run record nothing."""
    from custodes_cert import passledger, receipt
    root = checkout(tmp_path, step("a", "print('ok')") + step("b", "import sys; sys.exit(1)")
                    + step("c", "import time; time.sleep(30)", extra="timeout_s = 1"))
    signing(tmp_path, root, monkeypatch)
    signers = root / "keys" / "allowed_signers"
    signers.write_text(signers.read_text().replace("custodes.receipt/1", "custodes.receipt/1,custodes.passledger/1"))
    import subprocess
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    led = tmp_path / "ledger"
    monkeypatch.setenv("CUSTODES_PASS_LEDGER", str(led))
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
    assert go(root) != 0
    assert statuses(root) == {"a": "PASS", "b": "FAIL", "c": "ERROR"}
    got = {}
    for p in sorted(led.glob("runner_*.json")):
        e = obj(json.loads(p.read_text(encoding="utf-8")))
        got[str(e["step"])] = str(e["verdict"])
    assert got == {"runner:a": "PASS", "runner:b": "FAIL", "runner:c": "TIMEOUT"}, got
    assert "Pass ledger: 3 step verdict(s) recorded" in (root / "rep" / "report.md").read_text(encoding="utf-8")
    rec = obj(json.loads((root / "rep" / "receipt.json").read_text(encoding="utf-8")))
    assert {str(s["step"]): s.get("kind") for s in objs(rec["steps"])} == {"a": "decide", "b": "decide", "c": "decide"}
    assert "max_heartbeats" not in rec                 # no gates/heartbeat_policy.toml in this checkout
    assert receipt.structure_problems(rec) == []
    for p in led.glob("*"):
        p.unlink()
    monkeypatch.setenv("CUSTODES_COLD", "1")
    assert passledger.cold()
    go(root)
    assert not list(led.glob("runner_*.json"))
