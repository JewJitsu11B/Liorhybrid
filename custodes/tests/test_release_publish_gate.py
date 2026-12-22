"""The publish gate (Phase 0 item 0.5, audit F1): python/custodes_cert/releasegate.py and the pypi.yml job that
runs it. A signed fixture receipt for the tag's commit, with decision RELEASE, the policy inputs of that commit and
the sha256 of the files to upload, passes; each of these is refused: no receipt, unsigned, wrong commit, decision
REFUSE, policy inputs of another commit, an artifact whose bytes differ, an artifact the receipt does not record,
a receipt signed by a key other than the release key, and a receipt tampered with after signing. Sabotage: with
the signature check removed, the tampered receipt would pass.

Also refused: a receipt and a report that do not agree on the exit code, on being a release run or on the decision;
code 5 without a REUSED step; an exit code that is not a whole number; and a file that is not one plain JSON object.
The pairs that the runner itself writes in a released run pass as they are.

Throwaway keys made in tmp_path; never a real key."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import receipt, release_pin, releasegate as rg, runner, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests import release_checklist_helper as rch  # noqa: E402

needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TARGET = "targets/t.toml"
WARM: dict[str, object] = {"cold": False}
ABSENT = object()       # World.write: this field is not in the file


def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def keygen(d: Path, name: str) -> tuple[Path, str]:
    k = d / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(k)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    return k, k.with_suffix(".pub").read_text(encoding="utf-8").strip()


class World:
    """A checkout at a commit (policy inputs, keys/allowed_signers), throwaway release and battery keys, the built
    dists and a signed release receipt and report for that commit."""

    def __init__(self, tmp: Path) -> None:
        kd = tmp / "keys-outside"
        kd.mkdir(parents=True)
        self.release_key, rpub = keygen(kd, "release")
        self.battery_key, bpub = keygen(kd, "battery")
        self.root = tmp / "co"
        for rel, text in (("steps.toml", "[[step]]\nid = 'g0'\n"), ("gates/gates.toml", "[[gate]]\nid = 'G0'\n"),
                          ("lean/lean-toolchain", "leanprover/lean4:v4.35.0\n"),
                          ("lean/Custodes/Policy/Gate.lean", "def decide : Nat := 0\n"),
                          (TARGET, "name = 't'\n")):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")
        (self.root / "keys").mkdir()
        (self.root / "keys" / "allowed_signers").write_text(
            f'{rg.RELEASE_PRINCIPAL} namespaces="custodes.receipt/1,custodes.runreport/1" {rpub}\n'
            f'battery@test namespaces="custodes.receipt/1,custodes.runreport/1" {bpub}\n', encoding="utf-8")
        git(self.root, "init", "-q")
        git(self.root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
        git(self.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "c")
        self.commit = git(self.root, "rev-parse", "HEAD")
        self.dists = tmp / "dists"
        self.dists.mkdir()
        (self.dists / "custodiet_scientiam-0.1.8.2-cp313-cp313-manylinux_2_28_x86_64.whl").write_bytes(b"wheel")
        (self.dists / "custodiet_scientiam-0.1.8.2.tar.gz").write_bytes(b"sdist")
        self.rel = tmp / "rel"
        self.rel.mkdir()
        self.receipt, self.report = self.rel / "receipt.json", self.rel / "report.json"
        self.write()

    def write(self, *, decision: str = "RELEASE", key: Path | None = None, signer: str = rg.RELEASE_PRINCIPAL,
              sign_it: bool = True, mode: dict[str, object] | None = None, **override: object) -> None:
        """The receipt and the report of one run. As the runner does, both say the same about the exit code, being a
        release run, the decision and the steps, also when `override` changes one of them in the receipt. `mode`
        changes fields of the report alone. With code 5, step g3 is REUSED."""
        code = override.get("exit_code", 0 if decision == "RELEASE" else 1)
        both: dict[str, object] = {
            "release": True, "exit_code": code, "policy": {"decision": decision, "detail": "fixture"},
            "steps": [{"step": g, "kind": "decide", "status": "REUSED" if g == "g3" and code == 5 else "PASS"}
                      for g in runner.RELEASE_GATES]}
        rep = {"schema": runner.REPORT_SCHEMA, **both, **{k: v for k, v in override.items() if k in both},
               **(mode or {})}
        self.report.write_text(json.dumps({k: v for k, v in rep.items() if v is not ABSENT}) + "\n", encoding="utf-8")
        rec = {"schema": receipt.RECEIPT_SCHEMA, **both, "target": TARGET, "signer": signer,
               "report_sha256": hashlib.sha256(self.report.read_bytes()).hexdigest(),
               **rg.receipt_fields(self.root, TARGET, self.dists), **override}
        self.receipt.write_bytes(canonical({k: v for k, v in rec.items() if v is not ABSENT}).encode())
        self.sign_with((key or self.release_key) if sign_it else None)

    def sign_with(self, key: Path | None) -> None:
        for p, kind in ((self.receipt, "receipt"), (self.report, "runreport")):
            sign.sig_path(p).unlink(missing_ok=True)
            if key is not None:
                sign.sign(p, key, kind)

    def put(self, p: Path, data: bytes) -> None:
        """These bytes in place of the receipt or the report, validly signed; the receipt binds the new report."""
        p.write_bytes(data)
        if p == self.report:
            rec = json.loads(self.receipt.read_bytes())
            self.receipt.write_bytes(canonical({**rec, "report_sha256": hashlib.sha256(data).hexdigest()}).encode())
        self.sign_with(self.release_key)

    def problems(self, commit: str | None = None) -> list[str]:
        return rg.problems(self.receipt, self.report, self.root, commit or self.commit, self.dists)

    def cli(self) -> subprocess.CompletedProcess[str]:
        """The check as pypi.yml starts it: the command line in a process of its own."""
        return subprocess.run([sys.executable, "-m", "custodes_cert.releasegate", "verify", "--root", str(self.root),
                               "--commit", self.commit, "--receipt", str(self.receipt), "--report", str(self.report),
                               "--dists", str(self.dists)], capture_output=True, text=True, check=False,
                              env={**os.environ, "PYTHONPATH": str(REPO / "python")})


def _oc(status: str) -> runner.StepOutcome:
    return runner.StepOutcome("s", status, 0.0, 0 if status == "PASS" else None, "", None, [])


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def test_release_principal_matches_the_runner() -> None:
    assert rg.RELEASE_PRINCIPAL == runner.RELEASE_PRINCIPAL


def test_receipt_accepts_the_new_optional_keys() -> None:
    assert {"commit", "commit_tree", "commit_clean", "policy_inputs", "release_artifacts"} <= set(receipt.OPTIONAL_KEYS)


@needs_ssh
def test_valid_signed_release_receipt_passes(w: World) -> None:
    assert w.problems() == []
    assert rg.main(["verify", "--receipt", str(w.receipt), "--report", str(w.report), "--root", str(w.root),
                    "--commit", w.commit, "--dists", str(w.dists)]) == 0


@needs_ssh
def test_no_receipt_is_refused(w: World) -> None:
    w.receipt.unlink()
    assert any("no receipt.json" in p for p in w.problems())


@needs_ssh
def test_no_report_is_refused(w: World) -> None:
    w.report.unlink()
    assert w.problems() == ["no report.json: no signed release decision, no publish"]


@needs_ssh
def test_unsigned_receipt_is_refused(w: World) -> None:
    w.write(sign_it=False)
    assert any("signature missing" in p for p in w.problems())


@needs_ssh
def test_wrong_commit_is_refused(w: World) -> None:
    (w.root / "README").write_text("later\n", encoding="utf-8")
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "later")
    later = git(w.root, "rev-parse", "HEAD")
    assert any("is not the tag's commit" in p for p in w.problems(commit=later))


@needs_ssh
def test_commit_that_the_checkout_does_not_have_is_refused(w: World) -> None:
    probs = w.problems(commit="0" * 40)
    assert len(probs) == 1 and "is not in this checkout" in probs[0], probs


@needs_ssh
def test_dirty_run_is_refused(w: World) -> None:
    w.write(commit_clean=False)
    assert any("commit_clean" in p for p in w.problems())


@needs_ssh
def test_decision_refuse_is_refused(w: World) -> None:
    w.write(decision="REFUSE")
    probs = w.problems()
    assert any("not RELEASE" in p for p in probs) and any("exit code" in p for p in probs)


@needs_ssh
def test_warm_release_with_a_reused_verdict_passes(w: World) -> None:
    """Owner ruling R001: a release may reuse verified signed receipts. Such a run ends with 5, never with 0."""
    code = runner._exit_code([_oc("PASS"), _oc("REUSED")])  # pyright: ignore[reportPrivateUsage]
    w.write(mode={"cold": False}, exit_code=code)
    assert (code, w.problems()) == (5, [])


@needs_ssh
@pytest.mark.parametrize("mode", [{}, {"cold": True}, {"cold": "false"}, {"cold": 0}, {"cold": None}])
def test_reused_verdict_in_a_run_that_was_not_warm_is_refused(w: World, mode: dict[str, object]) -> None:
    w.write(mode=mode, exit_code=5)
    assert any("does not say that the run was warm" in p for p in w.problems())


@needs_ssh
@pytest.mark.parametrize("code", [1, 2, 3, 4, 6, -9, None, "0", "5", False, True, 0.0, 5.0,
                                  pytest.param(10**400, id="401 digits")])
def test_every_other_exit_code_is_refused_in_a_warm_run_too(w: World, code: object) -> None:
    """Whole numbers only: for Python, 5.0 equals 5 and false equals 0. The reason stays short."""
    w.write(mode=WARM, exit_code=code)
    probs = w.problems()
    assert len(probs) == 1 and probs[0].startswith("release run exit code is ") and len(probs[0]) < 200, probs


@needs_ssh
@pytest.mark.parametrize("field, value, what", [
    ("exit_code", 0, "the exit code: 5 in the receipt, 0 in report.json"),
    ("exit_code", 1, "the exit code: 5 in the receipt, 1 in report.json"),
    ("exit_code", 5.0, "the exit code: 5 in the receipt, 5.0 in report.json"),
    ("exit_code", ABSENT, "the exit code: 5 in the receipt, none in report.json"),
    ("release", False, "whether this was a release run: True in the receipt, False in report.json"),
    ("release", 1, "whether this was a release run: True in the receipt, 1 in report.json"),
    ("release", ABSENT, "whether this was a release run: True in the receipt, none in report.json"),
    ("policy", {"decision": "REFUSE"}, "the policy decision: 'RELEASE' in the receipt, 'REFUSE' in report.json"),
    ("policy", "RELEASE", "the policy decision: 'RELEASE' in the receipt, none in report.json"),
    ("policy", ABSENT, "the policy decision: 'RELEASE' in the receipt, none in report.json")])
def test_report_that_contradicts_its_receipt_is_refused(w: World, field: str, value: object, what: str) -> None:
    """Both files are signed by the release key and the receipt binds the report: only the comparison refuses."""
    w.write(mode={**WARM, field: value}, exit_code=5)
    assert w.problems() == [f"the receipt and report.json do not agree on {what}"]


@needs_ssh
@pytest.mark.parametrize("steps", [[{"step": "g3", "status": "PASS"}], [], ABSENT, {"g3": "REUSED"}, ["REUSED"],
                                   "REUSED"])
def test_code_5_without_a_reused_step_is_refused(w: World, steps: object) -> None:
    """Code 5 says that a verdict was reused. Each of the two files has to show such a step."""
    why = "release run exit code is 5 (a verdict was reused), but {} lists no step as REUSED"
    w.write(mode={**WARM, "steps": steps}, exit_code=5)
    assert w.problems() == [why.format("report.json")]
    w.write(mode={**WARM, "steps": [{"step": "g3", "status": "REUSED"}]}, exit_code=5, steps=steps)
    assert w.problems() == [why.format("the receipt")]


@needs_ssh
@pytest.mark.parametrize("release", [False, None, 1, "true"])
def test_receipt_of_a_run_that_is_not_a_release_is_refused(w: World, release: object) -> None:
    w.write(release=release)
    assert w.problems() == ["receipt is not of a release run"]


@needs_ssh
def test_reused_verdict_does_not_replace_the_policy_decision(w: World) -> None:
    w.write(mode={"cold": False}, decision="REFUSE", exit_code=5)
    assert any("not RELEASE" in p for p in w.problems())


@needs_ssh
def test_run_mode_changed_after_signing_is_refused(w: World) -> None:
    w.write(mode={"cold": True}, exit_code=5)
    w.report.write_text(w.report.read_text(encoding="utf-8").replace('"cold": true', '"cold": false'), encoding="utf-8")
    assert any("report_sha256 differs" in p for p in w.problems())


@needs_ssh
def test_policy_inputs_of_another_commit_are_refused(w: World) -> None:
    (w.root / "steps.toml").write_text("[[step]]\nid = 'g0'\nkind = 'record'\n", encoding="utf-8")
    assert any("policy inputs" in p for p in w.problems())


@needs_ssh
def test_artifact_with_other_bytes_is_refused(w: World) -> None:
    (w.dists / "custodiet_scientiam-0.1.8.2.tar.gz").write_bytes(b"rebuilt sdist")
    assert any("custodiet_scientiam-0.1.8.2.tar.gz hashes to" in p for p in w.problems())


@needs_ssh
def test_artifact_not_in_the_receipt_is_refused(w: World) -> None:
    (w.dists / "custodiet_scientiam-0.1.8.2-cp313-cp313-win_amd64.whl").write_bytes(b"extra")
    assert any("does not record it" in p for p in w.problems())


@needs_ssh
def test_receipt_without_artifacts_is_refused(w: World) -> None:
    w.write(release_artifacts={})
    assert any("no release artifacts" in p for p in w.problems())


@needs_ssh
@pytest.mark.parametrize("suffix", [".whl", ".tar.gz"])
def test_every_recorded_file_must_be_offered_and_both_kinds_recorded(w: World, suffix: str) -> None:
    gone = next(p for p in rg.dist_files(w.dists) if p.name.endswith(suffix))
    gone.unlink()
    assert w.problems() == [f"{gone.name} is recorded in the receipt but not offered for upload"]
    w.write()       # the receipt of a run that was given the other file only
    assert w.problems() == ["receipt must record at least one wheel and one sdist"]


@needs_ssh
def test_receipt_signed_by_the_battery_key_is_refused(w: World) -> None:
    w.write(key=w.battery_key, signer="battery@test")
    assert any("not release@author" in p for p in w.problems())


@needs_ssh
def test_signature_and_signer_field_must_both_be_the_release_key(w: World) -> None:
    w.write(key=w.battery_key)
    assert w.problems() == ["receipt: signed by battery@test, not release@author"]
    w.write(signer="battery@test")
    assert w.problems() == ["receipt names signer 'battery@test', not release@author"]


@needs_ssh
def test_report_needs_a_signature_of_its_own(w: World, tmp_path: Path) -> None:
    """The receipt is in order and binds these bytes of report.json. The report's signature is checked all the same."""
    sig = sign.sig_path(w.report)
    sig.unlink()
    assert w.problems() == ["report: signature missing: report.json.sig"]
    sign.sign(w.report, keygen(tmp_path, "stranger")[0], "runreport")
    probs = w.problems()
    assert len(probs) == 1 and probs[0].startswith("report: signature invalid: runreport "), probs
    sig.unlink()
    sign.sign(w.report, w.release_key, "receipt")
    probs = w.problems()
    assert len(probs) == 1 and probs[0].startswith("report: signature namespace mismatch: report.json "), probs


def nested(levels: int) -> Callable[[bytes], bytes]:
    """Lists and objects in turns, so many of them inside each other, as a new field of the object."""
    into = b"".join((b"[", b'{"y":')[i % 2] for i in range(levels))
    out = b"".join((b"]", b"}")[i % 2] for i in reversed(range(levels)))
    return lambda b: b.replace(b"{", b'{"x":' + into + b"0" + out + b",", 1)


UNREADABLE: dict[str, tuple[Callable[[bytes], bytes], str]] = {      # what is done to a good file, and the reason
    "a key twice": (lambda b: b.replace(b'"exit_code"', b'"exit_code":1,"exit_code"', 1),
                    "has the key 'exit_code' twice"),
    "a key twice inside": (lambda b: b.replace(b'"decision"', b'"decision":"REFUSE","decision"', 1),
                           "has the key 'decision' twice"),
    "empty": (lambda b: b"", "is not JSON: "),
    "cut off": (lambda b: b.rstrip()[:-1], "is not JSON: "),
    "NaN": (lambda b: b.replace(b"{", b'{"x":NaN,', 1), "is not JSON: NaN "),
    "a list": (lambda b: b"[" + b + b"]", "is not a JSON object"),
    "false": (lambda b: b"false", "is not a JSON object"),
    "a byte that is not UTF-8": (lambda b: b.replace(b"{", b'{"x":"\xff",', 1), "is not UTF-8 text: "),
    "UTF-16": (lambda b: b.decode().encode("utf-16"), "is not UTF-8 text: "),
    "65 levels": (nested(64), "is nested too deeply: more than 64 "),       # the file itself is the first level
    "100,000 levels": (nested(100_000), "is nested too deeply: more than 64 ")}


@needs_ssh
@pytest.mark.parametrize("name", ["receipt", "report"])
@pytest.mark.parametrize("change", UNREADABLE)
def test_file_that_is_not_one_plain_json_object_is_refused(w: World, name: str, change: str) -> None:
    """A good warm pair in which one file is changed and signed again: refused by name, without a traceback."""
    w.write(mode=WARM, exit_code=5)
    p: Path = getattr(w, name)
    edit, why = UNREADABLE[change]
    w.put(p, edit(p.read_bytes()))
    probs = w.problems()
    assert len(probs) == 1 and probs[0].startswith(f"{p.name} {why}"), probs


@needs_ssh
def test_nesting_of_64_levels_is_read(w: World) -> None:
    w.put(w.report, nested(63)(w.report.read_bytes()))
    assert w.problems() == []


@needs_ssh
def test_exit_status_of_the_command_line(w: World) -> None:
    """The workflow goes by this status: 0 for a good pair, 2 for a refused one, with reasons and no traceback."""
    w.write(mode=WARM, exit_code=5)
    r = w.cli()
    assert (r.returncode, r.stderr) == (0, "") and r.stdout.startswith("GO: signed RELEASE decision"), r
    w.write(mode=WARM, exit_code=4)
    refused = [w.cli()]
    w.put(w.report, nested(100_000)(w.report.read_bytes()))
    refused.append(w.cli())
    for r in refused:
        lines = r.stderr.splitlines()
        assert (r.returncode, r.stdout) == (2, "") and lines, r
        assert all(ln.startswith("REFUSE publish refused: ") for ln in lines), r.stderr


REUSE = "print('REUSED G3: 4 unit(s) from signed reuse receipts, not run')"      # how a gate says so
FAILS = "raise SystemExit(1)"


@needs_ssh
@pytest.mark.parametrize("args, steps, code", [
    ([], {}, 0), (["--cold"], {}, 0), ([], {"rec": FAILS}, 0), ([], {"g3": REUSE}, 5), ([], {"rec": REUSE}, 5),
    ([], {"g3": REUSE, "rec": FAILS}, 5)])
def test_what_the_runner_writes_for_a_released_run_passes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], steps: dict[str, str], code: int) -> None:
    """The check must not refuse a pair that the runner can write, so the runner writes this one: a toy release run in
    process, with nine gates and the record-only step `rec` that do nothing unless `steps` says otherwise, and a
    stand-in for the compiled policy program that releases. A FAIL of `rec` never decides (A2)."""
    rch.provide(tmp_path, monkeypatch)       # a valid launch checklist
    w = World(tmp_path)
    text = ('schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n'
            'setup = "none"\n\n')
    for s in (*runner.RELEASE_GATES, "rec"):
        command = json.dumps(["{python}", "-c", steps.get(s, "pass")])
        text += (f'[[step]]\nid = "{s}"\ngroup = "Toy"\ntitle = "{s}"\ndescription = "toy"\ncommand = {command}\n'
                 f'kind = "{"record" if s == "rec" else "decide"}"\nneeds = ["python"]\nest_s = 1\n'
                 'interpreter = "venv"\n\n')
    (w.root / "steps.toml").write_text(text, encoding="utf-8")
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-a", "-m", "toy steps")
    w.commit = git(w.root, "rev-parse", "HEAD")
    policy = w.root / runner.POLICY_EXE
    policy.parent.mkdir(parents=True)
    policy.write_text(f"#!/bin/sh\necho 'CODE {code}'\necho RELEASE\n", encoding="utf-8")
    policy.chmod(0o755)
    pin = tmp_path / "release.fpr"
    kind, blob = w.release_key.with_suffix(".pub").read_text(encoding="utf-8").split()[:2]
    pin.write_text(release_pin.fingerprint(kind, blob) + "\n", encoding="utf-8")
    pin.chmod(0o644)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.release_key))
    monkeypatch.setenv(release_pin.PIN_ENV, str(pin))
    monkeypatch.setattr(runner, "G8_STEP", "none")       # g8 as a plain step: a toy run has no tool certificate for it
    out = tmp_path / "run"
    assert runner.main(["--ci", "--release", *args, "--root", str(w.root), "--report-dir", str(out),
                        "--dists", str(w.dists)]) == code
    w.receipt, w.report = out / "receipt.json", out / "report.json"
    assert w.problems() == []


def tamper(w: World) -> None:
    """Sign a REFUSE decision, then edit the signed bytes to RELEASE (exit code 0). The report already says what the
    edited receipt says, so that nothing but the receipt's signature is wrong."""
    w.write(decision="REFUSE", mode={"exit_code": 0, "policy": {"decision": "RELEASE", "detail": "fixture"}})
    rec = json.loads(w.receipt.read_bytes())
    rec["policy"]["decision"], rec["exit_code"] = "RELEASE", 0
    w.receipt.write_bytes(canonical(rec).encode())


@needs_ssh
def test_receipt_tampered_after_signing_is_refused(w: World) -> None:
    tamper(w)
    probs = w.problems()
    assert probs and all(p.startswith("receipt: signature invalid") for p in probs), probs


@needs_ssh
def test_sabotage_without_signature_check_tampered_passes(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage: the verify step removed, the tampered receipt would pass; the signature check is load-bearing."""
    tamper(w)

    def none(*a: object) -> list[str]:
        return []

    monkeypatch.setattr(rg, "signature_problems", none)
    assert w.problems() == []


def test_publish_workflow_gates_on_the_decision() -> None:
    """pypi.yml: publish needs the release-decision job, runs only for a published release, verifies the downloaded
    files again and uploads only them (never the CI build artifacts)."""
    wf = (REPO / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")
    pub = wf[wf.index("\n  publish:"):]
    pub = pub[:pub.index("\n  # ", 1)] if "\n  # " in pub[1:] else pub
    assert "release-decision" in pub.split("steps:")[0], pub
    assert "custodes_cert.releasegate verify" in pub
    assert "download-artifact" not in pub
    dec = wf[wf.index("\n  release-decision:"):wf.index("\n  publish:")]
    assert "custodes_cert.releasegate verify" in dec and "gh release download" in dec
    assert "github.event_name == 'release'" in wf


@needs_ssh
def test_mirror_split_commit_is_bound_by_its_tree(tmp_path: Path) -> None:
    """The battery runs in a source worktree where the checkout is a subfolder (custodes/ of Liorhybrid); the tag is
    on the mirror's split commit, whose root tree is the same content. The receipt binds the tree, so the mirror
    commit verifies, and a mirror commit with other content is refused."""
    w = World(tmp_path / "w")
    src = tmp_path / "src"
    shutil.copytree(w.root, src / "custodes", ignore=shutil.ignore_patterns(".git"))
    git(src, "init", "-q")
    git(src, "-c", "user.email=s@s", "-c", "user.name=s", "add", "-A")
    git(src, "-c", "user.email=s@s", "-c", "user.name=s", "commit", "-q", "-m", "source")
    w.root = src / "custodes"            # the run happens in the subfolder of the source repository
    w.write()
    rec = json.loads(w.receipt.read_bytes())
    assert rec["commit"] == git(src, "rev-parse", "HEAD") and rec["commit"] != w.commit
    mirror = tmp_path / "w" / "co"       # the mirror: same content at its root, another commit id
    w.root = mirror
    assert w.problems(commit=w.commit) == []
    (mirror / "README").write_text("diverged\n", encoding="utf-8")
    git(mirror, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(mirror, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "diverged")
    assert any("is not the tag's commit" in p for p in w.problems(commit=git(mirror, "rev-parse", "HEAD")))


@needs_ssh
def test_release_attach_checks_before_it_creates_the_release(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """tools/release_attach.py: the same verifier first; the gh command attaches the signed decision and the dists
    and tags the given mirror commit. Planned only (dry run): nothing is created here."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_attach", REPO / "tools" / "release_attach.py")
    assert spec is not None and spec.loader is not None
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    (w.root / "pyproject.toml").write_text('[project]\nversion = "0.1.8.2"\n', encoding="utf-8")
    probs, cmd = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
    assert probs == [], probs
    assert cmd[:4] == ["gh", "release", "create", "v0.1.8.2"] and cmd[cmd.index("--target") + 1] == w.commit
    names = {Path(c).name for c in cmd}
    assert {"receipt.json", "receipt.json.sig", "report.json", "report.json.sig"} <= names
    assert set(rg.dist_hashes(w.dists)) <= names
    tamper(w)
    probs, _ = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
    assert probs, "a tampered receipt must stop the attach step"
    for data, why in ((b"[]", "is not a JSON object"), (nested(100_000)(b'{"a":1}'), "is nested too deeply"),
                      (b'{"commit":"a","commit":"b"}', "has the key 'commit' twice")):
        w.put(w.receipt, data)
        probs, cmd = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
        assert len(probs) == 1 and probs[0].startswith(f"receipt unreadable: receipt.json {why}") and cmd == [], probs
