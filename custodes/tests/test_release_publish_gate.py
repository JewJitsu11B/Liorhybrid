"""The publish gate (Phase 0 item 0.5, audit F1): python/custodes_cert/releasegate.py and the pypi.yml job that
runs it. A signed fixture receipt for the tag's commit, with decision RELEASE, the policy inputs of that commit and
the sha256 of the files to upload, passes; each of these is refused: no receipt, unsigned, wrong commit, decision
REFUSE, policy inputs of another commit, an artifact whose bytes differ, an artifact the receipt does not record,
a receipt signed by a key other than the release key, and a receipt tampered with after signing. Sabotage: with
the signature check removed, the tampered receipt would pass.

Also refused: a receipt and a report that do not agree on the exit code, on being a release run or on the decision;
code 5 without a REUSED step; an exit code that is not a whole number; a file that is not one plain JSON object;
a file that the publish workflow would upload although the receipt does not record it, whatever its ending; and a wheel
or an sdist whose name does not carry the package name and the version of pyproject.toml at the tag's commit. Each field
of the receipt that the check reads is wrong on its own, in each of the three kinds of release that may go out; a word
or a digest is also nearly right (`near`), because a comparison that is too loose takes such a value for the right one.
The pairs that the runner itself writes in a released run pass as they are.

Throwaway keys made in tmp_path; never a real key."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import receipt, release_pin, releasegate as rg, runner, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests import release_checklist_helper as rch  # noqa: E402
from tests.decisions import exit_code  # noqa: E402

needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TARGET = "targets/t.toml"
WARM: dict[str, object] = {"cold": False}
ABSENT = object()       # World.write: this field is not in the file
# neither the version of another table nor the line above the version counts
PYPROJECT = '[tool.other]\n  version = "9.9.8"\n[project]\nmin_version = "9.9.9"\nversion = "0.1.8.2"\n'


def near(word: str) -> list[object]:
    """Values that are not `word` and that a loose comparison takes for it: longer, shorter, with one other letter at
    the beginning, in the middle or at the end, in other letters, a list."""
    half = len(word) // 2
    return [f"{word} ", f" {word}", f"{word}-X", f"{word}1", f"X-{word}", f"NOT {word}", f"{word} {word}", word[:-1],
            word[1:], word[0], word[-1], f"_{word[1:]}", f"{word[:half]}_{word[half + 1:]}", f"{word[:-1]}_",
            word.swapcase(), word.title(), "", [word], {word: word}]


def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def keygen(d: Path, name: str) -> tuple[Path, str]:
    k = d / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(k)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    return k, k.with_suffix(".pub").read_text(encoding="utf-8").strip()


def plain(pub: str) -> str:
    """The type and the base64 of a public key, without its comment: keys/allowed_signers takes no more."""
    return " ".join(pub.split()[:2])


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
                          (TARGET, "name = 't'\n"), ("pyproject.toml", PYPROJECT)):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")
        (self.root / "keys").mkdir()
        (self.root / "keys" / "allowed_signers").write_text(
            f'{rg.RELEASE_PRINCIPAL} namespaces="custodes.receipt/1,custodes.runreport/1" {plain(rpub)}\n'
            f'battery@test namespaces="custodes.receipt/1,custodes.runreport/1" {plain(bpub)}\n', encoding="utf-8")
        # the release key's pin, outside the checkout; conftest's monkeypatch restores the variable
        pin = kd / "release.fpr"
        kd.chmod(0o700)
        pin.write_text(release_pin.fingerprint(*rpub.split()[:2]) + "\n", encoding="utf-8")
        pin.chmod(0o644)
        os.environ[release_pin.PIN_ENV] = str(pin)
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

    def commit_pyproject(self, text: str | None) -> None:
        """A new commit, the tag's from here on, in which pyproject.toml has this text (None: is not there)."""
        p = self.root / "pyproject.toml"
        p.unlink(missing_ok=True)
        if text is not None:
            p.write_text(text, encoding="utf-8")
        git(self.root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
        git(self.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "another pyproject.toml")
        self.commit = git(self.root, "rev-parse", "HEAD")

    def build(self, *files: tuple[str, str]) -> list[str]:
        """The folder holds a wheel and an sdist of each (package, version) and nothing else. Returns their names."""
        for p in self.dists.iterdir():
            p.unlink()
        names = [f"{pkg}-{v}{end}" for pkg, v in files for end in ("-cp313-cp313-win_amd64.whl", ".tar.gz")]
        for n in names:
            (self.dists / n).write_bytes(n.encode())
        return sorted(names)

    def problems(self, commit: str | None = None) -> list[str]:
        return rg.problems(self.receipt, self.report, self.root, commit or self.commit, self.dists)

    def cli(self, commit: str | None = None) -> subprocess.CompletedProcess[str]:
        """The check as pypi.yml starts it: the command line in a process of its own."""
        return subprocess.run([sys.executable, "-m", "custodes_cert.releasegate", "verify", "--root", str(self.root),
                               "--commit", commit or self.commit, "--receipt", str(self.receipt), "--report",
                               str(self.report), "--dists", str(self.dists)], capture_output=True, text=True,
                              check=False, env={**os.environ, "PYTHONPATH": str(REPO / "python")})


def attach_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_attach", REPO / "tools" / "release_attach.py")
    assert spec is not None and spec.loader is not None
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    return ra


# the kinds of release that may go out: a cold run, a warm one that reused nothing, a warm one that reused a verdict
RELEASES: tuple[dict[str, Any], ...] = ({"mode": {"cold": True}, "exit_code": 0}, {"mode": WARM, "exit_code": 0},
                                        {"mode": WARM, "exit_code": 5})
EACH_RELEASE = pytest.mark.parametrize("run", RELEASES, ids=("cold", "warm", "reused"))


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
@EACH_RELEASE
def test_unsigned_receipt_is_refused(w: World, run: dict[str, Any]) -> None:
    w.write(**run, sign_it=False)
    assert w.problems() == [f"{n}: signature missing: {n}.json.sig" for n in ("receipt", "report")]


@needs_ssh
def test_wrong_commit_is_refused(w: World) -> None:
    (w.root / "README").write_text("later\n", encoding="utf-8")
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "later")
    later = git(w.root, "rev-parse", "HEAD")
    assert any("is not the tag's commit" in p for p in w.problems(commit=later))
    # the commit that the command line names is the one that counts, not the commit that is checked out
    assert (w.cli(w.commit).returncode, w.cli(later).returncode) == (0, 2)


@needs_ssh
@EACH_RELEASE
def test_commit_that_the_checkout_does_not_have_is_refused(w: World, run: dict[str, Any]) -> None:
    w.write(**run)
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
    code = exit_code([_oc("PASS"), _oc("REUSED")])
    w.write(mode={"cold": False}, exit_code=code)
    assert (code, w.problems()) == (5, [])


@needs_ssh
@pytest.mark.parametrize("mode", [
    {}, *({"cold": v} for v in (True, 0, 0.0, None, "false", "False", *near("False")))])
def test_reused_verdict_in_a_run_that_was_not_warm_is_refused(w: World, mode: dict[str, object]) -> None:
    why = ['release run exit code is 5 (a verdict was reused), but report.json does not say that the run was warm '
           '("cold": false)']
    w.write(mode=mode, exit_code=5)
    assert w.problems() == why
    w.write(mode=mode, exit_code=5, cold=False)      # the report alone says how the run went, not the receipt
    assert w.problems() == why


@needs_ssh
@pytest.mark.parametrize("code", [1, 2, 3, 4, 6, -5, -9, 10, 15, 50, 55, None, "0", "5", "", False, True, 0.0, 5.0, 5.4,
                                  [5],
                                  pytest.param(10**400, id="401 digits")])
def test_every_other_exit_code_is_refused_in_a_warm_run_too(w: World, code: object) -> None:
    """Whole numbers only: for Python, 5.0 equals 5 and false equals 0. The reason stays short."""
    w.write(mode=WARM, exit_code=code)
    probs = w.problems()
    assert len(probs) == 1 and probs[0].startswith("release run exit code is ") and len(probs[0]) < 200, probs


@needs_ssh
@EACH_RELEASE
def test_report_that_contradicts_its_receipt_is_refused(w: World, run: dict[str, Any]) -> None:
    """Both files are signed by the release key and the receipt binds the report: only the comparison refuses."""
    code = run["exit_code"]
    for field, value, what in (
            ("exit_code", 5 - code, f"the exit code: {code} in the receipt, {5 - code} in report.json"),
            *(("exit_code", c, f"the exit code: {code} in the receipt, {c} in report.json") for c in (1, -5, 50)),
            ("exit_code", float(code), f"the exit code: {code} in the receipt, {float(code)} in report.json"),
            ("exit_code", "RELEASE", f"the exit code: {code} in the receipt, 'RELEASE' in report.json"),
            ("exit_code", ABSENT, f"the exit code: {code} in the receipt, none in report.json"),
            ("release", False, "whether this was a release run: True in the receipt, False in report.json"),
            ("release", 1, "whether this was a release run: True in the receipt, 1 in report.json"),
            ("release", ABSENT, "whether this was a release run: True in the receipt, none in report.json"),
            *(("policy", {"decision": d}, f"the policy decision: 'RELEASE' in the receipt, {d!r} in report.json")
              for d in ("REFUSE", *near("RELEASE"))),
            ("policy", "RELEASE", "the policy decision: 'RELEASE' in the receipt, none in report.json"),
            ("policy", ABSENT, "the policy decision: 'RELEASE' in the receipt, none in report.json")):
        w.write(exit_code=code, mode={**run["mode"], field: value})
        assert w.problems() == [f"the receipt and report.json do not agree on {what}"], (field, value)


@needs_ssh
@pytest.mark.parametrize("steps", [
    *[[{"step": "g3", "status": s}] for s in ("PASS", "FAIL", "ERROR", "SKIP", "WAIVED", None, *near("REUSED"))],
    [], ABSENT, {"g3": "REUSED"}, ["REUSED"], "REUSED"])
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


def other_digits(digest: str) -> list[str]:
    """The digest with one other digit, in the first place and in the last."""
    return [("1" if digest[0] == "0" else "0") + digest[1:], digest[:-1] + ("1" if digest[-1] == "0" else "0")]


def nearly(digest: str) -> list[object]:
    return [*other_digits(digest), *near(digest)]


@needs_ssh
@EACH_RELEASE
def test_one_wrong_field_of_the_receipt_is_refused(w: World, run: dict[str, Any]) -> None:
    """One field is absent, null, wrong or nearly right, all else is in order, and both files are signed by the release
    key. One other digit in a digest is enough."""
    w.write(**run)
    assert w.problems() == []
    good: dict[str, Any] = json.loads(w.receipt.read_bytes())
    arts: dict[str, str] = good["release_artifacts"]
    policy: str = good["policy_inputs"]["sha256"]
    wrong: dict[str, tuple[str, list[object]]] = {      # the field: how the reason begins, and wrong values
        "report_sha256": ("receipt does not bind this report.json ", nearly(good["report_sha256"])),
        "signer": ("receipt names signer ", ["battery@test", "release", *near(rg.RELEASE_PRINCIPAL)]),
        "commit_tree": ("receipt commit ", [w.commit, *nearly(good["commit_tree"])]),
        "commit_clean": ("the release run's tracked files differed ", [False, 1, "true", "True"]),
        "policy_inputs": ("receipt policy inputs ", [policy, {}, *({"sha256": h} for h in nearly(policy))]),
        "target": ("receipt policy inputs ", ["targets/other.toml", 5]),
        "release": ("receipt is not of a release run", [False, 1, "true", "True"]),
        "policy": ("policy decision is ", ["RELEASE", {}, *({"decision": d} for d in (
            "REFUSE", "RELEASE WITHHELD", True, *near("RELEASE")))]),
        "release_artifacts": ("receipt records no release artifacts ", [{}, [*arts]])}
    for field, (why, values) in wrong.items():
        for value in (ABSENT, None, *values):
            one: dict[str, Any] = {**run, field: value}
            w.write(**one)
            probs = w.problems()
            assert len(probs) == 1 and probs[0].startswith(why), (field, value, probs)
    for name, digest in arts.items():
        for value in (None, *nearly(digest)):
            w.write(**run, release_artifacts={**arts, name: value})
            probs = w.problems()
            assert len(probs) == 1 and probs[0].startswith(f"{name} hashes to "), (name, value, probs)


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
def test_policy_digest_covers_every_file_of_the_policy(w: World) -> None:
    nested_rule = w.root / "lean/Custodes/Policy/Sub/Rule.lean"
    nested_rule.parent.mkdir()
    nested_rule.write_text("def rule : Nat := 1\n", encoding="utf-8")
    names = {"steps.toml", "gates/gates.toml", "lean/lean-toolchain", "lean/Custodes/Policy/Gate.lean",
             "lean/Custodes/Policy/Sub/Rule.lean"}
    assert set(rg.policy_inputs(w.root, None)["files"]) == names
    before = rg.policy_inputs(w.root, TARGET)
    assert set(before["files"]) == names | {TARGET}
    for rel in before["files"]:
        data = (w.root / rel).read_bytes()
        (w.root / rel).write_bytes(data + b"\n")
        assert rg.policy_inputs(w.root, TARGET)["sha256"] != before["sha256"], rel
        (w.root / rel).write_bytes(data)
    assert rg.policy_inputs(w.root, TARGET) == before


@needs_ssh
@pytest.mark.parametrize("rel", ["lean/Custodes/Policy/Extra.lean", "targets/other.toml"])
def test_run_with_a_policy_file_that_the_commit_does_not_have_is_refused(w: World, rel: str) -> None:
    """The file is not tracked, so the receipt says commit_clean and the tag's tree: only the policy digest shows it."""
    target = rel if rel.startswith("targets/") else TARGET
    (w.root / rel).write_text("not in the commit\n", encoding="utf-8")
    fields = rg.receipt_fields(w.root, target, w.dists)
    assert fields["commit_clean"] is True and fields["commit"] == w.commit
    w.write(target=target, **fields)
    (w.root / rel).unlink()
    probs = w.problems()
    assert len(probs) == 1 and probs[0].startswith("receipt policy inputs "), probs


@needs_ssh
def test_receipt_says_whether_a_tracked_file_was_changed(w: World) -> None:
    """keys/allowed_signers is tracked and in no policy digest: only commit_clean tells of a change in it."""
    keys = w.root / "keys/allowed_signers"
    keys.write_text(keys.read_text(encoding="utf-8") + "# a change\n", encoding="utf-8")
    assert rg.receipt_fields(w.root, TARGET, None)["commit_clean"] is False
    git(w.root, "add", "-A")
    assert rg.receipt_fields(w.root, TARGET, None)["commit_clean"] is False
    git(w.root, "reset", "-q", "--hard")
    assert rg.receipt_fields(w.root, TARGET, None) == {
        "commit": w.commit, "commit_tree": git(w.root, "rev-parse", "HEAD^{tree}"), "commit_clean": True,
        "policy_inputs": rg.policy_inputs(w.root, TARGET)}       # and no artifacts without --dists


@needs_ssh
def test_artifact_with_other_bytes_is_refused(w: World) -> None:
    (w.dists / "custodiet_scientiam-0.1.8.2.tar.gz").write_bytes(b"rebuilt sdist")
    assert any("custodiet_scientiam-0.1.8.2.tar.gz hashes to" in p for p in w.problems())


BIG = b"w" * (1 << 20)


@needs_ssh
@pytest.mark.parametrize("before, after", [(BIG + b"good", BIG + b"evil"), (b"PK\r\nx", b"PK\nx")],
                         ids=["far behind", "line end"])
def test_every_byte_of_a_file_counts(w: World, before: bytes, after: bytes) -> None:
    wheel = next(p for p in w.dists.iterdir() if p.suffix == ".whl")
    wheel.write_bytes(before)
    w.write()
    assert w.problems() == []
    wheel.write_bytes(after)
    (reason,) = w.problems()
    assert reason.startswith(f"{wheel.name} hashes to ")


@needs_ssh
def test_artifact_not_in_the_receipt_is_refused(w: World) -> None:
    (w.dists / "custodiet_scientiam-0.1.8.2-cp313-cp313-win_amd64.whl").write_bytes(b"extra")
    assert any("does not record it" in p for p in w.problems())


@needs_ssh
def test_receipt_without_artifacts_is_refused(w: World) -> None:
    w.write(release_artifacts={})
    assert any("no release artifacts" in p for p in w.problems())


@needs_ssh
def test_list_of_files_comes_from_the_receipt_alone(w: World) -> None:
    w.write(release_artifacts=ABSENT, mode={"release_artifacts": rg.dist_hashes(w.dists)})
    assert w.problems() == ["receipt records no release artifacts (wheel and sdist sha256)"]


@needs_ssh
@EACH_RELEASE
@pytest.mark.parametrize("suffix", [".whl", ".tar.gz"])
def test_every_recorded_file_must_be_offered_and_both_kinds_recorded(w: World, suffix: str,
                                                                     run: dict[str, Any]) -> None:
    w.write(**run)
    gone = next(p for p in rg.dist_files(w.dists) if p.name.endswith(suffix))
    gone.unlink()
    assert w.problems() == [f"{gone.name} is recorded in the receipt but not offered for upload"]
    w.write(**run)       # the receipt of a run that was given the other file only
    assert w.problems() == ["receipt must record at least one wheel and one sdist"]


# no receipt records them; the publish workflow fetches every name that begins with custodiet_scientiam-
SIDE_FILES = (".asc", ".sig", ".sha256", ".publish.attestation", ".attestation", ".metadata", ".json", ".txt", ".any")
UNRECORDED = ("custodiet_scientiam-9.9.9.zip", "custodiet_scientiam-9.9.9-py3.13.egg",
              "custodiet_scientiam-9.9.9-py3-none-any.WHL", "custodiet_scientiam-9.9.9.tar.bz2",
              "custodiet_scientiam-9.9.9", "custodiet_scientiam-nightly", "custodiet_scientiam-9.9.9.tar.gz",
              "custodiet_scientiam-9.9.9-py3-none-any.whl", "other-1.0.tar.gz", "other-1.0-py3-none-any.whl",
              *(f"custodiet_scientiam-0.1.8.2.tar.gz{e}" for e in SIDE_FILES))
ODD_NAMES = (*UNRECORDED, *(f"custodiet_scientiam-{n}" for n in (
    "", ".", "~", " ", "a b", "\u00e9.zip", "9.9.9+local.exe", "x" * 200, "9.TAR.GZ", ".whl", "SHA256SUMS", "9.tmp",
    "9.bak", "9-win_amd64.zip", "9-linux_aarch64.zip", "9-py3-none-win32.whl",
    "9-py3-none-linux_aarch64.whl", "9+a b\u00e9.whl", "\u00e9.tar.gz", "x" * 200 + ".tar.gz")))


def other_version(names: Iterable[str], version: str = "0.1.8.2") -> list[str]:
    """The reasons of the version rule: one for each wheel and sdist among these files that are not of `version`."""
    return [f"{n} does not carry the pyproject.toml version {version}" for n in sorted(names)
            if n.endswith((".whl", ".tar.gz"))]


def test_every_file_that_the_workflow_fetches_is_offered(tmp_path: Path) -> None:
    """The beginning of the name decides, whatever follows it, and nothing about the file itself."""
    names = {*ODD_NAMES}
    for name in (*names, "SHA256SUMS", "custodiet-scientiam-9.zip", "Custodiet_scientiam-9.zip",
                 "x-custodiet_scientiam-9.zip"):
        (tmp_path / name).write_bytes(b"")                  # an empty file is a file
    (tmp_path / "custodiet_scientiam-link.zip").symlink_to("SHA256SUMS")
    (tmp_path / "custodiet_scientiam-folder.whl").mkdir()
    empty = hashlib.sha256(b"").hexdigest()
    assert rg.offered_hashes(tmp_path) == dict.fromkeys({*names, "custodiet_scientiam-link.zip"}, empty)


@needs_ssh
@EACH_RELEASE
def test_no_file_is_passed_over_because_of_its_name(w: World, run: dict[str, Any]) -> None:
    """All odd names at once, each with its reason: in the folder only, in both with other bytes, in the list only."""
    names, recorded = sorted(ODD_NAMES), rg.dist_hashes(w.dists)
    neither = [f"{n} is recorded in the receipt but is neither a wheel nor an sdist"
               for n in names if not n.endswith((".whl", ".tar.gz"))]
    w.write(**run)
    for n in names:
        (w.dists / n).write_bytes(b"x")
    assert w.problems() == [*(f"{n} is offered for upload but the receipt does not record it" for n in names),
                            *other_version(names)]
    w.write(**run, release_artifacts={**recorded, **dict.fromkeys(names, "0" * 64)})
    found = hashlib.sha256(b"x").hexdigest()[:12]
    assert w.problems() == [*neither, *(f"{n} hashes to {found}, the receipt recorded 000000000000" for n in names),
                            *other_version(names)]
    for n in names:
        (w.dists / n).unlink()
    assert w.problems() == [*neither, *(f"{n} is recorded in the receipt but not offered for upload" for n in names),
                            *other_version(names)]


@needs_ssh
@EACH_RELEASE
def test_files_to_upload_are_exactly_the_recorded_ones(w: World, run: dict[str, Any]) -> None:
    """A real release has four files. Each lies there under a name that is nearly its own, then has other bytes, then is
    missing; then a file lies there that the receipt does not record, whatever its ending; in the end the folder is
    gone."""
    for tags in ("cp313-cp313-manylinux_2_28_aarch64", "cp313-cp313-win_amd64"):
        (w.dists / f"custodiet_scientiam-0.1.8.2-{tags}.whl").write_bytes(tags.encode())
    w.write(**run)
    assert w.problems() == [] and len(rg.dist_files(w.dists)) == 4
    for p in rg.dist_files(w.dists):
        for old, new in (("-0", "-V0"), ("-0.1.8.2", "-0.1.8.2.1"), ("m-", "m-X"), (".", ". ")):
            other = p.rename(p.with_name(p.name.replace(old, new, 1)))
            assert w.problems() == [f"{other.name} is offered for upload but the receipt does not record it",
                                    f"{p.name} is recorded in the receipt but not offered for upload",
                                    *other_version([other.name])]
            other.rename(p)
        data = p.read_bytes()
        p.write_bytes(data + b" ")
        assert [x.split(" to ")[0] for x in w.problems()] == [f"{p.name} hashes"]
        p.unlink()
        assert w.problems() == [f"{p.name} is recorded in the receipt but not offered for upload"]
        p.write_bytes(data)
    for name in UNRECORDED:
        for data in (b"not signed", b""):
            (w.dists / name).write_bytes(data)
            assert w.problems() == [f"{name} is offered for upload but the receipt does not record it",
                                    *other_version([name])]
        (w.dists / name).unlink()
    assert w.problems() == []
    w.dists.rename(w.dists.with_name("gone"))
    probs = w.problems()
    assert len(probs) == 4 and all(x.endswith("is recorded in the receipt but not offered for upload") for x in probs)


@needs_ssh
@EACH_RELEASE
def test_recorded_file_that_is_neither_a_wheel_nor_an_sdist_is_refused(w: World, run: dict[str, Any]) -> None:
    """The runner records wheels and sdists only. A signed list that names another file does not let it out."""
    extra, recorded = w.dists / "custodiet_scientiam-0.1.8.2.zip", rg.dist_hashes(w.dists)
    extra.write_bytes(b"archive")
    assert rg.receipt_fields(w.root, TARGET, w.dists)["release_artifacts"] == recorded
    archive = hashlib.sha256(b"archive").hexdigest()
    w.write(**run, release_artifacts={**recorded, extra.name: archive})
    assert w.problems() == [f"{extra.name} is recorded in the receipt but is neither a wheel nor an sdist"]


@needs_ssh
def test_file_that_the_workflow_does_not_fetch_does_not_stop_a_release(w: World) -> None:
    """A release run may be given a folder that holds such files. The runner records the wheels and sdists alone, the
    receipt passes as it is, and the check says what it looked at."""
    recorded = {p.name for p in w.dists.iterdir()}
    for name in ("SHA256SUMS", ".gitignore", "wheel-x86_64.zip", "custodiet-scientiam-0.1.8.2.zip"):
        (w.dists / name).write_bytes(b"not for upload")
    (w.dists / "custodiet_scientiam-unpacked.whl").mkdir()
    w.write()
    assert set(json.loads(w.receipt.read_bytes())["release_artifacts"]) == recorded
    assert w.problems() == []
    r = w.cli()
    assert (r.returncode, r.stdout) == (0, f"GO: signed RELEASE decision for {w.commit[:12]} covers every wheel, "
                                           f"sdist and custodiet_scientiam-* file in {w.dists}\n")


OURS = "custodiet_scientiam"
# what a loose comparison takes for 0.1.8.2, and the two other versions that stand in PYPROJECT
OTHER_VERSIONS = ("0.1.8.3", "0.1.8", "0.1.8.2.1", "0.1.8.2rc1", "0.1.8.20", "0.1.8.2+a", "0_1_8_2", "0182", "1.8.2",
                  "10.1.8.2", "v0.1.8.2", "0.1.8.2 ", " 0.1.8.2", "0.2.8.2", "9.9.9", "9.9.8")


@needs_ssh
@EACH_RELEASE
def test_files_of_another_version_are_refused(w: World, run: dict[str, Any]) -> None:
    """The release run was given the files of another version. The runner signs what it is given, and the folder holds
    exactly the files of the signed list: only their names show that they are not the files of this release."""
    for other in OTHER_VERSIONS:
        names = w.build((OURS, other))
        w.write(**run)
        assert [*json.loads(w.receipt.read_bytes())["release_artifacts"]] == names
        assert w.problems() == other_version(names), other
    w.build((OURS, "0.1.8.2"))
    w.write(**run)
    assert w.problems() == []


@needs_ssh
@EACH_RELEASE
def test_one_file_of_another_version_among_the_right_ones_is_refused(w: World, run: dict[str, Any]) -> None:
    """A folder in which the files of two versions lie; then the wheel alone, then the sdist alone is of another one."""
    names = w.build((OURS, "0.1.8.2"), (OURS, "0.1.8.3"))
    w.write(**run)
    assert w.problems() == other_version(n for n in names if "0.1.8.3" in n)
    for end in (".whl", ".tar.gz"):
        for keep_the_right_one in (True, False):
            w.build((OURS, "0.1.8.2"))
            right = next(p for p in w.dists.iterdir() if p.name.endswith(end))
            wrong = right.with_name(right.name.replace("0.1.8.2", "0.1.8.3"))
            if keep_the_right_one:
                wrong.write_bytes(b"older")
            else:
                right.rename(wrong)
            w.write(**run)
            assert w.problems() == other_version([wrong.name])


@needs_ssh
@EACH_RELEASE
def test_files_of_another_package_are_refused(w: World, run: dict[str, Any]) -> None:
    """Each carries the right version. Alone in the folder, then beside the right files."""
    for package in ("other", "Custodiet_scientiam", "CUSTODIET_SCIENTIAM", "xcustodiet_scientiam", f"{OURS}_x",
                    "custodiet_scientia", "custodiet.scientiam", "custodietscientiam", "scientiam", "custodiet", ""):
        for files in ([(package, "0.1.8.2")], [(OURS, "0.1.8.2"), (package, "0.1.8.2")]):
            names = w.build(*files)
            w.write(**run)
            assert w.problems() == [f"{n} does not carry the pyproject.toml version 0.1.8.2 of custodiet_scientiam"
                                    for n in names if not n.startswith(f"{OURS}-")], package
    names = w.build(("custodiet-scientiam", "0.1.8.2"))       # the first hyphen ends the package name
    w.write(**run)
    assert w.problems() == other_version(names)


@needs_ssh
def test_a_version_with_a_suffix_is_another_version(w: World) -> None:
    """0.1.9, its repair 0.1.9.1 and its candidate 0.1.9rc1: the files of each go out as that version alone."""
    versions = ("0.1.9", "0.1.9.1", "0.1.9rc1", "0.1.9RC1")
    for version in versions:
        w.commit_pyproject(f'[project]\nversion = "{version}"\n')
        for other in versions:
            names = w.build((OURS, other))
            w.write()
            assert w.problems() == ([] if other == version else other_version(names, version)), (version, other)
        names = w.build(*((OURS, v) for v in versions))
        w.write()
        right = {f"{OURS}-{version}-cp313-cp313-win_amd64.whl", f"{OURS}-{version}.tar.gz"}
        assert w.problems() == other_version({*names} - right, version)


@needs_ssh
@EACH_RELEASE
def test_commit_without_a_version_is_refused(w: World, run: dict[str, Any]) -> None:
    """No version line, or no pyproject.toml. All else is in order, and the reason says what is missing."""
    for text in ("", "[project]\n", '[project]\nmin_version = "0.1.8.2"\n', '[tool.x]\n  version = "0.1.8.2"\n',
                 '[project]\nversion = ""\n', '[project]\ndynamic = ["version"]\n', None):
        w.commit_pyproject(text)
        w.write(**run)
        why = f"no version can be read from pyproject.toml at the tag's commit {w.commit[:12]}"
        assert w.problems() == [why], text
        # the file in the checkout does not count, only the one of the commit
        (w.root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
        assert w.problems() == [why], text
        w.write(**run, release_artifacts=ABSENT, commit_clean=True)
        assert w.problems() == [why, "receipt records no release artifacts (wheel and sdist sha256)"], text
        w.write(**run, commit_clean=True, sign_it=False)       # what else is wrong does not hide it
        assert w.problems() == [*(f"{n}: signature missing: {n}.json.sig" for n in ("receipt", "report")), why], text


@needs_ssh
def test_version_is_the_one_of_the_tags_commit(w: World) -> None:
    """Not the one that lies in the checkout, and not the one of the commit that is checked out."""
    tag = w.commit
    (w.root / "pyproject.toml").write_text('[project]\nversion = "0.1.8.3"\n', encoding="utf-8")
    assert w.problems() == []
    w.commit_pyproject('[project]\nversion = "0.1.8.3"\n')
    assert w.problems(commit=tag) == []
    w.write()
    assert w.problems() == other_version((p.name for p in w.dists.iterdir()), "0.1.8.3")


ME = ("-c", "user.email=t@t", "-c", "user.name=t")


@needs_ssh
def test_a_version_that_counts_as_nearly_the_same_is_another_version(w: World) -> None:
    """A repair release, a development build, and the spellings that a comparison of numbers takes for 0.1.8.2."""
    for other in ("0.1.8.2.post1", "0.1.8.2.dev1", "0.1.8.2.0", "0.1.08.2", "00.1.8.2"):
        names = w.build((OURS, other))
        w.write()
        assert w.problems() == other_version(names), other


@needs_ssh
def test_version_rule_holds_where_the_runs_commit_is_not_the_tags(w: World) -> None:
    """The way of a real release. The run is in custodes/ of the source repository, whose top folder may have a pyproject.toml of another version;
    the tag is on the mirror's commit, which has the same tree and another id."""
    mirror, source = w.root, w.root.parent / "source"
    shutil.copytree(mirror, source / "custodes", ignore=shutil.ignore_patterns(".git"))
    (source / "pyproject.toml").write_text('[project]\nversion = "0.1.8.3"\n', encoding="utf-8")
    git(source, "init", "-q")
    git(source, "add", "-A")
    git(source, *ME, "commit", "-q", "-m", "source")
    run = git(source, "rev-parse", "HEAD")
    for version in ("0.1.8.2", "0.1.8.3"):
        names = w.build((OURS, version))
        w.root = source / "custodes"
        w.write()
        want = [] if version == "0.1.8.2" else other_version(names)
        assert w.problems(commit=run) == want       # as tools/release_attach.py asks
        w.root = mirror
        assert w.problems() == want                 # as pypi.yml asks


@needs_ssh
def test_version_comes_from_the_first_version_line_of_pyproject_alone(w: World) -> None:
    """The first one, as in the first job of pypi.yml; and the version of the Rust program does not stand in for a missing one."""
    w.commit_pyproject('[project]\nversion = "0.1.8.2"\n[tool.other]\nversion = "0.1.8.3"\n')
    for version in ("0.1.8.2", "0.1.8.3"):
        names = w.build((OURS, version))
        w.write()
        assert w.problems() == ([] if version == "0.1.8.2" else other_version(names))
    (w.root / "rust").mkdir()
    (w.root / "rust/Cargo.toml").write_text('[package]\nversion = "0.1.8.2"\n', encoding="utf-8")
    w.commit_pyproject("[project]\n")
    w.build((OURS, "0.1.8.2"))
    w.write()
    assert w.problems() == [f"no version can be read from pyproject.toml at the tag's commit {w.commit[:12]}"]


@needs_ssh
def test_receipt_signed_by_the_battery_key_is_refused(w: World) -> None:
    w.write(key=w.battery_key, signer="battery@test")
    assert any("not release@author" in p for p in w.problems())


@needs_ssh
@EACH_RELEASE
def test_signature_and_signer_field_must_both_be_the_release_key(w: World, run: dict[str, Any]) -> None:
    w.write(**run, key=w.battery_key)
    assert w.problems() == ["receipt: signed by battery@test, not release@author"]
    w.write(**run, signer="battery@test")
    assert w.problems() == ["receipt names signer 'battery@test', not release@author"]


@needs_ssh
@pytest.mark.parametrize("name", [
    "release@author.example", "release@autho", "release", "author", "old.release@author", "RELEASE@author",
    "release.author", "release@authos", "selease@author", "release-author"])
def test_a_key_whose_name_only_resembles_the_release_key_is_refused(w: World, tmp_path: Path, name: str) -> None:
    key, pub = keygen(tmp_path, "lookalike")
    signers = w.root / "keys" / "allowed_signers"
    line = f'{name} namespaces="custodes.receipt/1,custodes.runreport/1" {plain(pub)}\n'
    signers.write_text(signers.read_text(encoding="utf-8") + line, encoding="utf-8")
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-a", "-m", "one more key")
    w.commit = git(w.root, "rev-parse", "HEAD")
    w.write()
    assert w.problems() == []
    w.write(key=key)
    assert w.problems() == [f"receipt: signed by {name}, not release@author"]


@needs_ssh
@EACH_RELEASE
def test_report_needs_a_signature_of_its_own(w: World, tmp_path: Path, run: dict[str, Any]) -> None:
    """The receipt is in order and binds these bytes of report.json. The report's signature is checked all the same."""
    w.write(**run)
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
    "a key twice, equal for Python": (lambda b: b.replace(b"{", b'{"x":0,"x":false,', 1), "has the key 'x' twice"),
    "empty": (lambda b: b"", "is not JSON: "),
    "cut off": (lambda b: b.rstrip()[:-1], "is not JSON: "),
    "NaN": (lambda b: b.replace(b"{", b'{"x":NaN,', 1), "is not JSON: NaN "),
    "Infinity": (lambda b: b.replace(b"{", b'{"x":Infinity,', 1), "is not JSON: Infinity "),
    "-Infinity": (lambda b: b.replace(b"{", b'{"x":-Infinity,', 1), "is not JSON: -Infinity "),
    "a byte order mark": (lambda b: b"\xef\xbb\xbf" + b, "is not JSON: "),
    "a second object behind it": (lambda b: b + b'{"exit_code":1}', "is not JSON: "),
    "a word behind it": (lambda b: b + b"REFUSE", "is not JSON: "),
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
    """A good pair in which one file is changed and signed again: refused by name, without a traceback."""
    p: Path = getattr(w, name)
    edit, why = UNREADABLE[change]
    for run in RELEASES:
        w.write(**run)
        w.put(p, edit(p.read_bytes()))
        probs = w.problems()
        assert len(probs) == 1 and probs[0].startswith(f"{p.name} {why}"), (run, probs)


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
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.release_key))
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
    ra = attach_module()
    (w.dists / "SHA256SUMS").write_bytes(b"not for upload")
    probs, cmd = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
    assert probs == [], probs
    assert cmd[:4] == ["gh", "release", "create", "v0.1.8.2"] and cmd[cmd.index("--target") + 1] == w.commit
    assert {*cmd[cmd.index("--notes") + 2:]} == {        # the decision and the recorded files, and nothing else
        *(str(w.rel / n) for n in ("receipt.json", "receipt.json.sig", "report.json", "report.json.sig")),
        *(str(w.dists / n) for n in json.loads(w.receipt.read_bytes())["release_artifacts"])}
    tamper(w)
    probs, _ = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
    assert probs, "a tampered receipt must stop the attach step"
    for data, why in ((b"[]", "is not a JSON object"), (nested(100_000)(b'{"a":1}'), "is nested too deeply"),
                      (b'{"commit":"a","commit":"b"}', "has the key 'commit' twice")):
        w.put(w.receipt, data)
        probs, cmd = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
        assert len(probs) == 1 and probs[0].startswith(f"receipt unreadable: receipt.json {why}") and cmd == [], probs


@needs_ssh
def test_release_attach_refuses_another_checkout_and_a_target_that_is_no_commit(w: World) -> None:
    ra = attach_module()
    assert ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)[0] == []
    for target in ("main", "", w.commit[:12], w.commit[:-1], w.commit + "0", f"{w.commit} ", f"v{w.commit}", "g" * 40):
        assert ra.plan(w.root, w.rel, w.dists, ra.MIRROR, target)[0] == [
            f"--target {target!r} is not a full commit id of the mirror"]
    for commit in (w.commit[:12], w.commit.upper(), "HEAD"):        # git finds the commit, only the comparison refuses
        w.write(commit=commit)
        probs, _ = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
        assert len(probs) == 1 and probs[0].startswith("this checkout is at "), (commit, probs)
    for other in (ABSENT, *nearly(w.commit)):
        w.write(commit=other)
        probs, _ = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
        assert any(p.startswith("this checkout is at ") for p in probs), (other, probs)
    w.write()
    git(w.root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "later")
    probs, _ = ra.plan(w.root, w.rel, w.dists, ra.MIRROR, w.commit)
    assert len(probs) == 1 and probs[0].startswith("this checkout is at "), probs


@needs_ssh
def test_release_attach_calls_gh_for_a_good_pair_only(w: World, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """The command line of tools/release_attach.py. Each call of `gh` is caught here: no release can be created."""
    ra = attach_module()
    real: Any = subprocess.run
    calls: list[list[str]] = []

    def run(cmd: list[str], **kw: Any) -> Any:
        if cmd[0] != "gh":
            return real(cmd, **kw)
        calls.append(cmd)
        return subprocess.CompletedProcess[str](cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(ra, "ROOT", w.root)
    args = ["--report-dir", str(w.rel), "--dists", str(w.dists), "--target", w.commit]
    assert ra.main([*args, "--dry-run"]) == 0 and calls == []
    assert ra.main(args) == 0 and [c[:4] for c in calls] == [["gh", "release", "create", "v0.1.8.2"]]
    calls.clear()
    capsys.readouterr()
    (w.dists / "custodiet_scientiam-9.9.9.zip").write_bytes(b"not signed")
    assert ra.main(args) == 2 and calls == []
    said = capsys.readouterr()
    assert (said.out, said.err) == ("", "REFUSE custodiet_scientiam-9.9.9.zip is offered for upload but the receipt "
                                        "does not record it\n")


@pytest.mark.parametrize("given", ["--receipt", "--report"])
def test_one_of_the_two_files_alone_is_a_usage_error(given: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        rg.main(["verify", given, "x.json", "--commit", "0" * 40, "--dists", "."])
    assert e.value.code == 2 and "verify needs --receipt and --report" in capsys.readouterr().err
