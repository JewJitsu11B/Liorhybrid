"""The publish gate (Phase 0 item 0.5, audit F1): python/custodes_cert/releasegate.py and the pypi.yml job that
runs it. A signed fixture receipt for the tag's commit, with decision RELEASE, the policy inputs of that commit and
the sha256 of the files to upload, passes; each of these is refused: no receipt, unsigned, wrong commit, decision
REFUSE, policy inputs of another commit, an artifact whose bytes differ, an artifact the receipt does not record,
a receipt signed by a key other than the release key, and a receipt tampered with after signing. Sabotage: with
the signature check removed, the tampered receipt would pass.

Throwaway keys made in tmp_path; never a real key."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import receipt, releasegate as rg, runner, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TARGET = "targets/t.toml"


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
        self.report.write_text(json.dumps({"schema": runner.REPORT_SCHEMA, "release": True, **(mode or {})}) + "\n",
                               encoding="utf-8")
        rec: dict[str, object] = {
            "schema": receipt.RECEIPT_SCHEMA, "release": True, "exit_code": 0 if decision == "RELEASE" else 1,
            "report_sha256": hashlib.sha256(self.report.read_bytes()).hexdigest(), "target": TARGET,
            "policy": {"decision": decision, "detail": "fixture"}, "signer": signer,
            **rg.receipt_fields(self.root, TARGET, self.dists)}
        rec.update(override)
        self.receipt.write_bytes(canonical(rec).encode())
        for p in (self.receipt, self.report):
            sign.sig_path(p).unlink(missing_ok=True)
        if sign_it:
            k = key or self.release_key
            sign.sign(self.receipt, k, "receipt")
            sign.sign(self.report, k, "runreport")

    def problems(self, commit: str | None = None) -> list[str]:
        return rg.problems(self.receipt, self.report, self.root, commit or self.commit, self.dists)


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
@pytest.mark.parametrize("code", [1, 2, 3, 4, 6, -9, None, False, "0", "5"])
def test_every_other_exit_code_is_refused_in_a_warm_run_too(w: World, code: object) -> None:
    w.write(mode={"cold": False}, exit_code=code)
    assert any("release run exit code is" in p for p in w.problems())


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
def test_receipt_signed_by_the_battery_key_is_refused(w: World) -> None:
    w.write(key=w.battery_key, signer="battery@test")
    assert any("not release@author" in p for p in w.problems())


def tamper(w: World) -> None:
    """Sign a REFUSE decision, then edit the signed bytes to RELEASE (exit code 0)."""
    w.write(decision="REFUSE")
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
