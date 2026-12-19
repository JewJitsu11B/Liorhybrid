"""The publish gate: nothing reaches the package index without a signed RELEASE decision for the exact commit and
the exact files (Phase 0 item 0.5, audit finding F1; owner's qualifications of 19 December 2026).

A valid signature on a failed battery is still a valid signature, so the gate checks what the receipt binds, not
only that it is signed:

1. the signatures: receipt.json under custodes.receipt/1 by the release principal, report.json under
   custodes.runreport/1, both against the checkout's keys/allowed_signers (and keys/revoked), as sign.verify does;
   the receipt's `report_sha256` equals the report's bytes;
2. the commit: the receipt's `commit_tree` (the git tree of the checkout folder at the run's commit) equals the
   tree of the tag's commit, and the run's tracked files were clean at that commit. The tree, not the commit id,
   because the release battery runs in a Liorhybrid worktree and the tag is on the mirror's `git subtree split`
   commit, whose root tree is byte-identical to custodes/ at the source commit but whose commit id differs. A tree
   id is a hash of the exact content, so this binds the same thing. `commit` (the run's own commit id) is kept for
   the record;
3. the policy: the receipt's `policy_inputs` digest equals the digest of the same files at the tag's commit
   (steps.toml, gates/gates.toml, the target file, lean/lean-toolchain and lean/Custodes/Policy/**/*.lean);
4. the decision: a release run, exit code 0, policy decision RELEASE;
5. the artifacts: `release_artifacts` names at least one wheel and one sdist, and the files offered for upload are
   exactly those, each with the recorded sha256. Build once, publish the same files: never a rebuild.

The release receipt gains `commit`, `commit_clean`, `policy_inputs` and `release_artifacts` (receipt_fields, called
by the runner for a release run; `--dists DIR` names the built wheels and sdist). Standard library plus sign.py, so
the publish workflow runs it with PYTHONPATH=python and no private key.

CLI: python -m custodes_cert.releasegate verify --receipt R --report J --root ROOT --commit SHA --dists DIR
Exit 0 = publish may proceed; 2 = refused (reasons on stderr)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from . import sign

RELEASE_PRINCIPAL = "release@author"    # = runner.RELEASE_PRINCIPAL (tests/test_release_publish_gate.py checks)
R_PUBLISH = "publish refused"
POLICY_FILES = ("steps.toml", "gates/gates.toml", "lean/lean-toolchain")
POLICY_GLOB = ("lean/Custodes/Policy", "**/*.lean")
DIST_SUFFIXES = (".whl", ".tar.gz")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def policy_inputs(root: Path, target: str | None) -> dict[str, Any]:
    """The release policy's inputs by content: {"files": {rel: sha256 or None}, "sha256": digest of that table}."""
    rels = list(POLICY_FILES) + ([target] if target else [])
    base = root / POLICY_GLOB[0]
    if base.is_dir():
        rels += sorted(p.relative_to(root).as_posix() for p in base.glob(POLICY_GLOB[1]) if p.is_file())
    files = {r: (_sha(root / r) if (root / r).is_file() else None) for r in sorted(set(rels))}
    doc = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"files": files, "sha256": hashlib.sha256(doc).hexdigest()}


def dist_files(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.name.endswith(DIST_SUFFIXES))


def dist_hashes(d: Path) -> dict[str, str]:
    return {p.name: _sha(p) for p in dist_files(d)}


def _git(root: Path, *a: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise ValueError(f"git {' '.join(a)} failed at {root}: {(r.stderr or r.stdout).strip()[-200:]}")
    return r.stdout.strip()


def tree_of(root: Path, rev: str) -> str:
    """The git tree id of the folder `root` at commit `rev` (the whole tree when root is the repository's top)."""
    return _git(root, "rev-parse", f"{rev}:./")


def git_commit(root: Path) -> tuple[str, str, bool]:
    """HEAD of the checkout, the tree of the checkout folder at HEAD, and whether its tracked files are unmodified."""
    head = _git(root, "rev-parse", "HEAD")
    return head, tree_of(root, head), _git(root, "status", "--porcelain", "--untracked-files=no", "--", ".") == ""


def receipt_fields(root: Path, target: str | None, dists: Path | None) -> dict[str, Any]:
    """What a release receipt adds: the commit, the policy inputs and the artifacts (absent without --dists)."""
    try:
        commit, tree, clean = git_commit(root)
    except ValueError:       # no git commit: recorded as such; the publish gate refuses this receipt
        commit, tree, clean = None, None, False
    out: dict[str, Any] = {"commit": commit, "commit_tree": tree, "commit_clean": clean,
                           "policy_inputs": policy_inputs(root, target)}
    if dists is not None:
        out["release_artifacts"] = dist_hashes(dists)
    return out


def signature_problems(receipt: Path, report: Path, root: Path) -> list[str]:
    """The signature checks (1): both files signed in their namespace; the receipt by the release principal."""
    out: list[str] = []
    v = sign.verify(receipt, root, "receipt")
    if not v.ok:
        out.append(f"receipt: {v.reason}")
    elif v.principal != RELEASE_PRINCIPAL:
        out.append(f"receipt: signed by {v.principal}, not {RELEASE_PRINCIPAL}")
    r = sign.verify(report, root, "runreport")
    if not r.ok:
        out.append(f"report: {r.reason}")
    return out


def problems(receipt: Path, report: Path, root: Path, commit: str, dists: Path) -> list[str]:
    """Why the files in `dists` may not be published as the release of `commit` (empty: they may)."""
    for p in (receipt, report):
        if not p.is_file():
            return [f"no {p.name}: no signed release decision, no publish"]
    out = signature_problems(receipt, report, root)
    try:
        rec: object = json.loads(receipt.read_bytes())
    except ValueError as e:
        return out + [f"receipt unreadable: {e}"]
    if not isinstance(rec, dict):
        return out + ["receipt is not a JSON object"]
    r: dict[str, Any] = rec   # pyright: ignore[reportUnknownVariableType]
    if r.get("report_sha256") != _sha(report):
        out.append("receipt does not bind this report.json (report_sha256 differs)")
    if r.get("signer") != RELEASE_PRINCIPAL:
        out.append(f"receipt names signer {r.get('signer')!r}, not {RELEASE_PRINCIPAL}")
    # (2) the commit
    try:
        want_tree = tree_of(root, commit)
    except ValueError as e:
        want_tree = ""
        out.append(f"the tag's commit {commit[:12]} is not in this checkout ({e})")
    if want_tree and r.get("commit_tree") != want_tree:
        out.append(f"receipt commit {str(r.get('commit'))[:12]} (tree {str(r.get('commit_tree'))[:12]}) is not the "
                   f"tag's commit {commit[:12]} (tree {want_tree[:12]})")
    if r.get("commit_clean") is not True:
        out.append("the release run's tracked files differed from its commit (commit_clean is not true)")
    # (3) the policy
    pol_in = r.get("policy_inputs")
    want: Any = cast("dict[str, Any]", pol_in).get("sha256") if isinstance(pol_in, dict) else None
    tgt = r.get("target")
    got = policy_inputs(root, tgt if isinstance(tgt, str) else None)["sha256"]
    if want != got:
        out.append(f"receipt policy inputs {str(want)[:12]} differ from the tag's ({got[:12]})")
    # (4) the decision
    pol = r.get("policy")
    decision: Any = cast("dict[str, Any]", pol).get("decision") if isinstance(pol, dict) else None
    if r.get("release") is not True:
        out.append("receipt is not of a release run")
    if r.get("exit_code") != 0:
        out.append(f"release run exit code is {r.get('exit_code')!r}, not 0")
    if decision != "RELEASE":
        out.append(f"policy decision is {decision!r}, not RELEASE")
    # (5) the artifacts
    arts = r.get("release_artifacts")
    if not isinstance(arts, dict) or not arts:
        out.append("receipt records no release artifacts (wheel and sdist sha256)")
        return out
    names: dict[str, Any] = arts   # pyright: ignore[reportUnknownVariableType]
    if not any(n.endswith(".whl") for n in names) or not any(n.endswith(".tar.gz") for n in names):
        out.append("receipt must record at least one wheel and one sdist")
    have = dist_hashes(dists) if dists.is_dir() else {}
    for n in sorted(set(have) - set(names)):
        out.append(f"{n} is offered for upload but the receipt does not record it")
    for n in sorted(set(names) - set(have)):
        out.append(f"{n} is recorded in the receipt but not offered for upload")
    for n in sorted(set(names) & set(have)):
        if have[n] != names[n]:
            out.append(f"{n} hashes to {have[n][:12]}, the receipt recorded {str(names[n])[:12]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.releasegate", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="check a signed release decision against a commit and the files to upload")
    v.add_argument("--receipt", required=True)
    v.add_argument("--report", required=True)
    v.add_argument("--root", default=".", help="the checkout at the tag's commit (keys/allowed_signers)")
    v.add_argument("--commit", required=True, help="the tag's commit (full sha)")
    v.add_argument("--dists", required=True, help="the folder of wheels and sdist to be uploaded")
    a = ap.parse_args(argv)
    errs = problems(Path(a.receipt), Path(a.report), Path(a.root).resolve(), a.commit, Path(a.dists))
    for e in errs:
        print(f"REFUSE {R_PUBLISH}: {e}", file=sys.stderr)
    if not errs:
        print(f"GO: signed RELEASE decision for {a.commit[:12]} covers every file in {a.dists}")
    return 2 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
