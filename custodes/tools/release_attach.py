"""Create the GitHub release for a signed release run, with its decision and its dists attached (Phase 0 item 0.5).

The release procedure's attach step. It checks the run's receipt and report against the dists exactly as the
publish workflow will (custodes_cert.releasegate, against this checkout's keys/allowed_signers at the receipt's
commit), and only then creates the release v<version> at that commit with these assets:

    receipt.json, receipt.json.sig, report.json, report.json.sig   the signed RELEASE decision
    custodiet_scientiam-*.whl, custodiet_scientiam-*.tar.gz        the files the receipt binds by sha256

`gh release create` with assets uploads them before the release is published, so the `release: published` event
that starts pypi.yml finds them. pypi.yml verifies again and uploads only these files.

Usage (from the checkout at the release commit, with gh authenticated for the mirror):
    python tools/release_attach.py --report-dir <battery report folder> --dists <folder> --target <mirror sha>
                                   [--repo OWNER/NAME] [--dry-run]
--dry-run checks and prints the gh command without running it. Nothing else here touches the network.

Owner sign-off mode (owner ruling R032, order of 19 December 2026): the owner's approval on the `pypi` environment is
the authorization, and no battery decision is attached. The manifest owner-signoff.json is built from --dists and the
tree of this checkout's HEAD (the release commit), checked with releasegate's owner-sign-off verify, and attached with
the dists; no receipt files. The decision type of such a release is OWNER-SIGNED, never PASS.
    python tools/release_attach.py --owner-signoff --dists <folder> --target <mirror sha>
                                   [--manifest-out FILE] [--repo OWNER/NAME] [--dry-run]
The manifest is written next to the dists folder (not inside it) unless --manifest-out names a file."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import releasegate  # noqa: E402

MIRROR = "JewJitsu11B/custodiet-scientiam"
# pypi.yml compares the step decisions of each wheel's program on its own platform before it hands the wheel on; a build
# from the sdist is compared by nobody, and the release says so
NOT_COMPARED = "Built from source, macOS included: step decisions not compared on this platform."
DECISION_FILES = ("receipt.json", "receipt.json.sig", "report.json", "report.json.sig")


def version(root: Path) -> str:
    m = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    if m is None:
        raise SystemExit("no version in pyproject.toml")
    return m.group(1)


def plan(root: Path, report_dir: Path, dists: Path, repo: str, target: str) -> tuple[list[str], list[str]]:
    """(problems, gh command). The command is only meaningful when there are no problems. `target` is the mirror
    commit to tag (the `git subtree split` commit of the receipt's source commit); pypi.yml checks that its tree is
    the receipt's commit_tree, so a wrong target is refused there."""
    rp, jp = report_dir / "receipt.json", report_dir / "report.json"
    try:
        commit = str(releasegate.read_object(rp).get("commit", ""))
    except (OSError, ValueError) as e:
        return [f"receipt unreadable: {e}"], []
    probs = releasegate.problems(rp, jp, root, commit, dists)
    head, _, _ = releasegate.git_commit(root)
    if head != commit:
        probs.append(f"this checkout is at {head[:12]}, the receipt's commit is {commit[:12]}: check out the "
                     "release commit first (the policy inputs and keys are read from it)")
    if not re.fullmatch(r"[0-9a-f]{40}", target):
        probs.append(f"--target {target!r} is not a full commit id of the mirror")
    tag = f"v{version(root)}"
    files = [str(report_dir / n) for n in DECISION_FILES] + [str(p) for p in releasegate.dist_files(dists)]
    cmd = ["gh", "release", "create", tag, "--repo", repo, "--target", target, "--title", tag,
           "--notes", f"Custodiet Scientiam {tag}. Signed release decision and dists attached; PyPI publishes "
                      f"only files the signed receipt binds. {NOT_COMPARED}", *files]
    return probs, cmd


def plan_owner_signoff(root: Path, dists: Path, repo: str, target: str, manifest: Path) -> tuple[list[str], list[str]]:
    """(problems, gh command) for an owner-sign-off release. Writes `manifest` (the only file written), built from the
    dists and the tree of the checkout's HEAD, then checks it with the same verifier pypi.yml runs."""
    try:
        head, tree, _ = releasegate.git_commit(root)
    except ValueError as e:
        return [f"no release commit: {e}"], []
    manifest.write_bytes((json.dumps(releasegate.owner_signoff_manifest(version(root), tree, dists), sort_keys=True,
                                     indent=2) + "\n").encode())
    probs = releasegate.owner_signoff_problems(root, head, dists, manifest)
    if not re.fullmatch(r"[0-9a-f]{40}", target):
        probs.append(f"--target {target!r} is not a full commit id of the mirror")
    tag = f"v{version(root)}"
    files = [str(manifest)] + [str(p) for p in releasegate.dist_files(dists)]
    cmd = ["gh", "release", "create", tag, "--repo", repo, "--target", target, "--title", tag,
           "--notes", f"Custodiet Scientiam {tag}. Decision type {releasegate.OWNER_SIGNED}, not PASS: no battery "
                      "decision; the owner's approval on the pypi environment authorizes the publish. Manifest and "
                      f"dists attached. {NOT_COMPARED}", *files]
    return probs, cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--report-dir", help="the battery report folder (not used with --owner-signoff)")
    ap.add_argument("--owner-signoff", action="store_true",
                    help="owner sign-off mode (R032): attach owner-signoff.json and the dists, no receipt files")
    ap.add_argument("--manifest-out", help="where to write owner-signoff.json (default: next to the dists folder)")
    ap.add_argument("--dists", required=True)
    ap.add_argument("--repo", default=MIRROR)
    ap.add_argument("--target", required=True, help="the mirror commit to tag (full sha): the subtree split of the "
                                                    "receipt's commit")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.owner_signoff:
        dists = Path(a.dists).resolve()
        out = Path(a.manifest_out).resolve() if a.manifest_out else dists.parent / releasegate.OWNER_SIGNOFF_FILE
        probs, cmd = plan_owner_signoff(ROOT, dists, a.repo, a.target, out)
    elif a.report_dir:
        probs, cmd = plan(ROOT, Path(a.report_dir).resolve(), Path(a.dists).resolve(), a.repo, a.target)
    else:
        ap.error("--report-dir is required unless --owner-signoff is given")
    for p in probs:
        print(f"REFUSE {p}", file=sys.stderr)
    if probs:
        return 2
    print(" ".join(cmd))
    if a.dry_run:
        return 0
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
