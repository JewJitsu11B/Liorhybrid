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
--dry-run checks and prints the gh command without running it. Nothing else here touches the network."""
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
        commit = str(json.loads(rp.read_bytes()).get("commit", ""))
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
                      "only files the signed receipt binds.", *files]
    return probs, cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--dists", required=True)
    ap.add_argument("--repo", default=MIRROR)
    ap.add_argument("--target", required=True, help="the mirror commit to tag (full sha): the subtree split of the "
                                                    "receipt's commit")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    probs, cmd = plan(ROOT, Path(a.report_dir).resolve(), Path(a.dists).resolve(), a.repo, a.target)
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
