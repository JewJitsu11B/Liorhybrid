"""The publish gate: nothing reaches the package index without a signed RELEASE decision for the exact commit and
the exact files (Phase 0 item 0.5, audit finding F1; owner's qualifications of 19 December 2026).

A valid signature on a failed battery is still a valid signature, so the gate checks what the receipt binds, not
only that it is signed:

1. the signatures: receipt.json under custodes.receipt/1 by the release principal, report.json under
   custodes.runreport/1, both against the checkout's keys/allowed_signers (and keys/revoked), as sign.verify does;
   the receipt's `report_sha256` equals the report's bytes; both files are JSON objects that every reader
   understands in the same way (`read_object`). keys/allowed_signers lies in the checkout, so it is believed only as
   the runner believes it: every line in the plain form, and the release key equal to the fingerprint pinned outside
   the checkout (release_pin.problem), which is also the key inside the receipt's signature. A machine without the
   pin, the publish workflow's included, refuses;
2. the commit: the receipt's `commit_tree` (the git tree of the checkout folder at the run's commit) equals the
   tree of the tag's commit, and the run's tracked files were clean at that commit. The tree, not the commit id,
   because the release battery runs in a Liorhybrid worktree and the tag is on the mirror's `git subtree split`
   commit, whose root tree is byte-identical to custodes/ at the source commit but whose commit id differs. A tree
   id is a hash of the exact content, so this binds the same thing. `commit` (the run's own commit id) is kept for
   the record;
3. the policy: the receipt's `policy_inputs` digest equals the digest of the same files at the tag's commit
   (steps.toml, gates/gates.toml, the target file, lean/lean-toolchain and lean/Custodes/Policy/**/*.lean);
4. the decision: a release run, policy decision RELEASE, and exit code 0, or 5 when the signed report says that the
   run was warm and both files list a step as REUSED. Code 5 means that a step took its verdict from a verified
   signed receipt (owner ruling R001), and the proved policy releases such a run (`judge_warm_release_runCode`,
   lean/Custodes/Policy/Gate.lean). The runner writes both files from one result, so they must agree on the exit
   code, on being a release run and on the decision. A record-only step may have failed (A2): that is accepted;
5. the artifacts: `release_artifacts` names at least one wheel and one sdist and nothing else, and the files offered
   for upload are exactly those, each with the recorded sha256. Offered is every file whose name begins with
   custodiet_scientiam-, whatever its ending, because the publish workflow fetches and uploads all of these, and
   every other wheel or sdist in the folder. Build once, publish the same files: never a rebuild. Each wheel
   and each sdist, recorded or offered, carries the package name and exactly the version of pyproject.toml at the
   tag's commit in its file name (`wrong_versions`, the rule of the second mode too): the runner signs whatever
   files it is given, also those of another version. A commit whose pyproject.toml gives no version is refused.

The release receipt gains `commit`, `commit_clean`, `policy_inputs` and `release_artifacts` (receipt_fields, called
by the runner for a release run; `--dists DIR` names the built wheels and sdist). Standard library plus sign.py and
release_pin.py, so the publish workflow runs it with PYTHONPATH=python and no private key.

CLI: python -m custodes_cert.releasegate verify --receipt R --report J --root ROOT --commit SHA --dists DIR
Exit 0 = publish may proceed; 2 = refused (reasons on stderr).

Second mode, owner sign-off (owner ruling R032 and the owner's order of 19 December 2026): the owner's approval on the
`pypi` GitHub environment is the authorization to publish, and no battery decision is required. The release then
carries `owner-signoff.json` (schema custodes.ownersignoff/1, integers and strings only) instead of a receipt. The
mode checks the commit binding and the artifacts only, because the 0.1.8.2 release went out from a stale commit and
that is the failure to keep out: the manifest's `commit_tree` equals the tree of the tag's commit, the manifest's
version is the pyproject.toml version at that commit, and the files offered are exactly the manifest's, each with
the recorded sha256 and the package name and version in its name, at least one wheel and one sdist. It does NOT check
signatures or a battery decision, and it says so: the decision type of this mode is OWNER-SIGNED, never PASS.

CLI: python -m custodes_cert.releasegate verify --owner-signoff --manifest M --root ROOT --commit SHA --dists DIR"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, cast

from . import release_pin, sign

RELEASE_PRINCIPAL = "release@author"    # = runner.RELEASE_PRINCIPAL (tests/test_release_publish_gate.py checks)
R_PUBLISH = "publish refused"
POLICY_FILES = ("steps.toml", "gates/gates.toml", "lean/lean-toolchain")
POLICY_GLOB = ("lean/Custodes/Policy", "**/*.lean")
DIST_SUFFIXES = (".whl", ".tar.gz")
UPLOAD_PREFIX = "custodiet_scientiam-"    # pypi.yml fetches the release files whose names begin so, and uploads them all
UPLOADED = f"wheel, sdist and {UPLOAD_PREFIX}* file"
REUSED_CODE = 5    # runner._exit_code: nothing failed, was waived or skipped, and a verdict was reused
MAX_DEPTH = 64     # objects and lists inside each other in a receipt or a report; the runner's own nest at most 5
OWNER_SIGNOFF_SCHEMA = "custodes.ownersignoff/1"
OWNER_SIGNOFF_TEXT = "owner approval on the pypi environment"
OWNER_SIGNOFF_FILE = "owner-signoff.json"
OWNER_SIGNED = "OWNER-SIGNED"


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


def offered_hashes(d: Path) -> dict[str, str]:
    """The files of `d` that a publication would take: what the publish workflow fetches by its name, whatever its
    ending, and every other wheel or sdist. Any further file, such as a list of checksums, never leaves the folder."""
    return {p.name: _sha(p) for p in sorted(d.iterdir())
            if p.is_file() and (p.name.startswith(UPLOAD_PREFIX) or p.name.endswith(DIST_SUFFIXES))}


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
    """The signature checks (1): both files signed in their namespace; the receipt by the release principal, with the
    key that is pinned outside the checkout."""
    out: list[str] = []
    pin = release_pin.problem(root)
    if pin is not None:
        out.append(f"receipt: {pin[0]}: {pin[1]}")
    v = sign.verify(receipt, root, "receipt")
    if not v.ok:
        out.append(f"receipt: {v.reason}")
    elif v.principal != RELEASE_PRINCIPAL:
        out.append(f"receipt: signed by {v.principal}, not {RELEASE_PRINCIPAL}")
    elif pin is None:
        other = release_pin.signer_key_problem(receipt)
        if other is not None:
            out.append(f"receipt: {other[0]}: {other[1]}")
    r = sign.verify(report, root, "runreport")
    if not r.ok:
        out.append(f"report: {r.reason}")
    return out


def _shown(v: object) -> str:
    """A value of a receipt or a report as a reason shows it: `none` for an absent or null one, a long one cut."""
    s = "none" if v is None else repr(v)
    return s if len(s) <= 60 else s[:57] + "..."


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """One JSON object. json.loads alone keeps the last of two values under the same key and does not say so."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"has the key {_shown(k)} twice in one object")
        out[k] = v
    return out


def _no_constant(name: str) -> Any:
    raise ValueError(f"is not JSON: {name} is not a JSON number")


def _too_deep(doc: object) -> bool:
    """More than MAX_DEPTH objects and lists are inside each other. Level by level, so that no depth is too much."""
    level: list[object] = [doc]
    for _ in range(MAX_DEPTH):
        below: list[object] = []
        for v in level:
            if isinstance(v, dict):
                below += cast("dict[str, object]", v).values()
            elif isinstance(v, list):
                below += cast("list[object]", v)
        level = below
    return any(isinstance(v, (dict, list)) for v in level)


def read_object(p: Path) -> dict[str, Any]:
    """The JSON object in a receipt or a report. ValueError, which names the file and the cause, for a file that two
    readers may understand differently or that would end this check in a traceback: a key that is there twice in one
    object, text that is not UTF-8 or not JSON, a document that is not an object or is nested too deeply."""
    deep = f"{p.name} is nested too deeply: more than {MAX_DEPTH} objects and lists inside each other"
    try:
        doc: Any = json.loads(p.read_bytes().decode("utf-8"), object_pairs_hook=_unique, parse_constant=_no_constant)
    except UnicodeDecodeError as e:
        raise ValueError(f"{p.name} is not UTF-8 text: {e}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"{p.name} is not JSON: {e}") from e
    except ValueError as e:         # _unique, _no_constant
        raise ValueError(f"{p.name} {e}") from e
    except RecursionError as e:     # json.loads gives up at a depth that differs between Python versions
        raise ValueError(deep) from e
    if _too_deep(doc):
        raise ValueError(deep)
    if not isinstance(doc, dict):
        raise ValueError(f"{p.name} is not a JSON object")
    return cast("dict[str, Any]", doc)


def _decision(doc: dict[str, Any]) -> Any:
    """`policy.decision` of a receipt or a report; None when there is none, as in a run that is not a release."""
    pol = doc.get("policy")
    return cast("dict[str, Any]", pol).get("decision") if isinstance(pol, dict) else None


def _ran_warm(report: dict[str, Any]) -> bool:
    """The report says `"cold": false`. Policy/Main.lean reads the field so: false is a warm run, true or no field is
    a cold one, and any other value is an error (exit 2, no decision, recorded by the runner as REFUSE). Here only
    false is warm: true, no field and any other value are not."""
    return report.get("cold") is False


def _reused(doc: dict[str, Any]) -> bool:
    """A step of this receipt or report is REUSED. A record-only step counts, as it does in the exit code."""
    steps = doc.get("steps")
    rows = cast("list[object]", steps) if isinstance(steps, list) else []
    return any(isinstance(s, dict) and cast("dict[str, object]", s).get("status") == "REUSED" for s in rows)


def problems(receipt: Path, report: Path, root: Path, commit: str, dists: Path) -> list[str]:
    """Why the files in `dists` may not be published as the release of `commit` (empty: they may)."""
    for p in (receipt, report):
        if not p.is_file():
            return [f"no {p.name}: no signed release decision, no publish"]
    out = signature_problems(receipt, report, root)
    try:
        r, rep = read_object(receipt), read_object(report)
    except ValueError as e:
        return [*out, str(e)]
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
    ver = pyproject_version(root, commit) if want_tree else None
    if want_tree and ver is None:
        out.append(f"no version can be read from pyproject.toml at the tag's commit {commit[:12]}")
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
    code, decision = r.get("exit_code"), _decision(r)
    for what, a, b in (("the exit code", code, rep.get("exit_code")),
                       ("whether this was a release run", r.get("release"), rep.get("release")),
                       ("the policy decision", decision, _decision(rep))):
        if type(a) is not type(b) or a != b:     # the type too: for Python 5 == 5.0 and 1 == True
            out.append(f"the receipt and report.json do not agree on {what}: {_shown(a)} in the receipt, {_shown(b)} "
                       "in report.json")
    if r.get("release") is not True:
        out.append("receipt is not of a release run")
    if type(code) is not int or code not in (0, REUSED_CODE):     # refuses 5.0, 0.0, true and false too
        out.append(f"release run exit code is {_shown(code)}, not one of the whole numbers 0 (passed) and "
                   f"{REUSED_CODE} (passed with a reused verdict, in a warm run)")
    elif code == REUSED_CODE:
        reused = f"release run exit code is {REUSED_CODE} (a verdict was reused), but "
        if not _ran_warm(rep):
            out.append(f'{reused}report.json does not say that the run was warm ("cold": false)')
        out += [f"{reused}{name} lists no step as REUSED"
                for name, doc in (("the receipt", r), ("report.json", rep)) if not _reused(doc)]
    if decision != "RELEASE":
        out.append(f"policy decision is {_shown(decision)}, not RELEASE")
    # (5) the artifacts
    arts = r.get("release_artifacts")
    if not isinstance(arts, dict) or not arts:
        out.append("receipt records no release artifacts (wheel and sdist sha256)")
        return out
    names: dict[str, Any] = arts   # pyright: ignore[reportUnknownVariableType]
    if not any(n.endswith(".whl") for n in names) or not any(n.endswith(".tar.gz") for n in names):
        out.append("receipt must record at least one wheel and one sdist")
    out += [f"{n} is recorded in the receipt but is neither a wheel nor an sdist"
            for n in sorted(names) if not n.endswith(DIST_SUFFIXES)]
    have = offered_hashes(dists) if dists.is_dir() else {}
    for n in sorted(set(have) - set(names)):
        out.append(f"{n} is offered for upload but the receipt does not record it")
    for n in sorted(set(names) - set(have)):
        out.append(f"{n} is recorded in the receipt but not offered for upload")
    for n in sorted(set(names) & set(have)):
        if have[n] != names[n]:
            out.append(f"{n} hashes to {have[n][:12]}, the receipt recorded {str(names[n])[:12]}")
    if ver is not None:       # a file that is neither a wheel nor an sdist has its reason above
        out += wrong_versions({n for n in (*names, *have) if n.endswith(DIST_SUFFIXES)}, "pyproject.toml", ver)
    return out


def pyproject_version(root: Path, commit: str) -> str | None:
    """The `version = "..."` line of pyproject.toml at `commit` (the folder `root`), or None when absent."""
    try:
        text = _git(root, "show", f"{commit}:./pyproject.toml")
    except ValueError:
        return None
    m = re.search(r'^version = "([^"]+)"', text, re.M)
    return m.group(1) if m else None


def dist_version(name: str) -> str | None:
    """The version a wheel or sdist file name carries: custodiet_scientiam-<version>[-tags].whl or -<version>.tar.gz."""
    if name.endswith(".whl"):
        parts = name[:-4].split("-")
        return parts[1] if len(parts) >= 2 else None
    if name.endswith(".tar.gz"):
        parts = name[:-7].split("-", 1)
        return parts[1] if len(parts) == 2 else None
    return None


def wrong_versions(names: Iterable[str], source: str, ver: str) -> list[str]:
    """The version rule of both modes: a reason for each of these files whose name does not carry the name of this
    package and exactly the version `ver`, which was read from `source`."""
    out: list[str] = []
    for n in sorted(names):
        if dist_version(n) != ver:
            out.append(f"{n} does not carry the {source} version {ver}")
        elif not n.startswith(UPLOAD_PREFIX):       # the same number, but of another package
            out.append(f"{n} does not carry the {source} version {ver} of {UPLOAD_PREFIX[:-1]}")
    return out


def owner_signoff_manifest(version: str, tree: str, dists: Path) -> dict[str, Any]:
    """The manifest the owner-sign-off release attaches: version, the tree of the release commit, every dist's sha256."""
    return {"schema": OWNER_SIGNOFF_SCHEMA, "version": version, "commit_tree": tree, "dists": dist_hashes(dists),
            "signoff": OWNER_SIGNOFF_TEXT}


def owner_signoff_problems(root: Path, commit: str, dists: Path, manifest: Path) -> list[str]:
    """Why the files in `dists` may not be published under the owner's sign-off as the release of `commit`."""
    if not manifest.is_file():
        return [f"no {manifest.name}: no owner sign-off manifest, no publish"]
    try:
        doc: object = json.loads(manifest.read_bytes())
    except ValueError as e:
        return [f"owner sign-off manifest unreadable: {e}"]
    if not isinstance(doc, dict):
        return ["owner sign-off manifest is not a JSON object"]
    m: dict[str, Any] = doc   # pyright: ignore[reportUnknownVariableType]
    out: list[str] = []
    if m.get("schema") != OWNER_SIGNOFF_SCHEMA:
        out.append(f"manifest schema is {m.get('schema')!r}, not {OWNER_SIGNOFF_SCHEMA}")
    if m.get("signoff") != OWNER_SIGNOFF_TEXT:
        out.append(f"manifest has no signoff field reading {OWNER_SIGNOFF_TEXT!r}")
    # the commit binding: the tree of the tag's commit
    try:
        want_tree = tree_of(root, commit)
    except ValueError as e:
        want_tree = ""
        out.append(f"the tag's commit {commit[:12]} is not in this checkout ({e})")
    if want_tree and m.get("commit_tree") != want_tree:
        out.append(f"manifest tree {str(m.get('commit_tree'))[:12]} is not the tree of the tag's commit "
                   f"{commit[:12]} ({want_tree[:12]})")
    # the version: the manifest's equals pyproject.toml at that commit
    ver = m.get("version")
    if not isinstance(ver, str) or not ver:
        out.append("manifest has no version")
        ver = None
    elif want_tree and pyproject_version(root, commit) != ver:
        out.append(f"manifest version {ver!r} is not the pyproject.toml version at {commit[:12]} "
                   f"({pyproject_version(root, commit)!r})")
    # the artifacts
    arts = m.get("dists")
    if not isinstance(arts, dict) or not arts:
        out.append("manifest records no dists (wheel and sdist sha256)")
        return out
    names: dict[str, Any] = arts   # pyright: ignore[reportUnknownVariableType]
    if not any(n.endswith(".whl") for n in names) or not any(n.endswith(".tar.gz") for n in names):
        out.append("manifest must record at least one wheel and one sdist")
    have = offered_hashes(dists) if dists.is_dir() else {}
    for n in sorted(set(have) - set(names)):
        out.append(f"{n} is offered for upload but the manifest does not record it")
    for n in sorted(set(names) - set(have)):
        out.append(f"{n} is recorded in the manifest but not offered for upload")
    for n in sorted(set(names) & set(have)):
        if have[n] != names[n]:
            out.append(f"{n} hashes to {have[n][:12]}, the manifest recorded {str(names[n])[:12]}")
    if ver is not None:
        out += wrong_versions({*names, *have}, "manifest", ver)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.releasegate", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="check a signed release decision (or, with --owner-signoff, the owner's "
                                      "sign-off manifest) against a commit and the files to upload")
    v.add_argument("--receipt")
    v.add_argument("--report")
    v.add_argument("--owner-signoff", action="store_true",
                   help="owner sign-off mode (R032): check --manifest and the artifacts, no signatures, no battery decision")
    v.add_argument("--manifest", help="owner-signoff.json (with --owner-signoff)")
    v.add_argument("--root", default=".", help="the checkout at the tag's commit (keys/allowed_signers)")
    v.add_argument("--commit", required=True, help="the tag's commit (full sha)")
    v.add_argument("--dists", required=True, help="the folder of wheels and sdist to be uploaded")
    a = ap.parse_args(argv)
    if a.owner_signoff:
        if not a.manifest:
            ap.error("--owner-signoff needs --manifest")
        errs = owner_signoff_problems(Path(a.root).resolve(), a.commit, Path(a.dists), Path(a.manifest))
        for e in errs:
            print(f"REFUSE {R_PUBLISH}: {e}", file=sys.stderr)
        if not errs:
            print(f"GO: decision type {OWNER_SIGNED}, not PASS: no signature and no battery decision were checked; "
                  f"the owner's sign-off covers {a.commit[:12]} and every {UPLOADED} in {a.dists}")
        return 2 if errs else 0
    if not a.receipt or not a.report:
        ap.error("verify needs --receipt and --report (or --owner-signoff with --manifest)")
    errs = problems(Path(a.receipt), Path(a.report), Path(a.root).resolve(), a.commit, Path(a.dists))
    for e in errs:
        print(f"REFUSE {R_PUBLISH}: {e}", file=sys.stderr)
    if not errs:
        print(f"GO: signed RELEASE decision for {a.commit[:12]} covers every {UPLOADED} in {a.dists}")
    return 2 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
