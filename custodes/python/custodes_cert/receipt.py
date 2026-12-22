"""Run receipts, schema custodes.receipt/1 (v0.1.8 step 4, mechanism 3).

A receipt states what a run checked and what it found, signed by the battery key (namespace custodes.receipt/1):

    {"schema": "custodes.receipt/1", "run_id", "started", "finished", "release", "exit_code",
     "tree_hash", "tree_hash_start", "tree_exclude", "toolchain", "binaries", "override_log_head",
     "report_sha256", "steps": [{"step", "status", "exit_code", "kind"}], "policy", "signer",
     "max_heartbeats" (optional)}

- `kind` of a step is "decide" or "record" (A2); receipts written before it carry no `kind`.
- `max_heartbeats` (heartbeats.receipt_record) is Lean's default limit, the policy ceiling and every limit a
  certificate sidecar declares (decision 4); receipts written before it lack the key, which is allowed.

- `tree_hash_start` is the tree when the run began, `tree_hash` when it ended (treehash.py; the report folder
  and .custodiet/ excluded, since the run itself writes there). A receipt speaks for the tree `tree_hash` names.
- `binaries` are the sha256 pins of the kernels for `toolchain` (gates/replay/binaries.toml).
- `override_log_head` is the sha256 of the last override-log line at the end of the run. The log only grows, so
  a later log that no longer contains it was truncated or rewritten (attack A16).
- `declledger_head` (optional) is the declaration ledger's checkpoint at the end of the run (declledger.py): a
  signed copy of the freshness checkpoint, so a ledger rolled back together with its pin file is still refused.
- `report_sha256` binds the receipt to the exact report.json bytes of the run.
- `target` (optional, v0.1.8.2) is the target file the run's gates checked ({target} of steps.toml), relative to
  the checkout; receipts written before it lack the key, and nothing that needs it reuses them.
- `commit`, `commit_tree`, `commit_clean`, `policy_inputs`, `release_artifacts` (optional, release receipts from
  Phase 0 on): the commit run, the git tree of the checkout folder at it, whether its tracked files were unmodified, the release policy's inputs by content hash,
  and the sha256 of every wheel and sdist the run was given (--dists); releasegate.py checks them before publish.
- No floating-point values: signed documents carry integers and strings only.

The receipt is written as canonical JSON (schema.canonical, no trailing newline) to <report dir>/receipt.json,
signed beside it, and copied with its signature to .custodiet/receipt.json, where G8 finds the latest one.
`problems` verifies a receipt for a checkout; an empty list means it holds."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, cast

from . import overrides, sign, treehash
from .schema import canonical, is_list, is_obj

RECEIPT_SCHEMA = "custodes.receipt/1"
KEYS = ("schema", "run_id", "started", "finished", "release", "exit_code", "tree_hash", "tree_hash_start",
        "tree_exclude", "toolchain", "binaries", "override_log_head", "report_sha256", "steps", "policy", "signer")
# optional keys (v0.1.8.1 wave 3): absent from receipts written before them, so a receipt without them still holds
OPTIONAL_KEYS = ("max_heartbeats", "declledger_head", "target",
                 # Phase 0 item 0.5 (release receipts only): what the publish gate checks (releasegate.py)
                 "commit", "commit_tree", "commit_clean", "policy_inputs", "release_artifacts")
LATEST_REL = Path(".custodiet") / "receipt.json"
ALWAYS_EXCLUDED = (".custodiet",)
JsonObj = dict[str, Any]


def exclusions(root: Path, report_dir: Path) -> tuple[str, ...]:
    out: list[str] = list(ALWAYS_EXCLUDED)
    try:
        out.append(report_dir.resolve().relative_to(root.resolve()).as_posix())
    except ValueError:
        pass
    return tuple(out)


def toolchain(root: Path) -> str:
    p = root / "lean" / "lean-toolchain"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def binaries(root: Path, tc: str) -> dict[str, str]:
    p = root / "gates" / "replay" / "binaries.toml"
    if not p.is_file() or not tc:
        return {}
    try:
        table: object = overrides.toml_loads(p.read_text(encoding="utf-8")).get(tc, {})
    except overrides.TOMLError:
        return {}
    if not isinstance(table, dict):
        return {}
    pins = cast("dict[object, object]", table)
    return {str(k): str(v) for k, v in pins.items()}


def principal_of(key: Path, root: Path) -> str | None:
    """The principal in keys/allowed_signers whose public key is key.pub, if any."""
    pub = key.with_name(key.name + ".pub")
    if not pub.is_file() or not sign.enabled(root):
        return None
    want = pub.read_text(encoding="utf-8").split()[:2]
    for line in sign.allowed_signers(root).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 3 and not line.lstrip().startswith("#"):
            if f[-2:] == want or f[-3:-1] == want:
                return f[0]
    return None


def ledger_head(root: Path) -> JsonObj | None:
    """The declaration ledger's checkpoint (declledger.py: store, counter, count, last, head id) as its last append
    wrote it, for the receipt: a second, signed copy of the checkpoint, so a rolled-back ledger is refused even if
    the pin file is rolled back with it. None when there is no ledger checkpoint."""
    from . import declledger
    try:
        return declledger.receipt_field(declledger.store_dir(root))
    except declledger.LedgerError:
        return None


def build(*, root: Path, run_id: str, started: str, finished: str, release: bool, exit_code: int,
          tree_hash_start: str, exclude: tuple[str, ...], report_json: Path, steps: list[JsonObj],
          policy: JsonObj | None, signer: str | None, max_heartbeats: JsonObj | None = None,
          target: str | None = None) -> JsonObj:
    tc = toolchain(root)
    pol = None if policy is None else {"decision": str(policy.get("decision")), "detail": str(policy.get("detail"))}
    extra: JsonObj = {} if max_heartbeats is None else {"max_heartbeats": max_heartbeats}
    head = ledger_head(root)
    if head is not None:
        extra["declledger_head"] = head
    if target is not None:
        extra["target"] = target
    return {
        "schema": RECEIPT_SCHEMA, "run_id": run_id, "started": started, "finished": finished,
        "release": bool(release), "exit_code": int(exit_code),
        "tree_hash": treehash.tree_hash(root, exclude), "tree_hash_start": tree_hash_start,
        "tree_exclude": list(exclude), "toolchain": tc, "binaries": binaries(root, tc),
        "override_log_head": overrides.log_head(root),
        "report_sha256": hashlib.sha256(report_json.read_bytes()).hexdigest(),
        "steps": [{"step": str(s["step"]), "status": str(s["status"]),
                   "exit_code": None if s.get("exit_code") is None else int(s["exit_code"]),
                   **({} if s.get("kind") is None else {"kind": str(s["kind"])})} for s in steps],
        "policy": pol, "signer": signer, **extra,
    }


def write_and_sign(path: Path, rec: JsonObj, key: Path, root: Path) -> None:
    path.write_bytes(canonical(rec).encode())
    sp = sign.sign(path, key, "receipt")
    latest = root / LATEST_REL
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, latest)
    shutil.copyfile(sp, sign.sig_path(latest))


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def structure_problems(rec: object) -> list[str]:
    if not is_obj(rec):
        return ["receipt is not a JSON object"]
    out = [f"receipt lacks {k!r}" for k in KEYS if k not in rec]
    out += [f"receipt has unknown key {k!r}" for k in sorted(set(rec) - set(KEYS) - set(OPTIONAL_KEYS))]
    if rec.get("schema") != RECEIPT_SCHEMA:
        out.append(f"receipt schema is {rec.get('schema')!r}, expected {RECEIPT_SCHEMA!r}")
    if "steps" in rec and not is_list(rec["steps"]):
        out.append("receipt steps must be a list")
    return out


def log_head_problem(rec: JsonObj, root: Path) -> str | None:
    """A16: the receipt's override-log head must still be a line of the (only growing) log."""
    head = rec.get("override_log_head")
    if head is None:
        return None
    lines, _ = overrides.read_log(root)
    if head not in {d.get("sha256") for d in lines}:
        return (f"override log head does not match signed receipt: the receipt of run {rec.get('run_id')} ends the "
                f"log at {str(head)[:12]}, which the current log no longer contains (truncated or rewritten)")
    return None


def problems(path: Path, root: Path, *, report_json: Path | None = None, check_tree: bool = True) -> list[str]:
    """Why the receipt at `path` does not hold for the checkout at `root` (empty list: it holds). Checks the
    signature first, then structure, the tree hash, the override-log head and, when given, the signed report."""
    v = sign.verify(path, root, "receipt")
    if not v.ok:
        return [v.reason]
    try:
        rec: object = load(path)
    except (OSError, ValueError) as e:
        return [f"receipt unreadable: {e}"]
    probs = structure_problems(rec)
    if probs or not is_obj(rec):
        return probs
    if check_tree:
        excl = tuple(str(x) for x in rec["tree_exclude"]) if is_list(rec["tree_exclude"]) else ()
        now = treehash.tree_hash(root, excl)
        if now != rec["tree_hash"]:
            probs.append(f"receipt tree hash mismatch: the receipt speaks for {str(rec['tree_hash'])[:12]}, "
                         f"this checkout is {now[:12]}")
    lp = log_head_problem(rec, root)
    if lp:
        probs.append(lp)
    if report_json is not None:
        rv = sign.verify(report_json, root, "runreport")
        if not rv.ok:
            probs.append(rv.reason)
        elif hashlib.sha256(report_json.read_bytes()).hexdigest() != rec["report_sha256"]:
            probs.append("receipt does not match report.json (report_sha256 differs)")
    return probs


def main(argv: list[str] | None = None) -> int:
    """python -m custodes_cert.receipt [--root DIR] verify REPORT_DIR

    Verify REPORT_DIR/receipt.json (and REPORT_DIR/report.json with it) for the checkout at --root (default: the
    current folder). A receipt that says it is a release must also be signed by the release key whose
    fingerprint is pinned outside the checkout (runner.accept_receipt: A4 and the release pin). This is what
    `custodiet verify` runs. Prints OK and the run's bottom facts, or one line per problem. Exit 0 holds, 1 does
    not, 2 usage."""
    import argparse
    ap = argparse.ArgumentParser(prog="custodiet verify", description="verify a signed run receipt")
    ap.add_argument("--root", default=".")
    ap.add_argument("cmd", choices=["verify"])
    ap.add_argument("report_dir")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    d = Path(a.report_dir)
    d = d if d.is_absolute() else (Path.cwd() / d)
    rp = d / "receipt.json"
    if not rp.is_file():
        print(f"signature missing: no receipt.json in {d} (the run was not signed)")
        return 1
    from . import runner   # late: runner imports this module
    probs = runner.accept_receipt(d, root)
    if probs:
        for p in probs:
            print(p)
        return 1
    rec = load(rp)
    print(f"OK: receipt of run {rec['run_id']} signed by {rec['signer']}; exit {rec['exit_code']}; "
          f"tree {str(rec['tree_hash'])[:12]} matches; {len(rec['steps'])} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
