"""Public-beacon seed driver CLI (python/custodes_cert/beacon.py). The only network code of the driver lives here.

Usage (from custodes/, PYTHONPATH=python):
  python tools/beacon.py commit  --purpose FILE [--domain D] [--log L] [--lead PULSES] [--min-gap S]
  python tools/beacon.py witness --id ID --kind K --receipt FILE --claimed-time T [--log L]
  python tools/beacon.py draw    --id ID [--log L] [--out FILE] [--max-wait S]
  python tools/beacon.py verify  RECORD
  python tools/beacon.py abandon --id ID --reason TEXT [--log L]
  python tools/beacon.py report  [--log L] [--check REPORT]

Network: only beacon.nist.gov and api.drand.sh, and each request carries nothing but the pulse or round it asks
for (a generic User-Agent, no other headers). commit signs and pushes nothing: it prints the operator commands.
draw never falls back to a local random number generator; a beacon still unreachable at --max-wait is recorded
in the log as unresolved, with no seed. Exit: 0 drawn or agreed, 1 refused, 2 usage, 3 unresolved."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import beacon as bc  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

UA = {"User-Agent": "beacon-fetch/1"}
ALLOWED_HOSTS = ("https://beacon.nist.gov/", "https://api.drand.sh/")


class NotYet(Exception):
    """The pulse or round does not exist yet, or the beacon is unreachable."""


def fetch(url: str) -> str:
    if not url.startswith(ALLOWED_HOSTS):
        raise SystemExit(f"refusing to fetch a host outside {ALLOWED_HOSTS}: {url}")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            body: bytes = r.read()
            return body.decode("utf-8")
    except urllib.error.HTTPError as e:
        raise NotYet(f"{url}: HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise NotYet(f"{url}: {e}") from e


def nist_pulse(chain: int, pulse: int) -> str:
    return fetch(f"{bc.NIST_BASE}/chain/{chain}/pulse/{pulse}")


def drand_round(chash: str, rnd: int) -> str:
    return fetch(f"{bc.DRAND_BASE}/{chash}/public/{rnd}")


def head_commit() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def cmd_commit(a: argparse.Namespace) -> int:
    pins = bc.load_pins()
    purpose = Path(a.purpose)
    psha = hashlib.sha256(purpose.read_bytes()).hexdigest()
    latest = bc.pulse_of(fetch(f"{bc.NIST_BASE}/pulse/last"))
    info: bc.Table = json.loads(fetch(f"{bc.DRAND_BASE}/{bc.QUICKNET}/info"))
    body = bc.make_commitment(domain=a.domain, commit=a.commit or head_commit(), purpose_sha256=psha,
                              purpose_name=purpose.name, latest_nist=latest, lead_pulses=a.lead, drand_info=info,
                              min_gap_s=a.min_gap, created_at=datetime.now(timezone.utc), pins=pins)
    cid = bc.commitment_id(body)
    log = Path(a.log)
    bc.append_log(log, {"event": "commit", "commitment_id": cid, "commitment": body}, checkout=ROOT.parent)
    cfile = log.parent / "commitments" / f"{cid}.json"
    cfile.parent.mkdir(parents=True, exist_ok=True)
    cfile.write_text(canonical(body) + "\n", encoding="utf-8")
    print(f"commitment {cid}")
    print(f"  NIST chain {body['nist']['chain']} pulse {body['nist']['pulse']} expected {body['nist']['expected_time']}")
    print(f"  drand quicknet round {body['drand']['round']} at {body['drand']['expected_time']}")
    print(f"  latest NIST pulse at commit: {body['latest_nist']['pulse']} ({body['latest_nist']['timeStamp']})")
    print(f"  record {cfile}\n  log    {log}")
    print("Operator steps (not run here), before the target pulse:")
    print(f"  1. register sha256 {cid} with the chosen external witness, then record its receipt:")
    print(f"     python tools/beacon.py witness --log {log} --id {cid} --kind KIND --receipt RECEIPT_FILE "
          "--claimed-time WITNESS_TIME")
    print("  2. publish the commitment as a signed commit:")
    print(f"     mkdir -p {ROOT}/beacon/commitments && cp {cfile} {ROOT}/beacon/commitments/ && "
          f"git -C {ROOT} add beacon/commitments/{cid}.json && "
          f"git -C {ROOT} commit -S -m 'beacon commitment {cid[:16]}' && git -C {ROOT} push")
    return 0


def cmd_witness(a: argparse.Namespace) -> int:
    log = Path(a.log)
    if a.id not in bc.campaigns(bc.read_log(log)):
        raise SystemExit(f"no commitment {a.id} in {log}")
    bc.parse_time(a.claimed_time)
    w = {"kind": a.kind, "receipt_b64": base64.b64encode(Path(a.receipt).read_bytes()).decode("ascii"),
         "claimed_time": a.claimed_time}
    bc.append_log(log, {"event": "witness", "commitment_id": a.id, "witness": w}, checkout=ROOT.parent)
    print(f"witness receipt recorded for {a.id[:16]} ({a.kind}, {a.claimed_time})")
    return 0


def wait_fetch(what: str, get: Callable[[], str], not_before: datetime, deadline: float) -> str | None:
    delay = 5.0
    while True:
        now = datetime.now(timezone.utc)
        if now < not_before:
            time.sleep(min((not_before - now).total_seconds() + 2.0, 60.0))
            continue
        try:
            return get()
        except NotYet as e:
            if time.time() + delay > deadline:
                print(f"{what}: giving up: {e}", file=sys.stderr)
                return None
            print(f"{what}: not yet ({e}); retry in {delay:.0f} s", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 2, 120.0)


def cmd_draw(a: argparse.Namespace) -> int:
    log = Path(a.log)
    c = bc.campaigns(bc.read_log(log)).get(a.id)
    if c is None:
        raise SystemExit(f"no commitment {a.id} in {log}")
    if c["status"] in ("completed", "abandoned"):
        raise SystemExit(f"campaign {a.id[:16]} is {c['status']}")
    body: bc.Table = c["commitment"]
    n, d = body["nist"], body["drand"]
    deadline = max(bc.parse_time(n["expected_time"]), bc.parse_time(d["expected_time"])).timestamp() + a.max_wait
    pulse = wait_fetch("NIST pulse", lambda: nist_pulse(n["chain"], n["pulse"]), bc.parse_time(n["expected_time"]),
                       deadline)
    prev = wait_fetch("NIST previous pulse", lambda: nist_pulse(n["chain"], n["pulse"] - 1),
                      bc.parse_time(n["expected_time"]), deadline) if pulse is not None else None
    rnd = wait_fetch("drand round", lambda: drand_round(d["chain_hash"], d["round"]),
                     bc.parse_time(d["expected_time"]), deadline) if prev is not None else None
    if pulse is None or prev is None or rnd is None:
        bc.append_log(log, {"event": "unresolved", "commitment_id": a.id,
                            "reason": "a committed beacon value could not be fetched by the deadline"},
                      checkout=ROOT.parent)
        print(f"UNRESOLVED {a.id[:16]}: no seed", file=sys.stderr)
        return 3
    rec = bc.make_draw_record(body, c["witness"], pulse, prev, rnd, bc.load_pins(), bc.Verifiers())
    out = Path(a.out) if a.out else log.parent / "draws" / f"{a.id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    out.write_text(text, encoding="utf-8")
    rsha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if rec["status"] == "drawn":
        bc.append_log(log, {"event": "completed", "commitment_id": a.id, "record_sha256": rsha},
                      checkout=ROOT.parent)
        print(f"DRAWN {a.id[:16]} seed {rec['seed']}\n  record {out}")
        return 0
    bc.append_log(log, {"event": "refused", "commitment_id": a.id, "record_sha256": rsha,
                        "reason": "; ".join(rec["findings"])}, checkout=ROOT.parent)
    print(f"REFUSED {a.id[:16]}: no seed\n  record {out}")
    for f in rec["findings"]:
        print(f"  - {f}")
    return 1


def cmd_verify(a: argparse.Namespace) -> int:
    rec: bc.Table = json.loads(Path(a.record).read_text(encoding="utf-8"))
    found = bc.verify_record(rec, bc.load_pins(), bc.Verifiers())
    if not found:
        print(f"AGREE seed {rec['seed']}")
        return 0
    print("REFUSE")
    for f in found:
        print(f"  - {f.line()}")
    return 1


def cmd_abandon(a: argparse.Namespace) -> int:
    bc.append_log(Path(a.log), {"event": "abandoned", "commitment_id": a.id, "reason": a.reason},
                  checkout=ROOT.parent)
    print(f"abandoned {a.id[:16]}: {a.reason}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    events = bc.read_log(Path(a.log))
    if a.check:
        found = bc.check_report(events, json.loads(Path(a.check).read_text(encoding="utf-8")))
        for f in found:
            print(f"  - {f.line()}")
        print("REPORT REFUSED" if found else "REPORT COMPLETE")
        return 1 if found else 0
    print(json.dumps(bc.build_report(events), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("commit")
    c.add_argument("--purpose", required=True, help="the file whose sha256 is committed (e.g. the operator list)")
    c.add_argument("--domain", default=bc.DOMAIN_N6, choices=sorted(bc.DOMAINS))
    c.add_argument("--commit", default="", help="the pinned commit (default: HEAD of this checkout)")
    c.add_argument("--lead", type=int, default=10, help="target the Nth pulse whose timeStamp is after now")
    c.add_argument("--min-gap", type=int, default=180,
                   help="seconds from the NIST pulse timeStamp to the drand round (at least two NIST periods)")
    c.add_argument("--log", default=str(bc.DEFAULT_LOG), help="the append-only commitments log")
    w = sub.add_parser("witness")
    w.add_argument("--id", required=True)
    w.add_argument("--kind", required=True)
    w.add_argument("--receipt", required=True)
    w.add_argument("--claimed-time", required=True)
    w.add_argument("--log", default=str(bc.DEFAULT_LOG), help="the append-only commitments log")
    d = sub.add_parser("draw")
    d.add_argument("--id", required=True)
    d.add_argument("--out", default="")
    d.add_argument("--max-wait", type=float, default=3600.0, help="seconds past the later target time")
    d.add_argument("--log", default=str(bc.DEFAULT_LOG), help="the append-only commitments log")
    v = sub.add_parser("verify")
    v.add_argument("record")
    b = sub.add_parser("abandon")
    b.add_argument("--id", required=True)
    b.add_argument("--reason", required=True)
    b.add_argument("--log", default=str(bc.DEFAULT_LOG), help="the append-only commitments log")
    r = sub.add_parser("report")
    r.add_argument("--check", default="")
    r.add_argument("--log", default=str(bc.DEFAULT_LOG), help="the append-only commitments log")
    a = ap.parse_args(argv)
    fn = {"commit": cmd_commit, "witness": cmd_witness, "draw": cmd_draw, "verify": cmd_verify,
          "abandon": cmd_abandon, "report": cmd_report}[a.cmd]
    try:
        return fn(a)
    except bc.BeaconError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
