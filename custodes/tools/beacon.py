"""Public-beacon seed driver CLI (python/custodes_cert/beacon.py). The only network code of the driver lives here.

NO SEED CAN BE DRAWN WITH WHAT IS INSTALLED TODAY: the verifiers of the NIST signature (RSA) and of the drand
signature (BLS12-381) need a library that is not installed, and no witness service has been chosen. These three
verifiers refuse, so `draw` ends with REFUSED, or with UNRESOLVED if a value cannot be fetched, and `verify` never
with AGREE. Until they exist, a campaign is a rehearsal: the log, the fetching and every other check are real, and
nothing has to be registered or published.

Usage (from custodes/, PYTHONPATH=python):
  python tools/beacon.py commit  --purpose FILE [--domain D] [--commit HASH] [--log L] [--lead PULSES] [--min-gap S]
  python tools/beacon.py witness --id ID --kind K --receipt FILE --claimed-time T [--log L]
  python tools/beacon.py draw    --id ID [--log L] [--out FILE] [--max-wait S]
  python tools/beacon.py verify  RECORD [--log L]
  python tools/beacon.py abandon --id ID --reason TEXT [--log L]
  python tools/beacon.py report  [--log L] [--check REPORT]

Network: only commit and draw, only beacon.nist.gov and api.drand.sh (a redirect to another host is refused), and a
request says nothing but the pulse, round or chain it asks for (a generic User-Agent, no cookies). commit signs and
pushes nothing. draw never falls back to a local random number generator; a beacon still unreachable at --max-wait
is recorded in the log as unresolved, with no seed. An existing file is never overwritten.
Exit: 0 done, drawn or agreed, 1 refused, 2 usage, 3 unresolved."""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import beacon as bc  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

UA = {"User-Agent": "beacon-fetch/1"}
ALLOWED_HOSTS = ("https://beacon.nist.gov/", "https://api.drand.sh/")
MAX_ANSWER = 1 << 18        # bytes; a NIST pulse has about 5,000, a drand round about 200
MAX_ANSWER_S = 60.0         # seconds for one whole answer
MAX_RECEIPT = 1 << 20       # bytes of a witness receipt
MAX_RECORD = 1 << 23        # bytes of a draw record or a report

R_HOST = "host outside the two beacons"
R_ANSWER = "unusable beacon answer"
R_UNREACHABLE = "beacon value not available"
R_COMMIT = "pinned commit unknown"
R_SIZE = "file too large"
R_EXISTS = "output file exists"
R_FILE = "file cannot be read or written"


VERIFIERS = bc.Verifiers()   # the defaults, which refuse; a verifier that can verify is named here, and only here


class NotYet(bc.BeaconError):
    """The pulse or round does not exist yet, or the beacon is unreachable."""


def check_host(url: str) -> str:
    """The one of ALLOWED_HOSTS that `url` is on; refuses every other url."""
    for h in ALLOWED_HOSTS:
        if url.startswith(h):
            return h
    raise bc.BeaconError(R_HOST, repr(url[:200]))


class SameHost(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only within the host that was asked."""

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> urllib.request.Request | None:
        if check_host(newurl) != check_host(req.full_url):
            raise bc.BeaconError(R_HOST, f"redirect from one beacon to the other: {newurl[:200]!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(SameHost)


def fetch(url: str) -> str:
    check_host(url)
    end = time.monotonic() + MAX_ANSWER_S
    body = b""
    try:
        with opener().open(urllib.request.Request(url, headers=UA), timeout=30) as r:
            while chunk := r.read1(MAX_ANSWER + 1 - len(body)):
                body += chunk
                if len(body) > MAX_ANSWER:
                    raise bc.BeaconError(R_ANSWER, f"{url}: more than {MAX_ANSWER} bytes")
                if time.monotonic() > end:
                    raise NotYet(R_UNREACHABLE, f"{url}: no whole answer within {MAX_ANSWER_S:.0f} s")
        return body.decode("utf-8")
    except urllib.error.HTTPError as e:
        raise NotYet(R_UNREACHABLE, f"{url}: HTTP {e.code}") from e
    except (OSError, http.client.HTTPException) as e:
        raise NotYet(R_UNREACHABLE, f"{url}: {type(e).__name__}: {e}") from e
    except UnicodeDecodeError as e:
        raise bc.BeaconError(R_ANSWER, f"{url}: not UTF-8") from e


def now() -> datetime:
    return datetime.now(timezone.utc)


def nist_pulse(chain: int, pulse: int) -> str:
    return fetch(f"{bc.NIST_BASE}/chain/{chain}/pulse/{pulse}")


def drand_round(chash: str, rnd: int) -> str:
    return fetch(f"{bc.DRAND_BASE}/{chash}/public/{rnd}")


def read_limited(path: str, limit: int) -> bytes:
    with Path(path).open("rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise bc.BeaconError(R_SIZE, f"{path}: more than {limit} bytes")
    return data


def write_new(path: Path, data: bytes) -> None:
    """Write a file that does not exist yet; an existing one is refused, never overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fh = path.open("xb")
    except FileExistsError as e:
        raise bc.BeaconError(R_EXISTS, str(path)) from e
    try:
        with fh:
            fh.write(data)
    except BaseException:
        path.unlink()                          # half a file is worse than none
        raise


def head_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise bc.BeaconError(R_COMMIT, "git does not name the HEAD of this checkout; pass --commit") from e


def cmd_commit(a: argparse.Namespace) -> int:
    pins = bc.load_pins()
    purpose = Path(a.purpose)
    psha = hashlib.sha256(purpose.read_bytes()).hexdigest()
    pinned = a.commit or head_commit()
    latest = bc.pulse_of(fetch(f"{bc.NIST_BASE}/pulse/last"))
    info = bc.load_object(fetch(f"{bc.DRAND_BASE}/{bc.QUICKNET}/info"), "drand chain info")
    body = bc.make_commitment(domain=a.domain, commit=pinned, purpose_sha256=psha,
                              purpose_name=purpose.name, latest_nist=latest, lead_pulses=a.lead, drand_info=info,
                              min_gap_s=a.min_gap, created_at=now(), pins=pins)
    cid = bc.commitment_id(body)
    log = Path(a.log)
    bc.append_log(log, {"event": "commit", "commitment_id": cid, "commitment": body}, checkout=ROOT.parent)
    print(f"commitment {cid}")
    print(f"  NIST chain {body['nist']['chain']} pulse {body['nist']['pulse']} expected {body['nist']['expected_time']}")
    print(f"  drand quicknet round {body['drand']['round']} at {body['drand']['expected_time']}")
    print(f"  latest NIST pulse at commit: {body['latest_nist']['pulse']} ({body['latest_nist']['timeStamp']})")
    print(f"  log    {log}")
    cfile = log.parent / "commitments" / f"{cid}.json"
    try:
        write_new(cfile, (canonical(body) + "\n").encode("utf-8"))
        print(f"  record {cfile} (a copy; the log holds the same)")
    except (bc.BeaconError, OSError) as e:
        print(f"  no copy of the record was written ({e}); the log holds it")
    print(f"Nothing has to be done with it now. {bc.NO_SEED_TODAY}")
    print("Once there is a witness service, two steps of the operator follow here, before the target pulse:")
    print(f"  1. register the sha256 {cid} with the witness and store its receipt with `beacon.py witness`;")
    print("  2. publish the record file as a signed commit of its own, through a pull request.")
    print("This program signs, registers and pushes nothing.")
    return 0


def cmd_witness(a: argparse.Namespace) -> int:
    log = Path(a.log)
    c = bc.open_campaign(bc.read_log(log), a.id)
    target = c["commitment"]["nist"]["expected_time"]
    if bc.parse_time(a.claimed_time) >= bc.parse_time(target):
        raise bc.BeaconError(bc.R_WITNESS, f"claimed time {a.claimed_time}, target pulse {target}")
    w = {"kind": a.kind, "receipt_b64": base64.b64encode(read_limited(a.receipt, MAX_RECEIPT)).decode("ascii"),
         "claimed_time": a.claimed_time}
    bc.append_log(log, {"event": "witness", "commitment_id": a.id, "witness": w}, checkout=ROOT.parent)
    print(f"witness receipt stored for {a.id[:16]} ({a.kind!a}, {a.claimed_time}); it was not checked: no witness "
          "verifier is installed")
    if c["witness"] is not None:
        print("  it takes the place of the receipt stored before; the log keeps both")
    return 0


def wait_fetch(what: str, get: Callable[[], str], not_before: datetime, deadline: float) -> str:
    delay = 5.0
    told = False
    while True:
        t = now()
        if t < not_before:
            if not told:
                print(f"{what}: waiting until {bc.fmt_time(not_before)}", file=sys.stderr)
                told = True
            time.sleep(min((not_before - t).total_seconds() + 2.0, 60.0))
            continue
        try:
            return get()
        except NotYet as e:
            if now().timestamp() + delay > deadline:
                raise
            print(f"{what}: not yet ({e.detail}); retry in {delay:.0f} s", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 2, 120.0)


def store_record(a: argparse.Namespace, log: Path, data: bytes) -> Path:
    """Write the record to --out, or to the first free name draws/<id>.json, draws/<id>.2.json, ... beside the log."""
    if a.out:
        write_new(Path(a.out), data)
        return Path(a.out)
    n, out = 1, log.parent / "draws" / f"{a.id}.json"
    while True:
        try:
            write_new(out, data)
            return out
        except bc.BeaconError:                 # the name is taken: a record is never overwritten
            n += 1
            out = out.with_name(f"{a.id}.{n}.json")


def cmd_draw(a: argparse.Namespace) -> int:
    log = Path(a.log)
    body: bc.Table = bc.open_campaign(bc.read_log(log), a.id)["commitment"]
    if a.out and Path(a.out).exists():
        raise bc.BeaconError(R_EXISTS, a.out)
    print(f"note: {bc.NO_SEED_TODAY}", file=sys.stderr)
    n, d = body["nist"], body["drand"]
    t_nist, t_drand = bc.parse_time(n["expected_time"]), bc.parse_time(d["expected_time"])
    deadline = max(t_nist, t_drand).timestamp() + a.max_wait
    try:
        pulse = wait_fetch("NIST pulse", lambda: nist_pulse(n["chain"], n["pulse"]), t_nist, deadline)
        prev = wait_fetch("NIST previous pulse", lambda: nist_pulse(n["chain"], n["pulse"] - 1), t_nist, deadline)
        rnd = wait_fetch("drand round", lambda: drand_round(d["chain_hash"], d["round"]), t_drand, deadline)
    except bc.BeaconError as e:
        bc.append_log(log, {"event": "unresolved", "commitment_id": a.id,
                            "reason": f"a committed beacon value could not be fetched: {e}"}, checkout=ROOT.parent)
        print(f"UNRESOLVED {a.id[:16]}: no seed: {e}", file=sys.stderr)
        return 3
    # read again: a witness receipt may have been stored, or the campaign closed, during the wait
    c = bc.open_campaign(bc.read_log(log), a.id)
    rec = bc.make_draw_record(body, c["witness"], pulse, prev, rnd, bc.load_pins(), VERIFIERS)
    data = (json.dumps(rec, indent=1, sort_keys=True) + "\n").encode("utf-8")
    event: bc.Table = {"event": "completed", "commitment_id": a.id, "record_sha256": hashlib.sha256(data).hexdigest()}
    if rec["status"] != "drawn":
        event.update(event="refused", reason="; ".join(rec["findings"]))
    out = store_record(a, log, data)
    try:
        bc.append_log(log, event, checkout=ROOT.parent)
    except BaseException:
        out.unlink()                       # a record that the log does not name is not left behind
        raise
    if rec["status"] == "drawn":
        print(f"DRAWN {a.id[:16]} seed {rec['seed']}\n  record {out}")
        return 0
    print(f"REFUSED {a.id[:16]}: no seed\n  record {out}")
    for f in rec["findings"]:
        print(f"  - {f}")
    return 1


def cmd_verify(a: argparse.Namespace) -> int:
    data = read_limited(a.record, MAX_RECORD)
    rec = bc.load_object(data, "draw record")
    found = bc.verify_record(rec, bc.load_pins(), VERIFIERS)
    if a.log:
        found += bc.check_logged(bc.read_log(Path(a.log)), rec, hashlib.sha256(data).hexdigest())
    if not found:
        print(f"AGREE seed {rec['seed']}")
        print("  the log names this record" if a.log else
              "  the record agrees with itself; whether its campaign was completed is only asked with --log")
        return 0
    print("REFUSE")
    for f in found:
        print(f"  - {f.line()}")
    return 1


def cmd_abandon(a: argparse.Namespace) -> int:
    bc.append_log(Path(a.log), {"event": "abandoned", "commitment_id": a.id, "reason": a.reason},
                  checkout=ROOT.parent)
    print(f"abandoned {a.id[:16]}: {a.reason!a}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    events = bc.read_log(Path(a.log))
    if a.check:
        found = bc.check_report(events, bc.load_object(read_limited(a.check, MAX_RECORD), "report"))
        for f in found:
            print(f"  - {f.line()}")
        print("REPORT REFUSED" if found else "REPORT COMPLETE")
        return 1 if found else 0
    if not events:
        raise bc.BeaconError(bc.R_NO_LOG, a.log)
    print(json.dumps(bc.build_report(events), indent=1))
    return 0


def seconds(s: str) -> float:
    v = float(s)
    if not 0 <= v <= 1e7:
        raise ValueError(s)
    return v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("commit", help="commit to a future pulse and round (no seed can be drawn from it today)")
    c.add_argument("--purpose", required=True, help="the file whose sha256 is committed (e.g. the operator list)")
    c.add_argument("--domain", default=bc.DOMAIN_N6, choices=sorted(bc.DOMAINS))
    c.add_argument("--commit", default="", help="the pinned commit, its full hash (default: HEAD of this checkout)")
    c.add_argument("--lead", type=int, default=10, help="target the Nth pulse whose timeStamp is after now")
    c.add_argument("--min-gap", type=int, default=180,
                   help="seconds from the NIST pulse timeStamp to the drand round (at least two NIST periods)")
    w = sub.add_parser("witness", help="store a witness receipt (stored, not checked)")
    w.add_argument("--id", required=True)
    w.add_argument("--kind", required=True)
    w.add_argument("--receipt", required=True, help="the receipt file of the witness")
    w.add_argument("--claimed-time", required=True, help="the time in the receipt, with its zone; before the target")
    d = sub.add_parser("draw", help="fetch the committed values and run every check (never gives a seed today)")
    d.add_argument("--id", required=True)
    d.add_argument("--out", default="", help="the record file, which must not exist (default: draws/ beside the log)")
    d.add_argument("--max-wait", type=seconds, default=3600.0, help="seconds past the later target time")
    v = sub.add_parser("verify", help="check a stored draw record offline (ends with REFUSE today)")
    v.add_argument("record")
    v.add_argument("--log", default="", help="also ask this log whether it names the record")
    b = sub.add_parser("abandon", help="close a campaign without a seed; it stays in every report")
    b.add_argument("--id", required=True)
    b.add_argument("--reason", required=True)
    r = sub.add_parser("report", help="print every commitment of the log, or check a report against it")
    r.add_argument("--check", default="", help="the report file to check")
    for p in (c, w, d, b, r):
        p.add_argument("--log", default=str(bc.DEFAULT_LOG), help="the append-only commitments log")
    a = ap.parse_args(argv)
    fn = {"commit": cmd_commit, "witness": cmd_witness, "draw": cmd_draw, "verify": cmd_verify,
          "abandon": cmd_abandon, "report": cmd_report}[a.cmd]
    try:
        return fn(a)
    except bc.BeaconError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
    except OSError as e:
        print(f"REFUSED: {R_FILE}: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")   # a name the terminal cannot show is no reason to stop
    raise SystemExit(main())
