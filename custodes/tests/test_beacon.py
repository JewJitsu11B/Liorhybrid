"""The public-beacon seed driver (python/custodes_cert/beacon.py; STRUCTURES_PLAN N6 items 2 and 7, P7 "The draw").

Offline only: no test touches the network, and a test that tried would fail (`no_network`). Two kinds of material:
  - real archived pulses (tests/fixtures/beacon/): a NIST pulse, its predecessor and a drand quicknet round, fetched
    once on 18 December 2026 (MST; 19 December in the UTC times of the pulses) by tools/beacon.py draw, stored as the raw responses. They pin the seed encoding (the
    committed test vector), the NIST serialization (outputValue recomputes, the chain and precommitment links hold),
    the drand randomness binding, and that the default verifiers refuse: no pulse counts as verified and no seed
    is produced while no signature library and no witness are installed;
  - a synthetic world with throwaway keys made in a temporary folder, standing in for RSA, BLS and the witness with
    keyed SHA-2 verifiers, so every check can be shown to pass on a good record and to refuse its planted fault.

Planted faults, each refused with its named reason: a fixed seed, a bad NIST signature, a bad drand signature, a
pulse or round other than the committed one, a commitment made after the target pulse, a commitment without a
witness receipt dated before the target, an abandoned commitment missing from the report, a broken NIST chain
link, a broken precommitment, a forged outputValue, a forged drand randomness, a chained drand target, a drand
round published before the NIST pulse, an unknown domain and an altered commitment. Each check is then disabled
in a custodes_sabotage_tmp copy, and its planted case is no longer refused: the sabotage is caught.

The tests between the planted cases and the sabotage hold the commitments log (two writers at once, a cut last
line, a full disk, every event after which the log could not be read), the forms of all values that are read, the
two pinned files, the commands of tools/beacon.py from commit to report with answers that stand in for the beacons,
and the network code with a handler that stands in for the network."""
from __future__ import annotations

import argparse
import base64
import copy
import dataclasses
import email.message
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
import urllib.response
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CUSTODES_SABOTAGE_PY") or str(REPO / "python"))
from custodes_cert import beacon as bc  # noqa: E402
sys.path.insert(1, str(REPO))
from tools import beacon as cli  # noqa: E402

FIX = REPO / "tests" / "fixtures" / "beacon"
Table = dict[str, Any]

# The committed test vector: the seed of the archived draw record's fields under each domain.
# NIST chain 2 pulse 2069845 (2026-12-19T04:03:00Z), drand quicknet round 34949932 (04:06:00Z), commit ae804d5.
VECTOR_N6 = "99886382056bd619cd5ec10ef19a2d7637fdb7e6e5ca1cb3f8aa924a36d31a0d"
VECTOR_P7 = "c7d36ae77e4caf8bc3208d123a98ee9688a68f87b5db20a5076e69a033197937"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*a: object, **k: object) -> None:
        raise AssertionError("a test asked for the network")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


# ----------------------------------------------------------------------------------------- encoding vector

def test_seed_serialization_is_pinned() -> None:
    got = bc.seed_bytes(bc.DOMAIN_N6, "ab" * 20, "cd" * 32, 2, 7, "ef" * 64, "12" * 32, 9, "34" * 32)
    want = b"".join(len(f).to_bytes(4, "big") + f for f in [
        b"custodes.n6.sabotage-seed/1", bytes.fromhex("ab" * 20), bytes.fromhex("cd" * 32),
        (2).to_bytes(8, "big"), (7).to_bytes(8, "big"), bytes.fromhex("ef" * 64), bytes.fromhex("12" * 32),
        (9).to_bytes(8, "big"), bytes.fromhex("34" * 32)])
    assert got == want
    assert bc.derive_seed(bc.DOMAIN_N6, "ab" * 20, "cd" * 32, 2, 7, "ef" * 64, "12" * 32, 9, "34" * 32) == \
        hashlib.sha256(want).hexdigest()


# ----------------------------------------------------------------------------------------- real archived pulses

def archived() -> Table:
    rec: Table = json.loads((FIX / "draw_record.json").read_text(encoding="utf-8"))
    return rec


def fields_of(rec: Table, domain: str) -> str:
    body: Table = rec["commitment"]
    p = bc.pulse_of(rec["nist_pulse"])
    dr: Table = json.loads(rec["drand_round"])
    return bc.derive_seed(domain, body["commit"], body["purpose_sha256"], int(p["chainIndex"]),
                          int(p["pulseIndex"]), p["outputValue"], body["drand"]["chain_hash"], int(dr["round"]),
                          dr["randomness"])


def test_archived_test_vector() -> None:
    rec = archived()
    assert fields_of(rec, bc.DOMAIN_N6) == VECTOR_N6
    assert fields_of(rec, bc.DOMAIN_P7) == VECTOR_P7


def test_archived_pulses_hash_chain_and_bindings_hold() -> None:
    rec = archived()
    p, prev = bc.pulse_of(rec["nist_pulse"]), bc.pulse_of(rec["nist_previous"])
    assert bc.nist_output_value(p) == p["outputValue"].upper()
    assert bc.nist_output_value(prev) == prev["outputValue"].upper()
    assert bc.nist_previous_value(p) == prev["outputValue"].upper()
    assert hashlib.sha512(bytes.fromhex(p["localRandomValue"])).hexdigest().upper() == \
        prev["precommitmentValue"].upper()
    dr: Table = json.loads(rec["drand_round"])
    assert "previous_signature" not in dr
    assert hashlib.sha256(bytes.fromhex(dr["signature"])).hexdigest() == dr["randomness"]
    pins = bc.load_pins()
    assert p["certificateId"].lower() in pins.nist_certs
    assert set(pins.drand_chains) == {bc.QUICKNET}
    assert pins.drand_chains[bc.QUICKNET]["schemeID"] == bc.UNCHAINED_SCHEME


def test_archived_record_is_refused_by_the_default_verifiers() -> None:
    rec = archived()
    assert rec["status"] == "refused" and rec["seed"] is None
    reasons = {f.reason for f in bc.verify_record(rec, bc.load_pins(), bc.Verifiers())}
    assert reasons == {bc.R_WITNESS, bc.R_NIST_SIG_UNAVAILABLE, bc.R_DRAND_SIG_UNAVAILABLE}, reasons


def test_archived_late_commitment_is_refused() -> None:
    """A real campaign whose lead counted from the latest published pulse, which lags the clock: its target pulse
    was already past when the commitment was written. The driver refused it as made after the target."""
    rec: Table = json.loads((FIX / "draw_record_late.json").read_text(encoding="utf-8"))
    assert bc.R_AFTER in {f.reason for f in bc.verify_record(rec, bc.load_pins(), bc.Verifiers())}


def test_domains_are_separated_and_unknown_domains_refused() -> None:
    rec = archived()
    assert bc.DOMAIN_N6 != bc.DOMAIN_P7 and bc.DOMAINS == {bc.DOMAIN_N6, bc.DOMAIN_P7}
    assert fields_of(rec, bc.DOMAIN_N6) != fields_of(rec, bc.DOMAIN_P7)
    with pytest.raises(bc.BeaconError) as e:
        fields_of(rec, "custodes.other/1")
    assert e.value.reason == bc.R_DOMAIN


# ----------------------------------------------------------------------------------------- synthetic world

FAKE_DRAND = "ab" * 32


def der(tag: int, *parts: bytes) -> bytes:
    """One DER element, its length written in two bytes when it is long."""
    b = b"".join(parts)
    return bytes([tag]) + (bytes([len(b)]) if len(b) < 128 else b"\x82" + len(b).to_bytes(2, "big")) + b


def fake_cert(key: bytes, not_before: bytes, not_after: bytes, tag: int = 0x17, version: bool = True,
              issuer: int = 200) -> bytes:
    """The fields of an X.509 certificate as far as its dates, with `key` where the public key would stand."""
    head = [der(0xA0, der(2, b"\2"))] if version else []
    return der(0x30, der(0x30, *head, der(2, b"\1"), der(0x30), der(0x30, b"\0" * issuer),
                         der(0x30, der(tag, not_before), der(tag, not_after)), der(4, key)))


class World:
    """Throwaway keys (random bytes in a temp folder) and keyed SHA-2 stand-ins for RSA, BLS and the witness."""

    def __init__(self, tmp: Path) -> None:
        kd = tmp / "throwaway_keys"
        kd.mkdir(parents=True)
        for n in ("nist", "drand", "witness", "cert", "pk"):
            (kd / n).write_bytes(os.urandom(32))
        self.k = {n: (kd / n).read_bytes() for n in ("nist", "drand", "witness")}
        der = fake_cert((kd / "cert").read_bytes(), b"261021000000Z", b"270320235959Z")
        self.pem = (b"-----BEGIN CERTIFICATE-----\n" + base64.b64encode(der) + b"\n-----END CERTIFICATE-----\n")
        self.cid = bc.cert_id(self.pem)
        self.info: Table = {"public_key": (kd / "pk").read_bytes().hex(), "period": 3, "genesis_time": 1692803367,
                            "hash": FAKE_DRAND, "groupHash": "00" * 32, "schemeID": bc.UNCHAINED_SCHEME,
                            "metadata": {"beaconID": "synthetic"}}
        self.pins = bc.Pins({self.cid: self.pem}, {FAKE_DRAND: self.info})
        self.ver = bc.Verifiers(nist=self.nist_ok, drand=self.drand_ok, witness=self.witness_ok)

    def nist_sig(self, msg: bytes) -> bytes:
        return hashlib.sha512(self.k["nist"] + self.cid.encode() + msg).digest()

    def nist_ok(self, cert_pem: bytes, message: bytes, signature: bytes) -> bool:
        return cert_pem == self.pem and signature == self.nist_sig(message)

    def drand_sig(self, rnd: int) -> bytes:
        return hashlib.sha256(self.k["drand"] + bytes.fromhex(self.info["public_key"]) + bc.drand_message(rnd)).digest()

    def drand_ok(self, public_key: bytes, message: bytes, signature: bytes) -> bool:
        return signature == hashlib.sha256(self.k["drand"] + public_key + message).digest()

    def witness(self, digest: str, t: str) -> Table:
        mac = hashlib.sha256(self.k["witness"] + digest.encode() + t.encode()).hexdigest()
        receipt = json.dumps({"digest": digest, "time": t, "mac": mac}).encode()
        return {"kind": "throwaway", "receipt_b64": base64.b64encode(receipt).decode(), "claimed_time": t}

    def witness_ok(self, kind: str, digest: str, receipt: bytes) -> datetime:
        r: Table = json.loads(receipt)
        mac = hashlib.sha256(self.k["witness"] + str(r["digest"]).encode() + str(r["time"]).encode()).hexdigest()
        if kind != "throwaway" or r["digest"] != digest or r["mac"] != mac:
            raise bc.BeaconError(bc.R_WITNESS, "receipt does not verify")
        return bc.parse_time(str(r["time"]))

    def pulse(self, idx: int, ts: datetime, rand: bytes, next_rand: bytes, prev_out: str) -> Table:
        p: Table = {"uri": f"https://beacon.example/chain/2/pulse/{idx}", "version": "2.0", "cipherSuite": 0,
                    "period": 60000, "certificateId": self.cid, "chainIndex": 2, "pulseIndex": idx,
                    "timeStamp": bc.fmt_time(ts), "localRandomValue": rand.hex().upper(),
                    "external": {"sourceId": "00" * 64, "statusCode": 0, "value": "00" * 64},
                    "listValues": [{"uri": "", "type": t, "value": prev_out if t == "previous" else "11" * 64}
                                   for t in ("previous", "hour", "day", "month", "year")],
                    "precommitmentValue": hashlib.sha512(next_rand).hexdigest().upper(), "statusCode": 0}
        return self.seal(p)

    def seal(self, p: Table) -> Table:
        p["signatureValue"] = self.nist_sig(bc.nist_signed_bytes(p)).hex().upper()
        p["outputValue"] = bc.nist_output_value(p)
        return p

    def round(self, rnd: int) -> Table:
        sig = self.drand_sig(rnd)
        return {"round": rnd, "randomness": hashlib.sha256(sig).hexdigest(), "signature": sig.hex()}


T_TARGET = datetime(2026, 12, 19, 4, 0, tzinfo=timezone.utc)


def good(w: World, domain: str = bc.DOMAIN_N6) -> tuple[Table, Table, dict[int, Table], Table]:
    """(commitment, witness, pulses 104..106, draw record) of a campaign that passes every check."""
    r = [os.urandom(64) for _ in range(4)]
    p103 = w.pulse(103, T_TARGET - timedelta(minutes=2), r[0], r[0], "22" * 64)
    p104 = w.pulse(104, T_TARGET - timedelta(minutes=1), r[0], r[1], p103["outputValue"])
    p105 = w.pulse(105, T_TARGET, r[1], r[2], p104["outputValue"])
    p106 = w.pulse(106, T_TARGET + timedelta(minutes=1), r[2], r[3], p105["outputValue"])
    latest = w.pulse(99, T_TARGET - timedelta(minutes=6), r[3], r[3], "33" * 64)
    body = bc.make_commitment(domain=domain, commit="ab" * 20, purpose_sha256="cd" * 32, purpose_name="ops.toml",
                              latest_nist=latest, lead_pulses=5, drand_info=w.info, min_gap_s=180,
                              created_at=T_TARGET - timedelta(minutes=4, seconds=50), pins=w.pins)
    assert body["nist"]["pulse"] == 105, body
    wit = w.witness(bc.commitment_id(body), bc.fmt_time(T_TARGET - timedelta(minutes=4)))
    rec = record(w, body, wit, p105, p104, w.round(int(body["drand"]["round"])))
    return body, wit, {104: p104, 105: p105, 106: p106}, rec


def record(w: World, body: Table, wit: Table | None, p: Table, prev: Table, dr: Table) -> Table:
    return bc.make_draw_record(body, wit, json.dumps({"pulse": p}), json.dumps({"pulse": prev}), json.dumps(dr),
                               w.pins, w.ver)


def recommit(w: World, body: Table, **change: Any) -> tuple[Table, Table]:
    """A changed commitment with a fresh, valid witness receipt for its new id (so only the change is at fault)."""
    b = copy.deepcopy(body)
    for k, v in change.items():
        path = k.split("__")
        tgt = b
        for x in path[:-1]:
            tgt = tgt[x]
        tgt[path[-1]] = v
    return b, w.witness(bc.commitment_id(b), bc.fmt_time(T_TARGET - timedelta(minutes=4)))


def log_line(log: Path, event: Table) -> bytes:
    """The line that would follow in `log`, rightly chained, whatever the event says."""
    lines = log.read_bytes().split(b"\n")[:-1]
    ev = {"schema": bc.SCHEMA_LOG, "seq": len(lines), "prev": hashlib.sha256(lines[-1]).hexdigest(), **event}
    return json.dumps(ev, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"


def reasons(fs: list[bc.Finding]) -> list[str]:
    return sorted({f.reason for f in fs})


def planted_cases(tmp: Path) -> dict[str, list[str]]:
    """Each planted case -> the named reasons it was refused with ([] = accepted)."""
    w = World(tmp)
    body, wit, ps, rec = good(w)
    out: dict[str, list[str]] = {"good": [*reasons(bc.verify_record(rec, w.pins, w.ver)),
                                          *([] if rec["seed"] == bc.seed_of(rec) else ["no seed"])]}

    def run(name: str, r: Table) -> None:
        out[name] = reasons(bc.verify_record(r, w.pins, w.ver)) if r.get("seed") is not None or r["findings"] \
            else ["(no seed and no finding)"]

    p104, p105 = ps[104], ps[105]
    dr = w.round(int(body["drand"]["round"]))
    fixed = copy.deepcopy(rec)
    fixed["seed"] = "00" * 32
    run("fixed_seed", fixed)
    bad = copy.deepcopy(p105)
    sig = bytearray(bytes.fromhex(bad["signatureValue"]))
    sig[0] ^= 1
    bad["signatureValue"] = bytes(sig).hex().upper()
    bad["outputValue"] = bc.nist_output_value(bad)
    run("bad_nist_signature", record(w, body, wit, bad, p104, dr))
    dsig = bytearray(bytes.fromhex(dr["signature"]))
    dsig[0] ^= 1
    bdr = dict(dr, signature=bytes(dsig).hex())
    bdr["randomness"] = hashlib.sha256(bytes.fromhex(bdr["signature"])).hexdigest()
    run("bad_drand_signature", record(w, body, wit, p105, p104, bdr))
    run("other_pulse", record(w, body, wit, ps[106], p105, dr))
    run("other_round", record(w, body, wit, p105, p104, w.round(int(body["drand"]["round"]) + 1)))
    late, lwit = recommit(w, body, created_at=bc.fmt_time(T_TARGET + timedelta(seconds=1)))
    run("commitment_after_target", record(w, late, lwit, p105, p104, dr))
    run("not_witnessed", record(w, body, None, p105, p104, dr))
    run("witnessed_after_target", record(w, body, w.witness(bc.commitment_id(body), bc.fmt_time(T_TARGET)),
                                         p105, p104, dr))
    broken = copy.deepcopy(p105)
    broken["listValues"][0]["value"] = "44" * 64
    run("broken_chain_link", record(w, body, wit, w.seal(broken), p104, dr))
    pre = copy.deepcopy(p105)
    pre["localRandomValue"] = "55" * 64
    run("broken_precommitment", record(w, body, wit, w.seal(pre), p104, dr))
    forged = dict(p105, outputValue="66" * 64)
    run("forged_output_value", record(w, body, wit, forged, p104, dr))
    run("forged_randomness", record(w, body, wit, p105, p104, dict(dr, randomness="77" * 32)))
    run("chained_round", record(w, body, wit, p105, p104, dict(dr, previous_signature="88" * 48)))
    early_round = bc.drand_round_at_or_after(w.info, T_TARGET + timedelta(seconds=30))
    early, ewit = recommit(w, body, drand__round=early_round)
    run("drand_before_nist", record(w, early, ewit, p105, p104, w.round(early_round)))
    odd, owit = recommit(w, body, domain="custodes.other/1")
    try:
        run("unknown_domain", record(w, odd, owit, p105, p104, dr))
    except bc.BeaconError as e:
        out["unknown_domain"] = [e.reason]
    altered = copy.deepcopy(rec)
    altered["commitment"]["purpose_sha256"] = "99" * 32
    run("altered_commitment", altered)
    # the commitments log and the report builder
    log = tmp / "log" / "commitments.jsonl"
    b2, _ = recommit(w, body, purpose_name="other.toml")
    for b in (body, b2):
        bc.append_log(log, {"event": "commit", "commitment_id": bc.commitment_id(b), "commitment": b})
    bc.append_log(log, {"event": "abandoned", "commitment_id": bc.commitment_id(b2), "reason": "dropped"})
    events = bc.read_log(log)
    full = bc.build_report(events)
    out["report_complete"] = reasons(bc.check_report(events, full))
    short = {**full, "campaigns": [c for c in full["campaigns"] if c["status"] != "abandoned"]}
    out["abandoned_missing_from_report"] = reasons(bc.check_report(events, short))
    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    try:
        bc.read_log(log)
        out["log_line_removed"] = []
    except bc.BeaconError as e:
        out["log_line_removed"] = [e.reason]
    return out


EXPECT: dict[str, str] = {
    "fixed_seed": bc.R_SEED,
    "bad_nist_signature": bc.R_NIST_SIG,
    "bad_drand_signature": bc.R_DRAND_SIG,
    "other_pulse": bc.R_PULSE,
    "other_round": bc.R_ROUND,
    "commitment_after_target": bc.R_AFTER,
    "not_witnessed": bc.R_WITNESS,
    "witnessed_after_target": bc.R_WITNESS,
    "broken_chain_link": bc.R_CHAIN,
    "broken_precommitment": bc.R_PRECOMMIT,
    "forged_output_value": bc.R_OUTPUT,
    "forged_randomness": bc.R_RANDOMNESS,
    "chained_round": bc.R_CHAINED,
    "drand_before_nist": bc.R_ORDER,
    "unknown_domain": bc.R_DOMAIN,
    "altered_commitment": bc.R_ALTERED,
    "abandoned_missing_from_report": bc.R_UNREPORTED,
    "log_line_removed": bc.R_LOG,
}


def refused_as_expected(got: dict[str, list[str]]) -> bool:
    return got["good"] == [] and got["report_complete"] == [] and all(r in got[c] for c, r in EXPECT.items())


def test_good_campaign_draws_a_seed(tmp_path: Path) -> None:
    w = World(tmp_path)
    body, _, _, rec = good(w)
    assert rec["status"] == "drawn" and rec["findings"] == []
    assert rec["seed"] == bc.seed_of(rec) and bc.verify_record(rec, w.pins, w.ver) == []
    _, _, _, rec7 = good(w, bc.DOMAIN_P7)
    assert bc.drand_round_time(w.info, int(body["drand"]["round"])) >= T_TARGET + timedelta(minutes=2)
    assert rec7["seed"] is not None and rec7["seed"] != rec["seed"]


def test_planted_faults_are_refused_with_their_reasons(tmp_path: Path) -> None:
    got = planted_cases(tmp_path)
    assert got["good"] == [] and got["report_complete"] == []
    for case, reason in EXPECT.items():
        assert reason in got[case], (case, got[case])
    # each planted fault is refused for its own reason, not only by a side effect of the planting
    for case in ("fixed_seed", "bad_nist_signature", "bad_drand_signature", "other_round", "not_witnessed",
                 "witnessed_after_target", "broken_chain_link", "broken_precommitment", "forged_randomness",
                 "chained_round", "drand_before_nist", "altered_commitment", "abandoned_missing_from_report"):
        assert got[case] == [EXPECT[case]], (case, got[case])


def test_commit_refuses_chained_unpinned_and_unknown(tmp_path: Path) -> None:
    w = World(tmp_path)
    latest = w.pulse(99, T_TARGET - timedelta(minutes=6), b"\0" * 64, b"\0" * 64, "33" * 64)
    kw: Table = {"domain": bc.DOMAIN_N6, "commit": "ab" * 20, "purpose_sha256": "cd" * 32, "purpose_name": "x",
                 "latest_nist": latest, "lead_pulses": 5, "drand_info": w.info, "min_gap_s": 180,
                 "created_at": T_TARGET - timedelta(minutes=5), "pins": w.pins}
    cases: dict[str, tuple[Table, str]] = {
        "chained": ({"drand_info": dict(w.info, hash=next(iter(bc.KNOWN_CHAINED)), schemeID="pedersen-bls-chained")},
                    bc.R_CHAINED),
        "unpinned chain": ({"drand_info": dict(w.info, hash="cd" * 32)}, bc.R_DRAND_CHAIN),
        "unpinned certificate": ({"pins": bc.Pins({}, w.pins.drand_chains)}, bc.R_CERT),
        "unknown domain": ({"domain": "custodes.other/1"}, bc.R_DOMAIN),
        "gap inside the NIST publication lag": ({"min_gap_s": 60}, bc.R_ORDER),
    }
    for name, (change, reason) in cases.items():
        with pytest.raises(bc.BeaconError) as e:
            bc.make_commitment(**{**kw, **change})
        assert e.value.reason == reason, name


def test_log_outside_checkout_and_campaign_states(tmp_path: Path) -> None:
    w = World(tmp_path)
    body, wit, _, _ = good(w)
    cid = bc.commitment_id(body)
    with pytest.raises(bc.BeaconError) as e:
        bc.append_log(tmp_path / "co" / "log.jsonl", {"event": "commit", "commitment_id": cid, "commitment": body},
                      checkout=tmp_path / "co")
    assert e.value.reason == bc.R_IN_CHECKOUT
    log = tmp_path / "outside" / "log.jsonl"
    bc.append_log(log, {"event": "commit", "commitment_id": cid, "commitment": body}, checkout=tmp_path / "co")
    bc.append_log(log, {"event": "witness", "commitment_id": cid, "witness": wit})
    bc.append_log(log, {"event": "unresolved", "commitment_id": cid, "reason": "offline"})
    c = bc.campaigns(bc.read_log(log))[cid]
    assert c["status"] == "unresolved" and c["witness"] == wit
    bc.append_log(log, {"event": "completed", "commitment_id": cid, "record_sha256": "00" * 32})
    with log.open("ab") as fh:         # append_log refuses this event, so the test writes the line itself
        fh.write(log_line(log, {"event": "abandoned", "commitment_id": cid, "reason": "after completion"}))
    with pytest.raises(bc.BeaconError) as e:
        bc.campaigns(bc.read_log(log))
    assert e.value.reason == bc.R_LOG


def test_default_verifiers_never_pass() -> None:
    for call in (lambda: bc.nist_verifier_unavailable(b"", b"", b""),
                 lambda: bc.drand_verifier_unavailable(b"", b"", b""),
                 lambda: bc.witness_verifier_unavailable("x", "", b"")):
        with pytest.raises(bc.VerifierUnavailable):
            call()


# ----------------------------------------------------------------------------------------- the log

def commit_event(body: Table) -> Table:
    return {"event": "commit", "commitment_id": bc.commitment_id(body), "commitment": body}


def three_campaigns(tmp: Path) -> tuple[Path, list[str], Table, Table]:
    """A log with an open, a completed and an abandoned campaign: (log, their ids, first commitment, witness)."""
    w = World(tmp)
    body, wit, _, _ = good(w)
    bodies = [body, recommit(w, body, purpose_name="b")[0], recommit(w, body, purpose_name="c")[0]]
    ids = [bc.commitment_id(b) for b in bodies]
    log = tmp / "log" / "commitments.jsonl"
    for b in bodies:
        bc.append_log(log, commit_event(b))
    bc.append_log(log, {"event": "witness", "commitment_id": ids[1], "witness": wit})
    bc.append_log(log, {"event": "completed", "commitment_id": ids[1], "record_sha256": "ab" * 32})
    bc.append_log(log, {"event": "abandoned", "commitment_id": ids[2], "reason": "dropped"})
    return log, ids, body, wit


# Both writers start together, and each one waits a little while it builds the line, which is between its reading of the
# log and its writing. Without that, a driver without a lock came through in 21 of 60 rounds.
WRITER = """
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from custodes_cert import beacon as bc
plain = bc.canonical
def slow(v):
    if "seq" in v:                 # the line itself, not the ids of the events before it
        time.sleep(0.002)
    return plain(v)
bc.canonical = slow
body = json.loads(sys.argv[4])
print("ready", flush=True)
sys.stdin.readline()
for i in range(150):
    body["purpose_name"] = f"{sys.argv[3]}{i}"
    bc.append_log(Path(sys.argv[2]), {"event": "commit", "commitment_id": bc.commitment_id(body), "commitment": body})
"""


def test_two_writers_lose_no_event_and_keep_the_chain(tmp_path: Path) -> None:
    body, _, _, _ = good(World(tmp_path))
    log = tmp_path / "log.jsonl"
    ps = [subprocess.Popen([sys.executable, "-B", "-c", WRITER, str(REPO / "python"), str(log), tag, json.dumps(body)],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
          for tag in "ab"]
    assert [p.stdout.readline() for p in ps if p.stdout] == ["ready\n"] * 2
    for p in ps:
        assert p.stdin
        p.stdin.write("go\n")
        p.stdin.flush()
    errs = [p.communicate(timeout=300)[1] for p in ps]
    assert [p.returncode for p in ps] == [0, 0], errs
    names = [c["commitment"]["purpose_name"] for c in bc.campaigns(bc.read_log(log)).values()]
    assert len(names) == 300 and set(names) == {f"{t}{i}" for t in "ab" for i in range(150)}
    assert [n for n in names if n[0] == "a"] == [f"a{i}" for i in range(150)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.jsonl", "throwaway_keys"]   # no lock file


def test_a_mistyped_id_does_not_make_the_log_unreadable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`abandon` with an id that is not in the log, or of a closed campaign, once ended with 0 and wrote an event,
    and no command could read the log any more."""
    body, _, _, _ = good(World(tmp_path))
    log = tmp_path / "log.jsonl"
    bc.append_log(log, commit_event(body))
    for cid, rc in (("bbbb", 1), (bc.commitment_id(body), 0), (bc.commitment_id(body), 1)):
        before = log.read_bytes()
        assert cli.main(["abandon", "--log", str(log), "--id", cid, "--reason", "typo"]) == rc, cid
        assert (log.read_bytes() == before) == (rc == 1)
        assert cli.main(["report", "--log", str(log)]) == 0           # still readable
    assert capsys.readouterr().err == (f"REFUSED: {bc.R_UNKNOWN}: event abandoned for 'bbbb'\n"
                                       f"REFUSED: {bc.R_CLOSED}: {bc.commitment_id(body)[:16]} is abandoned\n")


def test_an_event_the_log_could_not_be_read_with_is_refused(tmp_path: Path) -> None:
    log, (a, done, gone), body, wit = three_campaigns(tmp_path)
    before = log.read_bytes()
    w = World(tmp_path / "w2")
    other = recommit(w, body, purpose_name="d")[0]
    good_sha = "cd" * 32

    def ev(kind: object, cid: object = a, **more: Any) -> Table:
        return {"event": kind, "commitment_id": cid, **more}

    cases: list[tuple[Table, str, str]] = [
        *((ev(k, "bbbb", reason="x"), bc.R_UNKNOWN, k) for k in ("unresolved", "refused", "completed", "abandoned")),
        (ev("witness", "bbbb", witness=wit), bc.R_UNKNOWN, "witness"),
        *((ev(k, c, reason="x"), bc.R_CLOSED, s) for c, s in ((done, "completed"), (gone, "abandoned"))
          for k in ("unresolved", "refused", "completed", "abandoned", "witness")),
        (commit_event(body), bc.R_REPEATED, a[:16]),
        (commit_event(recommit(w, body, purpose_name="b")[0]), bc.R_REPEATED, done[:16]),
        ({**commit_event(other), "commitment_id": "aa" * 32}, bc.R_ALTERED, "not the commitment id"),
        (ev("commit", commitment={}), bc.R_EVENT, "missing"),
        (commit_event({**other, "domain": "custodes.other/1"}), bc.R_DOMAIN, "custodes.other"),
        (commit_event({**other, "schema": "custodes.beacon-commit/2"}), bc.R_EVENT, "schema of the commitment"),
        (ev("x"), bc.R_EVENT, "unknown event 'x'"),
        (ev(None), bc.R_EVENT, "event is not a string"),
        ({"event": "abandoned", "reason": "x"}, bc.R_EVENT, "commitment_id is not a string"),
        ({}, bc.R_EVENT, "event is not a string"),
        (ev("abandoned"), bc.R_EVENT, "missing ['reason']"),
        (ev("abandoned", reason=""), bc.R_EVENT, "the reason is empty"),
        (ev("abandoned", reason=" \n"), bc.R_EVENT, "the reason is empty"),
        (ev("abandoned", reason=7), bc.R_EVENT, "reason is not a string"),
        (ev("abandoned", reason="\udc80"), bc.R_EVENT, "surrogates"),
        (ev("abandoned", reason="x", more=1), bc.R_EVENT, "not expected ['more']"),
        (ev("unresolved", reason=""), bc.R_EVENT, "the reason is empty"),
        (ev("refused", reason="x"), bc.R_EVENT, "missing ['record_sha256']"),
        (ev("refused", reason="", record_sha256=good_sha), bc.R_EVENT, "the reason is empty"),
        (ev("refused", reason="x", record_sha256="cd"), bc.R_EVENT, "record_sha256 is not hex of 32 bytes"),
        (ev("completed", record_sha256=good_sha), bc.R_EVENT, "without a witness receipt"),
        (ev("completed", record_sha256=None), bc.R_EVENT, "record_sha256 is not hex"),
        (ev("witness", witness=None), bc.R_EVENT, "witness is not an object"),
        (ev("witness", witness={**wit, "claimed_time": "2026-12-19T03:56:00"}), bc.R_EVENT, "without zone"),
        (ev("witness", witness={**wit, "receipt_b64": "cg*=="}), bc.R_EVENT, "Error"),
        (ev("witness", witness={**wit, "receipt_b64": ""}), bc.R_EVENT, "kind or receipt is empty"),
        (ev("witness", witness={**wit, "kind": ""}), bc.R_EVENT, "kind or receipt is empty"),
        (ev("witness", witness={**wit, "kind": "\udc80"}), bc.R_EVENT, "surrogates"),
        *((ev("abandoned", reason="x", **{k: v}), bc.R_EVENT, "are set by the log")
          for k, v in (("schema", bc.SCHEMA_LOG), ("seq", 0), ("prev", bc.ZERO))),
    ]
    for event, reason, detail in cases:
        with pytest.raises(bc.BeaconError) as e:
            bc.append_log(log, event)
        assert e.value.reason == reason and detail in e.value.detail, (event, str(e.value))
        assert log.read_bytes() == before, event
        # the same line written past append_log makes the log unreadable, so the refusal was needed
        if not {"schema", "seq", "prev"} & set(event) and "surrogates" not in detail:
            bad = tmp_path / "bad.jsonl"
            bad.write_bytes(before + log_line(log, event))
            with pytest.raises(bc.BeaconError) as e:
                bc.campaigns(bc.read_log(bad))
            assert e.value.reason == bc.R_LOG and "line 7: " in e.value.detail, (event, str(e.value))
    new = tmp_path / "new" / "log.jsonl"
    with pytest.raises(bc.BeaconError):
        bc.append_log(new, ev("abandoned", reason="x"))
    assert not new.parent.exists()                                     # a refused first event leaves no file
    bc.append_log(new.parent / "deeper" / new.name, commit_event(body))
    for cid, reason in (("bbbb", bc.R_UNKNOWN), (done, bc.R_CLOSED), (gone, bc.R_CLOSED)):
        with pytest.raises(bc.BeaconError) as e:
            bc.open_campaign(bc.read_log(log), cid)
        assert e.value.reason == reason
    assert bc.open_campaign(bc.read_log(log), a)["commitment"] == body
    bc.append_log(log, ev("abandoned", reason="ends"))                 # and the log can still be written
    assert bc.campaigns(bc.read_log(log))[a]["reason"] == "ends"


def test_every_field_of_a_commitment_has_its_form_in_the_log(tmp_path: Path) -> None:
    """A commitment that a later draw could not use is refused when it is logged, not when the pulse is there."""
    body, _, _, _ = good(World(tmp_path))
    log = tmp_path / "log.jsonl"
    text, word, number, when = [None, 5], [None, 5, "x", "ab"], [None, "5", 5.0, True, -1, 1 << 64], [None, 5, "x"]
    wrong: dict[str, list[Any]] = {
        "schema": word, "commit": [*word, "ab" * 19, "ab" * 21], "purpose_sha256": word, "purpose_name": text,
        "nist": when, "drand": when, "latest_nist": when, "created_at": [*when, "2026-12-19T03:56:00"],
        "min_gap_s": number, "nist__chain": number, "nist__pulse": number, "nist__expected_time": when,
        "nist__certificate_id": word, "drand__chain_hash": word, "drand__round": number, "drand__scheme": text,
        "drand__expected_time": when, "latest_nist__chain": number, "latest_nist__pulse": number,
        "latest_nist__timeStamp": when, "latest_nist__outputValue": word, "more": [1], "nist__more": [1],
        "drand__more": [1], "latest_nist__more": [1]}
    leaves = {k for k in body} | {f"{k}__{x}" for k in ("nist", "drand", "latest_nist") for x in body[k]}
    assert leaves - set(wrong) == {"domain"}
    for name, values in {**wrong, "drand__scheme": [*text, "\udc80"]}.items():
        for v in values:
            b = copy.deepcopy(body)
            *top, last = name.split("__")
            (b[top[0]] if top else b)[last] = v
            with pytest.raises((bc.BeaconError, UnicodeEncodeError)) as e:
                bc.append_log(log, {"event": "commit", "commitment_id": "00" * 32, "commitment": b})
            assert isinstance(e.value, bc.BeaconError) and e.value.reason == bc.R_EVENT, (name, v, e.value)
    assert not log.exists()
    bc.append_log(log, commit_event(body))


def test_what_a_campaign_goes_through(tmp_path: Path) -> None:
    """Refused and unresolved are not final; a later receipt takes the place of the earlier one."""
    log, (a, done, gone), _, wit = three_campaigns(tmp_path)

    def state() -> tuple[Any, ...]:
        c = bc.campaigns(bc.read_log(log))[a]
        return c["status"], c["reason"], c["record_sha256"], c["witness"]

    assert state() == ("open", "", "", None)
    bc.append_log(log, {"event": "refused", "commitment_id": a, "reason": "r1", "record_sha256": "cd" * 32})
    assert state() == ("refused", "r1", "cd" * 32, None)
    bc.append_log(log, {"event": "witness", "commitment_id": a, "witness": wit})
    second = {**wit, "kind": "second"}
    bc.append_log(log, {"event": "witness", "commitment_id": a, "witness": second})
    assert state() == ("refused", "r1", "cd" * 32, second)
    bc.append_log(log, {"event": "unresolved", "commitment_id": a, "reason": "r2"})
    assert state() == ("unresolved", "r2", "", second)
    ev = bc.append_log(log, {"event": "completed", "commitment_id": a, "record_sha256": "ef" * 32})
    assert state() == ("completed", "", "ef" * 32, second)
    assert (ev["schema"], ev["seq"]) == ("custodes.beacon-log/1", 10) and bc.read_log(log)[-1] == ev
    cs = bc.campaigns(bc.read_log(log))
    assert (cs[done]["status"], cs[done]["record_sha256"]) == ("completed", "ab" * 32)
    assert (cs[gone]["status"], cs[gone]["reason"]) == ("abandoned", "dropped")


def test_line_separators_in_a_text_do_not_cut_the_log(tmp_path: Path) -> None:
    log, (a, _, _), _, _ = three_campaigns(tmp_path)
    reason = "one\u2028two\u2029three\x85four\x0bfive\x1csix\r\nseven"
    bc.append_log(log, {"event": "unresolved", "commitment_id": a, "reason": reason})
    bc.append_log(log, {"event": "abandoned", "commitment_id": a, "reason": reason})
    assert bc.campaigns(bc.read_log(log))[a]["reason"] == reason
    assert log.read_bytes().count(b"\n") == 8


def test_a_log_cut_in_its_last_line_is_named_and_can_go_on(tmp_path: Path) -> None:
    log, (a, _, c), _, _ = three_campaigns(tmp_path)
    whole = log.read_bytes()
    start = whole[:-1].rfind(b"\n") + 1
    other = whole[start:].replace(c.encode(), b"0" * 64)              # an event, but for an id that is not in the log
    assert other != whole[start:]
    for tail, fits in ((b"{", False), (whole[start:start + 40], False), (whole[start:-2], False), (other[:-1], False),
                       (whole[start:-1], True)):
        cut = whole[:start] + tail
        log.write_bytes(cut)
        for call in (lambda: bc.read_log(log),
                     lambda: bc.append_log(log, {"event": "abandoned", "commitment_id": a, "reason": "x"})):
            with pytest.raises(bc.BeaconError) as e:
                call()
            said = e.value.detail
            assert e.value.reason == bc.R_CUT
            assert said.startswith(f"the last {len(tail)} bytes, from byte {start} on, have no line end")
            assert ("Remove nothing" in said and "add one line feed" in said) is fits
            assert ("remove exactly these bytes" in said and "another copy of the log" in said) is not fits
            assert "cannot tell whether" in said and "no command reported" not in said
        assert log.read_bytes() == cut
    log.write_bytes(whole[:start])                                    # advice for a line that is no whole event
    bc.append_log(log, {"event": "abandoned", "commitment_id": a, "reason": "x"})
    assert len(bc.read_log(log)) == 6
    log.write_bytes(b"{")
    with pytest.raises(bc.BeaconError) as e:
        bc.read_log(log)
    assert e.value.reason == bc.R_CUT and "the last 1 bytes, from byte 0 on" in e.value.detail
    # a fault in an earlier line is named first: no advice about the last line would make this log readable
    for early in (whole[:start].replace(b'"seq":1', b'"seq":7'), other):
        log.write_bytes(early + b"{")
        with pytest.raises(bc.BeaconError) as e:
            bc.read_log(log)
        assert e.value.reason == bc.R_LOG


def test_an_event_whose_line_end_is_lost_later_is_not_given_up(tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    """The command ended with 0; then the log lost its last byte, as in an editor or a copy. The refusal once said
    that no command had reported the event, and told the user to remove it."""
    log, (a, _, _), _, _ = three_campaigns(tmp_path)
    assert cli.main(["abandon", "--log", str(log), "--id", a, "--reason", "dropped"]) == 0
    whole = log.read_bytes()
    log.write_bytes(whole[:-1])
    capsys.readouterr()
    assert cli.main(["report", "--log", str(log)]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"REFUSED: {bc.R_CUT}: ") and "Remove nothing" in err and "remove exactly" not in err
    assert f"whole event (abandoned for {a[:16]})" in err
    with log.open("ab") as fh:                                        # what the refusal tells the user to do
        fh.write(b"\n")
    assert log.read_bytes() == whole and bc.campaigns(bc.read_log(log))[a]["status"] == "abandoned"


def test_an_event_that_cannot_be_written_in_full_leaves_the_log_as_it_was(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log, (a, _, _), _, _ = three_campaigns(tmp_path)
    before = log.read_bytes()
    event = {"event": "abandoned", "commitment_id": a, "reason": "x"}

    def full(fd: int) -> None:
        raise OSError(28, "No space left on device")

    class Short(io.FileIO):
        def write(self, b: Any, /) -> int:
            return super().write(bytes(b)[:20])

    def short_open(self: Path, mode: str, buffering: int) -> io.FileIO:
        return Short(str(self), mode)

    with monkeypatch.context() as m:
        m.setattr(os, "fsync", full)
        with pytest.raises(OSError, match="No space left"):
            bc.append_log(log, event)
    assert log.read_bytes() == before
    with monkeypatch.context() as m:
        m.setattr(Path, "open", short_open)
        with pytest.raises(OSError, match="in full"):
            bc.append_log(log, event)
    assert log.read_bytes() == before
    synced: list[int] = []
    with monkeypatch.context() as m:
        m.setattr(os, "fsync", synced.append)
        bc.append_log(log, event)
    assert len(synced) == 1 and len(bc.read_log(log)) == 7


def test_a_locked_log_is_waited_for_and_then_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log, (a, _, _), _, _ = three_campaigns(tmp_path)
    before = log.read_bytes()
    monkeypatch.setattr(bc, "LOCK_WAIT_S", 0.05)
    event = {"event": "abandoned", "commitment_id": a, "reason": "x"}
    link = tmp_path / "other_name.jsonl"
    os.link(log, link)
    held: Callable[[int, bool], Any] = getattr(bc, "_locked")
    with link.open("ab+", buffering=0) as fh:
        with held(fh.fileno(), True):
            for call in (lambda: bc.append_log(log, event), lambda: bc.read_log(log)):
                with pytest.raises(bc.BeaconError) as e:
                    call()
                assert e.value.reason == bc.R_BUSY
        with held(fh.fileno(), False):
            assert len(bc.read_log(log)) == 6                         # readers do not shut each other out
            with pytest.raises(bc.BeaconError) as e:
                bc.append_log(log, event)
            assert e.value.reason == bc.R_BUSY
        assert log.read_bytes() == before
        bc.append_log(log, event)                                     # given back: written at once
        monkeypatch.setattr(bc, "LOCK_WAIT_S", 60.0)
        lock = held(fh.fileno(), True)
        lock.__enter__()
        t = threading.Timer(0.2, lambda: lock.__exit__(None, None, None))
        t.start()
        assert len(bc.read_log(log)) == 7                             # waits until the other one has ended
        t.join()


def test_the_lock_of_windows_is_one_byte_beyond_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The branch for Windows with a module that stands in for msvcrt: which byte, which modes, how it waits."""
    calls: list[tuple[str, int, int]] = []
    busy = [0]

    def locking(fd: int, mode: str, n: int) -> None:
        calls.append((mode, os.lseek(fd, 0, os.SEEK_CUR), n))
        if mode == "try" and busy[0]:
            busy[0] -= 1
            raise OSError("held")

    stand_in = types.ModuleType("msvcrt")
    for name, value in (("locking", locking), ("LK_NBLCK", "try"), ("LK_UNLCK", "free")):
        setattr(stand_in, name, value)
    body, _, _, _ = good(World(tmp_path))
    log = tmp_path / "log.jsonl"
    slept: list[float] = []
    clock = [0.0]
    monkeypatch.setattr(time, "sleep", slept.append)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setitem(sys.modules, "msvcrt", stand_in)
    monkeypatch.setattr(sys, "platform", "win32")
    once = [("try", 0x7FFFFFF0, 1), ("free", 0x7FFFFFF0, 1)]          # the largest log that can be locked: 2 GB
    bc.append_log(log, commit_event(body))
    assert calls == once and slept == []
    busy[0] = 2
    events = bc.read_log(log)
    assert [e["commitment_id"] for e in events] == [bc.commitment_id(body)]
    assert calls[2:] == [once[0], once[0], *once] and slept == [0.01, 0.01]
    before, busy[0] = log.read_bytes(), 2

    def late(s: float) -> None:
        clock[0] = 30.0

    monkeypatch.setattr(time, "sleep", late)
    with pytest.raises(bc.BeaconError) as e:                          # refused at the last second, not after it
        bc.append_log(log, {"event": "abandoned", "commitment_id": bc.commitment_id(body), "reason": "x"})
    assert e.value.reason == bc.R_BUSY and busy[0] == 0 and log.read_bytes() == before


def test_an_altered_log_is_refused(tmp_path: Path) -> None:
    log, _, _, _ = three_campaigns(tmp_path)
    lines = log.read_bytes().split(b"\n")[:-1]
    ev: Table = json.loads(lines[-1])

    def last(**change: Any) -> list[bytes]:
        return [*lines[:-1], json.dumps({**ev, **change}).encode()]

    cases: dict[str, tuple[list[bytes], str]] = {
        "first line gone": (lines[1:], "line 1"), "two lines exchanged": ([lines[1], lines[0], *lines[2:]], "line 1"),
        "a letter changed": ([lines[0].replace(b"ops.toml", b"ops.tomk"), *lines[1:]], "line 2"),
        "schema": (last(schema="custodes.beacon-log/2"), "line 6"), "seq": (last(seq=6), "line 6"),
        "prev": (last(prev="00" * 32), "line 6"), "not JSON": ([*lines, b"x"], "line 7: "),
        "an empty line": ([*lines, b""], "line 7: "), "a list": ([*lines, b"[]"], "line 7: event is not an object"),
        "not UTF-8": ([*lines, b'"\xff"'], "line 7: "),
        "a name twice": ([*lines[:-1], lines[-1][:-1] + b',"seq":5}'], "line 6: "),
    }
    for name, (ls, detail) in cases.items():
        log.write_bytes(b"\n".join(ls) + b"\n")
        with pytest.raises(bc.BeaconError) as e:
            bc.read_log(log)
        assert e.value.reason == bc.R_LOG and e.value.detail.startswith(detail), (name, str(e.value))
    log.write_bytes(b"")
    assert bc.read_log(log) == [] and bc.read_log(tmp_path / "none") == []


def test_reports_are_compared_row_by_row(tmp_path: Path) -> None:
    log, ids, _, _ = three_campaigns(tmp_path)
    events = bc.read_log(log)
    full = bc.build_report(events)
    assert full["schema"] == "custodes.beacon-report/1"
    assert full["campaigns"] == sorted([
        {"commitment_id": ids[0], "status": "open", "reason": ""},
        {"commitment_id": ids[1], "status": "completed", "reason": ""},
        {"commitment_id": ids[2], "status": "abandoned", "reason": "dropped"}], key=lambda r: r["commitment_id"])
    rows: list[Table] = full["campaigns"]
    at = {r["commitment_id"]: i for i, r in enumerate(rows)}

    def change(cid: str, **c: Any) -> Table:
        return {**full, "campaigns": [{**r, **c} if r["commitment_id"] == cid else r for r in rows]}

    assert bc.check_report(events, {**full, "campaigns": rows[::-1]}) == []
    row = rows[at[ids[1]]]
    cases: list[tuple[Table, str, str]] = [
        (change(ids[1], status="open"), bc.R_MISSTATED, "status 'open', log 'completed'"),
        (change(ids[2], reason="done"), bc.R_MISSTATED, "reason 'done', log 'dropped'"),
        ({**full, "campaigns": [*rows, row]}, bc.R_MISSTATED, "is listed twice"),
        ({**full, "campaigns": [*rows, {**row, "commitment_id": "aa" * 32}]}, bc.R_MISSTATED, "is not in the log"),
        ({**full, "campaigns": rows[1:]}, bc.R_UNREPORTED, rows[0]["commitment_id"][:16]),
        ({**full, "campaigns": []}, bc.R_UNREPORTED, ids[0][:16]),
        ({**full, "schema": "x"}, bc.R_RECORD, "schema of the report"),
        ({**full, "campaigns": {}}, bc.R_RECORD, "campaigns is not a list"),
        ({**full, "campaigns": [*rows, 1]}, bc.R_RECORD, "report row is not an object"),
        ({**full, "seed": "00" * 32}, bc.R_RECORD, "not expected ['seed']"),
        ({"schema": full["schema"]}, bc.R_RECORD, "missing ['campaigns']"),
        (change(ids[0], seed="00" * 32), bc.R_RECORD, "not expected ['seed']"),
        (change(ids[0], commitment_id=[]), bc.R_RECORD, "commitment_id is not a string"),
    ]
    for rep, reason, detail in cases:
        found = bc.check_report(events, rep)
        assert any(f.reason == reason and detail in f.detail for f in found), (rep, found)
    assert reasons(bc.check_report([], bc.build_report([]))) == [bc.R_NO_LOG]


def test_a_record_is_compared_with_the_log(tmp_path: Path) -> None:
    log, ids, _, _ = three_campaigns(tmp_path)
    events = bc.read_log(log)
    cases = [(ids[1], "ab" * 32, None), (ids[1], "ab" * 31 + "aa", "this file is abab"), (ids[0], "ab" * 32, "says open"),
             (ids[2], "ab" * 32, "says abandoned"), ("aa" * 32, "ab" * 32, "no commitment aaaa")]
    for cid, sha, detail in cases:
        found = bc.check_logged(events, {"commitment_id": cid}, sha)
        assert [f.reason for f in found] == ([] if detail is None else [bc.R_UNLOGGED])
        assert detail is None or detail in found[0].detail, found


# ----------------------------------------------------------------------------------------- forms, times, pins

def test_times_are_read_in_one_form_only() -> None:
    t = datetime(2026, 12, 19, 3, 56, 1, 250000, timezone.utc)
    for s in ("2026-12-19T03:56:01.250Z", "2026-12-19T03:56:01.25Z", "2026-12-18T20:56:01.250000-07:00",
              "2026-12-19T03:56:01.250+00:00"):
        assert bc.parse_time(s) == t and bc.parse_time(s).utcoffset() == timedelta(0), s
    assert bc.fmt_time(t) == "2026-12-19T03:56:01.250Z"
    assert bc.fmt_time(t.astimezone(timezone(timedelta(hours=-7)))) == "2026-12-19T03:56:01.250Z"
    for s, detail in {
            "2026-12-19T03:56:01": "time without zone", "2026-12-19T03:56:01.250": "time without zone",
            "20261219T035601Z": "not a time", "2026-12-19 03:56:01Z": "not a time", "2026-12-19": "not a time",
            "2026-12-19T03:56:01.2500000Z": "not a time", "2026-12-19T03:56:01Z\n": "not a time",
            "2026-12-19T03:56:01z": "not a time", "\u0662026-12-19T03:56:01Z": "not a time", "": "not a time",
            "2026-13-19T03:56:01Z": "ValueError", "2026-12-19T24:56:01Z": "ValueError",
            "2026-12-19T03:56:01+24:00": "ValueError", "0001-01-01T00:00:00+05:00": "OverflowError"}.items():
        with pytest.raises(bc.BeaconError) as e:
            bc.parse_time(s)
        assert e.value.reason == bc.R_RECORD and detail in e.value.detail, (s, str(e.value))


def test_the_letter_z_is_read_by_the_driver_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """datetime.fromisoformat reads it only since Python 3.11, and the driver is for 3.10 as well."""

    class Python310(datetime):
        @classmethod
        def fromisoformat(cls, date_string: str, /) -> Any:
            assert re.fullmatch(r"[-0-9]{10}T[:0-9]{8}\.[0-9]{6}[+-][0-9]{2}:[0-9]{2}", date_string)
            return datetime.fromisoformat(date_string)

    monkeypatch.setattr(bc, "datetime", Python310)
    assert bc.parse_time("2026-12-19T04:00:00Z") == bc.parse_time("2026-12-19T05:00:00.0+01:00") == T_TARGET


def test_drand_rounds_and_their_times() -> None:
    info = {"genesis_time": 1000, "period": 3}
    at = datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert [bc.drand_round_time(info, r) for r in (1, 2, 11)] == [at + timedelta(seconds=s) for s in (1000, 1003, 1030)]
    for s, r in ((0.0, 1), (999.0, 1), (1000.0, 1), (1000.001, 2), (1003.0, 2), (1003.5, 3), (1030.0, 11)):
        assert bc.drand_round_at_or_after(info, at + timedelta(seconds=s)) == r, s


def test_pins_are_what_their_names_and_constants_say(tmp_path: Path) -> None:
    """The certificate's id and dates and the chain hash, recomputed from the two files of data/beacon/."""
    files = sorted(p.name for p in bc.DATA.iterdir())
    assert files == ["drand_quicknet.json", "nist_5b6386e6.pem"]
    pem = (bc.DATA / files[1]).read_bytes()
    pins = bc.load_pins()
    assert list(pins.nist_certs.items()) == [(hashlib.sha512(bc.pem_der(pem)).hexdigest(), pem)]
    head = pem.decode("ascii").split("-----BEGIN")[0]
    cid = next(iter(pins.nist_certs))
    assert f"Source: {bc.NIST_BASE}/certificate/{cid}\n" in head and cid.startswith("5b6386e6")
    a, b = bc.cert_validity(pem)
    assert (bc.fmt_time(a), bc.fmt_time(b)) == ("2026-10-21T00:00:00.000Z", "2027-03-20T23:59:59.000Z")
    assert f"valid {a:%Y-%m-%d} to {b:%Y-%m-%d}" in head
    doc: Table = json.loads((bc.DATA / files[0]).read_text(encoding="utf-8"))
    assert doc["source"] == f"{bc.DRAND_BASE}/{bc.QUICKNET}/info"
    info: Table = doc["info"]
    assert pins.drand_chains == {bc.QUICKNET: info}
    assert bc.drand_chain_hash(info) == info["hash"] == bc.QUICKNET
    changes: list[tuple[str, Any]] = [
        ("public_key", "00" + info["public_key"][2:]), ("period", 30), ("genesis_time", info["genesis_time"] + 3),
        ("groupHash", "00" * 32), ("metadata", {"beaconID": "default"}), ("hash", "00" * 32)]
    for k, v in changes:                                              # a changed pin is not taken
        (tmp_path / "drand_x.json").write_text(json.dumps({**doc, "info": {**info, k: v}}), encoding="utf-8")
        with pytest.raises(bc.BeaconError) as e:
            bc.load_pins(tmp_path)
        assert e.value.reason == bc.R_DRAND_CHAIN, k
    for v in ({**info, "public_key": "00"}, {k: x for k, x in info.items() if k != "metadata"}, None, 1):
        (tmp_path / "drand_x.json").write_text(json.dumps({**doc, "info": v}), encoding="utf-8")
        with pytest.raises(bc.BeaconError) as e:
            bc.load_pins(tmp_path)
        assert e.value.reason == bc.R_RECORD, v
    (tmp_path / "drand_x.json").unlink()
    assert bc.load_pins(tmp_path) == bc.Pins()
    for text in (b"no certificate", pem.split(b"-----END")[0], pem.replace(b"MIIIA", b"MIIIA*"), b"\xff" + pem):
        (tmp_path / "nist_x.pem").write_bytes(text)
        with pytest.raises(bc.BeaconError) as e:
            bc.load_pins(tmp_path)
        assert e.value.reason == bc.R_CERT and "unreadable PEM file" in e.value.detail


def as_pem(b: bytes) -> bytes:
    return b"-----BEGIN CERTIFICATE-----\n" + base64.b64encode(b) + b"\n-----END CERTIFICATE-----\n"


def test_certificate_dates() -> None:
    def dates(*a: Any, **k: Any) -> list[str]:
        return [bc.fmt_time(t)[:19] for t in bc.cert_validity(as_pem(fake_cert(b"k", *a, **k)))]
    assert dates(b"491231235959Z", b"500101000000Z") == ["2049-12-31T23:59:59", "1950-01-01T00:00:00"]
    assert dates(b"261021000000Z", b"270320235959Z", version=False) == ["2026-10-21T00:00:00", "2027-03-20T23:59:59"]
    assert dates(b"20500101000000Z", b"20510101000001Z", tag=0x18) == ["2050-01-01T00:00:00", "2051-01-01T00:00:01"]
    for n in (0, 1, 126, 127, 128, 129, 255, 256, 5000):              # lengths written in one byte or in more
        assert dates(b"261021000000Z", b"270320235959Z", issuer=n) == ["2026-10-21T00:00:00", "2027-03-20T23:59:59"]
    # 0x80 is no length: not 128, and not the open end that BER has for it
    exact = next(c for c in (fake_cert(b"k" * n, b"261021000000Z", b"270320235959Z", issuer=0) for n in range(128))
                 if c[1] == 127)
    assert exact[1] == 127
    open_end = b"\x30\x80" + exact[2:] + b"\0"
    real = bc.pem_der((bc.DATA / "nist_5b6386e6.pem").read_bytes())
    bad = [fake_cert(b"k", b"261321000000Z", b"270320235959Z"), fake_cert(b"k", b"2610210000Z", b"270320235959Z"),
           fake_cert(b"k", b"261021000000Z", b"270320235959Z")[:-1], open_end, real[:-1], real[:200], b"", b"\x30", b"\x30\x00"]
    for b in bad:
        with pytest.raises(bc.BeaconError) as e:
            bc.cert_validity(as_pem(b))
        assert e.value.reason == bc.R_CERT and "unreadable certificate" in e.value.detail


def test_hex_is_nothing_but_pairs_of_digits() -> None:
    read: Callable[..., bytes] = getattr(bc, "_hx")
    assert read("00fF", "x", 2) == read("00fF", "x", 1, 2) == b"\0\xff" and read("", "x") == b""
    for v in ("0", "00 0", "0 00", " 00f", "00ff\n", "0x00", "\u0660\u0660", b"00", None, 0):
        with pytest.raises(bc.BeaconError) as e:
            read(v, "x")
        assert e.value.reason == bc.R_RECORD and "x is not hex" in e.value.detail, v
    with pytest.raises(bc.BeaconError, match="x is not hex of 1 or 3 bytes"):
        read("00ff", "x", 1, 3)


def test_json_with_two_meanings_or_none_is_refused() -> None:
    assert bc.load_object('{"a": 1}', "x") == bc.load_object(b'{"a": 1}', "x") == {"a": 1}
    assert bc.load_object('{"a": 18446744073709551615}', "x") == {"a": (1 << 64) - 1}
    for data in ('{"a": 1, "a": 1}', '{"b": {"a": 1, "a": 2}}', '{"a": NaN}', '{"a": -Infinity}', "[" * 200000, "{", "",
                 "[]", "1", "null", b"\xff", '\ufeff{"a": 1}'.encode(), '{"a": 1}'.encode("utf-16"),
                 '{"a": ' + "1" * 21 + "}"):
        with pytest.raises(bc.BeaconError) as e:
            bc.load_object(data, "the text")
        assert e.value.reason == bc.R_RECORD and e.value.detail.startswith("the text"), data[:20]


def nested(depth: int, a: str, b: str) -> str:
    return a * depth + "1" + b * depth


NESTS = (("[", "]"), ('{"a":', "}"))


def test_nesting_ends_at_a_fixed_depth_not_at_that_of_the_parser() -> None:
    assert bc.MAX_NESTING == 16
    for a, b in NESTS:
        for more, ok in ((14, True), (15, True), (16, False), (17, False), (3000, False), (30000, False),
                         (45000, False), (57000, False), (200000, False)):      # and one level for the object itself
            text = '{"x": 1, "k": ' + nested(more, a, b) + ', "y": [[]]}'
            if ok:
                assert bc.load_object(text, "t")["x"] == 1
                continue
            with pytest.raises(bc.BeaconError) as e:
                bc.load_object(text, "t")
            assert e.value.reason == bc.R_RECORD and e.value.detail.startswith("t: "), (more, a)
    for text in ('{"k": ' + nested(14, "[", "]").replace("1", "[]") + "}",):    # an empty list is a level as well
        assert bc.load_object(text, "t")
    with pytest.raises(bc.BeaconError, match="more than 16 levels"):
        bc.load_object('{"k": ' + nested(15, "[", "]").replace("1", "[]") + "}", "t")


def test_a_changed_field_never_agrees_and_never_crashes(tmp_path: Path) -> None:
    """Every field of a good record, in the commitment, the witness and the raw answers, is left out or replaced by
    values of another type, size or sign. Only the uri of a list value is not covered: NIST does not sign it and
    nothing here reads it."""
    w = World(tmp_path)
    _, _, _, rec = good(w)
    raw = ("nist_pulse", "nist_previous", "drand_round")
    tree: Table = {**rec, **{k: json.loads(rec[k]) for k in raw}}
    paths: list[list[Any]] = []

    def walk(v: Any, at: list[Any]) -> None:
        if at:
            paths.append(at)
        for k in v if hasattr(v, "keys") else range(len(v)) if hasattr(v, "append") else ():
            walk(v[k], [*at, k])

    walk(tree, [])
    values: list[Any] = [None, True, -1, 0, 7, 1 << 64, 10 ** 4000, 1.5, "", "x", "00", "0" * 129, "\ud800", [], {},
                         [None], "9999-12-31T23:59:59Z", "2026-12-19T04:00:00"]
    gone, n = object(), 0
    for path in paths:
        if path[-1] == "uri" and "listValues" in path:
            continue
        for v in [gone, *values]:
            t = copy.deepcopy(tree)
            tgt: Any = t
            for k in path[:-1]:
                tgt = tgt[k]
            if v is not gone and type(tgt[path[-1]]) is type(v) and tgt[path[-1]] == v:
                continue
            if v is gone:
                del tgt[path[-1]]
            else:
                tgt[path[-1]] = v
            r: Table = {**t, **{k: json.dumps(t[k]) for k in raw if k in t}}
            found = bc.verify_record(r, w.pins, w.ver)
            assert found, (path, v)
            n += 1
            if isinstance(r.get("commitment"), dict) and path[0] in ("commitment", *raw) and len(path) > 1:
                try:                                                  # and with a fresh id: no seed from a bad form
                    cid = bc.commitment_id(r["commitment"])
                except ValueError:
                    continue
                wit = w.witness(cid, bc.fmt_time(T_TARGET - timedelta(minutes=4)))
                bc.verify_record({**r, "commitment_id": cid, "witness": wit}, w.pins, w.ver)
    assert n > 1500, n


def test_a_pulse_of_another_form_is_refused_although_it_is_signed(tmp_path: Path) -> None:
    w = World(tmp_path)
    body, wit, ps, _ = good(w)
    dr = w.round(int(body["drand"]["round"]))

    def draw(p: Table, prev: Table = ps[104], dr: Table = dr) -> list[str]:
        found: list[str] = bc.make_draw_record(body, wit, json.dumps({"pulse": p}), json.dumps(prev), json.dumps(dr),
                                               w.pins, w.ver)["findings"]
        return found

    assert draw(ps[105]) == []                                        # an answer without the wrapper is read as well
    cases: list[tuple[Table, str]] = [
        ({"version": "2.1"}, "pulse: version, cipher suite"), ({"cipherSuite": 1}, "pulse: version, cipher suite"),
        ({"period": 1000}, "pulse: version, cipher suite"), ({"pulseIndex": 105.0}, "pulseIndex is not an unsigned 64"),
        ({"chainIndex": True}, "chainIndex is not an unsigned"), ({"statusCode": 1 << 32}, "statusCode is not an unsigned 32"),
        ({"listValues": ps[105]["listValues"][::-1]}, "the list values are not"),
        ({"listValues": ps[105]["listValues"][:4]}, "the list values are not"),
        ({"localRandomValue": "55" * 63}, "localRandomValue is not hex of 64 bytes")]
    for change, detail in cases:
        p = {**ps[105], **change}
        try:
            w.seal(p)
        except bc.BeaconError:
            pass
        assert any(f.startswith(bc.R_RECORD) and detail in f for f in draw(p)), (change, draw(p))
    assert any("previous pulse: version" in f for f in draw(ps[105], prev=w.seal({**ps[104], "version": "2.1"})))
    lying = {**ps[104], "statusCode": 1}
    assert draw(ps[105], prev=lying) == [f"{bc.R_OUTPUT}: previous pulse 104"]
    # another pulse with the right number, or the right pulse of another chain, does not chain
    assert [f for f in draw(ps[105], prev=w.seal({**ps[104], "statusCode": 1})) if f.startswith(bc.R_CHAIN)]
    for k, v in (("chainIndex", 1), ("pulseIndex", 103)):
        prev = w.seal({**ps[104], k: v})
        p = copy.deepcopy(ps[105])
        p["listValues"][0]["value"] = prev["outputValue"]
        assert draw(w.seal(p), prev=prev) == [f"{bc.R_CHAIN}: pulse 105 does not chain to {prev['pulseIndex']}"]
    # a right number on another chain is another pulse
    p = w.seal({**ps[105], "chainIndex": 1})
    assert f"{bc.R_PULSE}: got chain 1 pulse 105, committed 2 105" in draw(p, prev=w.seal({**ps[104], "chainIndex": 1}))
    for change, detail in (({"round": dr["round"] + 0.0}, "round is not an unsigned"), ({"signature": 5}, "drand signature"),
                           ({"randomness": "77" * 31}, "randomness is not hex of 32")):
        assert any(detail in f for f in draw(ps[105], dr={**dr, **change})), change
    # the certificate has to be valid at the pulse, to the second
    for a, b, ok in ((b"261219040000Z", b"261219040000Z", True), (b"261219040001Z", b"270320235959Z", False),
                     (b"261021000000Z", b"261219035959Z", False)):
        w.pins.nist_certs[w.cid] = as_pem(fake_cert(b"k", a, b))
        w.pem = w.pins.nist_certs[w.cid]
        assert [f.split(":")[0] for f in draw(ps[105])] == ([] if ok else [bc.R_CERT_DATES])


def test_numbers_fill_their_bytes_and_no_more(tmp_path: Path) -> None:
    """Each number of the two serializations, at the largest value its bytes hold and one above it."""
    p = World(tmp_path).pulse(1, T_TARGET, b"\1" * 64, b"\1" * 64, "22" * 64)
    info: Table = bc.load_pins().drand_chains[bc.QUICKNET]
    signed: Callable[[Table], object] = bc.nist_signed_bytes
    cases: list[tuple[Callable[[Table], object], Table, str, int]] = [
        *((signed, p, k, 32) for k in ("cipherSuite", "period", "statusCode")), (signed, p, "chainIndex", 64),
        (signed, p, "pulseIndex", 64), (lambda ext: signed({**p, "external": ext}), p["external"], "statusCode", 32),
        (bc.drand_chain_hash, info, "period", 32), (bc.drand_chain_hash, info, "genesis_time", 63)]
    for write, at, k, bits in cases:
        assert write({**at, k: (1 << bits) - 1}) != write({**at, k: 0})
        for v in (1 << bits, -1):
            with pytest.raises(bc.BeaconError, match=f"{k} is not an unsigned {bits}-bit integer"):
                write({**at, k: v})


def test_chronology_to_the_second(tmp_path: Path) -> None:
    w = World(tmp_path)
    body, _, ps, _ = good(w)

    def draw(at: str = "2026-12-19T03:56:00.000Z", rnd: int = 0, **change: Any) -> list[str]:
        b, _ = recommit(w, body, **change)
        rec = bc.make_draw_record(b, w.witness(bc.commitment_id(b), at), json.dumps(ps[105]), json.dumps(ps[104]),
                                  json.dumps(w.round(rnd or b["drand"]["round"])), w.pins, w.ver)
        assert (rec["seed"] is None) == bool(rec["findings"]) == (rec["status"] == "refused")
        return sorted({f.split(":")[0] for f in rec["findings"]})

    latest = "2026-12-19T03:54:00.000Z"
    assert body["latest_nist"]["timeStamp"] == latest
    assert draw() == draw(created_at=latest) == draw(created_at="2026-12-19T03:59:59.999Z") == []
    assert draw(created_at="2026-12-19T03:53:59.999Z") == [bc.R_BEFORE]
    assert draw(created_at="2026-12-19T04:00:00.000Z") == [bc.R_AFTER]
    assert draw(latest_nist__pulse=104) == [] and draw(latest_nist__pulse=105) == [bc.R_AFTER]
    assert draw(latest_nist__chain=1) == [bc.R_AFTER]
    assert draw(latest_nist__timeStamp="2026-12-19T04:00:00.000Z", created_at="2026-12-19T04:00:00.000Z") == [bc.R_AFTER]
    assert draw(at="2026-12-19T03:59:59.999Z") == [] and draw(at="2026-12-19T04:00:00.000Z") == [bc.R_WITNESS]
    # public by 04:02:00: the round of that very second is the first one allowed
    first = bc.drand_round_at_or_after(w.info, T_TARGET + timedelta(minutes=2))
    assert bc.drand_round_time(w.info, first) == T_TARGET + timedelta(minutes=2)
    assert draw(drand__round=first) == [] and draw(drand__round=first - 1) == [bc.R_ORDER]
    assert draw(drand__chain_hash="cd" * 32) == [bc.R_DRAND_CHAIN]
    assert draw(drand__chain_hash=next(iter(bc.KNOWN_CHAINED))) == [bc.R_CHAINED]
    assert draw(drand__scheme="pedersen-bls-chained") == [bc.R_CHAINED]
    assert draw(nist__certificate_id="00" * 64) == [bc.R_CERT]
    assert draw(schema="custodes.beacon-commit/2") == [bc.R_RECORD]


def test_only_true_from_a_verifier_and_only_the_witnessed_time_count(tmp_path: Path) -> None:
    w = World(tmp_path)
    body, wit, ps, rec = good(w)

    def truthy(*a: object) -> Any:
        return 1

    def no_zone(kind: str, digest: str, receipt: bytes) -> datetime:
        return datetime(2026, 12, 19, 3, 56)

    def no_word(kind: str, digest: str, receipt: bytes) -> datetime:
        raise bc.BeaconError("receipt too old")

    def verify(rec: Table = rec, **v: Any) -> list[str]:
        return [f.line() for f in bc.verify_record(rec, w.pins, dataclasses.replace(w.ver, **v))]

    assert verify() == []
    assert verify(nist=truthy) == [f"{bc.R_NIST_SIG}: the signature does not verify"]
    assert verify(drand=truthy) == [f"{bc.R_DRAND_SIG}: the signature does not verify"]
    defaults = bc.Verifiers()
    assert verify(nist=defaults.nist)[0].startswith(bc.R_NIST_SIG_UNAVAILABLE)
    assert verify(drand=defaults.drand)[0].startswith(bc.R_DRAND_SIG_UNAVAILABLE)
    assert verify(witness=defaults.witness)[0].startswith(f"{bc.R_WITNESS}: witness verifier unavailable")
    later = {**wit, "claimed_time": "2026-12-19T03:55:59.000Z"}
    assert verify({**rec, "witness": later}) == [f"{bc.R_WITNESS}: the receipt's time is not the claimed time"]
    assert verify({**rec, "witness": {**wit, "kind": "other"}}) == [f"{bc.R_WITNESS}: receipt does not verify"]
    assert verify({**rec, "witness": 5}) == [f"{bc.R_WITNESS}: witness is not an object"]
    # a verifier that answers with something that is no time with a zone has not attested a time
    assert verify(witness=no_zone)[-1].startswith(f"{bc.R_RECORD}: TypeError")
    assert verify(witness=no_word)[0] == f"{bc.R_WITNESS}: receipt too old"
    # a certificate that only the commitment names is not a pinned one
    assert [f.reason for f in bc.verify_record(rec, bc.Pins({}, w.pins.drand_chains), w.ver)] == [bc.R_CERT]
    # the record's own words count as well
    for change in ({"status": "refused"}, {"findings": ["x"]}):
        assert verify({**rec, **change})[0].startswith(bc.R_RECORD), change
    assert verify({**rec, "seed": None}) == [f"{bc.R_SEED}: the record holds no seed"]
    assert verify({**rec, "more": 1}) == [f"{bc.R_RECORD}: draw record: missing [], not expected ['more']"]
    assert verify({**rec, "schema": "x"}) == [f"{bc.R_RECORD}: schema"]
    # the group key, the certificate and the messages that the verifiers are asked about
    asked: list[tuple[Any, ...]] = []

    def ask(*a: Any) -> bool:
        asked.append(a)
        return True

    assert verify(nist=ask, drand=ask) == []
    p, dr = ps[105], json.loads(rec["drand_round"])
    assert asked == [(w.pem, bc.nist_signed_bytes(p), bytes.fromhex(p["signatureValue"])),
                     (bytes.fromhex(w.info["public_key"]), hashlib.sha256(dr["round"].to_bytes(8, "big")).digest(),
                      bytes.fromhex(dr["signature"]))]
    assert body["drand"]["round"] == dr["round"]


def test_commit_targets_and_refusals(tmp_path: Path) -> None:
    w = World(tmp_path)
    t_last = T_TARGET - timedelta(minutes=6)
    latest = w.pulse(99, t_last, b"\0" * 64, b"\0" * 64, "33" * 64)

    def make(created: timedelta, lead: int = 1, gap: int = 120, **change: Any) -> Table:
        kw: Table = {"domain": bc.DOMAIN_N6, "commit": "AB" * 20, "purpose_sha256": "CD" * 32, "purpose_name": "x",
                     "latest_nist": latest, "lead_pulses": lead, "drand_info": w.info, "min_gap_s": gap,
                     "created_at": t_last + created, "pins": w.pins}
        return bc.make_commitment(**{**kw, **change})

    for sec, lead, pulse in ((0.0, 1, 100), (59.999, 1, 100), (60.0, 1, 101), (77.0, 3, 103), (86400.0, 1, 1540)):
        b = make(timedelta(seconds=sec), lead)
        t = t_last + timedelta(minutes=pulse - 99)
        assert (b["nist"]["pulse"], b["nist"]["expected_time"]) == (pulse, bc.fmt_time(t)), sec
        assert t > t_last + timedelta(seconds=sec)
        r = bc.drand_round_time(w.info, b["drand"]["round"])
        assert t + timedelta(seconds=120) <= r < t + timedelta(seconds=123)
        assert b["drand"]["expected_time"] == bc.fmt_time(r)
    b = make(timedelta(0))
    assert (b["commit"], b["purpose_sha256"], b["min_gap_s"], b["schema"]) == ("ab" * 20, "cd" * 32, 120, bc.SCHEMA_COMMIT)
    assert b["latest_nist"] == {"chain": 2, "pulse": 99, "timeStamp": "2026-12-19T03:54:00.000Z",
                                "outputValue": latest["outputValue"]}
    assert b["nist"]["chain"] == 2 and b["drand"]["scheme"] == bc.UNCHAINED_SCHEME
    assert make(timedelta(0), commit="ab" * 32)["commit"] == "ab" * 32
    one = timedelta(minutes=1)
    late = {**w.pins.nist_certs, w.cid: as_pem(fake_cert(b"k", b"261021000000Z", b"261219035500Z"))}
    expiring = bc.Pins(late, w.pins.drand_chains)
    assert make(timedelta(0), pins=expiring)["nist"]["pulse"] == 100
    cases: list[tuple[Table, str, str]] = [
        ({"created": -timedelta(milliseconds=1)}, bc.R_BEFORE, "clock says 2026-12-19T03:53:59.999Z"),
        ({"created": one, "lead": 0}, bc.R_RECORD, "at least one pulse"),
        ({"created": one, "lead": 1 << 64}, bc.R_RECORD, "OverflowError"),
        ({"created": one, "gap": 119}, bc.R_ORDER, "shorter than the assumed NIST publication lag (120 s)"),
        ({"created": one, "gap": 1 << 64}, bc.R_RECORD, "OverflowError"),
        ({"created": one, "pins": expiring}, bc.R_CERT_DATES, "pulse 2026-12-19T03:56:00.000Z"),
        ({"created": one, "commit": "ae804d5"}, bc.R_RECORD, "the full hash is needed"),
        ({"created": one, "commit": "HEAD"}, bc.R_RECORD, "the full hash is needed"),
        ({"created": one, "purpose_sha256": "cd"}, bc.R_RECORD, "purpose_sha256"),
        ({"created": one, "purpose_name": "\udc80"}, bc.R_RECORD, "surrogates"),
        ({"created": one, "latest_nist": {**latest, "outputValue": "00" * 64}}, bc.R_OUTPUT, "latest pulse 99"),
        ({"created": one, "latest_nist": {**latest, "outputValue": None}}, bc.R_RECORD, "outputValue"),
        ({"created": one, "latest_nist": w.seal({**latest, "period": 0})}, bc.R_RECORD, "latest pulse: version"),
        ({"created": one, "latest_nist": w.seal({**latest, "timeStamp": "2026-12-19"})}, bc.R_RECORD, "not a time"),
        ({"created": one, "latest_nist": {}}, bc.R_RECORD, "external"),
        ({"created": one, "drand_info": {}}, bc.R_CHAINED, ""),
        ({"created": one, "drand_info": {**w.info, "period": 1}}, bc.R_DRAND_CHAIN, "differs from the pinned info"),
        ({"created": one, "pins": bc.Pins(w.pins.nist_certs, {FAKE_DRAND: {**w.info, "schemeID": "x"}})}, bc.R_CHAINED,
         "")]
    for kw, reason, detail in cases:
        with pytest.raises(bc.BeaconError) as e:
            make(**kw)
        assert e.value.reason == reason and detail in e.value.detail, (kw, str(e.value))


# Refusals stand in stored records and logs by these words, so the words are held as well.
REASONS = {
    "R_DOMAIN": "unknown domain",
    "R_RECORD": "malformed record",
    "R_ALTERED": "commitment altered",
    "R_PULSE": "pulse other than the committed one",
    "R_ROUND": "round other than the committed one",
    "R_CHAINED": "chained drand target refused",
    "R_DRAND_CHAIN": "drand chain not pinned",
    "R_CERT": "NIST certificate not pinned",
    "R_CERT_DATES": "NIST certificate not valid at the pulse time",
    "R_NIST_SIG": "bad NIST signature",
    "R_NIST_SIG_UNAVAILABLE": "NIST signature verifier unavailable",
    "R_DRAND_SIG": "bad drand signature",
    "R_DRAND_SIG_UNAVAILABLE": "drand signature verifier unavailable",
    "R_OUTPUT": "NIST outputValue does not match its pulse",
    "R_CHAIN": "broken NIST chain link",
    "R_PRECOMMIT": "broken NIST precommitment link",
    "R_RANDOMNESS": "drand randomness does not match its signature",
    "R_BEFORE": "commitment dated before its recorded latest pulse",
    "R_AFTER": "commitment made after the target pulse was published",
    "R_WITNESS": "commitment not witnessed before target",
    "R_ORDER": "drand round published before the NIST pulse",
    "R_SEED": "seed is not the derived seed",
    "R_UNREPORTED": "logged commitment missing from the report",
    "R_MISSTATED": "report misstates a campaign",
    "R_LOG": "commitments log altered",
    "R_CUT": "commitments log ends in an unfinished line",
    "R_BUSY": "commitments log locked by another process",
    "R_NO_LOG": "no commitment has been logged",
    "R_IN_CHECKOUT": "commitments log inside the checkout",
    "R_EVENT": "malformed event",
    "R_UNKNOWN": "commitment not in the log",
    "R_REPEATED": "commitment already in the log",
    "R_CLOSED": "campaign already closed",
    "R_UNLOGGED": "record and log disagree",
}
CLI_REASONS = {
    "R_HOST": "host outside the two beacons",
    "R_ANSWER": "unusable beacon answer",
    "R_UNREACHABLE": "beacon value not available",
    "R_COMMIT": "pinned commit unknown",
    "R_SIZE": "file too large",
    "R_EXISTS": "output file exists",
    "R_FILE": "file cannot be read or written",
}


def test_constants_that_a_record_rests_on() -> None:
    """The names and numbers that stand in stored records or decide a check, written out a second time."""
    assert (bc.SCHEMA_COMMIT, bc.SCHEMA_DRAW, bc.SCHEMA_LOG, bc.SCHEMA_REPORT) == tuple(
        f"custodes.beacon-{n}/1" for n in ("commit", "draw", "log", "report"))
    assert bc.KNOWN_CHAINED == {"8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce"}
    assert bc.QUICKNET == "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
    assert (bc.UNCHAINED_SCHEME, bc.NIST_FORM, bc.NIST_PUBLICATION_PERIODS) == \
        ("bls-unchained-g1-rfc9380", ("2.0", 0, 60000), 2)
    assert (bc.NIST_BASE, bc.DRAND_BASE) == ("https://beacon.nist.gov/beacon/2.0", "https://api.drand.sh")
    assert bc.ZERO == "0" * 64 and bc.LOCK_WAIT_S == 30.0
    assert bc.DEFAULT_LOG == Path.home() / ".local" / "share" / "custodes" / "beacon" / "commitments.jsonl"
    for mod, table in ((bc, REASONS), (cli, CLI_REASONS)):
        assert {k: v for k, v in vars(mod).items() if k.startswith("R_")} == table
    assert len({*REASONS.values(), *CLI_REASONS.values()}) == len(REASONS) + len(CLI_REASONS)   # no two read the same
    # sizes and times that bound what the commands read and wait for
    assert (cli.MAX_ANSWER, cli.MAX_ANSWER_S, cli.MAX_RECEIPT, cli.MAX_RECORD) == (262144, 60.0, 1048576, 8388608)
    assert cli.ALLOWED_HOSTS == ("https://beacon.nist.gov/", "https://api.drand.sh/")
    for v, name in ((bc.Finding("a", "b"), "reason"), (bc.Verifiers(), "nist"), (bc.Pins(), "nist_certs")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(v, name, None)
    assert str(bc.BeaconError("a", "b")) == "a: b" and str(bc.BeaconError("a")) == "a"


# ----------------------------------------------------------------------------------------- the command line

class Net:
    """Answers of the two beacons without a network, and a clock that only `sleep` moves."""

    def __init__(self, w: World, monkeypatch: pytest.MonkeyPatch, trusted: bool = True) -> None:
        self.t = T_TARGET - timedelta(minutes=4, seconds=50)
        self.answers: Mapping[str, str | bc.BeaconError] = {}
        self.asked: list[str] = []
        self.on_sleep: list[Callable[[], object]] = []
        monkeypatch.setattr(cli, "fetch", self.fetch)
        monkeypatch.setattr(cli, "now", lambda: self.t)
        monkeypatch.setattr(time, "sleep", self.sleep)
        monkeypatch.setattr(bc, "load_pins", lambda: w.pins)
        if trusted:
            monkeypatch.setattr(cli, "VERIFIERS", w.ver)

    def fetch(self, url: str) -> str:
        self.asked.append(url)
        a = self.answers.get(url, cli.NotYet(cli.R_UNREACHABLE, f"{url}: HTTP 404"))
        if isinstance(a, bc.BeaconError):
            raise a
        return a

    def sleep(self, s: float) -> None:
        self.t += timedelta(seconds=s)
        while self.on_sleep:
            self.on_sleep.pop(0)()


class Campaign:
    """One campaign through the commands: `commit` has run, the pulses and the round can be fetched."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                 trusted: bool = True) -> None:
        self.w, self.tmp, self.capsys = World(tmp), tmp, capsys
        self.net = Net(self.w, monkeypatch, trusted)
        _, _, self.pulses, _ = good(self.w)
        self.latest = self.w.pulse(99, T_TARGET - timedelta(minutes=6), b"\1" * 64, b"\1" * 64, "33" * 64)
        self.log = tmp / "out" / "log.jsonl"
        self.purpose = tmp / "ops.toml"
        self.purpose.write_bytes(b"ops")
        answers = {f"{bc.NIST_BASE}/pulse/last": json.dumps({"pulse": self.latest}),
                   f"{bc.DRAND_BASE}/{bc.QUICKNET}/info": json.dumps(self.w.info)}
        self.net.answers = answers
        self.printed = self.run("commit", "--purpose", str(self.purpose), "--commit", "ab" * 20, "--lead", "5")
        assert self.printed[0] == 0, self.printed
        (self.cid, c), = bc.campaigns(bc.read_log(self.log)).items()
        self.body: Table = c["commitment"]
        for i in (104, 105):
            answers[f"{bc.NIST_BASE}/chain/2/pulse/{i}"] = json.dumps({"pulse": self.pulses[i]})
        r = self.body["drand"]["round"]
        answers[f"{bc.DRAND_BASE}/{FAKE_DRAND}/public/{r}"] = json.dumps(self.w.round(r))

    def run(self, *argv: str) -> tuple[int, str, str]:
        log = [] if "--log" in argv or argv[0] == "verify" else ["--log", str(self.log)]
        rc = cli.main([*argv, *log])
        o = self.capsys.readouterr()
        return rc, o.out, o.err

    def witness(self, t: str = "2026-12-19T03:56:00.000Z", *more: str) -> tuple[int, str, str]:
        f = self.tmp / "receipt"
        f.write_bytes(base64.b64decode(self.w.witness(self.cid, t)["receipt_b64"]))
        return self.run("witness", "--id", self.cid, "--kind", "throwaway", "--receipt", str(f), "--claimed-time", t, *more)

    def state(self) -> Table:
        return bc.campaigns(bc.read_log(self.log))[self.cid]


def test_a_campaign_through_the_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    assert (c.body["nist"]["pulse"], c.body["purpose_name"]) == (105, "ops.toml")
    r = c.body["drand"]["round"]
    assert c.printed[1].splitlines() == [
        f"commitment {c.cid}", "  NIST chain 2 pulse 105 expected 2026-12-19T04:00:00.000Z",
        f"  drand quicknet round {r} at 2026-12-19T04:03:00.000Z",
        "  latest NIST pulse at commit: 99 (2026-12-19T03:54:00.000Z)", f"  log    {c.log}",
        f"  record {c.log.parent / 'commitments' / c.cid}.json (a copy; the log holds the same)",
        f"Nothing has to be done with it now. {bc.NO_SEED_TODAY}",
        "Once there is a witness service, two steps of the operator follow here, before the target pulse:",
        f"  1. register the sha256 {c.cid} with the witness and store its receipt with `beacon.py witness`;",
        "  2. publish the record file as a signed commit of its own, through a pull request.",
        "This program signs, registers and pushes nothing."]
    assert c.body["purpose_sha256"] == hashlib.sha256(b"ops").hexdigest()
    copy_ = c.log.parent / "commitments" / f"{c.cid}.json"
    assert hashlib.sha256(copy_.read_bytes()[:-1]).hexdigest() == c.cid
    rc, out, _ = c.witness()
    assert rc == 0 and "it was not checked" in out and "takes the place" not in out
    assert "takes the place of the receipt stored before" in c.witness("2026-12-19T03:57:00.000Z")[1]
    rc, out, err = c.run("draw", "--id", c.cid)
    record = c.log.parent / "draws" / f"{c.cid}.json"
    rec: Table = json.loads(record.read_text(encoding="utf-8"))
    assert rc == 0 and out == f"DRAWN {c.cid[:16]} seed {rec['seed']}\n  record {record}\n"
    assert record.read_text(encoding="utf-8") == json.dumps(rec, indent=1, sort_keys=True) + "\n"
    assert "waiting until 2026-12-19T04:00:00.000Z" in err and c.net.t > T_TARGET + timedelta(minutes=3)
    assert rec["seed"] == bc.seed_of(rec) and rec["witness"]["claimed_time"] == "2026-12-19T03:57:00.000Z"
    assert c.state()["status"] == "completed"
    rc, out, _ = c.run("verify", str(record))
    assert rc == 0 and out.startswith(f"AGREE seed {rec['seed']}\n") and "only asked with --log" in out
    rc, out, _ = c.run("verify", str(record), "--log", str(c.log))
    assert rc == 0 and "the log names this record" in out
    record.write_bytes(record.read_bytes() + b" ")                    # the same record in other bytes
    rc, out, _ = c.run("verify", str(record), "--log", str(c.log))
    assert rc == 1 and out.startswith(f"REFUSE\n  - {bc.R_UNLOGGED}: ")
    rc, out, _ = c.run("verify", str(record), "--log", str(tmp_path / "none"))
    assert rc == 1 and "the log has no commitment" in out
    rc, out, _ = c.run("report")
    assert rc == 0 and out == json.dumps(bc.build_report(bc.read_log(c.log)), indent=1) + "\n"
    rep = tmp_path / "report.json"
    rep.write_text(out, encoding="utf-8")
    assert c.run("report", "--check", str(rep))[:2] == (0, "REPORT COMPLETE\n")
    rep.write_text(out.replace("completed", "refused"), encoding="utf-8")
    rc, out, _ = c.run("report", "--check", str(rep))
    assert rc == 1 and out.endswith("REPORT REFUSED\n") and bc.R_MISSTATED in out
    # closed: no command takes another event, and nothing is asked of the beacons
    before, asked = c.log.read_bytes(), len(c.net.asked)
    for r in (c.witness(), c.run("draw", "--id", c.cid), c.run("abandon", "--id", c.cid, "--reason", "x")):
        assert r[0] == 1 and r[2] == f"REFUSED: {bc.R_CLOSED}: {c.cid[:16]} is completed\n", r
    assert c.log.read_bytes() == before and len(c.net.asked) == asked


def test_the_commands_refuse_what_the_log_cannot_take(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    before = c.log.read_bytes()
    receipt = tmp_path / "r"
    receipt.write_bytes(b"r")
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    big = tmp_path / "big"
    big.write_bytes(b"0" * (cli.MAX_RECEIPT + 1))
    wit = ("--kind", "k", "--claimed-time", "2026-12-19T03:56:00Z", "--receipt")
    refused: list[tuple[tuple[str, ...], str]] = [
        (("abandon", "--id", "bbbb", "--reason", "typo"), bc.R_UNKNOWN),
        (("abandon", "--id", c.cid[:16], "--reason", "typo"), bc.R_UNKNOWN),
        (("abandon", "--id", "", "--reason", "typo"), bc.R_UNKNOWN),
        (("abandon", "--id", c.cid, "--reason", ""), bc.R_EVENT),
        (("abandon", "--id", c.cid, "--reason", "\udc80"), bc.R_EVENT),
        (("witness", "--id", "bbbb", *wit, str(receipt)), bc.R_UNKNOWN),
        (("witness", "--id", c.cid, *wit, str(empty)), bc.R_EVENT),
        (("witness", "--id", c.cid, *wit, str(big)), cli.R_SIZE),
        (("witness", "--id", c.cid, *wit, str(tmp_path)), cli.R_FILE),
        (("witness", "--id", c.cid, *wit, str(tmp_path / "none")), cli.R_FILE),
        (("draw", "--id", "bbbb"), bc.R_UNKNOWN),
        (("commit", "--purpose", str(tmp_path / "none")), cli.R_FILE),
        (("commit", "--purpose", str(c.purpose), "--commit", "ab" * 20, "--lead", "5"), bc.R_REPEATED),
        (("commit", "--purpose", str(c.purpose), "--commit", "HEAD"), bc.R_RECORD),
        (("report", "--log", str(tmp_path / "none")), bc.R_NO_LOG),
        (("report", "--log", str(tmp_path)), cli.R_FILE),
        (("verify", str(tmp_path / "none")), cli.R_FILE), (("verify", str(receipt)), bc.R_RECORD),
        (("report", "--check", str(receipt)), bc.R_RECORD)]
    for argv, reason in refused:
        rc, out, err = c.run(*argv)
        assert rc == 1 and err.startswith(f"REFUSED: {reason}: ") and out == "", (argv, rc, out, err)
        assert c.log.read_bytes() == before
    for t in ("2026-12-19T04:00:00.000Z", "2026-12-20T00:00:00Z"):
        assert c.witness(t)[2] == f"REFUSED: {bc.R_WITNESS}: claimed time {t}, target pulse 2026-12-19T04:00:00.000Z\n"
    assert "time without zone" in c.run("witness", "--id", c.cid, "--kind", "k", "--receipt", str(receipt),
                                        "--claimed-time", "2026-12-19T03:56:00")[2]
    inside = REPO / "never_written.jsonl"
    rc, _, err = c.run("abandon", "--id", c.cid, "--reason", "x", "--log", str(inside))
    assert rc == 1 and bc.R_IN_CHECKOUT in err and not inside.exists()
    assert (cli.seconds("0"), cli.seconds("1e7")) == (0.0, 1e7)
    (tmp_path / "limit").write_bytes(b"12345")
    assert cli.read_limited(str(tmp_path / "limit"), 5) == b"12345"
    with pytest.raises(bc.BeaconError, match=f"^{cli.R_SIZE}: .*limit: more than 4 bytes$"):
        cli.read_limited(str(tmp_path / "limit"), 4)
    for s in ("nan", "inf", "-1", "10000001", "x"):
        with pytest.raises(SystemExit) as e:
            c.run("draw", "--id", c.cid, "--max-wait", s)
        assert e.value.code == 2
    assert c.log.read_bytes() == before
    empty_report = tmp_path / "report.json"
    empty_report.write_text(json.dumps(bc.build_report([])), encoding="utf-8")
    rc, out, _ = c.run("report", "--log", str(tmp_path / "none"), "--check", str(empty_report))
    assert rc == 1 and out.endswith("REPORT REFUSED\n")               # a mistyped log is no complete report
    rc, out, _ = c.run("abandon", "--id", c.cid, "--reason", "r\u00e9sum\u00e9")
    assert rc == 0 and out == f"abandoned {c.cid[:16]}: 'r\\xe9sum\\xe9'\n"
    assert (c.state()["status"], c.state()["reason"]) == ("abandoned", "r\u00e9sum\u00e9")


def test_arguments_that_are_needed_and_the_values_without_them(monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[dict[str, Any]] = []

    def note(a: argparse.Namespace) -> int:
        seen.append(vars(a))
        return 0

    for cmd in ("commit", "witness", "draw", "verify", "abandon", "report"):
        monkeypatch.setattr(cli, f"cmd_{cmd}", note)
    log = str(bc.DEFAULT_LOG)
    calls: list[tuple[list[str], dict[str, Any]]] = [
        (["commit", "--purpose", "p"], {"domain": bc.DOMAIN_N6, "commit": "", "lead": 10, "min_gap": 180, "log": log}),
        (["witness", "--id", "i", "--kind", "k", "--receipt", "r", "--claimed-time", "t"], {"log": log}),
        (["draw", "--id", "i"], {"out": "", "max_wait": 3600.0, "log": log}), (["verify", "f"], {"log": ""}),
        (["abandon", "--id", "i", "--reason", "r"], {"log": log}), (["report"], {"check": "", "log": log})]
    for argv, defaults in calls:
        seen.clear()
        assert cli.main(argv) == 0
        given = {k[2:].replace("-", "_"): v for k, v in zip(argv[1::2], argv[2::2])} or {"record": "f"}
        assert seen == [{"cmd": argv[0], **(given if argv[0] != "report" else {}), **defaults}]
        for i in range(1, len(argv), 2):                              # each argument left out, one at a time
            with pytest.raises(SystemExit) as e:
                cli.main(argv[:i] + argv[i + 2:])
            assert e.value.code == 2, (argv, i)
    for bad in ([], ["seed"], ["commit", "--purpose", "p", "--domain", "x"]):
        with pytest.raises(SystemExit) as e:
            cli.main(bad)
        assert e.value.code == 2, bad
    capsys.readouterr()


def test_a_draw_never_overwrites_and_can_be_repeated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    draws = c.log.parent / "draws"
    out_file = tmp_path / "mine.json"
    out_file.write_text("mine", encoding="utf-8")
    asked = len(c.net.asked)
    rc, _, err = c.run("draw", "--id", c.cid, "--out", str(out_file))
    assert rc == 1 and err == f"REFUSED: {cli.R_EXISTS}: {out_file}\n" and len(c.net.asked) == asked
    # without a receipt: refused, recorded, open for another draw
    for name in (f"{c.cid}.json", f"{c.cid}.2.json"):
        rc, out, _ = c.run("draw", "--id", c.cid)
        assert rc == 1 and f"record {draws / name}\n  - {bc.R_WITNESS}: no witness receipt\n" in out
        s = c.state()
        assert (s["status"], s["reason"]) == ("refused", f"{bc.R_WITNESS}: no witness receipt")
        assert s["record_sha256"] == hashlib.sha256((draws / name).read_bytes()).hexdigest()
    first = (draws / f"{c.cid}.json").read_bytes()
    rec: Table = json.loads(first)
    assert rec["seed"] is None and rec["status"] == "refused"
    # the campaign is closed while the draw waits: no event, no record with a seed is left behind
    c.net.t = T_TARGET - timedelta(minutes=1)
    c.net.on_sleep.append(lambda: cli.main(["abandon", "--id", c.cid, "--reason", "x", "--log", str(c.log)]))
    rc, _, err = c.run("draw", "--id", c.cid)
    assert rc == 1 and bc.R_CLOSED in err and c.state()["status"] == "abandoned"
    assert sorted(p.name for p in draws.iterdir()) == [f"{c.cid}.2.json", f"{c.cid}.json"]
    assert (draws / f"{c.cid}.json").read_bytes() == first and out_file.read_text(encoding="utf-8") == "mine"


def test_a_receipt_stored_while_a_draw_waits_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    c.net.on_sleep.append(c.witness)
    out_file = tmp_path / "new" / "folder" / "record.json"
    rc, out, _ = c.run("draw", "--id", c.cid, "--out", str(out_file))
    assert rc == 0 and f"record {out_file}" in out and c.state()["status"] == "completed"
    assert c.state()["record_sha256"] == hashlib.sha256(out_file.read_bytes()).hexdigest()
    assert not (c.log.parent / "draws").exists()


def test_a_file_that_cannot_be_written_in_full_is_not_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Full(io.FileIO):
        def write(self, b: Any, /) -> int:
            super().write(b[:3])
            raise OSError("no space left")

    def full(self: Path, mode: str) -> Full:
        assert mode == "xb"
        return Full(str(self), "x")

    f = tmp_path / "record.json"
    with monkeypatch.context() as m:
        m.setattr(Path, "open", full)
        with pytest.raises(OSError, match="no space left"):
            cli.write_new(f, b"0123456789")
    assert not f.exists()


def test_a_commitment_without_its_copy_is_still_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    for where, word in (("exists", cli.R_EXISTS), ("blocked", "Error")):
        d = tmp_path / where
        d.mkdir()
        if where == "exists":
            (d / "commitments").mkdir()
            (d / "commitments" / f"{c.cid}.json").write_text("mine", encoding="utf-8")
        else:
            (d / "commitments").write_text("a file, no folder", encoding="utf-8")
        rc, out, _ = c.run("commit", "--purpose", str(c.purpose), "--commit", "ab" * 20, "--lead", "5",
                           "--log", str(d / "log.jsonl"))
        assert rc == 0 and "  no copy of the record was written (" in out and "; the log holds it\n" in out, out
        assert word in out or word == "Error" and "Errno" in out, out
        assert list(bc.campaigns(bc.read_log(d / "log.jsonl"))) == [c.cid]


def test_a_record_whose_event_is_refused_is_taken_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    c.witness()
    write_new = cli.write_new

    def and_close(path: Path, data: bytes) -> None:                   # another process is faster by one step
        write_new(path, data)
        cli.main(["abandon", "--id", c.cid, "--reason", "x", "--log", str(c.log)])

    monkeypatch.setattr(cli, "write_new", and_close)
    rc, out, err = c.run("draw", "--id", c.cid)
    assert rc == 1 and bc.R_CLOSED in err and "seed" not in out
    assert list((c.log.parent / "draws").iterdir()) == []


def test_values_that_cannot_be_fetched_are_unresolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    c.witness()
    good_answers = {u: a for u, a in c.net.answers.items() if isinstance(a, str)}
    urls = [u for u in good_answers if "/105" in u or "/104" in u or "/public/" in u]
    assert len(urls) == 3
    for url in urls:
        c.net.answers = {k: v for k, v in good_answers.items() if k != url}
        c.net.t = T_TARGET
        rc, out, err = c.run("draw", "--id", c.cid, "--max-wait", "100")
        assert rc == 3 and out == "" and f"UNRESOLVED {c.cid[:16]}: no seed: {cli.R_UNREACHABLE}: {url}" in err
        assert c.state()["status"] == "unresolved" and c.state()["reason"].startswith(
            f"a committed beacon value could not be fetched: {cli.R_UNREACHABLE}: {url}")
        assert T_TARGET + timedelta(seconds=180) < c.net.t <= T_TARGET + timedelta(seconds=280)
    c.net.answers = {**good_answers, urls[0]: bc.BeaconError(cli.R_ANSWER, "too long")}
    assert c.run("draw", "--id", c.cid)[0] == 3 and "too long" in c.state()["reason"]
    for text in ("", "<html>busy</html>", "[]", '{"pulse": []}', '{"pulse": {}}', good_answers[urls[0]][:-9], "9" * 5000):
        for url in urls:                                              # an answer that came, but is none: refused
            c.net.answers = {**good_answers, url: text}
            rc, out, _ = c.run("draw", "--id", c.cid)
            assert rc == 1 and out.startswith("REFUSED") and bc.R_RECORD in out, (url, text[:20], out)
    c.net.answers = good_answers
    assert c.run("draw", "--id", c.cid)[0] == 0                       # and the campaign can still be drawn


def test_commit_with_unusable_answers_logs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    c = Campaign(tmp_path, monkeypatch, capsys)
    before, ok = c.log.read_bytes(), dict(c.net.answers)
    argv = ("commit", "--purpose", str(c.purpose), "--commit", "ab" * 20)
    for url in (f"{bc.NIST_BASE}/pulse/last", f"{bc.DRAND_BASE}/{bc.QUICKNET}/info"):
        for a, reason in ((None, cli.R_UNREACHABLE), ("", bc.R_RECORD), ("[]", bc.R_RECORD), ("{}", "")):
            c.net.answers = {k: v for k, v in ok.items() if k != url} if a is None else {**ok, url: a}
            rc, out, err = c.run(*argv)
            assert rc == 1 and out == "" and err.startswith(f"REFUSED: {reason}"), (url, a, err)
            assert c.log.read_bytes() == before
    c.net.answers = ok
    for name, value in (("GIT_DIR", str(tmp_path / "none")), ("PATH", str(tmp_path))):    # no repository; no git
        with monkeypatch.context() as m:
            m.setenv(name, value)
            rc, _, err = c.run("commit", "--purpose", str(c.purpose), "--log", str(tmp_path / "other.jsonl"))
        assert rc == 1 and cli.R_COMMIT in err, name
    # without --commit it is the HEAD of the checkout that the program lies in
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, timeout=60)
    (repo / ".git" / "HEAD").write_text("cd" * 20 + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "ROOT", repo)
    assert cli.head_commit() == "cd" * 20


def test_deeply_nested_values_are_refused_by_every_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    """Python 3.14 parses about 57,000 levels, but printing or writing such a value stops earlier with a
    RecursionError. A report, a record and the answer of a beacon once ended a command in a traceback that way."""
    c = Campaign(tmp_path, monkeypatch, capsys)
    c.witness()
    before, answers = c.log.read_bytes(), dict(c.net.answers)
    f, info = tmp_path / "f.json", f"{bc.DRAND_BASE}/{bc.QUICKNET}/info"
    row = {"commitment_id": c.cid, "status": "@@", "reason": ""}
    rec: Table = json.loads((FIX / "draw_record.json").read_text(encoding="utf-8"))
    for deep in (nested(45000, *NESTS[0]), nested(30000, *NESTS[1]), nested(50000, *NESTS[0])):
        def put(v: Table, deep: str = deep) -> str:
            text = json.dumps(v)
            assert text.count('"@@"') == 1
            return text.replace('"@@"', deep)

        f.write_text(put({"schema": bc.SCHEMA_REPORT, "campaigns": [row]}), encoding="utf-8")
        got = [c.run("report", "--check", str(f))]
        f.write_text(put({**rec, "commitment_id": "@@"}), encoding="utf-8")
        got.append(c.run("verify", str(f), "--log", str(c.log)))
        for name in ("metadata", "hash"):
            c.net.answers = {**answers, info: put({**c.w.info, name: "@@"})}
            got.append(c.run("commit", "--purpose", str(c.purpose), "--commit", "ab" * 20))
        for rc, out, err in got:
            assert (rc, out) == (1, "") and err.startswith(f"REFUSED: {bc.R_RECORD}: "), err[:200]
        assert c.log.read_bytes() == before
    # a drand round of this form is an answer that came: the draw is refused, and its record says why
    url = f"{bc.DRAND_BASE}/{FAKE_DRAND}/public/{c.body['drand']['round']}"
    c.net.answers = {**answers, url: '{"round": ' + nested(45000, *NESTS[0]) + "}"}
    rc, out, _ = c.run("draw", "--id", c.cid)
    assert rc == 1 and out.startswith(f"REFUSED {c.cid[:16]}: no seed") and c.state()["status"] == "refused"


def test_the_clock_of_the_commands_is_that_of_the_computer() -> None:
    a = datetime.now(timezone.utc)
    t = cli.now()
    assert a <= t <= datetime.now(timezone.utc) and t.utcoffset() == timedelta(0)


def test_what_is_printed_says_what_can_be_done_today(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """With the verifiers as they are installed: no seed, and every text says so."""
    c = Campaign(tmp_path, monkeypatch, capsys, trusted=False)
    assert cli.VERIFIERS == bc.Verifiers(bc.nist_verifier_unavailable, bc.drand_verifier_unavailable,
                                         bc.witness_verifier_unavailable)
    out = c.printed[1]
    assert "Nothing has to be done with it now. No seed can be drawn" in out and bc.NO_SEED_TODAY in out
    assert "git" not in out.replace(str(tmp_path), "") and "signs, registers and pushes nothing" in out
    c.witness()
    rc, out, err = c.run("draw", "--id", c.cid)
    assert rc == 1 and out.startswith("REFUSED") and "DRAWN" not in out and bc.NO_SEED_TODAY in err
    rec: Table = json.loads(next((c.log.parent / "draws").iterdir()).read_text(encoding="utf-8"))
    assert rec["seed"] is None and [f.split(":")[0] for f in rec["findings"]] == [
        bc.R_WITNESS, bc.R_NIST_SIG_UNAVAILABLE, bc.R_DRAND_SIG_UNAVAILABLE]
    assert (c.state()["status"], c.state()["reason"]) == ("refused", "; ".join(rec["findings"]))
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    for doc in (text, " ".join((bc.__doc__ or "").split()), " ".join((cli.__doc__ or "").split())):
        assert "NO SEED CAN BE DRAWN WITH WHAT IS INSTALLED TODAY" in doc
        assert "RSA" in doc and "BLS12-381" in doc and "witness service" in doc
        assert "always ends" not in doc
    # a value that cannot be fetched ends a draw with UNRESOLVED, so not every draw ends in a refusal
    assert bc.NO_SEED_TODAY.endswith("No draw ends with a seed.") and "or with UNRESOLVED" in text
    for cmd in ("commit", "witness", "draw", "verify", "abandon", "report"):
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, "--help"])
        assert e.value.code == 0


# ----------------------------------------------------------------------------------------- the network code

class Answer(io.BytesIO):
    """What an opener returns, as far as `fetch` uses it."""


class StubHTTPS(urllib.request.HTTPSHandler):
    """Stands where the network would be, below the redirect handler: url -> (status, headers, body)."""

    def __init__(self, pages: dict[str, tuple[int, dict[str, str], bytes]]) -> None:
        super().__init__()
        self.pages, self.asked = pages, list[tuple[str, dict[str, str]]]()

    def https_open(self, req: urllib.request.Request) -> Any:
        self.asked.append((req.full_url, dict(req.header_items())))
        code, headers, body = self.pages[req.full_url]
        h = email.message.Message()
        for k, v in headers.items():
            h[k] = v
        r = urllib.response.addinfourl(io.BytesIO(body), h, req.full_url, code)
        setattr(r, "msg", "")
        return r


def test_fetch_refuses_other_hosts_and_answers_without_end(monkeypatch: pytest.MonkeyPatch) -> None:
    n, d = "https://beacon.nist.gov/", "https://api.drand.sh/"
    ok = (200, dict[str, str](), b"\xc3\xa9")

    def to(url: str) -> tuple[int, dict[str, str], bytes]:
        return 302, {"Location": url}, b""

    stub = StubHTTPS({n + "a": ok, d + "a": ok, n + "moved": to("/a"), n + "other": to(d + "a"),
                      n + "evil": to("https://beacon.nist.gov.example/a"), n + "plain": to("http://beacon.nist.gov/a"),
                      n + "file": to("file:///etc/passwd"), n + "loop": to("/loop"), n + "404": (404, {}, b"no"),
                      n + "max": (200, {}, b"0" * cli.MAX_ANSWER), n + "over": (200, {}, b"0" * (cli.MAX_ANSWER + 1)),
                      n + "latin": (200, {}, b"\xe9")})
    monkeypatch.setattr(cli, "opener", lambda: urllib.request.build_opener(cli.SameHost, stub))
    assert cli.fetch(n + "a") == cli.fetch(d + "a") == cli.fetch(n + "moved") == "\u00e9"
    assert stub.asked[0][1] == {"User-agent": "beacon-fetch/1", "Host": "beacon.nist.gov"}
    assert len(cli.fetch(n + "max")) == cli.MAX_ANSWER == 262144
    stub.asked.clear()
    for path, reason in {"other": cli.R_HOST, "evil": cli.R_HOST, "plain": cli.R_HOST,
                         "over": cli.R_ANSWER, "latin": cli.R_ANSWER}.items():
        with pytest.raises(bc.BeaconError) as e:
            cli.fetch(n + path)
        assert e.value.reason == reason and not isinstance(e.value, cli.NotYet), path
    assert [u for u, _ in stub.asked] == [n + p for p in ("other", "evil", "plain", "over", "latin")]
    for path in ("404", "loop", "file"):
        with pytest.raises(cli.NotYet) as e:
            cli.fetch(n + path)
        assert "HTTP " in e.value.detail and e.value.reason == cli.R_UNREACHABLE
    stub.asked.clear()
    for url in ("http://beacon.nist.gov/a", "https://beacon.nist.gov.example/a", "https://beacon.nist.gov@example.org/a",
                "file:///etc/passwd", "https://example.org/https://api.drand.sh/", ""):
        with pytest.raises(bc.BeaconError) as e:
            cli.fetch(url)
        assert e.value.reason == cli.R_HOST
    long = "ftp://" + "x" * 5000
    with pytest.raises(bc.BeaconError) as e:
        cli.check_host(long)
    assert e.value.detail == repr(long[:200])                          # as much as a log line can take
    assert stub.asked == []
    # the opener that is really used holds the redirect rule
    monkeypatch.undo()
    assert [type(h) for h in getattr(cli.opener(), "handlers")
            if isinstance(h, urllib.request.HTTPRedirectHandler)] == [cli.SameHost]


def test_a_broken_connection_is_not_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://beacon.nist.gov/a"

    class Opener:
        def __init__(self, does: Callable[[], Any]) -> None:
            self.does = does

        def open(self, req: urllib.request.Request, timeout: float) -> Any:
            assert timeout == 30
            return self.does()

    def fail(e: Exception) -> Callable[[], Any]:
        def f() -> Any:
            raise e
        return f

    class Slow(io.BytesIO):
        def read1(self, size: int | None = -1, /) -> bytes:
            clock[0] += 31.0
            return b"0"

    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    for does, detail in ((fail(urllib.error.URLError("no route")), "no route"), (fail(TimeoutError("slow")), "slow"),
                         (fail(http.client.BadStatusLine("x")), "BadStatusLine"), (lambda: Slow(b""), "within 60 s")):
        monkeypatch.setattr(cli, "opener", lambda: Opener(does))
        with pytest.raises(cli.NotYet) as e:
            cli.fetch(url)
        assert e.value.reason == cli.R_UNREACHABLE and detail in e.value.detail, detail
    assert clock[0] == 62.0

    class Exact(io.BytesIO):
        def read1(self, size: int | None = -1, /) -> bytes:
            clock[0] = 160.0
            return super().read1(size)

    clock[0] = 100.0                                                   # whole at the last second that is allowed
    monkeypatch.setattr(cli, "opener", lambda: Opener(lambda: Exact(b"whole")))
    assert cli.fetch(url) == "whole" and clock[0] == 160.0


def test_waiting_doubles_its_delay_and_ends_at_the_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    net = Net(World(tmp_path), monkeypatch)
    net.t = start = T_TARGET - timedelta(seconds=90)
    calls: list[float] = []
    at: list[datetime] = []
    net.on_sleep.append(lambda: at.append(net.t))

    def get() -> str:
        calls.append((net.t - T_TARGET).total_seconds())
        raise cli.NotYet(cli.R_UNREACHABLE, "x")

    with pytest.raises(cli.NotYet):
        cli.wait_fetch("v", get, T_TARGET, (T_TARGET + timedelta(seconds=517)).timestamp())
    assert calls == [2.0, 7.0, 17.0, 37.0, 77.0, 157.0, 277.0, 397.0, 517.0]      # the last one at the deadline itself
    assert at == [start + timedelta(seconds=60)]                       # looks at the clock at least once a minute
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "v: waiting until 2026-12-19T04:00:00.000Z"    # said once, although it slept twice
    assert lines[1:] == [f"v: not yet (x); retry in {n} s" for n in (5, 10, 20, 40, 80, 120, 120, 120)]
    net.t = T_TARGET                                                   # the very second: asked, not waited for
    assert cli.wait_fetch("v", lambda: "now", T_TARGET, 0.0) == "now" and net.t == T_TARGET
    assert capsys.readouterr().err == ""


def test_the_file_runs_as_a_program(tmp_path: Path) -> None:
    """As its help text says, but without PYTHONPATH, and for a terminal that cannot show every letter."""
    body, _, _, _ = good(World(tmp_path))
    log = tmp_path / "l\u00f6g.jsonl"
    bc.append_log(log, commit_event(body))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    rep = bc.build_report(bc.read_log(log))
    rep["campaigns"][0]["status"] = "\u00f6pen"
    (tmp_path / "r.json").write_text(json.dumps(rep), encoding="utf-8")
    for what, more, rc, out in ((log, (), 0, bc.commitment_id(body)), (tmp_path / "n\u00f6ne", (), 1, "n\\xf6ne"),
                                (log, ("--check", str(tmp_path / "r.json")), 1, "status '\\xf6pen', log 'open'")):
        r = subprocess.run([sys.executable, "-B", str(REPO / "tools" / "beacon.py"), "report", "--log", str(what), *more],
                           capture_output=True, text=True, timeout=120, check=False, cwd=tmp_path,
                           env={**env, "PYTHONIOENCODING": "ascii"})
        assert r.returncode == rc and out in r.stdout + r.stderr, r


def test_the_modules_load_without_the_locks_of_linux() -> None:
    code = ("import sys; sys.modules['fcntl'] = None; sys.modules['msvcrt'] = None; "
            f"sys.path[:0] = [{str(REPO)!r}, {str(REPO / 'python')!r}]; from tools import beacon; "
            "print(len(beacon.bc.load_pins().nist_certs), len(beacon.bc.load_pins().drand_chains))")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120, check=False,
                       env={**os.environ, "CUSTODES_BEARTYPE_CLAW": "0"})
    assert (r.returncode, r.stdout) == (0, "1 1\n"), r.stderr[-1000:]


# ----------------------------------------------------------------------------------------------- sabotage

SRC = "beacon.py"
# check -> (planted case, [(exact text, replacement)]): each replacement disables exactly that check.
SABOTAGE: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "seed is derived": ("fixed_seed", [(
        '    if rec.get("seed") is not None and not out and rec.get("seed") != seed_of(rec):\n', "    if False:\n")]),
    "NIST signature": ("bad_nist_signature", [(
        'lambda: ver.nist(pem, nist_signed_bytes(p), _hx(p["signatureValue"], "signatureValue")))', "lambda: True)")]),
    "drand signature": ("bad_drand_signature", [(
        'lambda: ver.drand(pk, drand_message(dr["round"]), sig))', "lambda: True)")]),
    "committed pulse": ("other_pulse", [(
        '    if (p["chainIndex"], p["pulseIndex"]) != (cn["chain"], cn["pulse"]):\n',
        "    if False:\n")]),
    "committed round": ("other_round", [(
        '    if _uint(dr["round"], "round") != cd["round"]:\n', "    if False:\n")]),
    "commitment before target": ("commitment_after_target", [(
        " or created >= t_pulse:\n", ":\n")]),
    "witnessed before target": ("witnessed_after_target", [(
        "            if attested >= t_pulse:\n", "            if False:\n")]),
    "NIST chain link": ("broken_chain_link", [(
        '    if (prev["chainIndex"] != p["chainIndex"]', '    if False and (prev["chainIndex"] != p["chainIndex"]')]),
    "NIST precommitment": ("broken_precommitment", [(
        '    if hashlib.sha512(bytes.fromhex(p["localRandomValue"])).hexdigest().upper() != '
        'prev["precommitmentValue"].upper():\n', "    if False:\n")]),
    "NIST outputValue": ("forged_output_value", [(
        '    if out != _hx(p.get("outputValue"), "outputValue", 64).hex().upper():\n', "    if False:\n")]),
    "drand randomness": ("forged_randomness", [(
        '    if hashlib.sha256(sig).digest() != _hx(dr["randomness"], "randomness", 32):\n',
        "    if False:\n")]),
    "unchained drand": ("chained_round", [(
        '    if "previous_signature" in dr or cd["scheme"] != UNCHAINED_SCHEME:\n', "    if False:\n")]),
    "drand after NIST": ("drand_before_nist", [(
        '    if dinfo is not None and drand_round_time(dinfo, cd["round"]) < nist_published_by(p):\n',
        "    if False:\n")]),
    "domain": ("unknown_domain", [("not in DOMAINS:", "in ():")]),
    "commitment intact": ("altered_commitment", [(
        '    if commitment_id(body) != rec.get("commitment_id"):\n', "    if False:\n")]),
    "report lists every commitment": ("abandoned_missing_from_report", [(
        "            out.append(Finding(R_UNREPORTED, f\"{cid[:16]} ({c['status']})\"))\n", "            pass\n")]),
    "log chain": ("log_line_removed", [(
        '        if ev.get("schema") != SCHEMA_LOG or ev.get("seq") != n or ev.get("prev") != prev:\n',
        "        if False:\n")]),
}


def run_cases(py: Path, tmp: Path) -> dict[str, list[str]]:
    """planted_cases in a fresh interpreter against the package at `py`."""
    tmp.mkdir()
    code = ("import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "import test_beacon as t; print(json.dumps(t.planted_cases(Path(sys.argv[2]))))")
    env = dict(os.environ, CUSTODES_SABOTAGE_PY=str(py), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", code, str(REPO / "tests"), str(tmp)], env=env, capture_output=True,
                       text=True, check=False, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    got: dict[str, list[str]] = json.loads(r.stdout.strip().splitlines()[-1])
    return got


@pytest.mark.parametrize("check", sorted(SABOTAGE))
def test_sabotage_of_each_check_is_caught(tmp_path: Path, check: str) -> None:
    case, edits = SABOTAGE[check]
    top = tmp_path / "custodes_sabotage_tmp"
    (top / "custodes_cert").mkdir(parents=True)
    for n in ("__init__.py", "schema.py", SRC):
        shutil.copy2(REPO / "python" / "custodes_cert" / n, top / "custodes_cert" / n)
    try:
        assert refused_as_expected(run_cases(top, tmp_path / "control"))
        src = top / "custodes_cert" / SRC
        text = src.read_text(encoding="utf-8")
        for old, new in edits:
            assert old in text, (check, old)
            text = text.replace(old, new)
        src.write_text(text, encoding="utf-8")
        got = run_cases(top, tmp_path / "sabotaged")
        assert not refused_as_expected(got)                 # the planted-case test would fail: caught
        assert EXPECT[case] not in got[case], (check, got[case])
    finally:
        shutil.rmtree(top)
    assert not top.exists()
