"""The public-beacon seed driver (python/custodes_cert/beacon.py; STRUCTURES_PLAN N6 items 2 and 7, P7 "The draw").

Offline only: no test touches the network. Two kinds of material:
  - real archived pulses (tests/fixtures/beacon/): a NIST pulse, its predecessor and a drand quicknet round, fetched
    once on 18 December 2026 by tools/beacon.py draw, stored as the raw responses. They pin the seed encoding (the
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
in a custodes_sabotage_tmp copy, and its planted case is no longer refused: the sabotage is caught."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CUSTODES_SABOTAGE_PY") or str(REPO / "python"))
from custodes_cert import beacon as bc  # noqa: E402

FIX = REPO / "tests" / "fixtures" / "beacon"
Table = dict[str, Any]

# The committed test vector: the seed of the archived draw record's fields under each domain.
# NIST chain 2 pulse 2069845 (2026-12-19T04:03:00Z), drand quicknet round 34949932 (04:06:00Z), commit ae804d5.
VECTOR_N6 = "99886382056bd619cd5ec10ef19a2d7637fdb7e6e5ca1cb3f8aa924a36d31a0d"
VECTOR_P7 = "c7d36ae77e4caf8bc3208d123a98ee9688a68f87b5db20a5076e69a033197937"


def utc(s: str) -> datetime:
    return bc.parse_time(s)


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


class World:
    """Throwaway keys (random bytes in a temp folder) and keyed SHA-2 stand-ins for RSA, BLS and the witness."""

    def __init__(self, tmp: Path) -> None:
        kd = tmp / "throwaway_keys"
        kd.mkdir(parents=True)
        for n in ("nist", "drand", "witness", "cert", "pk"):
            (kd / n).write_bytes(os.urandom(32))
        self.k = {n: (kd / n).read_bytes() for n in ("nist", "drand", "witness")}
        der = (kd / "cert").read_bytes()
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
    bc.append_log(log, {"event": "abandoned", "commitment_id": cid, "reason": "after completion"})
    with pytest.raises(bc.BeaconError) as e:
        bc.campaigns(bc.read_log(log))
    assert e.value.reason == bc.R_LOG


def test_default_verifiers_never_pass() -> None:
    for call in (lambda: bc.nist_verifier_unavailable(b"", b"", b""),
                 lambda: bc.drand_verifier_unavailable(b"", b"", b""),
                 lambda: bc.witness_verifier_unavailable("x", "", b"")):
        with pytest.raises(bc.VerifierUnavailable):
            call()


# ----------------------------------------------------------------------------------------------- sabotage

SRC = "beacon.py"
# check -> (planted case, [(exact text, replacement)]): each replacement disables exactly that check.
SABOTAGE: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "seed is derived": ("fixed_seed", [(
        '    if rec.get("seed") is not None and not out and rec.get("seed") != seed_of(rec):\n', "    if False:\n")]),
    "NIST signature": ("bad_nist_signature", [(
        'lambda: ver.nist(pem, nist_signed_bytes(p), _hx(p["signatureValue"])))', "lambda: True)")]),
    "drand signature": ("bad_drand_signature", [(
        'lambda: ver.drand(pk, drand_message(int(dr["round"])), _hx(dr["signature"])))', "lambda: True)")]),
    "committed pulse": ("other_pulse", [(
        '    if (int(p["chainIndex"]), int(p["pulseIndex"])) != (int(cn["chain"]), int(cn["pulse"])):\n',
        "    if False:\n")]),
    "committed round": ("other_round", [(
        '    if int(dr.get("round", -1)) != int(cd["round"]):\n', "    if False:\n")]),
    "commitment before target": ("commitment_after_target", [(
        '    if (int(lt["chain"]) != int(cn["chain"])', '    if False and (int(lt["chain"]) != int(cn["chain"])')]),
    "witnessed before target": ("witnessed_after_target", [(
        "            if attested >= t_pulse:\n", "            if False:\n")]),
    "NIST chain link": ("broken_chain_link", [(
        '    if (int(prev["chainIndex"]) != int(p["chainIndex"])', '    if False and (int(prev["chainIndex"]) != '
        'int(p["chainIndex"])')]),
    "NIST precommitment": ("broken_precommitment", [(
        '    if hashlib.sha512(_hx(p["localRandomValue"])).hexdigest().upper() != '
        'str(prev["precommitmentValue"]).upper():\n', "    if False:\n")]),
    "NIST outputValue": ("forged_output_value", [(
        '    if nist_output_value(p) != str(p["outputValue"]).upper():\n', "    if False:\n")]),
    "drand randomness": ("forged_randomness", [(
        '    if hashlib.sha256(_hx(dr.get("signature", ""))).hexdigest() != str(dr.get("randomness", "")).lower():\n',
        "    if False:\n")]),
    "unchained drand": ("chained_round", [(
        '    if "previous_signature" in dr or cd.get("scheme") != UNCHAINED_SCHEME:\n', "    if False:\n")]),
    "drand after NIST": ("drand_before_nist", [(
        '    if dinfo is not None and drand_round_time(dinfo, int(cd["round"])) < nist_published_by(p):\n',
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
