"""The public-beacon seed driver (STRUCTURES_PLAN N6 item 2 and item 7; ITERATION_TIME_PLAN P7 "The draw").

A seed is derived from two public randomness beacons whose exact future values were committed to in advance:
the NIST Randomness Beacon 2.0 (one RSA-signed, hash-chained pulse a minute) and drand quicknet (League of
Entropy, chain hash QUICKNET, unchained BLS threshold signatures on G1, one round every 3 s). Nothing here ever
falls back to a local random number generator.

Three operations, each a function here and a subcommand of tools/beacon.py:

  commit   choose the target NIST pulse (chain index, pulse index) and the target drand round (chain hash, round)
           so that the round is published no earlier than the pulse (plus a margin), record the latest
           already-published NIST pulse, and append a canonical commitment record (custodes.beacon-commit/1) to an
           append-only commitments log outside the checkout. Nothing is signed or pushed: registering the
           commitment's sha256 with an external witness, and publishing it as a signed commit, are operator steps.
  draw     wait and retry until both committed values exist, fetch them, run every check of `check_draw` and only
           then derive the seed. An unreachable beacon is recorded as unresolved, never as a seed.
  verify   given a stored draw record (custodes.beacon-draw/1, holding the raw responses), recompute everything
           offline and agree or refuse.

Checks (each refusal carries one of the named reasons R_*), all run before any seed exists:
  - the domain string is one of DOMAINS (N6 and P7 seeds always use distinct domains);
  - the commitment is intact (its sha256 is the commitment id) and names exactly the fetched pulse and round;
  - the drand target is the pinned unchained quicknet chain; a chained-mode target is refused;
  - the commitment was witnessed, by an external witness, before the target NIST pulse; it was made after the
    recorded latest NIST pulse and before the target pulse;
  - the drand round is published no earlier than the NIST pulse (assumed public by its timeStamp plus
    NIST_PUBLICATION_PERIODS periods, a measured lag);
  - the NIST pulse is signed by a pinned certificate (RSA PKCS#1 v1.5, SHA-512, over `nist_signed_bytes`), its
    outputValue is SHA-512(signed bytes || signatureValue), and it is hash-chained to the previous pulse
    (previous.outputValue is the pulse's "previous" list value; previous.precommitmentValue is
    SHA-512(pulse.localRandomValue));
  - the drand signature verifies against the pinned group key over SHA-256(round as uint64 big-endian), and the
    round's randomness is SHA-256(signature);
  - a stored seed equals the seed derived from the record (a fixed seed in its place is refused).

The two signature verifiers and the witness verifier are pluggable. The defaults refuse: no RSA/X.509 or
BLS12-381 library is installed in the custodes environment, and the witness service is the owner's choice. A
refusing verifier means no pulse ever counts as verified and no seed is ever produced by the defaults.

Seed derivation (pinned; the test vector in tests/test_beacon.py fixes it): SHA-256 over the concatenation of
nine fields in this order, each preceded by its length as a 4-byte big-endian unsigned integer:
  1 the domain string, UTF-8;           2 the pinned commit, raw bytes of its hex;
  3 the purpose file sha256, raw bytes;  4 NIST chain index, 8-byte big-endian;
  5 NIST pulse index, 8-byte BE;          6 NIST outputValue, raw bytes (64);
  7 drand chain hash, raw bytes (32);     8 drand round, 8-byte BE;
  9 drand randomness, raw bytes (32).

What the two beacons guarantee (plan wording, panel 18 December 2026): drand's round value is a unique BLS
threshold signature over the round, fixed by the group key and the round number, so it cannot adapt to NIST;
NIST cannot see the target drand round before fixing its own pulse, because the round is published no earlier.
The seed is unpredictable at commitment time if NIST is honest, or if fewer than drand's threshold of operators
collude. It is not an unconditional claim."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

from .schema import canonical

Table = dict[str, Any]

SCHEMA_COMMIT = "custodes.beacon-commit/1"
SCHEMA_DRAW = "custodes.beacon-draw/1"
SCHEMA_LOG = "custodes.beacon-log/1"
SCHEMA_REPORT = "custodes.beacon-report/1"

DOMAIN_N6 = "custodes.n6.sabotage-seed/1"
DOMAIN_P7 = "custodes.p7.audit-seed/1"   # proposed name for the P7 store audits (ITERATION_TIME_PLAN P7)
DOMAINS = frozenset({DOMAIN_N6, DOMAIN_P7})

NIST_BASE = "https://beacon.nist.gov/beacon/2.0"
DRAND_BASE = "https://api.drand.sh"
QUICKNET = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
UNCHAINED_SCHEME = "bls-unchained-g1-rfc9380"
# drand's default League of Entropy chain (chained, pedersen-bls-chained): named so a target on it is refused as
# chained rather than merely as unpinned.
KNOWN_CHAINED = frozenset({"8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce"})

DATA = Path(__file__).resolve().parent / "data" / "beacon"
DEFAULT_LOG = Path.home() / ".local" / "share" / "custodes" / "beacon" / "commitments.jsonl"

# ---- named refusal reasons ----
R_DOMAIN = "unknown domain"
R_RECORD = "malformed record"
R_ALTERED = "commitment altered"
R_PULSE = "pulse other than the committed one"
R_ROUND = "round other than the committed one"
R_CHAINED = "chained drand target refused"
R_DRAND_CHAIN = "drand chain not pinned"
R_CERT = "NIST certificate not pinned"
R_NIST_SIG = "bad NIST signature"
R_NIST_SIG_UNAVAILABLE = "NIST signature verifier unavailable"
R_DRAND_SIG = "bad drand signature"
R_DRAND_SIG_UNAVAILABLE = "drand signature verifier unavailable"
R_OUTPUT = "NIST outputValue does not match its pulse"
R_CHAIN = "broken NIST chain link"
R_PRECOMMIT = "broken NIST precommitment link"
R_RANDOMNESS = "drand randomness does not match its signature"
R_AFTER = "commitment made after the target pulse was published"
R_WITNESS = "commitment not witnessed before target"
R_ORDER = "drand round published before the NIST pulse"
R_SEED = "seed is not the derived seed"
R_UNREPORTED = "abandoned commitment missing from the report"
R_MISSTATED = "report misstates a campaign"
R_LOG = "commitments log altered"
R_IN_CHECKOUT = "commitments log inside the checkout"


class BeaconError(Exception):
    """A refusal with a named reason (one of R_*)."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class VerifierUnavailable(Exception):
    """Raised by a verifier that cannot verify at all (the defaults). Never counts as a pass."""


@dataclass(frozen=True)
class Finding:
    reason: str
    detail: str

    def line(self) -> str:
        return f"{self.reason}: {self.detail}"


# ---- pluggable verifiers ----

# (cert_pem, signed bytes, signature) -> True when the signature verifies; raise VerifierUnavailable if it cannot.
NistVerifier = Callable[[bytes, bytes, bytes], bool]
# (group public key, message, signature) -> True when the BLS signature verifies; raise VerifierUnavailable if it cannot.
DrandVerifier = Callable[[bytes, bytes, bytes], bool]
# (kind, commitment id, receipt) -> the time the witness attests for that id; raise VerifierUnavailable or
# BeaconError when it cannot or does not.
WitnessVerifier = Callable[[str, str, bytes], datetime]


def nist_verifier_unavailable(cert_pem: bytes, message: bytes, signature: bytes) -> bool:
    raise VerifierUnavailable("RSA PKCS#1 v1.5 / X.509 verification needs a library the custodes environment does "
                              "not have (see the beacon report: cryptography, or a pinned openssl CLI)")


def drand_verifier_unavailable(public_key: bytes, message: bytes, signature: bytes) -> bool:
    raise VerifierUnavailable("BLS12-381 (RFC 9380, signatures on G1) verification needs a library the custodes "
                              "environment does not have (see the beacon report)")


def witness_verifier_unavailable(kind: str, digest: str, receipt: bytes) -> datetime:
    raise VerifierUnavailable("no witness service chosen (RFC 3161, Sigstore Rekor or GitHub push time: the "
                              "owner's decision)")


@dataclass(frozen=True)
class Verifiers:
    nist: NistVerifier = nist_verifier_unavailable
    drand: DrandVerifier = drand_verifier_unavailable
    witness: WitnessVerifier = witness_verifier_unavailable


@dataclass(frozen=True)
class Pins:
    """Pinned trust roots: NIST certificates by certificateId, drand chain info by chain hash."""
    nist_certs: dict[str, bytes] = field(default_factory=lambda: dict[str, bytes]())
    drand_chains: dict[str, Table] = field(default_factory=lambda: dict[str, Table]())


def pem_der(pem: bytes) -> bytes:
    """The DER bytes of the first certificate in a PEM file."""
    text = pem.decode("ascii")
    a = text.index("-----BEGIN CERTIFICATE-----") + len("-----BEGIN CERTIFICATE-----")
    b = text.index("-----END CERTIFICATE-----", a)
    return base64.b64decode("".join(text[a:b].split()))


def cert_id(pem: bytes) -> str:
    """NIST's certificateId: SHA-512 of the certificate's DER encoding, lower-case hex."""
    return hashlib.sha512(pem_der(pem)).hexdigest()


def load_pins(data: Path = DATA) -> Pins:
    """The repository's pinned NIST certificate(s) and drand chain info (data/beacon/, each with its source)."""
    certs: dict[str, bytes] = {}
    for p in sorted(data.glob("nist_*.pem")):
        b = p.read_bytes()
        certs[cert_id(b)] = b
    chains: dict[str, Table] = {}
    for p in sorted(data.glob("drand_*.json")):
        doc: Table = json.loads(p.read_text(encoding="utf-8"))
        info: Table = doc["info"]
        chains[str(info["hash"])] = info
    return Pins(certs, chains)


# ---- time ----

def parse_time(s: str) -> datetime:
    t = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
    if t.tzinfo is None:
        raise BeaconError(R_RECORD, f"time without zone: {s!r}")
    return t.astimezone(timezone.utc)


def fmt_time(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def drand_round_time(info: Table, rnd: int) -> datetime:
    return datetime.fromtimestamp(int(info["genesis_time"]) + (rnd - 1) * int(info["period"]), timezone.utc)


def drand_round_at_or_after(info: Table, t: datetime) -> int:
    """The first round whose publication time is at or after `t`."""
    g, per = int(info["genesis_time"]), int(info["period"])
    secs = t.timestamp() - g
    r = int(secs // per) + 1
    while drand_round_time(info, r) < t:
        r += 1
    return max(r, 1)


# ---- NIST pulse serialization ----

def _lp(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


def _hx(s: object) -> bytes:
    return bytes.fromhex(str(s))


def nist_signed_bytes(p: Table) -> bytes:
    """The bytes NIST signs: Beacon 2.0 field order; strings and byte strings 4-byte length-prefixed, cipherSuite,
    period and status codes uint32, chain and pulse index uint64, all big-endian. Checked on live pulses: RSA
    verification by openssl of these bytes succeeds (beacon report, 18 December 2026)."""
    ext: Table = p["external"]
    o = _lp(str(p["uri"]).encode()) + _lp(str(p["version"]).encode())
    o += struct.pack(">II", int(p["cipherSuite"]), int(p["period"]))
    o += _lp(_hx(p["certificateId"]))
    o += struct.pack(">QQ", int(p["chainIndex"]), int(p["pulseIndex"]))
    o += _lp(str(p["timeStamp"]).encode())
    o += _lp(_hx(p["localRandomValue"]))
    o += _lp(_hx(ext["sourceId"])) + struct.pack(">I", int(ext["statusCode"])) + _lp(_hx(ext["value"]))
    lvs: list[Table] = p["listValues"]
    for lv in lvs:
        o += _lp(_hx(lv["value"]))
    o += _lp(_hx(p["precommitmentValue"]))
    o += struct.pack(">I", int(p["statusCode"]))
    return o


def nist_output_value(p: Table) -> str:
    """SHA-512(signed bytes || signatureValue), upper-case hex as NIST prints it."""
    return hashlib.sha512(nist_signed_bytes(p) + _hx(p["signatureValue"])).hexdigest().upper()


def nist_previous_value(p: Table) -> str:
    lvs: list[Table] = p["listValues"]
    for lv in lvs:
        if lv.get("type") == "previous":
            return str(lv["value"]).upper()
    raise BeaconError(R_CHAIN, "pulse has no previous list value")


# A NIST pulse is not public at its timeStamp: on 18 December 2026 pulse 2/2069838 (timeStamp 03:56:00Z) still
# answered 404 at +37 s and was served at about +77 s. The latest publication time assumed for a pulse is its
# timeStamp plus this many periods; the drand round must be published no earlier than that.
NIST_PUBLICATION_PERIODS = 2


def nist_published_by(p: Table) -> datetime:
    """The latest time the pulse is assumed to have become public (NIST_PUBLICATION_PERIODS after its timeStamp)."""
    return parse_time(str(p["timeStamp"])) + timedelta(milliseconds=NIST_PUBLICATION_PERIODS * int(p["period"]))


def drand_message(rnd: int) -> bytes:
    """The message signed by an unchained drand round: SHA-256 of the round as uint64 big-endian."""
    return hashlib.sha256(struct.pack(">Q", rnd)).digest()


# ---- seed ----

def seed_bytes(domain: str, commit: str, purpose_sha256: str, nist_chain: int, nist_pulse: int,
               nist_output: str, drand_chain: str, drand_round: int, drand_randomness: str) -> bytes:
    """The canonical serialization the seed hashes (module docstring, "Seed derivation")."""
    if domain not in DOMAINS:
        raise BeaconError(R_DOMAIN, repr(domain))
    fields = [domain.encode("utf-8"), _hx(commit), _hx(purpose_sha256), struct.pack(">Q", nist_chain),
              struct.pack(">Q", nist_pulse), _hx(nist_output), _hx(drand_chain), struct.pack(">Q", drand_round),
              _hx(drand_randomness)]
    return b"".join(_lp(f) for f in fields)


def derive_seed(domain: str, commit: str, purpose_sha256: str, nist_chain: int, nist_pulse: int,
                nist_output: str, drand_chain: str, drand_round: int, drand_randomness: str) -> str:
    return hashlib.sha256(seed_bytes(domain, commit, purpose_sha256, nist_chain, nist_pulse, nist_output,
                                     drand_chain, drand_round, drand_randomness)).hexdigest()


# ---- commitment ----

def commitment_id(body: Table) -> str:
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def make_commitment(*, domain: str, commit: str, purpose_sha256: str, purpose_name: str, latest_nist: Table,
                    lead_pulses: int, drand_info: Table, min_gap_s: int, created_at: datetime,
                    pins: Pins) -> Table:
    """The commitment record for the pulse `lead_pulses` after `latest_nist` and the first drand round published at
    least `min_gap_s` after that pulse's nominal time. Refuses an unknown domain, an unpinned certificate or chain,
    and a chained drand chain."""
    if domain not in DOMAINS:
        raise BeaconError(R_DOMAIN, repr(domain))
    if lead_pulses < 1:
        raise BeaconError(R_RECORD, "lead must be at least one pulse")
    cid = str(latest_nist["certificateId"]).lower()
    if cid not in pins.nist_certs:
        raise BeaconError(R_CERT, cid[:16])
    chash = str(drand_info.get("hash", ""))
    _check_drand_chain(chash, drand_info, pins)
    # The latest published pulse lags the clock (NIST_PUBLICATION_PERIODS), so the lead counts from now: the target
    # is the `lead_pulses`-th pulse whose timeStamp is after `created_at`.
    t_last = parse_time(str(latest_nist["timeStamp"]))
    per = timedelta(milliseconds=int(latest_nist["period"]))
    behind = 0
    while t_last + per * (behind + 1) <= created_at:
        behind += 1
    lead_pulses += behind
    t_nist = t_last + per * lead_pulses
    if t_nist <= created_at:
        raise BeaconError(R_AFTER, f"target pulse time {fmt_time(t_nist)} is not after {fmt_time(created_at)}")
    bound_ms = NIST_PUBLICATION_PERIODS * int(latest_nist["period"])
    if min_gap_s * 1000 < bound_ms:
        raise BeaconError(R_ORDER, f"min gap {min_gap_s} s is shorter than the assumed NIST publication lag "
                                   f"({bound_ms // 1000} s)")
    rnd = drand_round_at_or_after(drand_info, t_nist + timedelta(seconds=min_gap_s))
    return {
        "schema": SCHEMA_COMMIT, "domain": domain, "commit": commit.lower(),
        "purpose_sha256": purpose_sha256.lower(), "purpose_name": purpose_name,
        "nist": {"chain": int(latest_nist["chainIndex"]), "pulse": int(latest_nist["pulseIndex"]) + lead_pulses,
                 "expected_time": fmt_time(t_nist), "certificate_id": cid},
        "drand": {"chain_hash": chash, "round": rnd, "scheme": str(drand_info.get("schemeID", "")),
                  "expected_time": fmt_time(drand_round_time(drand_info, rnd))},
        "latest_nist": {"chain": int(latest_nist["chainIndex"]), "pulse": int(latest_nist["pulseIndex"]),
                        "timeStamp": str(latest_nist["timeStamp"]),
                        "outputValue": str(latest_nist["outputValue"]).upper()},
        "created_at": fmt_time(created_at), "min_gap_s": min_gap_s,
    }


def _check_drand_chain(chash: str, info: Table | None, pins: Pins) -> Table:
    if chash in KNOWN_CHAINED or (info is not None and info.get("schemeID") != UNCHAINED_SCHEME):
        raise BeaconError(R_CHAINED, chash[:16])
    pinned = pins.drand_chains.get(chash)
    if pinned is None:
        raise BeaconError(R_DRAND_CHAIN, chash[:16])
    if pinned.get("schemeID") != UNCHAINED_SCHEME:
        raise BeaconError(R_CHAINED, chash[:16])
    if info is not None and canonical(info) != canonical(pinned):
        raise BeaconError(R_DRAND_CHAIN, "fetched chain info differs from the pinned info")
    return pinned


# ---- the checks ----

def pulse_of(raw: str) -> Table:
    """The pulse object of a NIST response (the response wraps it in {"pulse": ...})."""
    doc: Table = json.loads(raw)
    p: Table = doc["pulse"] if "pulse" in doc else doc
    return p


def check_draw(rec: Table, pins: Pins, ver: Verifiers) -> list[Finding]:
    """Every check of a draw record (module docstring), none of which needs the network. Empty: the record may
    yield a seed. Signature verifiers that cannot verify are findings, never passes."""
    out: list[Finding] = []
    try:
        _checks(rec, pins, ver, out)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        out.append(Finding(R_RECORD, f"{type(e).__name__}: {e}"))
    return out


def _checks(rec: Table, pins: Pins, ver: Verifiers, out: list[Finding]) -> None:

    def bad(reason: str, detail: str) -> None:
        out.append(Finding(reason, detail))

    body: Table = rec["commitment"]
    if rec.get("schema") != SCHEMA_DRAW or body.get("schema") != SCHEMA_COMMIT:
        bad(R_RECORD, "schema")
        return
    p = pulse_of(str(rec["nist_pulse"]))
    prev = pulse_of(str(rec["nist_previous"]))
    dr: Table = json.loads(str(rec["drand_round"]))
    cn: Table = body["nist"]
    cd: Table = body["drand"]
    if body.get("domain") not in DOMAINS:
        bad(R_DOMAIN, repr(body.get("domain")))
    if commitment_id(body) != rec.get("commitment_id"):
        bad(R_ALTERED, "the commitment's sha256 is not the commitment id")
    # the committed targets, exactly
    if (int(p["chainIndex"]), int(p["pulseIndex"])) != (int(cn["chain"]), int(cn["pulse"])):
        bad(R_PULSE, f"got chain {p['chainIndex']} pulse {p['pulseIndex']}, committed {cn['chain']} {cn['pulse']}")
    if int(dr.get("round", -1)) != int(cd["round"]):
        bad(R_ROUND, f"got round {dr.get('round')}, committed {cd['round']}")
    # drand chain: pinned, unchained
    dinfo: Table | None = None
    try:
        dinfo = _check_drand_chain(str(cd["chain_hash"]), None, pins)
    except BeaconError as e:
        bad(e.reason, e.detail)
    if "previous_signature" in dr or cd.get("scheme") != UNCHAINED_SCHEME:
        bad(R_CHAINED, "the round or the commitment is in chained mode")
    # chronology: after the recorded latest pulse, before the target, witnessed before the target
    t_pulse = parse_time(str(p["timeStamp"]))
    lt: Table = body["latest_nist"]
    created = parse_time(str(body["created_at"]))
    if (int(lt["chain"]) != int(cn["chain"]) or int(lt["pulse"]) >= int(cn["pulse"])
            or parse_time(str(lt["timeStamp"])) >= t_pulse or created >= t_pulse):
        bad(R_AFTER, f"created {body['created_at']}, latest pulse {lt['pulse']}, target pulse {cn['pulse']} at "
                     f"{p['timeStamp']}")
    wit = rec.get("witness")
    if not isinstance(wit, dict):
        bad(R_WITNESS, "no witness receipt")
    else:
        w = cast(Table, wit)
        try:
            attested = ver.witness(str(w["kind"]), str(rec.get("commitment_id")),
                                   base64.b64decode(str(w["receipt_b64"])))
            if attested != parse_time(str(w["claimed_time"])):
                bad(R_WITNESS, "the receipt's time is not the claimed time")
            if attested >= t_pulse:
                bad(R_WITNESS, f"witnessed {fmt_time(attested)}, target pulse {p['timeStamp']}")
        except VerifierUnavailable as e:
            bad(R_WITNESS, f"witness verifier unavailable: {e}")
        except BeaconError as e:
            bad(R_WITNESS, e.detail or e.reason)
    if dinfo is not None and drand_round_time(dinfo, int(cd["round"])) < nist_published_by(p):
        bad(R_ORDER, f"round {cd['round']} at {fmt_time(drand_round_time(dinfo, int(cd['round'])))}, "
                     f"pulse {p['timeStamp']} public by {fmt_time(nist_published_by(p))}")
    # NIST: pinned certificate, signature, output value, hash chain
    cid = str(p["certificateId"]).lower()
    pem = pins.nist_certs.get(cid)
    if pem is None or cid != str(cn["certificate_id"]):
        bad(R_CERT, cid[:16])
    else:
        _sig(out, R_NIST_SIG, R_NIST_SIG_UNAVAILABLE,
             lambda: ver.nist(pem, nist_signed_bytes(p), _hx(p["signatureValue"])))
    if nist_output_value(p) != str(p["outputValue"]).upper():
        bad(R_OUTPUT, f"pulse {p['pulseIndex']}")
    if nist_output_value(prev) != str(prev["outputValue"]).upper():
        bad(R_OUTPUT, f"previous pulse {prev['pulseIndex']}")
    if (int(prev["chainIndex"]) != int(p["chainIndex"]) or int(prev["pulseIndex"]) != int(p["pulseIndex"]) - 1
            or nist_previous_value(p) != str(prev["outputValue"]).upper()):
        bad(R_CHAIN, f"pulse {p['pulseIndex']} does not chain to {prev['pulseIndex']}")
    if hashlib.sha512(_hx(p["localRandomValue"])).hexdigest().upper() != str(prev["precommitmentValue"]).upper():
        bad(R_PRECOMMIT, f"pulse {p['pulseIndex']}")
    # drand: signature, randomness
    if dinfo is not None:
        pk = _hx(dinfo["public_key"])
        _sig(out, R_DRAND_SIG, R_DRAND_SIG_UNAVAILABLE,
             lambda: ver.drand(pk, drand_message(int(dr["round"])), _hx(dr["signature"])))
    if hashlib.sha256(_hx(dr.get("signature", ""))).hexdigest() != str(dr.get("randomness", "")).lower():
        bad(R_RANDOMNESS, f"round {dr.get('round')}")
    # a stored seed must be the derived seed
    if rec.get("seed") is not None and not out and rec.get("seed") != seed_of(rec):
        bad(R_SEED, "the stored seed is not derived from the record")


def _sig(out: list[Finding], bad_reason: str, unavailable: str, call: Callable[[], bool]) -> None:
    try:
        ok = call()
    except VerifierUnavailable as e:
        out.append(Finding(unavailable, str(e)))
        return
    if ok is not True:
        out.append(Finding(bad_reason, "the signature does not verify"))


def seed_of(rec: Table) -> str:
    """The seed derived from a draw record's own fields (never its stored seed). Call only after check_draw."""
    body: Table = rec["commitment"]
    p = pulse_of(str(rec["nist_pulse"]))
    dr: Table = json.loads(str(rec["drand_round"]))
    return derive_seed(str(body["domain"]), str(body["commit"]), str(body["purpose_sha256"]), int(p["chainIndex"]),
                       int(p["pulseIndex"]), str(p["outputValue"]), str(body["drand"]["chain_hash"]),
                       int(dr["round"]), str(dr["randomness"]))


def make_draw_record(body: Table, witness: Table | None, nist_pulse: str, nist_previous: str, drand_round: str,
                     pins: Pins, ver: Verifiers) -> Table:
    """Assemble a draw record from raw responses, run every check, and derive the seed only if all pass."""
    rec: Table = {"schema": SCHEMA_DRAW, "commitment": body, "commitment_id": commitment_id(body),
                  "witness": witness, "nist_pulse": nist_pulse, "nist_previous": nist_previous,
                  "drand_round": drand_round, "seed": None}
    found = check_draw(rec, pins, ver)
    rec["findings"] = [f.line() for f in found]
    rec["status"] = "refused" if found else "drawn"
    if not found:
        rec["seed"] = seed_of(rec)
    return rec


def verify_record(rec: Table, pins: Pins, ver: Verifiers) -> list[Finding]:
    """Offline replay of a stored draw record. Empty: agree (the stored seed is the derived one)."""
    found = check_draw(rec, pins, ver)
    if not found and rec.get("seed") is None:
        found.append(Finding(R_SEED, "the record holds no seed"))
    return found


# ---- the append-only commitments log ----

ZERO = "0" * 64


def _line_hash(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def read_log(path: Path) -> list[Table]:
    """The log's events, each chained to the previous line by sha256; a broken chain raises R_LOG."""
    if not path.exists():
        return []
    events: list[Table] = []
    prev = ZERO
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        ev: Table = json.loads(line)
        if ev.get("schema") != SCHEMA_LOG or ev.get("seq") != n or ev.get("prev") != prev:
            raise BeaconError(R_LOG, f"line {n + 1}")
        events.append(ev)
        prev = _line_hash(line)
    return events


def _inside(path: Path, top: Path) -> bool:
    try:
        path.resolve().relative_to(top.resolve())
        return True
    except ValueError:
        return False


def append_log(path: Path, event: Table, checkout: Path | None = None) -> Table:
    """Append one event; refuses a log inside `checkout`."""
    if checkout is not None and _inside(path, checkout):
        raise BeaconError(R_IN_CHECKOUT, str(path))
    events = read_log(path)
    prev = ZERO
    if events:
        prev = _line_hash(path.read_text(encoding="utf-8").splitlines()[-1])
    ev: Table = {"schema": SCHEMA_LOG, "seq": len(events), "prev": prev, **event}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(canonical(ev) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return ev


def campaigns(events: Sequence[Table]) -> dict[str, Table]:
    """Commitment id -> {"commitment", "witness", "status", "reason"}; status is open, unresolved, refused,
    completed or abandoned (the last terminal event wins; completed and abandoned are final)."""
    out: dict[str, Table] = {}
    for ev in events:
        kind, cid = ev.get("event"), str(ev.get("commitment_id", ""))
        if kind == "commit":
            out[cid] = {"commitment": ev["commitment"], "witness": None, "status": "open", "reason": ""}
            continue
        c = out.get(cid)
        if c is None:
            raise BeaconError(R_LOG, f"event {kind} for an unknown commitment {cid[:16]}")
        if c["status"] in ("completed", "abandoned"):
            raise BeaconError(R_LOG, f"event {kind} after the campaign {cid[:16]} closed")
        if kind == "witness":
            c["witness"] = ev["witness"]
        elif kind in ("unresolved", "refused", "completed", "abandoned"):
            c["status"], c["reason"] = kind, str(ev.get("reason", ""))
        else:
            raise BeaconError(R_LOG, f"unknown event {kind!r}")
    return out


def build_report(events: Sequence[Table]) -> Table:
    """Every commitment in the log, completed or not, with its status and reason."""
    return {"schema": SCHEMA_REPORT,
            "campaigns": [{"commitment_id": cid, "status": c["status"], "reason": c["reason"]}
                          for cid, c in sorted(campaigns(events).items())]}


def check_report(events: Sequence[Table], report: Table) -> list[Finding]:
    """Refuses a report that omits any logged commitment (abandoned ones included) or misstates its status."""
    out: list[Finding] = []
    listed: dict[str, str] = {}
    rows: list[Table] = report.get("campaigns", [])
    for row in rows:
        listed[str(row.get("commitment_id"))] = str(row.get("status"))
    for cid, c in sorted(campaigns(events).items()):
        if cid not in listed:
            out.append(Finding(R_UNREPORTED, f"{cid[:16]} ({c['status']})"))
            continue
        if listed[cid] != c["status"]:
            out.append(Finding(R_MISSTATED, f"{cid[:16]}: report {listed[cid]}, log {c['status']}"))
    return out
