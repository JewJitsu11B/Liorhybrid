"""The public-beacon seed driver (STRUCTURES_PLAN N6 item 2 and item 7; ITERATION_TIME_PLAN P7 "The draw").

NO SEED CAN BE DRAWN WITH WHAT IS INSTALLED TODAY. The driver commits to future beacon values, fetches them, keeps
the log and the records, and then refuses, because its three verifiers refuse by default. Missing are a verifier of
NIST's signature (RSA PKCS#1 v1.5 with SHA-512), a verifier of drand's signature (BLS12-381), which both need a
library that the custodes environment does not have, and an external witness service with a verifier of its
receipts, which is the owner's choice. Until all three are passed in as `Verifiers`, a campaign is a rehearsal.

A seed is derived from two public randomness beacons whose exact future values were committed to in advance:
the NIST Randomness Beacon 2.0 (one RSA-signed, hash-chained pulse a minute) and drand quicknet (League of
Entropy, chain hash QUICKNET, unchained BLS threshold signatures on G1, one round every 3 s). Nothing here ever
falls back to a local random number generator.

The commands of tools/beacon.py, each resting on functions here:

  commit   choose the target NIST pulse (chain index, pulse index) and the target drand round (chain hash, round)
           so that the round is published no earlier than the pulse (plus a margin), record the latest
           already-published NIST pulse, and append a canonical commitment record (custodes.beacon-commit/1) to an
           append-only commitments log outside the checkout. Nothing is signed or pushed: registering the
           commitment's sha256 with an external witness, and publishing the record, are steps of the operator.
  witness  store a witness receipt for a commitment. It is stored, not checked: only `draw` and `verify` ask the
           witness verifier. The last receipt recorded is the one a draw uses; earlier ones stay in the log.
  draw     wait and retry until both committed values exist, fetch them, run every check of `check_draw` and only
           then derive the seed. An unreachable beacon is recorded as unresolved, never as a seed.
  verify   given a stored draw record (custodes.beacon-draw/1, holding the raw responses), recompute everything
           offline and agree or refuse; with the log, also whether the log holds this record (`check_logged`).
  abandon  close a campaign without a seed; it stays in every report.
  report   every commitment of the log with its status, or the check of a report against the log.

Checks (each refusal carries one of the named reasons R_*), all run before any seed exists:
  - the domain string is one of DOMAINS (N6 and P7 seeds always use distinct domains);
  - every field that is read has its exact type and size; a value of another form is refused, never converted;
  - the commitment is intact (its sha256 is the commitment id) and names exactly the fetched pulse and round;
  - the drand target is the pinned unchained quicknet chain; a chained-mode target is refused;
  - the commitment was witnessed, by an external witness, before the target NIST pulse; by its own dates it was
    made no earlier than the recorded latest NIST pulse and before the target pulse;
  - the drand round is published no earlier than the NIST pulse (assumed public by its timeStamp plus
    NIST_PUBLICATION_PERIODS periods, a measured lag);
  - the NIST pulse is signed by a pinned certificate (RSA PKCS#1 v1.5, SHA-512, over `nist_signed_bytes`) that is
    valid at the pulse's time, its outputValue is SHA-512(signed bytes || signatureValue), and it is hash-chained
    to the previous pulse (previous.outputValue is the pulse's "previous" list value; previous.precommitmentValue
    is SHA-512(pulse.localRandomValue));
  - the drand signature verifies against the pinned group key over SHA-256(round as uint64 big-endian), and the
    round's randomness is SHA-256(signature);
  - a stored seed equals the seed derived from the record (a fixed seed in its place is refused).

What is not checked: the outputValue of the recorded latest pulse against NIST; the revocation of the pinned
certificate; and what the log alone cannot show. Each line of the log holds the sha256 of the line before it, so a
change in any line but the last is noticed. A changed last line, whole lines cut from the end, and a log replaced
as a whole are not: against these only the external witness, or a copy kept elsewhere, helps.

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
import re
import struct
import sys
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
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
# The only form of pulse the serialization below is written for: version, cipher suite (0: SHA-512 with RSA
# PKCS#1 v1.5) and period in milliseconds.
NIST_FORM = ("2.0", 0, 60000)
# The list values of a pulse, in this order. NIST signs the values, not these names, so the order is what counts.
NIST_LIST = ["previous", "hour", "day", "month", "year"]

DATA = Path(__file__).resolve().parent / "data" / "beacon"
DEFAULT_LOG = Path.home() / ".local" / "share" / "custodes" / "beacon" / "commitments.jsonl"

NO_SEED_TODAY = ("No seed can be drawn with what is installed today: the verifiers of the NIST signature (RSA) and of "
                 "the drand signature (BLS12-381) need a library that is not installed, and no witness service has "
                 "been chosen. No draw ends with a seed.")

# ---- named refusal reasons ----
R_DOMAIN = "unknown domain"
R_RECORD = "malformed record"
R_ALTERED = "commitment altered"
R_PULSE = "pulse other than the committed one"
R_ROUND = "round other than the committed one"
R_CHAINED = "chained drand target refused"
R_DRAND_CHAIN = "drand chain not pinned"
R_CERT = "NIST certificate not pinned"
R_CERT_DATES = "NIST certificate not valid at the pulse time"
R_NIST_SIG = "bad NIST signature"
R_NIST_SIG_UNAVAILABLE = "NIST signature verifier unavailable"
R_DRAND_SIG = "bad drand signature"
R_DRAND_SIG_UNAVAILABLE = "drand signature verifier unavailable"
R_OUTPUT = "NIST outputValue does not match its pulse"
R_CHAIN = "broken NIST chain link"
R_PRECOMMIT = "broken NIST precommitment link"
R_RANDOMNESS = "drand randomness does not match its signature"
R_BEFORE = "commitment dated before its recorded latest pulse"
R_AFTER = "commitment made after the target pulse was published"
R_WITNESS = "commitment not witnessed before target"
R_ORDER = "drand round published before the NIST pulse"
R_SEED = "seed is not the derived seed"
R_UNREPORTED = "logged commitment missing from the report"
R_MISSTATED = "report misstates a campaign"
R_LOG = "commitments log altered"
R_CUT = "commitments log ends in an unfinished line"
R_BUSY = "commitments log locked by another process"
R_NO_LOG = "no commitment has been logged"
R_IN_CHECKOUT = "commitments log inside the checkout"
R_EVENT = "malformed event"
R_UNKNOWN = "commitment not in the log"
R_REPEATED = "commitment already in the log"
R_CLOSED = "campaign already closed"
R_UNLOGGED = "record and log disagree"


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


# ---- reading untrusted values: a value of another type or size is refused, never converted ----

def _pairs(kv: list[tuple[str, Any]]) -> Table:
    t: Table = dict(kv)
    if len(t) != len(kv):
        raise ValueError("a name occurs twice in one object")
    return t


def _no_constant(s: str) -> object:
    raise ValueError(f"{s} is not a JSON number")


def _digits(s: str) -> int:
    if len(s) > 20:                                    # the largest 64-bit number has 20 digits
        raise ValueError("a number of more than 20 digits")
    return int(s)


# Levels of objects and lists in one text; the records, the log and the answers of the beacons have at most four. The
# limit is fixed because that of the parser is not enough: Python 3.14 parses values that it cannot print or write.
MAX_NESTING = 16


def _nested_deeper(doc: object, limit: int) -> bool:
    """Whether `doc` has more than `limit` levels of objects and lists; goes level by level, without recursion."""
    level: list[object] = [doc]
    for _ in range(limit + 1):
        inner: list[object] = []
        found = False
        for v in level:
            if isinstance(v, (dict, list)):
                found = True
                inner += cast(Table, v).values() if isinstance(v, dict) else cast("list[object]", v)
        if not found:
            return False
        level = inner
    return True


def load_object(data: str | bytes, what: str) -> Table:
    """The JSON object in `data`. Refuses text that is not UTF-8 or not JSON, a name used twice, NaN and
    Infinity, longer whole numbers than any field holds, more than MAX_NESTING levels, and anything but an object
    at the top."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        doc: object = json.loads(text, object_pairs_hook=_pairs, parse_constant=_no_constant,
                                 parse_int=_digits)
        if _nested_deeper(doc, MAX_NESTING):
            raise ValueError(f"more than {MAX_NESTING} levels of objects and lists")
    except (ValueError, RecursionError) as e:
        raise BeaconError(R_RECORD, f"{what}: {type(e).__name__}: {e}") from e
    return _table(doc, what)


def _table(v: object, what: str) -> Table:
    if not isinstance(v, dict):
        raise BeaconError(R_RECORD, f"{what} is not an object")
    return cast(Table, v)


def _fields(v: object, what: str, names: Sequence[str]) -> Table:
    """`v` as an object with exactly the fields `names`."""
    t = _table(v, what)
    if set(t) != set(names):
        raise BeaconError(R_RECORD, f"{what}: missing {sorted(set(names) - set(t))}, "
                                    f"not expected {sorted(set(t) - set(names))}")
    return t


def _list(v: object, what: str) -> list[object]:
    if not isinstance(v, list):
        raise BeaconError(R_RECORD, f"{what} is not a list")
    return cast("list[object]", v)


def _text(v: object, what: str) -> str:
    if not isinstance(v, str):
        raise BeaconError(R_RECORD, f"{what} is not a string")
    return v


def _uint(v: object, what: str, bits: int = 64) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < 1 << bits:
        raise BeaconError(R_RECORD, f"{what} is not an unsigned {bits}-bit integer")
    return v


def _hx(v: object, what: str = "value", *sizes: int) -> bytes:
    """The bytes of a hex string; with `sizes`, only of one of these lengths."""
    if not isinstance(v, str) or not re.fullmatch("(?:[0-9a-fA-F]{2})*", v) or (sizes and len(v) // 2 not in sizes):
        raise BeaconError(R_RECORD, f"{what} is not hex" + (f" of {' or '.join(map(str, sizes))} bytes" if sizes else ""))
    return bytes.fromhex(v)


@contextmanager
def _shaped() -> Generator[None, None, None]:
    """A missing field, or a value that no time or comparison can hold, is a malformed record, not a crash."""
    try:
        yield
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        raise BeaconError(R_RECORD, f"{type(e).__name__}: {e}") from e


# ---- pluggable verifiers ----

# (cert_pem, signed bytes, signature) -> True when the signature verifies; raise VerifierUnavailable if it cannot.
NistVerifier = Callable[[bytes, bytes, bytes], bool]
# (group public key, message, signature) -> True when the BLS signature verifies; raise VerifierUnavailable if it cannot.
DrandVerifier = Callable[[bytes, bytes, bytes], bool]
# (kind, commitment id, receipt) -> the time the witness attests for that id; raise VerifierUnavailable or
# BeaconError when it cannot or does not.
WitnessVerifier = Callable[[str, str, bytes], datetime]


def nist_verifier_unavailable(cert_pem: bytes, message: bytes, signature: bytes) -> bool:
    raise VerifierUnavailable("RSA PKCS#1 v1.5 verification needs a library the custodes environment does not have "
                              "(a new dependency is the owner's decision)")


def drand_verifier_unavailable(public_key: bytes, message: bytes, signature: bytes) -> bool:
    raise VerifierUnavailable("BLS12-381 (RFC 9380, signatures on G1) verification needs a library the custodes "
                              "environment does not have (a new dependency is the owner's decision)")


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


_BEGIN = "-----BEGIN CERTIFICATE-----"


def pem_der(pem: bytes) -> bytes:
    """The DER bytes of the first certificate in a PEM file."""
    try:
        text = pem.decode("ascii")
        a = text.index(_BEGIN) + len(_BEGIN)
        b = text.index("-----END CERTIFICATE-----", a)
        return base64.b64decode("".join(text[a:b].split()), validate=True)
    except ValueError as e:
        raise BeaconError(R_CERT, f"unreadable PEM file: {e}") from e


def cert_id(pem: bytes) -> str:
    """NIST's certificateId: SHA-512 of the certificate's DER encoding, lower-case hex."""
    return hashlib.sha512(pem_der(pem)).hexdigest()


def _der(b: bytes, at: int) -> tuple[int, int, int]:
    """(tag, start, end) of the contents of the DER element at `at`."""
    tag, n = b[at], b[at + 1]
    at += 2
    if n >= 0x80:
        k = n - 0x80
        if k == 0:
            raise ValueError("a length that is not given")
        n = int.from_bytes(b[at:at + k], "big")
        at += k
    if at + n > len(b):
        raise ValueError("an element reaches beyond the end")
    return tag, at, at + n


def cert_validity(pem: bytes) -> tuple[datetime, datetime]:
    """(notBefore, notAfter) of a certificate, read from its DER bytes (RFC 5280, 4.1). Only the two dates are
    read: whose certificate it is, is settled by the pin on its SHA-512, not here."""
    der = pem_der(pem)
    try:
        at = _der(der, _der(der, 0)[1])[1]             # Certificate, TBSCertificate, its first field
        if der[at] == 0xA0:                            # the version, which a v1 certificate leaves out
            at = _der(der, at)[2]
        for _ in range(3):                             # serialNumber, signature, issuer
            at = _der(der, at)[2]
        at = _der(der, at)[1]                          # validity
        out: list[datetime] = []
        for _ in range(2):
            tag, a, at = _der(der, at)
            s = der[a:at].decode("ascii")
            if tag == 0x17:                            # UTCTime: two digits of the year, 50 to 99 are 19xx
                s = ("19" if s[:2] >= "50" else "20") + s
            if not re.fullmatch("[0-9]{14}Z", s):
                raise ValueError(f"not a time: {s!r}")
            out.append(datetime.strptime(s, "%Y%m%d%H%M%SZ").replace(tzinfo=timezone.utc))
    except (IndexError, ValueError) as e:
        raise BeaconError(R_CERT, f"unreadable certificate: {e}") from e
    return out[0], out[1]


def drand_chain_hash(info: Table) -> str:
    """The chain hash of a drand chain that has a name: SHA-256 of period (uint32), genesis time (int64), group
    public key, group hash and beacon id. It binds the pinned group key to the constant QUICKNET."""
    with _shaped():
        return hashlib.sha256(
            struct.pack(">Iq", _uint(info["period"], "period", 32), _uint(info["genesis_time"], "genesis_time", 63))
            + _hx(info["public_key"], "public_key", 96) + _hx(info["groupHash"], "groupHash", 32)
            + _text(info["metadata"]["beaconID"], "beaconID").encode("utf-8")).hexdigest()


def load_pins(data: Path = DATA) -> Pins:
    """The repository's pinned NIST certificate(s) and drand chain info (data/beacon/, each with its source)."""
    certs: dict[str, bytes] = {}
    for p in sorted(data.glob("nist_*.pem")):
        b = p.read_bytes()
        certs[cert_id(b)] = b
    chains: dict[str, Table] = {}
    for p in sorted(data.glob("drand_*.json")):
        info = _table(load_object(p.read_bytes(), p.name).get("info"), p.name)
        chash = drand_chain_hash(info)
        if info.get("hash") != chash:
            raise BeaconError(R_DRAND_CHAIN, f"{p.name}: the chain hash is not that of the chain info")
        chains[chash] = info
    return Pins(certs, chains)


# ---- time ----

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def parse_time(s: str) -> datetime:
    """A time written YYYY-MM-DDThh:mm:ss, with up to six decimals and with Z or an offset; nothing else, so
    that every Python version reads the same times."""
    m = re.fullmatch(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.([0-9]{1,6}))?"
                     r"(Z|[+-][0-9]{2}:[0-9]{2})?", s)
    if m is None:
        raise BeaconError(R_RECORD, f"not a time: {s!r}")
    if m[3] is None:
        raise BeaconError(R_RECORD, f"time without zone: {s!r}")
    zone = "+00:00" if m[3] == "Z" else m[3]
    with _shaped():
        return datetime.fromisoformat(f"{m[1]}.{(m[2] or '').ljust(6, '0')}{zone}").astimezone(timezone.utc)


def _time(v: object, what: str) -> datetime:
    return parse_time(_text(v, what))


def fmt_time(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def drand_round_time(info: Table, rnd: int) -> datetime:
    return EPOCH + timedelta(seconds=int(info["genesis_time"]) + (rnd - 1) * int(info["period"]))


def drand_round_at_or_after(info: Table, t: datetime) -> int:
    """The first round whose publication time is at or after `t`."""
    return max(1, 1 - (drand_round_time(info, 1) - t) // timedelta(seconds=int(info["period"])))


# ---- NIST pulse serialization ----

def _lp(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


def nist_signed_bytes(p: Table) -> bytes:
    """The bytes NIST signs: Beacon 2.0 field order; strings and byte strings 4-byte length-prefixed, cipherSuite,
    period and status codes uint32, chain and pulse index uint64, all big-endian. Checked on the four archived
    pulses of tests/fixtures/beacon: openssl verifies NIST's signature over these bytes with the pinned
    certificate, and no longer when one bit is changed (24 December 2026, UTC; not part of the tests)."""
    with _shaped():
        ext = _table(p["external"], "external")
        o = _lp(_text(p["uri"], "uri").encode("utf-8")) + _lp(_text(p["version"], "version").encode("utf-8"))
        o += struct.pack(">II", _uint(p["cipherSuite"], "cipherSuite", 32), _uint(p["period"], "period", 32))
        o += _lp(_hx(p["certificateId"], "certificateId", 64))
        o += struct.pack(">QQ", _uint(p["chainIndex"], "chainIndex"), _uint(p["pulseIndex"], "pulseIndex"))
        o += _lp(_text(p["timeStamp"], "timeStamp").encode("utf-8"))
        o += _lp(_hx(p["localRandomValue"], "localRandomValue", 64))
        o += _lp(_hx(ext["sourceId"], "sourceId", 64)) + struct.pack(">I", _uint(ext["statusCode"], "statusCode", 32))
        o += _lp(_hx(ext["value"], "external value", 64))
        for lv in _list(p["listValues"], "listValues"):
            o += _lp(_hx(_table(lv, "list value")["value"], "list value", 64))
        o += _lp(_hx(p["precommitmentValue"], "precommitmentValue", 64))
        o += struct.pack(">I", _uint(p["statusCode"], "statusCode", 32))
    return o


def nist_output_value(p: Table) -> str:
    """SHA-512(signed bytes || signatureValue), upper-case hex as NIST prints it."""
    with _shaped():
        return hashlib.sha512(nist_signed_bytes(p) + _hx(p["signatureValue"], "signatureValue")).hexdigest().upper()


def nist_previous_value(p: Table) -> str:
    """The first list value: the outputValue of the previous pulse (`check_pulse` holds the order)."""
    return str(p["listValues"][0]["value"]).upper()


def check_pulse(p: Table, what: str) -> datetime:
    """The timeStamp of a pulse of the one form this driver reads, whose outputValue is that of its own fields.
    The signature is not looked at here."""
    out = nist_output_value(p)
    if (p["version"], p["cipherSuite"], p["period"]) != NIST_FORM:
        raise BeaconError(R_RECORD, f"{what}: version, cipher suite and period are not {NIST_FORM}")
    if [lv.get("type") for lv in p["listValues"]] != NIST_LIST:
        raise BeaconError(R_RECORD, f"{what}: the list values are not {NIST_LIST}")
    if out != _hx(p.get("outputValue"), "outputValue", 64).hex().upper():
        raise BeaconError(R_OUTPUT, f"{what} {p['pulseIndex']}")
    return _time(p["timeStamp"], "timeStamp")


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


def check_commitment(v: object) -> Table:
    """`v` as a commitment record: exactly its fields, each of its type and size. Whether the targets are right is
    the business of `_checks`."""
    with _shaped():
        b = _fields(v, "commitment", ("schema", "domain", "commit", "purpose_sha256", "purpose_name", "nist", "drand",
                                      "latest_nist", "created_at", "min_gap_s"))
        if b["schema"] != SCHEMA_COMMIT:
            raise BeaconError(R_RECORD, "schema of the commitment")
        if _text(b["domain"], "domain") not in DOMAINS:
            raise BeaconError(R_DOMAIN, repr(b["domain"]))
        _hx(b["commit"], "commit (the full hash is needed)", 20, 32)
        _hx(b["purpose_sha256"], "purpose_sha256", 32)
        _text(b["purpose_name"], "purpose_name").encode("utf-8")
        n = _fields(b["nist"], "nist target", ("chain", "pulse", "expected_time", "certificate_id"))
        d = _fields(b["drand"], "drand target", ("chain_hash", "round", "scheme", "expected_time"))
        lt = _fields(b["latest_nist"], "latest pulse", ("chain", "pulse", "timeStamp", "outputValue"))
        for t, name in ((n, "chain"), (n, "pulse"), (d, "round"), (lt, "chain"), (lt, "pulse"), (b, "min_gap_s")):
            _uint(t[name], name)
        for t, name in ((n, "expected_time"), (d, "expected_time"), (lt, "timeStamp"), (b, "created_at")):
            _time(t[name], name)
        _hx(n["certificate_id"], "certificate_id", 64)
        _hx(d["chain_hash"], "chain_hash", 32)
        _text(d["scheme"], "scheme").encode("utf-8")
        _hx(lt["outputValue"], "outputValue", 64)
    return b


def make_commitment(*, domain: str, commit: str, purpose_sha256: str, purpose_name: str, latest_nist: Table,
                    lead_pulses: int, drand_info: Table, min_gap_s: int, created_at: datetime,
                    pins: Pins) -> Table:
    """The commitment record for the pulse `lead_pulses` after `created_at` and the first drand round published at
    least `min_gap_s` after that pulse's nominal time. Refuses an unknown domain, a malformed latest pulse, an
    unpinned certificate or one that is not valid at the target time, an unpinned or a chained drand chain."""
    if lead_pulses < 1:
        raise BeaconError(R_RECORD, "lead must be at least one pulse")
    t_last = check_pulse(latest_nist, "latest pulse")
    cid = str(latest_nist["certificateId"]).lower()
    if cid not in pins.nist_certs:
        raise BeaconError(R_CERT, cid[:16])
    chash = str(drand_info.get("hash"))
    _check_drand_chain(chash, drand_info, pins)
    if created_at < t_last:
        raise BeaconError(R_BEFORE, f"this computer's clock says {fmt_time(created_at)}, the latest NIST pulse is of "
                                    f"{fmt_time(t_last)}")
    with _shaped():
        per = timedelta(milliseconds=latest_nist["period"])
        gap, lag = timedelta(seconds=min_gap_s), NIST_PUBLICATION_PERIODS * per
        if gap < lag:
            raise BeaconError(R_ORDER, f"min gap {min_gap_s} s is shorter than the assumed NIST publication lag "
                                       f"({lag.total_seconds():.0f} s)")
        # The latest published pulse lags the clock (NIST_PUBLICATION_PERIODS), so the lead counts from now: the
        # target is the `lead_pulses`-th pulse whose timeStamp is after `created_at`.
        lead_pulses += (created_at - t_last) // per
        t_nist = t_last + per * lead_pulses
        rnd = drand_round_at_or_after(drand_info, t_nist + gap)
        t_drand = drand_round_time(drand_info, rnd)
    _check_cert_dates(pins.nist_certs[cid], t_nist)
    return check_commitment({
        "schema": SCHEMA_COMMIT, "domain": domain, "commit": commit.lower(),
        "purpose_sha256": purpose_sha256.lower(), "purpose_name": purpose_name,
        "nist": {"chain": latest_nist["chainIndex"], "pulse": latest_nist["pulseIndex"] + lead_pulses,
                 "expected_time": fmt_time(t_nist), "certificate_id": cid},
        "drand": {"chain_hash": chash, "round": rnd, "scheme": UNCHAINED_SCHEME, "expected_time": fmt_time(t_drand)},
        "latest_nist": {"chain": latest_nist["chainIndex"], "pulse": latest_nist["pulseIndex"],
                        "timeStamp": latest_nist["timeStamp"], "outputValue": latest_nist["outputValue"].upper()},
        "created_at": fmt_time(created_at), "min_gap_s": min_gap_s,
    })


def _check_cert_dates(pem: bytes, t: datetime) -> None:
    a, b = cert_validity(pem)
    if not a <= t <= b:
        raise BeaconError(R_CERT_DATES, f"pulse {fmt_time(t)}, certificate {fmt_time(a)} to {fmt_time(b)}")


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
    doc = load_object(raw, "NIST answer")
    return _table(doc["pulse"], "pulse") if "pulse" in doc else doc


def check_witness(v: object) -> tuple[str, bytes, datetime]:
    """(kind, receipt bytes, claimed time) of a witness entry. Only its form is checked, not the receipt."""
    with _shaped():
        w = _fields(v, "witness", ("kind", "receipt_b64", "claimed_time"))
        kind = _text(w["kind"], "kind")
        kind.encode("utf-8")
        receipt = base64.b64decode(_text(w["receipt_b64"], "receipt_b64"), validate=True)
        if not kind or not receipt:
            raise BeaconError(R_RECORD, "witness: kind or receipt is empty")
        return kind, receipt, _time(w["claimed_time"], "claimed_time")


def check_draw(rec: Table, pins: Pins, ver: Verifiers) -> list[Finding]:
    """Every check of a draw record (module docstring), none of which needs the network. Empty: the record may
    yield a seed. Signature verifiers that cannot verify are findings, never passes."""
    out: list[Finding] = []
    try:
        with _shaped():
            _checks(rec, pins, ver, out)
    except BeaconError as e:
        out.append(Finding(e.reason, e.detail))
    return out


def _checks(rec: Table, pins: Pins, ver: Verifiers, out: list[Finding]) -> None:

    def bad(reason: str, detail: str) -> None:
        out.append(Finding(reason, detail))

    if rec.get("schema") != SCHEMA_DRAW:
        bad(R_RECORD, "schema")
        return
    body = check_commitment(rec["commitment"])
    p = pulse_of(_text(rec["nist_pulse"], "nist_pulse"))
    prev = pulse_of(_text(rec["nist_previous"], "nist_previous"))
    dr = load_object(_text(rec["drand_round"], "drand_round"), "drand answer")
    cn: Table = body["nist"]
    cd: Table = body["drand"]
    if commitment_id(body) != rec.get("commitment_id"):
        bad(R_ALTERED, "the commitment's sha256 is not the commitment id")
    # each pulse: of the form this driver reads, its output value that of its own fields
    t_pulse = check_pulse(p, "pulse")
    check_pulse(prev, "previous pulse")
    # the committed targets, exactly
    if (p["chainIndex"], p["pulseIndex"]) != (cn["chain"], cn["pulse"]):
        bad(R_PULSE, f"got chain {p['chainIndex']} pulse {p['pulseIndex']}, committed {cn['chain']} {cn['pulse']}")
    if _uint(dr["round"], "round") != cd["round"]:
        bad(R_ROUND, f"got round {dr['round']}, committed {cd['round']}")
    # drand chain: pinned, unchained
    dinfo: Table | None = None
    try:
        dinfo = _check_drand_chain(cd["chain_hash"], None, pins)
    except BeaconError as e:
        bad(e.reason, e.detail)
    if "previous_signature" in dr or cd["scheme"] != UNCHAINED_SCHEME:
        bad(R_CHAINED, "the round or the commitment is in chained mode")
    # chronology: after the recorded latest pulse, before the target, witnessed before the target
    lt: Table = body["latest_nist"]
    created, t_last = parse_time(body["created_at"]), parse_time(lt["timeStamp"])
    if created < t_last:
        bad(R_BEFORE, f"created {body['created_at']}, latest pulse {lt['pulse']} at {lt['timeStamp']}")
    if lt["chain"] != cn["chain"] or lt["pulse"] >= cn["pulse"] or created >= t_pulse:
        bad(R_AFTER, f"created {body['created_at']}, latest pulse {lt['pulse']}, target pulse {cn['pulse']} at "
                     f"{p['timeStamp']}")
    if rec.get("witness") is None:
        bad(R_WITNESS, "no witness receipt")
    else:
        try:
            kind, receipt, claimed = check_witness(rec["witness"])
            attested = ver.witness(kind, _text(rec["commitment_id"], "commitment_id"), receipt)
            if attested != claimed:
                bad(R_WITNESS, "the receipt's time is not the claimed time")
            if attested >= t_pulse:
                bad(R_WITNESS, f"witnessed {fmt_time(attested)}, target pulse {p['timeStamp']}")
        except VerifierUnavailable as e:
            bad(R_WITNESS, f"witness verifier unavailable: {e}")
        except BeaconError as e:
            bad(R_WITNESS, e.detail or e.reason)
    if dinfo is not None and drand_round_time(dinfo, cd["round"]) < nist_published_by(p):
        bad(R_ORDER, f"round {cd['round']} at {fmt_time(drand_round_time(dinfo, cd['round']))}, "
                     f"pulse {p['timeStamp']} public by {fmt_time(nist_published_by(p))}")
    # NIST: pinned certificate, valid at the pulse, signature, hash chain
    cid = p["certificateId"].lower()
    pem = pins.nist_certs.get(cid)
    if pem is None or cid != cn["certificate_id"]:
        bad(R_CERT, cid[:16])
    else:
        try:
            _check_cert_dates(pem, t_pulse)
        except BeaconError as e:
            bad(e.reason, e.detail)
        _sig(out, R_NIST_SIG, R_NIST_SIG_UNAVAILABLE,
             lambda: ver.nist(pem, nist_signed_bytes(p), _hx(p["signatureValue"], "signatureValue")))
    if (prev["chainIndex"] != p["chainIndex"] or prev["pulseIndex"] != p["pulseIndex"] - 1
            or nist_previous_value(p) != prev["outputValue"].upper()):
        bad(R_CHAIN, f"pulse {p['pulseIndex']} does not chain to {prev['pulseIndex']}")
    if hashlib.sha512(bytes.fromhex(p["localRandomValue"])).hexdigest().upper() != prev["precommitmentValue"].upper():
        bad(R_PRECOMMIT, f"pulse {p['pulseIndex']}")
    # drand: signature, randomness
    sig = _hx(dr["signature"], "drand signature")
    if dinfo is not None:
        pk = _hx(dinfo["public_key"], "public_key")
        _sig(out, R_DRAND_SIG, R_DRAND_SIG_UNAVAILABLE, lambda: ver.drand(pk, drand_message(dr["round"]), sig))
    if hashlib.sha256(sig).digest() != _hx(dr["randomness"], "randomness", 32):
        bad(R_RANDOMNESS, f"round {dr['round']}")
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
    p = pulse_of(rec["nist_pulse"])
    dr = load_object(rec["drand_round"], "drand answer")
    return derive_seed(body["domain"], body["commit"], body["purpose_sha256"], p["chainIndex"], p["pulseIndex"],
                       p["outputValue"], body["drand"]["chain_hash"], dr["round"], dr["randomness"])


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
    """Offline replay of a stored draw record. Empty: agree (the stored seed is the derived one, and the record's
    own status and findings say that it was drawn)."""
    try:
        _fields(rec, "draw record", ("schema", "commitment", "commitment_id", "witness", "nist_pulse", "nist_previous",
                                     "drand_round", "seed", "findings", "status"))
    except BeaconError as e:
        return [Finding(e.reason, e.detail)]
    found = check_draw(rec, pins, ver)
    if not found and rec["seed"] is None:
        found.append(Finding(R_SEED, "the record holds no seed"))
    if not found and (rec["status"], rec["findings"]) != ("drawn", []):
        found.append(Finding(R_RECORD, "the record holds a seed, but its status or findings say it was refused"))
    return found


# ---- the append-only commitments log ----

ZERO = "0" * 64
LOCK_WAIT_S = 30.0
_LOCK_AT = 0x7FFFFFF0   # Windows locks bytes, not files: one byte that no log reaches, so that reading goes on
# event -> its fields besides schema, seq, prev, event and commitment_id
EVENTS: dict[str, tuple[str, ...]] = {
    "commit": ("commitment",), "witness": ("witness",), "unresolved": ("reason",),
    "refused": ("reason", "record_sha256"), "completed": ("record_sha256",), "abandoned": ("reason",)}


def _try_lock(fd: int, exclusive: bool) -> bool:
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, _LOCK_AT, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
    else:
        import fcntl                  # POSIX only; imported here so the module still imports elsewhere
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def _unlock(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, _LOCK_AT, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _locked(fd: int, exclusive: bool) -> Generator[None, None, None]:
    """The lock is on the log itself, so there is no lock file, and two names of one log share one lock."""
    end = time.monotonic() + LOCK_WAIT_S
    while not _try_lock(fd, exclusive):
        if time.monotonic() >= end:
            raise BeaconError(R_BUSY, f"waited {LOCK_WAIT_S:.0f} s")
        time.sleep(0.01)
    try:
        yield
    finally:
        _unlock(fd)


def _line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _cut_detail(data: bytes, cut: int) -> str:
    """What is known of a last line without a line end, which begins at byte `cut`, and what can be done. Whether its
    event was reported is not known: the write may have been interrupted, or the end was lost afterwards."""
    head = f"the last {len(data) - cut} bytes, from byte {cut} on, have no line end"
    try:
        events, _ = _parse_log(data + b"\n")
        campaigns(events)
    except BeaconError:
        return (f"{head} and are not a whole event that fits the log. The log cannot tell whether writing them was "
                "interrupted or the rest was lost later, after a command had reported the event as recorded. If "
                "another copy of the log holds the whole line, use that copy. If none does, keep a copy of this log "
                "and remove exactly these bytes; what the event recorded is then no longer in the log")
    ev = events[-1]
    return (f"{head}, but they are a whole event ({ev['event']} for {ev['commitment_id'][:16]}) that fits the log. The "
            "log cannot tell whether a command reported it as recorded. Remove nothing: keep a copy of the log and "
            "add one line feed (byte 0x0a) at its end; the event then counts")


def _parse_log(data: bytes) -> tuple[list[Table], str]:
    """(events, hash of the last line). Lines end with a line feed and with nothing else."""
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        campaigns(_parse_log(data[:cut])[0])           # a fault in an earlier line is named first
        raise BeaconError(R_CUT, _cut_detail(data, cut))
    events: list[Table] = []
    prev = ZERO
    for n, line in enumerate(data.split(b"\n")[:-1]):
        try:
            ev = load_object(line, "event")
        except BeaconError as e:
            raise BeaconError(R_LOG, f"line {n + 1}: {e.detail}") from e
        if ev.get("schema") != SCHEMA_LOG or ev.get("seq") != n or ev.get("prev") != prev:
            raise BeaconError(R_LOG, f"line {n + 1}")
        events.append(ev)
        prev = _line_hash(line)
    return events, prev


def read_log(path: Path) -> list[Table]:
    """The log's events, each chained to the previous line by sha256; a broken chain raises R_LOG, an unfinished
    last line R_CUT, with what can be done about it (`_cut_detail`). A log that does not exist has no events."""
    if not path.exists():
        return []
    with path.open("rb", buffering=0) as fh, _locked(fh.fileno(), exclusive=False):
        fh.seek(0)
        return _parse_log(fh.readall())[0]


def _inside(path: Path, top: Path) -> bool:
    try:
        path.resolve().relative_to(top.resolve())
        return True
    except ValueError:
        return False


def _next_event(events: Sequence[Table], prev: str, event: Table) -> tuple[Table, bytes]:
    """The event as it would stand in the log, and its line; refuses one that the log could not be read with."""
    if not {"schema", "seq", "prev"}.isdisjoint(event):
        raise BeaconError(R_EVENT, "schema, seq and prev are set by the log")
    ev: Table = {"schema": SCHEMA_LOG, "seq": len(events), "prev": prev, **event}
    _apply(campaigns(events), ev)
    return ev, canonical(ev).encode("utf-8") + b"\n"


def append_log(path: Path, event: Table, checkout: Path | None = None) -> Table:
    """Append one event; refuses a log inside `checkout`, and every event after which the log could not be read
    (`_apply`). Reading, checking and writing are under one lock across processes. A refused event, or one that
    could not be written in full, leaves the log byte for byte as it was."""
    if checkout is not None and _inside(path, checkout):
        raise BeaconError(R_IN_CHECKOUT, str(path))
    if not path.exists():
        _next_event([], ZERO, event)              # a refused first event creates no file
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+", buffering=0) as fh, _locked(fh.fileno(), exclusive=True):
        fh.seek(0)
        data = fh.readall()
        ev, line = _next_event(*_parse_log(data), event)
        try:
            if fh.write(line) != len(line):
                raise OSError("the event could not be written in full")
            os.fsync(fh.fileno())
        except BaseException:
            os.ftruncate(fh.fileno(), len(data))
            raise
    return ev


def _apply(state: dict[str, Table], ev: Table) -> None:
    """Take one event into the campaigns `state`, or refuse it by a named reason."""
    try:
        kind, cid = _text(ev.get("event"), "event"), _text(ev.get("commitment_id"), "commitment_id")
        if kind not in EVENTS:
            raise BeaconError(R_EVENT, f"unknown event {kind!r}")
        if kind != "commit" and cid not in state:
            raise BeaconError(R_UNKNOWN, f"event {kind} for {cid[:16]!r}")
        if kind != "commit" and state[cid]["status"] in ("completed", "abandoned"):
            raise BeaconError(R_CLOSED, f"{cid[:16]} is {state[cid]['status']}")
        _fields(ev, f"event {kind}", ("schema", "seq", "prev", "event", "commitment_id", *EVENTS[kind]))
        if kind == "commit":
            body = check_commitment(ev["commitment"])
            if commitment_id(body) != cid:
                raise BeaconError(R_ALTERED, "the commitment's sha256 is not the commitment id")
            if cid in state:
                raise BeaconError(R_REPEATED, cid[:16])
            state[cid] = {"commitment": body, "witness": None, "status": "open", "reason": "", "record_sha256": ""}
            return
        if kind == "witness":
            check_witness(ev["witness"])
            state[cid]["witness"] = ev["witness"]
            return
        reason, sha = ev.get("reason", ""), ev.get("record_sha256", "")
        with _shaped():
            if "reason" in EVENTS[kind] and not _text(reason, "reason").encode("utf-8").strip():
                raise BeaconError(R_RECORD, "the reason is empty")
        if "record_sha256" in EVENTS[kind]:
            _hx(sha, "record_sha256", 32)
        if kind == "completed" and state[cid]["witness"] is None:
            raise BeaconError(R_RECORD, "completed without a witness receipt")
        state[cid].update(status=kind, reason=reason, record_sha256=sha)
    except BeaconError as e:
        if e.reason == R_RECORD:
            raise BeaconError(R_EVENT, e.detail) from e
        raise


def campaigns(events: Sequence[Table]) -> dict[str, Table]:
    """Commitment id -> {"commitment", "witness", "status", "reason", "record_sha256"}; status is open, unresolved,
    refused, completed or abandoned (the last one wins; completed and abandoned are final)."""
    out: dict[str, Table] = {}
    for n, ev in enumerate(events):
        try:
            _apply(out, ev)
        except BeaconError as e:
            raise BeaconError(R_LOG, f"line {n + 1}: {e}") from e
    return out


def open_campaign(events: Sequence[Table], cid: str) -> Table:
    """The campaign `cid`, if it is in the log and not closed."""
    c = campaigns(events).get(cid)
    if c is None:
        raise BeaconError(R_UNKNOWN, repr(cid[:64]))
    if c["status"] in ("completed", "abandoned"):
        raise BeaconError(R_CLOSED, f"{cid[:16]} is {c['status']}")
    return c


def check_logged(events: Sequence[Table], rec: Table, record_sha256: str) -> list[Finding]:
    """Whether the log holds the draw record whose file has the sha256 `record_sha256`: the same commitment, and the
    campaign completed with exactly this file."""
    cid = str(rec.get("commitment_id"))
    c = campaigns(events).get(cid)
    if c is None:
        return [Finding(R_UNLOGGED, f"the log has no commitment {cid[:16]}")]
    out: list[Finding] = []
    if c["status"] != "completed":
        out.append(Finding(R_UNLOGGED, f"the log says {c['status']}"))
    elif c["record_sha256"] != record_sha256:
        out.append(Finding(R_UNLOGGED, f"the log names the record {c['record_sha256'][:16]}, this file is "
                                       f"{record_sha256[:16]}"))
    return out


def build_report(events: Sequence[Table]) -> Table:
    """Every commitment in the log, completed or not, with its status and reason."""
    return {"schema": SCHEMA_REPORT,
            "campaigns": [{"commitment_id": cid, "status": c["status"], "reason": c["reason"]}
                          for cid, c in sorted(campaigns(events).items())]}


def check_report(events: Sequence[Table], report: Table) -> list[Finding]:
    """Refuses a report that omits any logged commitment (abandoned ones included), names one twice or one that is
    not in the log, or misstates a status or a reason; and any report while the log has no commitment."""
    out: list[Finding] = []
    logged = campaigns(events)
    if not logged:
        out.append(Finding(R_NO_LOG, "there is nothing a report could be checked against"))
    listed: dict[str, Table] = {}
    try:
        if _fields(report, "report", ("schema", "campaigns"))["schema"] != SCHEMA_REPORT:
            raise BeaconError(R_RECORD, "schema of the report")
        for v in _list(report["campaigns"], "campaigns"):
            row = _fields(v, "report row", ("commitment_id", "status", "reason"))
            cid = _text(row["commitment_id"], "commitment_id")
            if cid in listed:
                out.append(Finding(R_MISSTATED, f"{cid[:16]} is listed twice"))
            if cid not in logged:
                out.append(Finding(R_MISSTATED, f"{cid[:16]} is not in the log"))
            listed[cid] = row
    except BeaconError as e:
        return [*out, Finding(e.reason, e.detail)]
    for cid, c in sorted(logged.items()):
        if cid not in listed:
            out.append(Finding(R_UNREPORTED, f"{cid[:16]} ({c['status']})"))
            continue
        for name in ("status", "reason"):
            if listed[cid][name] != c[name]:
                out.append(Finding(R_MISSTATED, f"{cid[:16]}: {name} {listed[cid][name]!r}, log {c[name]!r}"))
    return out
