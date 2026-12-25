"""Canonical JSON schema v1.

    {"schema": "custodes.cert/1", "spec_id": str, "field": "Q" | "QI" | "Fin" | "B",
     "data": {name: value}, "sha256": hex(canonical(data-part))}

Scalars are strings: a rational is "p" or "p/q" in lowest terms with q > 1; a Gaussian rational is
a two-element list [re, im] of rationals. Floats are refused. A matrix is a list of rows; a vector a
list. `canonical` is JSON with sorted keys and no whitespace; the hash covers schema, spec_id,
field and data. Field `B` (Boolean certificates: a CNF and its LRAT refutation, family F3b) carries
integers only."""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction
from typing import Any, Callable, TypeAlias, TypeGuard, TypeVar

from . import SCHEMA

_RAT = re.compile(r"^-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?$")

T = TypeVar("T")

ENVELOPE = ("schema", "spec_id", "field", "data", "sha256")   # the keys of a certificate, all required, no other

# A certificate as read from JSON. `json.loads` returns Any (the stdlib boundary): nothing about its
# shape is known until `validate` and the spec decoders have checked it.
Cert: TypeAlias = dict[str, Any]
# A Gaussian rational re + i im.
GI: TypeAlias = tuple[Fraction, Fraction]
QMat: TypeAlias = list[list[Fraction]]

class SchemaError(ValueError):
    pass

def is_list(v: object) -> TypeGuard[list[object]]:
    """`isinstance(v, list)`, telling the type checker the elements are still unchecked."""
    return isinstance(v, list)

def is_obj(v: object) -> TypeGuard[dict[Any, Any]]:
    """`isinstance(v, dict)` for a parsed JSON value. Keys and values stay unchecked (Any, as json.loads
    gives them; JSON object keys are strings, but a caller may hand over any dict)."""
    return isinstance(v, dict)


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SchemaError(f"key {k!r} is written twice in one object")
        out[k] = v
    return out


def loads(text: str | bytes) -> Any:
    """json.loads for a certificate file. Of two values under one key json.loads keeps the last and says nothing: the
    seal holds, and a person who reads the file sees the first."""
    return json.loads(text, object_pairs_hook=_once)


def is_rows(v: object) -> TypeGuard[list[list[object]]]:
    """A list whose every element is a list (elements unchecked)."""
    return is_list(v) and all(is_list(r) for r in v)

def enc_q(x: Fraction | int) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"

def dec_q(s: object) -> Fraction:
    if not isinstance(s, str) or not _RAT.match(s):
        raise SchemaError(f"not a canonical rational string: {s!r}")
    x = Fraction(s)
    if enc_q(x) != s:
        raise SchemaError(f"rational not in lowest terms / canonical form: {s!r}")
    return x

def enc_qi(z: GI) -> list[str]:
    return [enc_q(z[0]), enc_q(z[1])]

def dec_qi(v: object) -> GI:
    if not (is_list(v) and len(v) == 2):
        raise SchemaError(f"not a Gaussian rational pair: {v!r}")
    return dec_q(v[0]), dec_q(v[1])

def canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def digest(cert: Cert) -> str:
    core = {k: cert[k] for k in ("schema", "spec_id", "field", "data")}
    return hashlib.sha256(canonical(core).encode()).hexdigest()

def make(spec_id: str, field: str, data: dict[str, Any]) -> Cert:
    cert: Cert = {"schema": SCHEMA, "spec_id": spec_id, "field": field, "data": data}
    cert["sha256"] = digest(cert)
    return cert

def validate(cert: object) -> None:
    """Structural validation; raises SchemaError. Shapes are checked by the spec decoders."""
    checked(cert)


def checked(cert: object) -> Cert:
    """`validate`, returning the certificate (now known to be an object with the envelope keys)."""
    if not is_obj(cert):
        raise SchemaError("certificate is not an object")
    for k in ENVELOPE:
        if k not in cert:
            raise SchemaError(f"missing key {k!r}")
    for k in cert:
        if k not in ENVELOPE:   # the hash does not cover it, so anyone could add it to a sealed certificate
            raise SchemaError(f"unknown key {k!r} (the envelope is {', '.join(ENVELOPE)})")
    c = cert
    if c["schema"] != SCHEMA:
        raise SchemaError(f"unknown schema {c['schema']!r}")
    if c["field"] not in ("Q", "QI", "Fin", "B"):
        raise SchemaError(f"unknown field {c['field']!r}")
    if not is_obj(c["data"]):
        raise SchemaError("data is not an object")
    if digest(c) != c["sha256"]:
        raise SchemaError("sha256 does not match the canonical content")
    return c

def dec_mat(v: object, dec: Callable[[object], T], rows: int | None = None,
            cols: int | None = None) -> list[list[T]]:
    if not is_rows(v):
        raise SchemaError("matrix must be a list of rows")
    if rows is not None and len(v) != rows:
        raise SchemaError(f"expected {rows} rows, got {len(v)}")
    widths = {len(r) for r in v}
    if len(widths) > 1:
        raise SchemaError("ragged matrix")
    if cols is not None and v and widths != {cols}:
        raise SchemaError(f"expected {cols} columns")
    return [[dec(x) for x in r] for r in v]

def dec_vec(v: object, dec: Callable[[object], T], n: int | None = None) -> list[T]:
    if not is_list(v):
        raise SchemaError("vector must be a list")
    if n is not None and len(v) != n:
        raise SchemaError(f"expected length {n}, got {len(v)}")
    return [dec(x) for x in v]
