"""Canonical JSON schema v1.

    {"schema": "custodes.cert/1", "spec_id": str, "field": "Q" | "QI" | "Fin",
     "data": {name: value}, "sha256": hex(canonical(data-part))}

Scalars are strings: a rational is "p" or "p/q" in lowest terms with q > 1; a Gaussian rational is
a two-element list [re, im] of rationals. Floats are refused. A matrix is a list of rows; a vector a
list. `canonical` is JSON with sorted keys and no whitespace; the hash covers schema, spec_id,
field and data."""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction

from . import SCHEMA

_RAT = re.compile(r"^-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?$")


class SchemaError(ValueError):
    pass


def enc_q(x: Fraction | int) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def dec_q(s) -> Fraction:
    if not isinstance(s, str) or not _RAT.match(s):
        raise SchemaError(f"not a canonical rational string: {s!r}")
    x = Fraction(s)
    if enc_q(x) != s:
        raise SchemaError(f"rational not in lowest terms / canonical form: {s!r}")
    return x


def enc_qi(z) -> list[str]:
    return [enc_q(z[0]), enc_q(z[1])]


def dec_qi(v) -> tuple[Fraction, Fraction]:
    if not (isinstance(v, list) and len(v) == 2):
        raise SchemaError(f"not a Gaussian rational pair: {v!r}")
    return dec_q(v[0]), dec_q(v[1])


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(cert: dict) -> str:
    core = {k: cert[k] for k in ("schema", "spec_id", "field", "data")}
    return hashlib.sha256(canonical(core).encode()).hexdigest()


def make(spec_id: str, field: str, data: dict) -> dict:
    cert = {"schema": SCHEMA, "spec_id": spec_id, "field": field, "data": data}
    cert["sha256"] = digest(cert)
    return cert


def validate(cert: dict) -> None:
    """Structural validation; raises SchemaError. Shapes are checked by the spec decoders."""
    if not isinstance(cert, dict):
        raise SchemaError("certificate is not an object")
    for k in ("schema", "spec_id", "field", "data", "sha256"):
        if k not in cert:
            raise SchemaError(f"missing key {k!r}")
    if cert["schema"] != SCHEMA:
        raise SchemaError(f"unknown schema {cert['schema']!r}")
    if cert["field"] not in ("Q", "QI", "Fin"):
        raise SchemaError(f"unknown field {cert['field']!r}")
    if digest(cert) != cert["sha256"]:
        raise SchemaError("sha256 does not match the canonical content")


def dec_mat(v, dec, rows: int | None = None, cols: int | None = None):
    if not isinstance(v, list) or not all(isinstance(r, list) for r in v):
        raise SchemaError("matrix must be a list of rows")
    if rows is not None and len(v) != rows:
        raise SchemaError(f"expected {rows} rows, got {len(v)}")
    widths = {len(r) for r in v}
    if len(widths) > 1:
        raise SchemaError("ragged matrix")
    if cols is not None and v and widths != {cols}:
        raise SchemaError(f"expected {cols} columns")
    return [[dec(x) for x in r] for r in v]


def dec_vec(v, dec, n: int | None = None):
    if not isinstance(v, list):
        raise SchemaError("vector must be a list")
    if n is not None and len(v) != n:
        raise SchemaError(f"expected length {n}, got {len(v)}")
    return [dec(x) for x in v]
