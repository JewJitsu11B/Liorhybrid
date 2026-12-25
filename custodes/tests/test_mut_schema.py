"""Mutation-killing tests for custodes_cert/schema.py (tools/mutmut_run.sh, 'custodes_cert.schema.*').

Each test pins one behaviour a surviving mutant changed: the exact error text (a mutant that blanks or
rewrites a message is a real regression for anyone reading a refusal), the exact boundary of every size
check, and the exact keys of the hashed envelope."""
from __future__ import annotations

import hashlib
import re
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import SCHEMA, schema  # noqa: E402
from custodes_cert.schema import SchemaError  # noqa: E402


def refused(msg: str) -> pytest.RaisesExc[SchemaError]:
    """The exact SchemaError (not a bare ValueError from Fraction, not a TypeError) with exactly `msg`."""
    return pytest.raises(SchemaError, match="^" + re.escape(msg) + "$")


def test_loads_refuses_a_key_written_twice() -> None:
    assert schema.loads('{"a": 1, "b": [{"a": 2}, {"a": 3}]}') == {"a": 1, "b": [{"a": 2}, {"a": 3}]}
    assert schema.loads(b'[{}, 1]') == [{}, 1]
    with refused("key 'a' is written twice in one object"):
        schema.loads('{"b": 0, "a": 1, "a": 1}')
    with refused("key 'data' is written twice in one object"):
        schema.loads('[{"x": {"data": 1, "\\u0064ata": 2}}]')


def test_is_rows() -> None:
    assert schema.is_rows([[1], []]) is True
    assert schema.is_rows([]) is True
    assert schema.is_rows([[1], 2]) is False
    assert schema.is_rows({}) is False        # an empty dict iterates as no rows: still not a list
    assert schema.is_rows({"a": 1}) is False


def test_enc_q() -> None:
    assert schema.enc_q(3) == "3"
    assert schema.enc_q(Fraction(-6, 4)) == "-3/2"
    assert schema.enc_q(Fraction(1, 2)) == "1/2"
    assert schema.enc_q(Fraction(7, 1)) == "7"


def test_dec_q_accepts_canonical() -> None:
    assert schema.dec_q("0") == 0
    assert schema.dec_q("-3/2") == Fraction(-3, 2)
    assert schema.dec_q("12") == Fraction(12)


def test_dec_q_refusals() -> None:
    with refused("not a canonical rational string: 5"):
        schema.dec_q(5)
    with refused("not a canonical rational string: 'abc'"):
        schema.dec_q("abc")
    with refused("not a canonical rational string: '1.5'"):
        schema.dec_q("1.5")
    with refused("rational not in lowest terms / canonical form: '2/4'"):
        schema.dec_q("2/4")
    with refused("rational not in lowest terms / canonical form: '3/1'"):
        schema.dec_q("3/1")


def test_qi_round_trip_and_refusals() -> None:
    z = (Fraction(1, 2), Fraction(-3))
    assert schema.enc_qi(z) == ["1/2", "-3"]
    assert schema.dec_qi(["1/2", "-3"]) == z
    with refused("not a Gaussian rational pair: ['1']"):
        schema.dec_qi(["1"])
    with refused("not a Gaussian rational pair: ['1', '2', '3']"):
        schema.dec_qi(["1", "2", "3"])
    with refused("not a Gaussian rational pair: '12'"):
        schema.dec_qi("12")


def test_canonical_and_digest() -> None:
    assert schema.canonical({"b": [1, "é"], "a": None}) == '{"a":null,"b":[1,"é"]}'
    cert = {"schema": "s", "spec_id": "i", "field": "Q", "data": {"x": "1"}, "sha256": "ignored", "extra": 1}
    core = {"data": {"x": "1"}, "field": "Q", "schema": "s", "spec_id": "i"}
    want = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert schema.digest(cert) == want


def test_make() -> None:
    c = schema.make("inv", "QI", {"m": [["1"]]})
    assert c == {"schema": SCHEMA, "spec_id": "inv", "field": "QI", "data": {"m": [["1"]]},
                 "sha256": schema.digest(c)}
    assert sorted(c) == ["data", "field", "schema", "sha256", "spec_id"]
    assert len(c["sha256"]) == 64


def test_checked_accepts_and_returns() -> None:
    c = schema.make("det", "Fin", {"n": "1"})
    assert schema.checked(c) is c
    schema.validate(c)   # no exception


def test_validate_is_checked() -> None:
    with refused("certificate is not an object"):
        schema.validate([1])


def test_checked_refusals() -> None:
    with refused("certificate is not an object"):
        schema.checked("x")
    good = schema.make("det", "Q", {"n": "1"})
    for k in ("schema", "spec_id", "field", "data", "sha256"):
        c = dict(good)
        del c[k]
        with refused(f"missing key {k!r}"):
            schema.checked(c)
    bad_schema = dict(good, schema="custodes.cert/0")
    with refused("unknown schema 'custodes.cert/0'"):
        schema.checked(bad_schema)
    for f in ("q", "qi", "fin", "FIN", "R"):
        c = dict(good, field=f)
        c["sha256"] = schema.digest(c)
        with refused(f"unknown field {f!r}"):
            schema.checked(c)
    for f in ("Q", "QI", "Fin"):
        c = dict(good, field=f)
        c["sha256"] = schema.digest(c)
        assert schema.checked(c) is c
    tampered = dict(good, sha256="0" * 64)
    with refused("sha256 does not match the canonical content"):
        schema.checked(tampered)


def test_dec_mat() -> None:
    assert schema.dec_mat([["1", "2"], ["3", "1/2"]], schema.dec_q) == \
        [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(1, 2)]]
    assert schema.dec_mat([["1"]], schema.dec_q, rows=1, cols=1) == [[Fraction(1)]]
    assert schema.dec_mat([], schema.dec_q, rows=0, cols=2) == []
    assert schema.dec_mat([["1"]], schema.dec_q, rows=None, cols=None) == [[Fraction(1)]]
    with refused("matrix must be a list of rows"):
        schema.dec_mat({}, schema.dec_q)
    with refused("matrix must be a list of rows"):
        schema.dec_mat(["1"], schema.dec_q)
    with refused("expected 2 rows, got 1"):
        schema.dec_mat([["1"]], schema.dec_q, rows=2)
    with refused("ragged matrix"):
        schema.dec_mat([["1"], ["1", "2"]], schema.dec_q)
    with refused("expected 2 columns"):
        schema.dec_mat([["1"]], schema.dec_q, cols=2)


def test_dec_vec() -> None:
    assert schema.dec_vec(["1", "-1/3"], schema.dec_q) == [Fraction(1), Fraction(-1, 3)]
    assert schema.dec_vec(["1"], schema.dec_q, n=1) == [Fraction(1)]
    with refused("vector must be a list"):
        schema.dec_vec("1", schema.dec_q)
    with refused("expected length 2, got 1"):
        schema.dec_vec(["1"], schema.dec_q, n=2)
