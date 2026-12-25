"""Certificate data of the wrong form, with the Python decoder switched off: Lean itself refuses it (v0.1.9.1).

An alternative, player, point or table entry out of range used to be read modulo n, a missing table entry as 0, and a
surplus one not at all; a profile without voters makes every score 0. Only the decoders refused such data, so the
kernel would have certified a claim about other data than the certificate states. Now the emitted file writes plain
numbers and builds the object only from a proof of a test on them (lean/Custodes/*/...Data.lean).

tests/fixtures/data_in_lean/planted.json holds one fault per case and the same data without it. The Lean test runs both
through custodes_cert.run with a decoder that converts and refuses nothing. rust/custodes-check/tests/recheck_corpus.rs
reads the same file, so the two answers can be compared case by case."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from math import prod
from pathlib import Path
from typing import Any

import pytest

from custodes_cert import emit, run, schema, specs

REPO = Path(__file__).resolve().parent.parent
CASES: list[dict[str, Any]] = json.loads(
    (REPO / "tests" / "fixtures" / "data_in_lean" / "planted.json").read_text(encoding="utf-8"))["cases"]
FAMILIES = ("Q.vote_", "Q.game_", "Q.coop_", "Q.mod_", "Fin.")
TABLES = {"u", "lo", "hi", "u_yes", "u_no", "sigma", "A", "L"}
LISTS = {"mu", "beta", "pi", "pot", "v", "x", "dv"}
NUMBERS = {"eps", "v", "tau", "L", "U", "L1", "U1", "L2", "U2"}


def _ext(v: str) -> F | None:
    return None if v == "inf" else F(v)


def _value(key: str, v: Any) -> Any:
    if key in TABLES and not isinstance(v, str):
        return [[F(x) for x in r] for r in v]
    if key in LISTS and not isinstance(v, (str, int)):
        return [F(x) for x in v]
    if key in NUMBERS and isinstance(v, str):
        return _ext(v)
    return v


def _stratum(v: Mapping[str, Any]) -> dict[str, Any]:
    return {"d": [[_ext(e) for e in r] for r in v["d"]], "pts": v["pts"], "vals": [F(x) for x in v["vals"]]}


def loose(spec_id: str, data: Mapping[str, Any]) -> dict[str, Any]:
    """What the spec's decoder returns, without any of its refusals."""
    d: dict[str, Any] = {k: _value(k, v) for k, v in data.items()}
    if spec_id.startswith("Q.vote_"):
        d = {"counts": None, "scores": None, "dictator": 0, **d}
    elif spec_id.startswith("Q.coop_"):
        d["lam"] = [(m, F(w)) for m, w in d.pop("lambda", [])]
    elif spec_id == "Q.mod_conditional":
        d["stratum"] = _stratum(d["stratum"])
    elif spec_id == "Q.mod_contrast":
        d["s1"], d["s2"] = map(_stratum, d.pop("strata"))
    elif spec_id == "Fin.monoid":
        d["n"] = len(d["T"])
    if "s" in d:
        d["N"], d["P"] = len(d["s"]), prod(d["s"])
    return d


def cert(case: Mapping[str, Any], which: str) -> dict[str, object]:
    sid = case["spec_id"]
    return {**schema.make(sid, specs.get(sid).field, case[which])}


def decoders_off(mp: pytest.MonkeyPatch) -> None:
    for sid in {c["spec_id"] for c in CASES}:
        def decode(self: object, data: Mapping[str, Any], sid: str = sid) -> dict[str, Any]:
            return loose(sid, data)
        mp.setattr(type(specs.get(sid)), "decode", decode)


def test_every_spec_of_the_families_has_a_case() -> None:
    """All but Q.game_not_ess, whose data are a square table and two lists: Lean's types fix every length."""
    ids = {s for s in specs.SPECS if s.startswith(FAMILIES)}
    assert ids - {c["spec_id"] for c in CASES} == {"Q.game_not_ess"}
    assert len({c["name"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_decoder_still_refuses_first(case: dict[str, Any]) -> None:
    """The decoder's message names the entry; the good data pass and give the same text as the loose decoder."""
    with pytest.raises(schema.SchemaError):
        emit.emit(cert(case, "bad"))
    good = cert(case, "good")
    sp: Any = specs.get(case["spec_id"])
    assert sp.body(loose(case["spec_id"], case["good"])) in emit.emit(good)[0]


@pytest.mark.parametrize("path", sorted((REPO / "python" / "custodes_cert" / "selftest_certs").glob("*.json")),
                         ids=lambda p: p.stem)
def test_no_bare_numeral_as_an_index(path: Path) -> None:
    """In an emitted file no definition of type `Fin n`, or list or function of such, takes a bare numeral, and no
    reader that fills a gap (`getD ... 0`) is called directly."""
    c = json.loads(path.read_text(encoding="utf-8"))
    src, _ = emit.emit(c)
    for line in src.splitlines():
        m = re.match(r"def \w+ : (.*?) := (.*)$", line)
        if m and re.search(r"(^|→ |List \()Fin \S+\)?$", m.group(1)):
            assert not re.fullmatch(r"!?\[?[\d, \[\]!]*\d[\d, \[\]!]*", m.group(2)), line
    assert not re.search(r"ofTable|mixedOfLists|beliefOfList|ofMasks|lamOfList|ofCounts|getD", src)


@pytest.mark.lean_kernel
def test_lean_refuses_what_the_decoder_would(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the decoders off: every good certificate is accepted, every bad one is a REJECT, and the first error stands
    at the declaration the case names."""
    decoders_off(monkeypatch)
    # one file per certificate in .work/certs: cases that share their good data are run once
    good = {str(cert(c, "good")["sha256"]): (c, "good") for c in CASES}
    jobs = [*good.values(), *((c, "bad") for c in CASES)]

    def one(job: tuple[dict[str, Any], str]) -> str | None:
        case, which = job
        ce = cert(case, which)
        v = run.run_cert(ce, timeout=600)
        if which == "good":
            return None if v["verdict"] == "ACCEPT" else f"{case['name']}: good data refused: {v.get('reason')}"
        if v["verdict"] != "REJECT":
            return f"{case['name']}: {v['verdict']}: {v.get('reason')}"
        m = re.search(r"\.lean:(\d+):\d+: error", v["reason"])
        src = emit.emit(ce)[0].splitlines()
        at = src[int(m.group(1)) - 1] if m else ""
        name = re.match(r"(?:def|theorem) (\w+) :", at)
        got = name.group(1) if name else at
        return None if got == case["refused_at"] else f"{case['name']}: refused at {got}, not {case['refused_at']}"

    with ThreadPoolExecutor(3) as ex:
        wrong = [r for r in ex.map(one, jobs) if r]
    assert wrong == []
