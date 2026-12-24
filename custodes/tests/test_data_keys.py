"""The keys a certificate may carry (v0.1.9.1): an unknown key is refused on every route, from one table.

A key no reader knows is a sentence the certificate's author believes is checked and nobody checks. The case that
showed it: `counts` of a plurality vote misspelled as `count`, with the hash made again, was emitted and the kernel
accepted the claim about the ballots without the counts. The Rust reader refused it from the start; its lists are
compared here with the Python table, so the two cannot drift apart."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import api, emit, run, schema, specs  # noqa: E402
from gates import g5_certs  # noqa: E402

BUNDLED = sorted((REPO / "python" / "custodes_cert" / "selftest_certs").glob("*.json"))
CORPUS = sorted(p for d in ("python/corpus", "python/examples", "python/custodes_cert/selftest_certs") for p in (REPO / d).rglob("*.json"))


def load(name: str) -> dict[str, Any]:
    return dict(json.loads((REPO / "python" / "custodes_cert" / "selftest_certs" / f"{name}.json").read_text(encoding="utf-8")))


def resealed(c: dict[str, Any]) -> dict[str, Any]:
    c["sha256"] = schema.digest(c)
    return c


def by_spec() -> dict[str, dict[str, Any]]:
    """One bundled certificate of each spec."""
    out: dict[str, dict[str, Any]] = {}
    for p in BUNDLED:
        c = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(c["spec_id"], c)
    return out


def test_a_misspelled_optional_key_is_refused_on_every_route() -> None:
    c = load("vote_plurality")
    emit.emit(c)
    c["data"]["count"] = c["data"].pop("counts")
    resealed(c)
    with pytest.raises(schema.SchemaError, match="unknown data key 'count'"):
        emit.emit(c)
    with pytest.raises(schema.SchemaError, match="unknown data key 'count'"):
        specs.get(c["spec_id"]).render(c["data"], None, "auto")
    r = api.validate(c)
    assert r["verdict"] != "PASS" and any("'count'" in e["message"] for e in r["errors"]), r


@pytest.mark.parametrize("spec_id", sorted(specs.SPECS))
def test_every_spec_refuses_a_key_it_does_not_know(spec_id: str) -> None:
    c = copy.deepcopy(by_spec()[spec_id])
    c["data"]["zz_unknown"] = "1"
    with pytest.raises(schema.SchemaError):
        emit.emit(resealed(c))


@pytest.mark.parametrize("spec_id", sorted(specs.SPECS))
def test_every_spec_names_a_required_key_that_is_absent(spec_id: str) -> None:
    c = copy.deepcopy(by_spec()[spec_id])
    for k in specs.DATA_KEYS[spec_id][0]:
        bad = copy.deepcopy(c)
        del bad["data"][k]
        with pytest.raises(schema.SchemaError):
            emit.emit(resealed(bad))


@pytest.mark.parametrize("where", ["stratum", "strata"])
def test_an_unknown_key_inside_a_stratum_is_refused(where: str) -> None:
    c = copy.deepcopy(by_spec()["Q.mod_conditional" if where == "stratum" else "Q.mod_contrast"])
    s = c["data"][where] if where == "stratum" else c["data"][where][1]
    s["weights"] = ["1"]
    with pytest.raises(schema.SchemaError, match="weights"):
        emit.emit(resealed(c))


def test_an_unknown_envelope_key_is_refused() -> None:
    """The hash covers schema, spec_id, field and data only: a further key could be added without breaking the seal."""
    c = load("inverse")
    c["note"] = "read by nobody"
    assert schema.digest(c) == c["sha256"]
    with pytest.raises(schema.SchemaError, match="unknown key 'note'"):
        emit.emit(c)


@pytest.mark.parametrize("data", [[], "x", None, 5])
def test_data_that_is_no_object_is_a_schema_error(data: object) -> None:
    c = load("inverse")
    c["data"] = data
    with pytest.raises(schema.SchemaError):
        emit.emit(resealed(c))


def twice(where: str) -> str:
    """The text of a sealed certificate with one key written twice, the true value last: json.loads takes the last one,
    so the seal holds, while a reader of the text sees the first."""
    text = json.dumps(load("vote_plurality"))
    old = {"envelope": '{"schema": ', "data": '"data": {'}[where]
    assert text.count(old) == 1
    key = '"spec_id": "Q.other", ' if where == "envelope" else '"ballots": [], '
    out = text.replace(old, "{" + key + '"schema": ' if where == "envelope" else old + key)
    assert json.loads(out) == json.loads(text)
    return out


@pytest.mark.parametrize("where,key", [("envelope", "spec_id"), ("data", "ballots")])
def test_a_key_written_twice_is_refused_by_every_reader_of_a_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], where: str, key: str) -> None:
    said = f"key '{key}' is written twice"
    (tmp_path / "certs").mkdir()
    p = tmp_path / "certs" / "c.json"
    p.write_text(twice(where), encoding="utf-8")
    r = api.dispatch(["validate", str(p)])
    assert r["verdict"] != "PASS" and said in json.dumps(r), r
    # no Lean root and a store of its own: a reader that lets the file through must neither run a kernel nor store it
    env = dict(os.environ, PYTHONPATH=str(REPO / "python"), PYTHONDONTWRITEBYTECODE="1",
               CUSTODES_ROOT=str(tmp_path / "none"), CUSTODES_ALEXANDRIA=str(tmp_path / "store"))
    k = subprocess.run([sys.executable, "-m", "custodes_cert.run", str(p)], capture_output=True, text=True, env=env,
                       check=False)
    assert k.returncode == 2 and said in k.stdout, k.stdout + k.stderr
    def accept(cert: object) -> dict[str, Any]:
        return {"verdict": "ACCEPT", "axioms": [], "result": "true"}
    monkeypatch.setattr(run, "run_cert", accept)
    t = tmp_path / "target.toml"
    t.write_text('name = "t"\nroot = "."\n[certs]\ndirs = ["certs"]\nmutate = false\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["g5_certs.py", "--target", str(t)])
    assert g5_certs.gate() == 1
    out = capsys.readouterr().out
    assert said in out, out


def test_no_json_file_of_the_corpus_writes_a_key_twice() -> None:
    for p in CORPUS:
        schema.loads(p.read_text(encoding="utf-8"))


def test_every_certificate_of_the_repository_has_only_known_keys() -> None:
    n = 0
    for p in CORPUS:
        doc: object = json.loads(p.read_text(encoding="utf-8"))
        if not schema.is_obj(doc) or doc.get("schema") != "custodes.cert/1" or doc.get("spec_id") not in specs.SPECS:
            continue
        c: dict[str, Any] = dict(doc)
        specs.check_data_keys(c["spec_id"], c["data"])
        n += 1
    assert n >= 200


def test_every_bundled_certificate_still_passes() -> None:
    for p in BUNDLED:
        c = json.loads(p.read_text(encoding="utf-8"))
        assert api.validate(c)["verdict"] == "PASS", p.name
        emit.emit(c)


def rust_keys() -> dict[str, tuple[set[str], set[str]]]:
    """(required, optional) of every spec as rust/custodes-cert/src/spec.rs has them: the arms of `check_data`, a list
    given by name (`known`, `req`) or in a function of its own (img_stack, img_grid) looked up."""
    src = (REPO / "rust" / "custodes-cert" / "src" / "spec.rs").read_text(encoding="utf-8")
    call = re.compile(r"keys\(data, &(\[[^\]]*\]|\w+), &(\[[^\]]*\])\)\?;")

    def words(t: str) -> set[str]:
        return set(re.findall(r'"([^"]+)"', t))

    def read(body: str) -> tuple[set[str], set[str]]:
        m = call.search(body)
        assert m is not None, body[:200]
        req = m[1]
        if not req.startswith("["):
            named = re.search(rf"let {req} = (\[[^\]]*\]);", body)
            assert named is not None, req
            req = named[1]
        return words(req), words(m[2])
    out: dict[str, tuple[set[str], set[str]]] = {}
    arms = src[src.index("pub fn check_data("):]
    for m in re.finditer(r'^        ((?:"[\w.]+"(?: \| )?)+) => (.*?)(?=^        ["_])', arms, re.S | re.M):
        body = m[2]
        if call.search(body) is None:
            fn = re.match(r"(?:\{\s*)?(\w+)\(data\)", body)
            assert fn is not None, body[:200]
            body = src[src.index(f"fn {fn[1]}("):]
        for sid in words(m[1]):
            out[sid] = read(body)
    return out


def test_the_table_is_the_rust_readers() -> None:
    assert set(specs.DATA_KEYS) == set(specs.SPECS)
    assert {s: (set(a), set(b)) for s, (a, b) in specs.DATA_KEYS.items()} == rust_keys()


def test_the_schema_a_reader_is_shown_has_the_optional_keys() -> None:
    """api._keys read the bundled examples only: a legitimate `counts` of a Condorcet winner was called unknown."""
    c = copy.deepcopy(by_spec()["Q.vote_condorcet_winner"])
    n = len(c["data"]["ballots"])
    c["data"].setdefault("counts", [1] * n)
    assert api.validate(resealed(c))["verdict"] == "PASS", api.validate(c)["errors"]
