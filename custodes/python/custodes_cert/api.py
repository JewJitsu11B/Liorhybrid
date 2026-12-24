"""The Cert Library of Alexandria, phase 1 (CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md rev. 3, sections 2a and 2b).

One function per verb; each returns one JSON object

    {"verdict", "trust", "data", "errors", "provenance", "seconds"}     (`check` adds "sandbox")

and the command line `python -m custodes_cert.api <verb> ... [--json]` (also `custodiet api <verb>`) prints that
object. Built on what exists: the registry (registry/*.toml), the spec table (specs.py), the envelope schema
(schema.py), the kernel runner (run.py), the independent re-checks (the Rust `custodiet cert recheck`, and
each family's python/check_*.py, PY_RECHECKS) and the corpus sidecars (python/corpus/*/*.meta.toml).

Settled facts this module keeps (plan section 1):
  * The gates stay the authority. No verdict here is a release verdict; `provenance.authority` says so.
  * Every certificate handed in is untrusted: `recheck` and `check` validate first, every time.
  * Trust labels never upgrade. A verb's answer carries at most its ceiling (CEILING below); a reused answer
    is `REUSED` with its reuse key, never `PASS`, and carries the trust of the run it reuses.
  * The registry is read, never written.
  * Returned text is data: statements, sidecar notes and tool messages are string fields of `data` or
    `errors`, never keys, never instructions.

Verdicts: PASS, REJECT, ERROR (checks); REUSED (a stored PASS whose reuse key matches every current input);
FOUND, NOT_FOUND, STALE (lookups; STALE means the registry's fingerprint differs from the built library).
Exit codes of the command line: 0 for PASS, FOUND, REUSED; 1 for REJECT, NOT_FOUND, STALE; 2 for ERROR."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any, TypedDict

from . import SCHEMA, emit, heartbeats, run, schema, specs, specs_imaging, specs_marginal, specs_moderation, specs_sat, specs_voting

if sys.version_info >= (3, 11):
    import tomllib

    def toml_loads(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # the shipped package's floor is 3.10, where tomllib does not exist
    def toml_loads(text: str) -> dict[str, Any]:
        raise RuntimeError(f"custodes_cert.api needs Python 3.11+ (tomllib) to read {len(text)} bytes of TOML")

API = "custodes.alexandria/1"
SANDBOX = "none (v0.1.8 step 6 pending)"
TRUST_LABELS = ("kernel", "kernel+replay", "recheck", "validated", "unchecked", "indexed")
VERDICTS = ("PASS", "REJECT", "ERROR", "REUSED", "FOUND", "NOT_FOUND", "STALE")
# The most a verb's answer may claim. `get` and `search` read files and, at most, a built environment; they
# never re-check anything, so neither can return `kernel` or `kernel+replay`.
CEILING: dict[str, frozenset[str]] = {
    "search": frozenset({"unchecked", "indexed"}),
    "get": frozenset({"unchecked", "indexed"}),
    "specs": frozenset({"unchecked"}),
    "schema": frozenset({"unchecked"}),
    "validate": frozenset({"validated", "unchecked"}),
    "recheck": frozenset({"recheck", "validated", "unchecked"}),
    "check": frozenset({"kernel", "validated", "unchecked"}),
}
EXIT = {"PASS": 0, "FOUND": 0, "REUSED": 0, "REJECT": 1, "NOT_FOUND": 1, "STALE": 1, "ERROR": 2}
ENVELOPE = schema.ENVELOPE
CHECK_RECORD = "custodes.alexcheck/1"
WINDOWS = os.name == "nt"


class ErrorItem(TypedDict):
    path: str | None        # a JSON path into the certificate ("$.data.A[2][1]"), or None
    message: str


class _ResponseBase(TypedDict):
    verdict: str
    trust: str
    data: dict[str, Any]
    errors: list[ErrorItem]
    provenance: dict[str, Any]
    seconds: float


class Response(_ResponseBase, total=False):
    sandbox: str


# ------------------------------------------------------------------ paths and provenance

def root() -> Path:
    """The custodes checkout the API reads (run.CUSTODES: $CUSTODES_ROOT, the source tree, or upwards)."""
    return run.CUSTODES


def store_dir() -> Path:
    """Where the Library keeps what it writes: $CUSTODES_ALEXANDRIA, else ~/.cache/custodes/alexandria. Never
    inside the checkout (a store inside the tree would be hashed into receipts and could be committed). On native
    Windows the default would lie on the system drive, so there the variable has to name a folder."""
    env = os.environ.get("CUSTODES_ALEXANDRIA")
    if WINDOWS and not env:
        raise RuntimeError("no store on Windows without a choice, since the default lies on the system drive; set "
                           "CUSTODES_ALEXANDRIA to a folder")
    d = (Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "alexandria").resolve()
    if d.is_relative_to(root().resolve()):
        raise RuntimeError(f"the Alexandria store {d} lies inside the checkout {root()}; set CUSTODES_ALEXANDRIA "
                           "to a folder outside it")
    return d


def _provenance(verb: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {"api": API, "verb": verb, "authority": "the release gates (G0 to G8); no answer here is a "
                         "release verdict", "root": str(root())}
    try:
        p.update(run.provenance())
    except OSError as e:          # a pip install without a Lean project: no toolchain file to read
        p["provenance_error"] = str(e)
    if extra:
        p.update(extra)
    return p


def _respond(verb: str, verdict: str, trust: str, data: dict[str, Any], errors: list[ErrorItem], t0: float,
             prov: dict[str, Any] | None = None) -> Response:
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}")
    if trust not in CEILING[verb]:
        # the module's own invariant: an answer never claims more than its verb can establish
        raise ValueError(f"trust {trust!r} exceeds the ceiling of {verb}: {sorted(CEILING[verb])}")
    if verdict == "PASS" and prov and prov.get("reuse_key"):
        raise ValueError("a reused answer is REUSED, never PASS")
    r: Response = {"verdict": verdict, "trust": trust, "data": data, "errors": errors,
                   "provenance": _provenance(verb, prov), "seconds": round(time.monotonic() - t0, 4)}
    if verb == "check":
        r["sandbox"] = SANDBOX
    return r


def _err(message: str, path: str | None = None) -> ErrorItem:
    return {"path": path, "message": message}


# ------------------------------------------------------------------ registry, corpus, specs (read only)

def _registries() -> list[Path]:
    return sorted((root() / "registry").glob("*.toml"))


def registry_entries() -> list[dict[str, str]]:
    """Every registry entry, with the registry file it came from (`registry`). Values are strings."""
    out: list[dict[str, str]] = []
    for p in _registries():
        for e in toml_loads(p.read_text(encoding="utf-8")).get("entry", []):
            if schema.is_obj(e):
                row = {str(k): str(v) for k, v in e.items()}
                row["registry"] = p.stem
                out.append(row)
    return out


def _inert(v: object) -> str:
    """A sidecar value as an inert string: text stays text; anything else is its JSON spelling."""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)


def corpus_entries() -> list[dict[str, Any]]:
    """Every corpus certificate with its sidecar, sidecar values as strings."""
    out: list[dict[str, Any]] = []
    base = root() / "python" / "corpus"
    for meta in sorted(base.glob("*/*.meta.toml")):
        cert = meta.with_name(meta.name[: -len(".meta.toml")] + ".json")
        side = toml_loads(meta.read_text(encoding="utf-8"))
        out.append({"id": f"{meta.parent.name}/{cert.stem}", "file": str(side["module"]) if "decl" in side else str(cert.relative_to(root())),
                    "sidecar": {str(k): _inert(v) for k, v in side.items()}})
    return out


FAMILIES = ("F0", "F1", "F1-coop", "F1-marg", "F2", "F2-evo", "F3", "F3b", "F4", "IMG",
            "semiotics_readings", "semiotics_histories", "semiotics_signaling",
            "shortest_path", "games_perfect", "games_repeated")
# the kinds of F2-evo share no prefix of their own, so they are named one by one
EVOLUTION = ("Q.game_ess", "Q.game_not_ess", "Q.game_potential", "Q.game_no_potential")


def family(spec_id: str) -> str:
    """F1 linear programming (minimal infeasibility included), F2 finite games, F3 collective decision, F3b the
    Boolean certificates (field B), F4 moderation, F1-coop coalitions and F1-marg marginal problems (both built on
    F1, each with its own re-check), F2-evo evolutionary stability and exact potentials (built on F2, with its own
    re-check), IMG imaging (chains of image stages, tile grids), F0 the linear-algebra and monoid certificates."""
    if spec_id.startswith("B."):
        return "F3b"
    if spec_id.startswith("Q.coop_"):
        return "F1-coop"
    if spec_id.startswith("Q.marg_"):
        return "F1-marg"
    if spec_id.startswith("Q.mod_"):
        return "F4"
    if spec_id.startswith("Q.img_"):
        return "IMG"
    if spec_id.startswith("Q.vote_"):
        return "F3"
    if spec_id.startswith("Q.lp_"):
        return "F1"
    if spec_id in EVOLUTION:
        return "F2-evo"
    if spec_id.startswith("Q.game_"):
        return "F2"
    return "F0"


def _examples() -> dict[str, list[dict[str, Any]]]:
    """Bundled known-correct certificates (selftest_certs), by spec id."""
    out: dict[str, list[dict[str, Any]]] = {}
    for f in sorted((Path(__file__).resolve().parent / "selftest_certs").glob("*.json")):
        c: dict[str, Any] = json.loads(f.read_text(encoding="utf-8"))
        c["_file"] = f.name
        out.setdefault(str(c.get("spec_id")), []).append(c)
    return out


def _spec_row(s: specs.Spec) -> dict[str, Any]:
    return {"spec_id": s.spec_id, "family": family(s.spec_id), "field": s.field, "lean_checker": s.check,
            "soundness": s.sound, "lean_statement": s.statement,
            "status": "merged (in custodes_cert.specs.SPECS at this commit)"}


# ------------------------------------------------------------------ 2a: find

def search(query: str, kind: str | None = None, fam: str | None = None) -> Response:
    """Lexical search over registry entries (tag, decl, module, statement), corpus sidecars and spec ids."""
    t0 = time.monotonic()
    q = query.lower().strip()
    if not q:
        return _respond("search", "ERROR", "unchecked", {"query": query}, [_err("empty query")], t0)
    if kind not in (None, "registry", "corpus", "spec"):
        return _respond("search", "ERROR", "unchecked", {"query": query},
                        [_err(f"unknown kind {kind!r}; one of registry, corpus, spec")], t0)
    hits: list[dict[str, Any]] = []
    if kind in (None, "registry"):
        for e in registry_entries():
            if any(q in e.get(k, "").lower() for k in ("tag", "decl", "module", "statement")):
                hits.append({"kind": "registry", "id": e["tag"], "registry": e["registry"], "decl": e.get("decl"),
                             "module": e.get("module"), "statement": e.get("statement"), "trust": "unchecked"})
    if kind in (None, "corpus"):
        for c in corpus_entries():
            side: dict[str, str] = c["sidecar"]
            if q in c["id"].lower() or any(q in v.lower() for v in side.values()):
                if fam is None or (side.get("family") or family(side.get("spec_id", ""))) == fam:
                    hits.append({"kind": "corpus", "id": c["id"], "file": c["file"], "sidecar": side,
                                 "trust": "unchecked"})
    if kind in (None, "spec"):
        for s in specs.SPECS.values():
            row = _spec_row(s)
            if (fam is None or row["family"] == fam) and any(q in str(v).lower() for v in row.values()):
                hits.append({"kind": "spec", "id": s.spec_id, **row, "trust": "unchecked"})
    return _respond("search", "FOUND" if hits else "NOT_FOUND", "unchecked",
                    {"query": query, "count": len(hits), "results": hits}, [], t0)


# A resolver for `get(live=True)`: tag -> the current fingerprint (decl, module, expr_hash, deps_hash,
# pp_sha256, statement) in the built library, or None when the tag no longer resolves.
Resolver = Callable[[str, str], dict[str, str] | None]


def g4_resolver(tag: str, registry: str) -> dict[str, str] | None:
    """The G4 resolver (gates/g4_registry.py) on the target that owns `registry`: builds nothing new (lake build
    of an up-to-date library is a no-op) and elaborates the resolver body for this one tag."""
    sys.path.insert(0, str(root()))
    from gates import g4_registry as g4  # the checkout's gate code: read-only reuse
    from gates.common import load_target
    t = load_target(root() / "targets" / f"{registry}.toml")
    m, _why = g4.pick(g4.resolve(g4.lean_ctx(t), [tag]))
    if m is None:
        return None
    return g4.fingerprint(m)


FINGERPRINT = ("decl", "expr_hash", "deps_hash", "pp_sha256")


def get(key: str, live: bool = False, resolver: Resolver | None = None) -> Response:
    """One registry entry by tag, declaration name or fingerprint (expr_hash, deps_hash or pp_sha256). With
    `live`, the statement is resolved again in the built library and compared: a difference is STALE, and the
    registry's fingerprint is never served as current."""
    t0 = time.monotonic()
    ents = [e for e in registry_entries()
            if key in (e.get("tag"), e.get("decl"), e.get("expr_hash"), e.get("deps_hash"), e.get("pp_sha256"))]
    if not ents:
        return _respond("get", "NOT_FOUND", "unchecked", {"key": key}, [_err(f"no registry entry for {key!r}")], t0)
    if len(ents) > 1:
        ids = [f"{e['registry']}:{e['tag']}" for e in ents]
        return _respond("get", "ERROR", "unchecked", {"key": key, "candidates": ids},
                        [_err(f"{key!r} is ambiguous: {', '.join(ids)}; ask by tag")], t0)
    e = ents[0]
    data: dict[str, Any] = {"key": key, "tag": e["tag"], "registry": e["registry"], "decl": e.get("decl"),
                            "module": e.get("module"), "statement": e.get("statement"),
                            "fingerprint": {k: e.get(k) for k in ("expr_hash", "deps_hash", "pp_sha256")},
                            "freshness": "not checked (live=False): the registry file as committed"}
    if not live:
        return _respond("get", "FOUND", "unchecked", data, [], t0)
    try:
        cur = (resolver or g4_resolver)(e["tag"], e["registry"])
    except Exception as ex:  # noqa: BLE001 - a resolver failure is an ERROR, never a fresh answer
        data["freshness"] = "unknown: the resolver failed"
        return _respond("get", "ERROR", "unchecked", data, [_err(f"resolver: {type(ex).__name__}: {ex}")], t0)
    if cur is None:
        data["freshness"] = "stale: the tag no longer resolves in the built library"
        return _respond("get", "STALE", "indexed", data, [_err(f"{e['tag']} no longer resolves")], t0)
    diffs = [k for k in FINGERPRINT if str(cur.get(k)) != str(e.get(k))]
    data["current"] = {k: cur.get(k) for k in ("decl", "module", "expr_hash", "deps_hash", "pp_sha256", "statement")}
    if diffs:
        data["freshness"] = "stale: " + ", ".join(diffs) + " differ from the registry"
        return _respond("get", "STALE", "indexed", data,
                        [_err(f"{k}: registry {e.get(k)!r}, built library {cur.get(k)!r}") for k in diffs], t0)
    data["freshness"] = "current: the built library resolves the tag to the registry's fingerprint"
    return _respond("get", "FOUND", "indexed", data, [], t0)


# ------------------------------------------------------------------ 2b: build

def specs_list() -> Response:
    t0 = time.monotonic()
    rows = [_spec_row(s) for s in specs.SPECS.values()]
    return _respond("specs", "FOUND", "unchecked", {"count": len(rows), "specs": rows}, [], t0)


def _json_schema(v: object, field: str) -> dict[str, Any]:
    if isinstance(v, bool):
        return {"type": "boolean"}
    if isinstance(v, int):
        return {"type": "integer"}
    if isinstance(v, str):
        return {"$ref": "#/$defs/rational"}
    if schema.is_list(v):
        if field == "QI" and len(v) == 2 and all(isinstance(x, str) for x in v):
            return {"$ref": "#/$defs/gaussian"}
        return {"type": "array", "items": _json_schema(v[0], field) if v else {}}
    return {}


def schema_of(spec_id: str) -> Response:
    """A JSON Schema for the spec's `data`, the Lean role of every key, the bundled valid example(s) and the
    planted corruptions the basic self-test applies to them (custodes_cert.selftest.variants)."""
    t0 = time.monotonic()
    try:
        s = specs.get(spec_id)
    except schema.SchemaError as e:
        return _respond("schema", "NOT_FOUND", "unchecked", {"spec_id": spec_id}, [_err(str(e), "$.spec_id")], t0)
    exs = _examples().get(spec_id, [])
    if not exs:
        return _respond("schema", "ERROR", "unchecked", {"spec_id": spec_id},
                        [_err(f"no bundled example for {spec_id}")], t0)
    req, allowed = _keys(spec_id)
    props: dict[str, Any] = {}
    for ex in exs:
        exd: dict[str, Any] = ex["data"]
        for k, v in exd.items():
            props.setdefault(k, _json_schema(v, s.field))
    roles = {k: ("argument of the Lean checker `" + s.check + "`" if re.search(rf"\b{re.escape(k)}\b", s.check)
                 else "used by the checker's definitions (see the spec's lean_defs)") for k in sorted(allowed)}
    js = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": f"{spec_id} data",
          "type": "object", "properties": props, "required": sorted(req), "additionalProperties": False,
          "$defs": {"rational": {"type": "string", "pattern": r"^-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?$",
                                 "description": "p or p/q in lowest terms, q > 1"},
                    "gaussian": {"type": "array", "items": {"$ref": "#/$defs/rational"}, "minItems": 2,
                                 "maxItems": 2, "description": "[re, im]"}}}
    from . import selftest
    corr = [{"example": ex["_file"], "family": fam, "label": label}
            for ex in exs for fam, label, _c in selftest.variants({k: v for k, v in ex.items() if k != "_file"})]
    data = {"spec_id": spec_id, "spec": _spec_row(s), "json_schema": js, "key_roles": roles,
            "examples": [{k: v for k, v in ex.items() if k != "_file"} | {"file": ex["_file"]} for ex in exs],
            "corruptions": corr, "corruption_count": len(corr)}
    return _respond("schema", "FOUND", "unchecked", data, [], t0)


def _keys(spec_id: str) -> tuple[set[str], set[str]]:
    """(required, allowed) data keys of a spec, from the table the renderer uses (specs.DATA_KEYS). Until v0.1.9.1 they
    were read from the bundled examples, which called a legitimate optional key unknown when no example used it."""
    req, opt = specs.DATA_KEYS.get(spec_id, ((), ()))
    return set(req), {*req, *opt}


FIELDS = ("Q", "QI", "Fin", "B")

# Word values (v0.1.8.1 families). A leaf is a word only where its spec says so: (spec id prefix) -> (shape path)
# -> (the words allowed, True when only words are allowed there). A shape path is the data key, then the keys of
# any objects under it joined by ".", list indices dropped ("strata.d" is every entry of every strata[i].d).
WORDS: dict[str, dict[str, tuple[frozenset[str], bool]]] = {
    "Q.vote_": {"rule": (frozenset(specs_voting.RULES), True)},
    "Q.marg_": {"verdict": (frozenset(specs_marginal.VERDICTS), True)},
    "Q.mod_": {"verdict": (frozenset(specs_moderation.VERDICTS), True),
               # "inf" is infinity, allowed in the distances and the upper bounds only (specs_moderation)
               **{k: (frozenset({"inf"}), False) for k in ("stratum.d", "strata.d", "U", "U1", "U2")}},
    "B.arrow_base": {"iia_mode": (frozenset(specs_sat.IIA_MODES), True)},
    "Q.img_stack": {k: (frozenset(w), True) for k, w in (("kind", specs_imaging.KINDS), ("e_source", specs_imaging.SOURCES),
                                                         ("scope", specs_imaging.SCOPES),
                                                         ("verdict", specs_imaging.VERDICTS))},
}


def _words(spec_id: str) -> dict[str, tuple[frozenset[str], bool]]:
    out: dict[str, tuple[frozenset[str], bool]] = {}
    for prefix, rules in WORDS.items():
        if spec_id.startswith(prefix):
            out.update(rules)
    return out


def _walk(v: object, path: str, shape: str, objs: set[str]) -> Iterator[tuple[str, str, object]]:
    """(JSON path, shape path, leaf) for every leaf of `v`. Lists are walked; an object is walked only where the
    spec's bundled examples hold an object (its shape path is in `objs`), elsewhere it is a leaf (and an error)."""
    if schema.is_list(v):
        for i, x in enumerate(v):
            yield from _walk(x, f"{path}[{i}]", shape, objs)
    elif schema.is_obj(v) and shape in objs:
        for k, x in v.items():
            yield from _walk(x, f"{path}.{k}", f"{shape}.{k}", objs)
    else:
        yield path, shape, v


def _obj_shapes(spec_id: str) -> set[str]:
    """Shape paths at which the spec's bundled examples hold objects (Q.mod_conditional's `stratum`, the entries
    of Q.mod_contrast's `strata`)."""
    out: set[str] = set()

    def visit(v: object, shape: str) -> None:
        if schema.is_list(v):
            for x in v:
                visit(x, shape)
        elif schema.is_obj(v):
            out.add(shape)
            for k, x in v.items():
                visit(x, f"{shape}.{k}")
    for ex in _examples().get(spec_id, []):
        for k, v in ex["data"].items():
            visit(v, str(k))
    return out


def _leaf_kinds(spec_id: str) -> dict[str, set[str]]:
    """Per shape path (the data key, or key.subkey inside objects), the JSON leaf types its bundled examples use
    ("str" for rationals and words, "int" for indices)."""
    out: dict[str, set[str]] = {}
    objs = _obj_shapes(spec_id)
    for ex in _examples().get(spec_id, []):
        for k, v in ex["data"].items():
            for _p, shape, leaf in _walk(v, "", str(k), objs):
                out.setdefault(shape, set()).add(type(leaf).__name__)
    return out


def _never_empty(spec_id: str) -> set[str]:
    """Data keys that hold a non-empty list in every bundled example of the spec (an empty one is a shape error;
    the Rust validator refuses it too)."""
    exs = _examples().get(spec_id, [])
    keys = {k for ex in exs for k, v in ex["data"].items() if schema.is_list(v)}
    return {k for k in keys if all(schema.is_list(ex["data"].get(k)) and ex["data"][k] for ex in exs)}


def _rational_hint(s: str) -> str:
    try:
        return f'; write "{schema.enc_q(Fraction(s.strip()))}"'
    except (ValueError, ZeroDivisionError):
        return ""


def locate(cert: object) -> list[ErrorItem]:
    """Every form error of `cert` that can be pinned to a place, as JSON paths, in reading order."""
    if not schema.is_obj(cert):
        return [_err("the certificate is not a JSON object", "$")]
    errs: list[ErrorItem] = []
    for k in ENVELOPE:
        if k not in cert:
            errs.append(_err(f"missing key {k!r}", f"$.{k}"))
    for k in cert:
        if k not in ENVELOPE:
            errs.append(_err(f"unknown key {k!r} (the envelope is {', '.join(ENVELOPE)})", f"$.{k}"))
    if "schema" in cert and cert["schema"] != SCHEMA:
        errs.append(_err(f"unknown schema {cert['schema']!r}; this library reads {SCHEMA}", "$.schema"))
    spec: specs.Spec | None = None
    if "spec_id" in cert:
        try:
            spec = specs.get(cert["spec_id"]) if isinstance(cert["spec_id"], str) else None
        except schema.SchemaError:
            spec = None
        if spec is None:
            errs.append(_err(f"unknown spec_id {cert['spec_id']!r} (see `specs`)", "$.spec_id"))
    if "field" in cert:
        if cert["field"] not in FIELDS:
            errs.append(_err(f"unknown field {cert['field']!r}", "$.field"))
        elif spec is not None and cert["field"] != spec.field:
            errs.append(_err(f"field {cert['field']!r} does not match spec {spec.spec_id} (field {spec.field!r})",
                             "$.field"))
    data = cert.get("data")
    if "data" in cert and not schema.is_obj(data):
        errs.append(_err("data is not an object", "$.data"))
    elif schema.is_obj(data) and spec is not None:
        req, allowed = _keys(spec.spec_id)
        for k in sorted(req - set(data)):
            errs.append(_err(f"missing key {k!r} for {spec.spec_id}", f"$.data.{k}"))
        for k in sorted(set(data) - allowed):
            errs.append(_err(f"unknown key {k!r} for {spec.spec_id}", f"$.data.{k}"))
        kinds = _leaf_kinds(spec.spec_id)
        never_empty = _never_empty(spec.spec_id)
        objs = _obj_shapes(spec.spec_id)
        words = _words(spec.spec_id)
        for k, v in data.items():
            if schema.is_list(v) and not v and k in never_empty:
                errs.append(_err(f"{k} is empty; no {spec.spec_id} certificate has an empty {k}", f"$.data.{k}"))
            for p, shape, leaf in _walk(v, f"$.data.{k}", str(k), objs):
                want = kinds.get(shape, set())
                allowed_words, only_words = words.get(shape, (frozenset(), False))
                if shape in objs and not schema.is_obj(leaf):
                    errs.append(_err(f"a value where an object was expected ({shape} holds objects)", p))
                elif isinstance(leaf, str) and leaf in allowed_words:
                    pass
                elif only_words:
                    errs.append(_err(f"{json.dumps(leaf)} is not one of {', '.join(sorted(allowed_words))} "
                                     f"(the words {shape} may hold)", p))
                elif isinstance(leaf, bool) or leaf is None:
                    errs.append(_err(f"{json.dumps(leaf)} is not a {'rational string' if 'str' in want else 'number'}",
                                     p))
                elif isinstance(leaf, float):
                    errs.append(_err(f"{leaf!r} is a JSON float; floats are refused, write an exact rational string"
                                     + _rational_hint(repr(leaf)), p))
                elif isinstance(leaf, str):
                    if want and "str" not in want:
                        errs.append(_err(f"{leaf!r} is a string; {shape} holds integers", p))
                    else:
                        try:
                            schema.dec_q(leaf)
                        except schema.SchemaError:
                            errs.append(_err(f"{json.dumps(leaf)} is not a canonical rational{_rational_hint(leaf)}",
                                             p))
                elif isinstance(leaf, int):
                    if want and "int" not in want:
                        errs.append(_err(f"{leaf} is a JSON number; {shape} holds rational strings, write \"{leaf}\"", p))
                elif schema.is_obj(leaf):
                    errs.append(_err("an object where a value was expected", p))
    if all(k in cert for k in ENVELOPE) and not errs:
        try:
            if schema.digest(cert) != cert["sha256"]:
                errs.append(_err("sha256 does not match the canonical content (schema, spec_id, field, data); "
                                 "the certificate was changed after sealing", "$.sha256"))
        except (TypeError, ValueError) as ex:
            errs.append(_err(f"cannot hash: {ex}", "$"))
    return errs


UNREADABLE = "__unreadable__"   # the one key of what `_load` returns for a file it could not read


def _validate(cert: object) -> tuple[bool, list[ErrorItem]]:
    if schema.is_obj(cert) and list(cert) == [UNREADABLE]:
        return False, [_err(str(cert[UNREADABLE]), "$")]
    errs = locate(cert)
    if errs:
        return False, errs
    try:
        c = schema.checked(cert)
        sp = specs.get(c["spec_id"])
        sp.render(c["data"], run.auto_band(c), "auto")   # decode and render as the runner would: shapes, sizes
    except (schema.SchemaError, KeyError, TypeError, ValueError, ZeroDivisionError, IndexError) as ex:
        return False, [_err(f"{type(ex).__name__}: {ex}", "$.data")]
    return True, []


def validate(cert: object) -> Response:
    """Form only, milliseconds: envelope, canonical rationals, leaf types, keys, shapes, seal."""
    t0 = time.monotonic()
    ok, errs = _validate(cert)
    c = cert if schema.is_obj(cert) else {}
    data = {"spec_id": c.get("spec_id"), "sha256": c.get("sha256")}
    return _respond("validate", "PASS" if ok else "REJECT", "validated", data, errs, t0)


# ------------------------------------------------------------------ recheck

def custodiet_exe() -> str | None:
    """The Rust command line: $CUSTODIET_EXE, `custodiet` on PATH, or a build in rust/target."""
    env = os.environ.get("CUSTODIET_EXE")
    if env and Path(env).is_file():
        return env
    w = shutil.which("custodiet")
    if w:
        return w
    for sub in ("release", "debug"):
        p = root() / "rust" / "target" / sub / "custodiet"
        if p.is_file():
            return str(p)
    return None


PY_RECHECKS = {"F1": "check_lp.py", "F2": "check_games.py", "F3": "check_voting.py", "F1-coop": "check_core.py",
               "F1-marg": "check_marginal.py", "F4": "check_moderation.py", "F3b": "check_sat.py",
               "F2-evo": "check_evolution.py", "IMG": "check_imaging_specs.py"}
# Arguments a re-check script needs before the certificate (check_marginal.py re-checks given certificates only
# under --certs; without it, it runs its whole own suite and ignores the file).
PY_RECHECK_ARGS: dict[str, tuple[str, ...]] = {"F1-marg": ("--certs",)}


def _rust_recheck(exe: str, path: Path) -> tuple[str, str]:
    """(PASS | FAIL | UNSUPPORTED | ERROR, message) from `custodiet --json cert recheck`."""
    try:
        r = subprocess.run([exe, "--json", "cert", "recheck", str(path)], capture_output=True, text=True,
                           timeout=600, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return "ERROR", f"cannot run {exe}: {ex}"
    lines = r.stdout.strip().splitlines()
    try:
        j: object = json.loads(lines[-1]) if lines else None
    except ValueError:
        j = None
    if not schema.is_obj(j):
        return "ERROR", (r.stdout + r.stderr)[-300:]
    v, msg = str(j.get("verdict", "ERROR")), str(j.get("reason", ""))
    if v == "ERROR" and "no Rust re-check" in msg:
        return "UNSUPPORTED", msg
    return v, msg


def _py_recheck(script: Path, path: Path, pre: tuple[str, ...] = ()) -> tuple[str, list[str], str]:
    """(PASS | FAIL | ERROR, failing check names, summary line) from a family's independent re-check script."""
    try:
        r = subprocess.run([sys.executable, str(script), *pre, str(path)], capture_output=True, text=True, timeout=900,
                           cwd=script.parent, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return "ERROR", [], f"cannot run {script.name}: {ex}"
    fails = [ln[5:] for ln in r.stdout.splitlines() if ln.startswith("FAIL ")]
    m = re.search(r"PASS=(\d+) FAIL=(\d+)", r.stdout)
    if not m:
        return "ERROR", fails, (r.stdout + r.stderr)[-300:]
    if r.returncode == 0 and int(m.group(2)) == 0 and int(m.group(1)) > 0:
        return "PASS", [], m.group(0)
    return "FAIL", fails, m.group(0)


def recheck(cert: object) -> Response:
    """Validate, then an independent re-check: the Rust exact re-check where it covers the spec, else the family's
    own script (PY_RECHECKS: check_lp.py, check_games.py, check_voting.py, check_core.py, check_marginal.py,
    check_moderation.py, check_sat.py, check_evolution.py, check_imaging_specs.py). Trust `recheck` at most, never
    `kernel`."""
    t0 = time.monotonic()
    ok, errs = _validate(cert)
    c = cert if schema.is_obj(cert) else {}
    data: dict[str, Any] = {"spec_id": c.get("spec_id"), "sha256": c.get("sha256")}
    if not ok:
        data["stage"] = "validate"
        return _respond("recheck", "REJECT", "validated", data, errs, t0)
    spec_id = str(c["spec_id"])
    tried: list[str] = []
    with tempfile.TemporaryDirectory(prefix="alex-recheck-") as td:
        p = Path(td) / "cert.json"
        p.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
        exe = custodiet_exe()
        if exe:
            v, msg = _rust_recheck(exe, p)
            tried.append(f"rust ({exe}): {v}")
            if v in ("PASS", "FAIL"):
                data["rechecker"] = "custodes-check ExactRecheck (Rust)"
                data["message"] = msg
                return _respond("recheck", "PASS" if v == "PASS" else "REJECT", "recheck", data,
                                [] if v == "PASS" else [_err(msg)], t0, {"rechecks_tried": tried})
        fam = family(spec_id)
        script_name = PY_RECHECKS.get(fam)
        script = root() / "python" / script_name if script_name else None
        if script is not None and script.is_file():
            v, fails, summary = _py_recheck(script, p, PY_RECHECK_ARGS.get(fam, ()))
            tried.append(f"{script.name}: {v}")
            if v in ("PASS", "FAIL"):
                data["rechecker"] = f"python/{script.name} (independent re-check, shares no code with custodes_cert)"
                data["message"] = summary
                return _respond("recheck", "PASS" if v == "PASS" else "REJECT", "recheck", data,
                                [_err(f) for f in fails], t0, {"rechecks_tried": tried})
    data["rechecker"] = None
    return _respond("recheck", "ERROR", "validated", data,
                    [_err(f"no independent re-check covers {spec_id} here (tried: {'; '.join(tried) or 'none'}); "
                          "the form was validated, nothing more")], t0, {"rechecks_tried": tried})


# ------------------------------------------------------------------ check (kernel), with REUSED

def reuse_inputs(cert: dict[str, Any], max_heartbeats: int | None = None) -> dict[str, str]:
    """Everything a kernel verdict depends on: the certificate's recomputed seal, the exact Lean source the runner
    would compile (with the heartbeat limit its sidecar declares, decision 4), the toolchain, the Lake manifest,
    and the Custodes library sources (tree hash of lean/ minus .lake). A change to any of them changes the reuse
    key. A declared limit is also an input of its own; with none declared the inputs are as before."""
    from . import treehash
    band = run.auto_band(cert)
    src, _res = emit.emit(cert, band, "auto", max_heartbeats)
    lean = run.LEAN_DIR
    out = {"cert_sha256": schema.digest(cert), "lean_sha256": hashlib.sha256(src.encode()).hexdigest(),
           "toolchain": (lean / "lean-toolchain").read_text().strip(),
           "manifest_sha256": hashlib.sha256((lean / "lake-manifest.json").read_bytes()).hexdigest(),
           "library_tree": treehash.tree_hash(lean, exclude=(".lake",))}
    if max_heartbeats is not None:
        out["max_heartbeats"] = str(max_heartbeats)
    return out


def reuse_key(inputs: dict[str, str]) -> str:
    return hashlib.sha256(schema.canonical(inputs).encode()).hexdigest()


def _record_path(key: str, store: Path) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError(f"not a reuse key: {key!r}")
    return store / "checks" / f"{key}.json"


def find_reusable(inputs: dict[str, str], store: Path) -> dict[str, Any] | None:
    """A stored kernel PASS usable for `inputs`, or None. The record is used only if its file name, its own key
    and the hash of its own inputs all equal the key of the current inputs, and its inputs equal them field by
    field: a record keyed on other inputs (a collision, a renamed file, an edited record) is never served."""
    key = reuse_key(inputs)
    p = _record_path(key, store)
    if not p.is_file():
        return None
    try:
        rec: object = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if not schema.is_obj(rec):
        return None
    got: object = rec.get("inputs")
    if not (schema.is_obj(got) and rec.get("schema") == CHECK_RECORD and rec.get("key") == key
            and reuse_key({str(k): str(v) for k, v in got.items()}) == key and got == inputs
            and rec.get("verdict") == "PASS" and rec.get("trust") == "kernel"):
        return None
    out: dict[str, Any] = rec
    return out


def check(cert: object, timeout: int = 3600, reuse: bool = False, store: Path | None = None,
          cert_path: Path | None = None) -> Response:
    """Validate, then the Lean kernel (custodes_cert.run.run_cert). No sandbox yet. With `reuse`, a stored PASS
    whose reuse key equals the key of the current inputs is returned as REUSED, never as PASS. Release runs do
    not call this (plan section 7, option (a)): the gates replay everything. When the certificate's file is
    known (`cert_path`), the heartbeat limit its sidecar declares (heartbeats.declared, decision 4) is passed to
    the emitter and the kernel run; a refused declaration is an ERROR before Lean runs."""
    t0 = time.monotonic()
    ok, errs = _validate(cert)
    c = cert if schema.is_obj(cert) else {}
    data: dict[str, Any] = {"spec_id": c.get("spec_id"), "sha256": c.get("sha256")}
    if not ok:
        data["stage"] = "validate"
        return _respond("check", "REJECT", "validated", data, errs, t0)
    try:
        max_hb = heartbeats.declared(cert_path) if cert_path is not None else None
    except heartbeats.HeartbeatError as ex:
        data["stage"] = "heartbeats"
        return _respond("check", "ERROR", "validated", data, [_err(str(ex))], t0)
    if max_hb is not None:
        data["max_heartbeats"] = max_hb
    st, no_store = store, ""
    if st is None:
        try:
            st = store_dir()
        except RuntimeError as ex:      # the verdict needs no store; what is accepted is reported as not stored
            no_store = str(ex)
    inputs = reuse_inputs(c, max_hb)
    key = reuse_key(inputs)
    if reuse and st is not None:
        rec = find_reusable(inputs, st)
        if rec is not None:
            data.update(rec.get("data", {}))
            return _respond("check", "REUSED", "kernel", data, [], t0,
                            {"reuse_key": key, "reused_run": rec.get("run_id"), "reused_at": rec.get("at"),
                             "reuse_inputs": inputs})
    from . import certstore     # not at the top: certstore imports this module
    pins = certstore.pins_before()
    v = run.run_cert(c, timeout=timeout, max_heartbeats=max_hb)
    data.update({k: v[k] for k in ("result", "axioms", "lean_sha256", "lean_file", "band_rows", "engine") if k in v})
    run_id = uuid.uuid4().hex
    prov = {"run_id": run_id, "reuse_inputs": inputs, "would_reuse_key": key}
    if v["verdict"] == "ACCEPT":
        rec = {"schema": CHECK_RECORD, "key": key, "inputs": inputs, "verdict": "PASS", "trust": "kernel",
               "data": {k: data[k] for k in ("result", "axioms", "lean_sha256") if k in data},
               "run_id": run_id, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            if st is None:
                raise OSError(no_store)
            p = _record_path(key, st)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
            prov["stored"] = str(p)
        except OSError as ex:
            prov["store_error"] = str(ex)
        try:                        # R040: the certificate and its verdict, apart from the reuse record above
            prov["certificate_stored"] = str(certstore.store_tool(c, v, inputs, max_hb, st, pins))
            certstore.now_stored(v)
        except Exception as ex:  # noqa: BLE001 - the verdict stands whatever the store does; the failure is named
            prov["certificate_store_error"] = certstore.not_stored(c, v, ex, cert_path, "custodes_cert.api")
        return _respond("check", "PASS", "kernel", data, [], t0, prov)
    reason = str(v.get("reason", ""))
    if v["verdict"] == "REJECT":
        return _respond("check", "REJECT", "kernel", data, [_err(reason)], t0, prov)
    return _respond("check", "ERROR", "validated", data, [_err(reason)], t0, prov)


# ------------------------------------------------------------------ command line

def _load(path: str) -> object:
    """The file's content, or why it cannot be read, which `_validate` reports as its one error."""
    try:
        return schema.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        return {UNREADABLE: f"{type(ex).__name__}: {ex}"}


def dispatch(argv: list[str]) -> Response:
    ap = argparse.ArgumentParser(prog="custodiet api", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", help="the custodes checkout (default: $CUSTODES_ROOT, else found from here)")
    ap.add_argument("--json", action="store_true", help="accepted for symmetry; the output is always one JSON object")
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--kind", choices=["registry", "corpus", "spec"])
    s.add_argument("--family", choices=list(FAMILIES))
    g = sub.add_parser("get")
    g.add_argument("key")
    g.add_argument("--live", action="store_true", help="resolve the tag again in the built library (G4 resolver)")
    sub.add_parser("specs")
    sc = sub.add_parser("schema")
    sc.add_argument("spec_id")
    for name in ("validate", "recheck", "check"):
        fp = sub.add_parser(name)
        fp.add_argument("file")
        if name == "check":
            fp.add_argument("--timeout", type=int, default=3600)
            fp.add_argument("--reuse", action="store_true", help="answer REUSED from a stored PASS with the same key")
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.root:
        os.environ["CUSTODES_ROOT"] = a.root
        run.CUSTODES = Path(a.root).resolve()
        run.LEAN_DIR = run.CUSTODES / "lean"
        run.WORK = run.CUSTODES / ".work" / "certs"
    verb: str = a.verb
    if verb == "search":
        return search(a.query, a.kind, a.family)
    if verb == "get":
        return get(a.key, live=a.live)
    if verb == "specs":
        return specs_list()
    if verb == "schema":
        return schema_of(a.spec_id)
    cert = _load(a.file)
    if verb == "validate":
        return validate(cert)
    if verb == "recheck":
        return recheck(cert)
    return check(cert, timeout=a.timeout, reuse=a.reuse, cert_path=Path(a.file))


def main(argv: list[str] | None = None) -> int:
    try:
        r = dispatch(sys.argv[1:] if argv is None else argv)
    except SystemExit as ex:      # argparse: usage errors are ERROR (2), help is 0
        return ex.code if isinstance(ex.code, int) else 2
    print(json.dumps(r, ensure_ascii=False, sort_keys=True))
    return EXIT[r["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
