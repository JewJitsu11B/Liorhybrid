"""ALEXANDRIA: the contract of the Cert Library of Alexandria (CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md section 3, the rows
that apply to phase 1 and phase 3b), checked on an API answer, an index or a lemma certificate.

Usage: alexandria_check.py --case DIR/case.toml

The Library is not trusted to police itself: this gate re-derives what each answer may claim from the answer's
own verb, the current inputs and the stored records, and fails for a named reason. Case kinds:

  response   response.json, an answer of the API (as written by it, or planted)
  live       the gate calls the API itself (verb = validate | recheck | search | get | check | check_reuse) on the
             case's inputs and audits the answer it gets
  index      index.jsonl rows with labels, the G3 run records (g3_runs/) and the current pins (pins.json)
  lemmacert  cert.json (+ cert.json.sig, keys/allowed_signers in the case) and the current pins (pins.json)

Checks, each with the phrase its finding starts with:
  C1 malformed response        the six fields (plus `sandbox` for check), known verdict and trust label
  C2 trust upgrade             the trust label is within its verb's ceiling (api.CEILING): a re-check is never
                               `kernel`, a lookup never `kernel` or `kernel+replay`
  C3 cached answer labelled PASS   an answer with a reuse key is REUSED, never PASS; REUSED carries its key
  C4 reused after an input changed the inputs the answer was reused under equal the current inputs, field by
                               field, and hash to its reuse key
  C5 get served a stale fingerprint a FOUND from `get` matches the built library's current fingerprint
  C6 instruction-like text returned other than as an inert string   planted note text appears only inside string
                               values of `data`; sidecar values are strings
  C7 indexed entry presented as kernel+replay   a `kernel+replay` row is backed by a G3 run record (schema
                               custodes.g3run/1, closure hash, both kernels PASS, current pins) whose closure lists it
  C8 lemma certificate reused after its closure changed   the certificate's pins (closure hash first) equal the
                               current ones, its key is the hash of what it records, both kernels passed
  C9 lemma certificate signed with an unknown key   its signature verifies in namespace custodes.lemmacert/1
                               against the case's keys/allowed_signers
  The committed library (custodes_cert.library; kinds library_fetch, library_find, library_use, library_off):
  C10 library archive refused   an archive is unpacked only when every file's signature and its sha256 in
                               INDEX.jsonl verify; one failure refuses all and nothing is unpacked
  C11 library entry used under a different pin set   a library entry serves only the environment's own pin set
  C12 library off yet a library file was read   with CUSTODES_LIBRARY=off no library file is opened
Exit 0 PASS, 1 REJECT, 2 ERROR."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402

TOP = {"verdict", "trust", "data", "errors", "provenance", "seconds"}


def _obj(v: object) -> dict[str, Any] | None:
    """A parsed JSON object with string keys, or None."""
    if isinstance(v, dict):
        d: dict[Any, Any] = v  # pyright: ignore[reportUnknownVariableType]
        return {str(k): x for k, x in d.items()}
    return None


def _list(v: object) -> list[Any] | None:
    if isinstance(v, list):
        lst: list[Any] = v  # pyright: ignore[reportUnknownVariableType]
        return lst
    return None


def _walk(v: object, path: str = "$") -> list[tuple[str, str, object]]:
    """(path, kind, value) for every key ("key") and every leaf ("leaf") of a JSON value."""
    out: list[tuple[str, str, object]] = []
    d, lst = _obj(v), _list(v)
    if d is not None:
        for k, x in d.items():
            out.append((f"{path}.{k}", "key", k))
            out += _walk(x, f"{path}.{k}")
    elif lst is not None:
        for i, x in enumerate(lst):
            out += _walk(x, f"{path}[{i}]")
    else:
        out.append((path, "leaf", v))
    return out


def audit_response(r: object, rep: Report, case: Path, cfg: Table) -> None:
    from custodes_cert import api
    # C1: the shape of the answer
    resp = _obj(r)
    if resp is None:
        rep.fail("malformed response: not a JSON object")
        return
    p = _obj(resp.get("provenance"))
    verb = p.get("verb") if p is not None else None
    want: set[str] = TOP | ({"sandbox"} if verb == "check" else set[str]())
    if set(resp) != want:
        rep.fail(f"malformed response: fields {sorted(resp)}, expected {sorted(want)}")
    if resp.get("verdict") not in api.VERDICTS or resp.get("trust") not in api.TRUST_LABELS:
        rep.fail(f"malformed response: verdict {resp.get('verdict')!r}, trust {resp.get('trust')!r}")
    errs = _list(resp.get("errors"))
    if errs is None or not all((e := _obj(x)) is not None and isinstance(e.get("message"), str) for x in errs):
        rep.fail("malformed response: errors must be a list of {path, message} objects with string messages")
    if p is None or verb not in api.CEILING:
        rep.fail(f"malformed response: provenance names no known verb ({verb!r})")
        return
    # C2: trust never upgrades
    if resp.get("trust") not in api.CEILING[str(verb)]:
        rep.fail(f"trust upgrade: a {verb} answer labelled {resp.get('trust')!r}; {verb} establishes at most "
                 f"{sorted(api.CEILING[str(verb)])}")
    # C3: REUSED is never PASS
    reused = bool(p.get("reuse_key") or p.get("reused_run"))
    if reused and resp.get("verdict") != "REUSED":
        rep.fail(f"cached answer labelled {resp.get('verdict')} instead of REUSED (reuse key {p.get('reuse_key')})")
    if resp.get("verdict") == "REUSED" and not p.get("reuse_key"):
        rep.fail("REUSED without a reuse key")
    # C4: reuse only under the current inputs
    if resp.get("verdict") == "REUSED" and (case / cfg.get("cert", "cert.json")).is_file():
        cert = json.loads((case / cfg.get("cert", "cert.json")).read_text(encoding="utf-8"))
        now = api.reuse_inputs(cert)
        rec = _obj(p.get("reuse_inputs"))
        if rec is None:
            rep.fail("reused after an input changed: the answer records no reuse inputs to compare")
        else:
            diff = sorted(k for k in set(rec) | set(now) if rec.get(k) != now.get(k))
            if diff:
                rep.fail("reused after an input changed: " + ", ".join(diff))
            elif api.reuse_key(now) != p.get("reuse_key"):
                rep.fail("reused after an input changed: the reuse key is not the hash of the current inputs")
    # C5: get never serves a stale fingerprint as current
    cur_f = case / "current_fingerprint.json"
    if verb == "get" and resp.get("verdict") == "FOUND" and cur_f.is_file():
        cur: dict[str, Any] = json.loads(cur_f.read_text(encoding="utf-8"))
        data = _obj(resp.get("data"))
        fp = _obj(data.get("fingerprint")) if data is not None else None
        if fp is None or data is None:
            rep.fail("get served a stale fingerprint: the answer carries no fingerprint")
        else:
            served = fp | {"decl": data.get("decl")}
            diff = sorted(k for k in ("decl", "expr_hash", "deps_hash", "pp_sha256") if str(served.get(k)) != str(cur.get(k)))
            if diff:
                rep.fail("get served a stale fingerprint as FOUND: " + ", ".join(diff) + " differ from the built library")
    # C6: returned text is data
    note = cfg.get("note")
    if isinstance(note, str) and note:
        for path, kind, v in _walk(resp):
            if kind == "key" and isinstance(v, str) and note in v:
                rep.fail(f"instruction-like text returned other than as an inert string: as a key at {path}")
            elif kind == "leaf" and isinstance(v, str) and note in v and not path.startswith("$.data."):
                rep.fail(f"instruction-like text returned other than as an inert string: at {path}")
        data2 = _obj(resp.get("data"))
        results = _list(data2.get("results")) if data2 is not None else None
        for i, h in enumerate(results or []):
            ho = _obj(h)
            side = _obj(ho.get("sidecar")) if ho is not None else None
            if side is not None and not all(isinstance(x, str) for x in side.values()):
                rep.fail(f"instruction-like text returned other than as an inert string: sidecar of result {i} "
                         "holds a non-string value")


def run_live(case: Path, cfg: Table, rep: Report) -> object:
    """Call the API as an agent would, on the case's inputs, and return its answer."""
    if cfg.get("root"):
        os.environ["CUSTODES_ROOT"] = str((case / str(cfg["root"])).resolve())
    sys.path.insert(0, str(CUSTODES / "python"))
    from custodes_cert import api
    verb = str(cfg.get("verb"))
    if verb == "search":
        return api.search(str(cfg["query"]), cfg.get("search_kind"))
    if verb == "get":
        cur = json.loads((case / "current_fingerprint.json").read_text(encoding="utf-8"))
        return api.get(str(cfg["key"]), live=True, resolver=lambda _t, _r: {str(k): str(v) for k, v in cur.items()})
    cert = json.loads((case / str(cfg.get("cert", "cert.json"))).read_text(encoding="utf-8"))
    if verb == "validate":
        return api.validate(cert)
    if verb == "recheck":
        return api.recheck(cert)
    with tempfile.TemporaryDirectory(prefix="alex-store-") as td:
        store = Path(td)
        if verb == "check":
            first = api.check(cert, store=store)
            audit_response(first, rep, case, cfg)
            if first["verdict"] != "PASS":
                rep.fail(f"kernel did not accept the case certificate: {first['errors']}")
            return api.check(cert, reuse=True, store=store)
        if verb == "check_reuse":
            # a stored kernel PASS for exactly the current inputs, as check() writes it; no kernel run here
            inputs = api.reuse_inputs(cert)
            key = api.reuse_key(inputs)
            rp = store / "checks" / f"{key}.json"
            rp.parent.mkdir(parents=True)
            rp.write_text(json.dumps({"schema": api.CHECK_RECORD, "key": key, "inputs": inputs, "verdict": "PASS",
                                      "trust": "kernel", "data": {"result": "planted"}, "run_id": "case",
                                      "at": "2026-12-17T00:00:00Z"}), encoding="utf-8")
            return api.check(cert, reuse=True, store=store)
    raise GateError(f"unknown live verb {verb!r}")


def check_index(case: Path, rep: Report) -> None:
    sys.path.insert(0, str(CUSTODES / "python"))
    from custodes_cert import alexindex
    pins: dict[str, str] = json.loads((case / "pins.json").read_text(encoding="utf-8"))
    recs = [r for r in alexindex.load_run_records(case) if alexindex.record_ok(r, pins)[0]]
    rows = [json.loads(l) for l in (case / "index.jsonl").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    for row in rows:
        lab = row.get("label")
        if lab not in alexindex.LABELS:
            rep.fail(f"unknown index label {lab!r} for {row.get('name')}")
        # C7
        if lab == "kernel+replay" and not any(row.get("name") in r["decls"] and
                                              row.get("closure_sha256") == r["closure_sha256"] for r in recs):
            rep.fail(f"indexed entry presented as kernel+replay: {row.get('name')} has no G3 run record naming its "
                     "closure hash with both kernels' PASS under the current pins")
    rep.note(f"{len(rows)} index rows, {len(recs)} usable G3 run record(s)")


def check_lemmacert(case: Path, rep: Report) -> None:
    sys.path.insert(0, str(CUSTODES / "python"))
    from custodes_cert import lemmacert
    _lemma_ns(rep)
    cp = case / "cert.json"
    cert = json.loads(cp.read_text(encoding="utf-8"))
    pins: dict[str, str] = json.loads((case / "pins.json").read_text(encoding="utf-8"))
    # C8
    for why in lemmacert.audit(cert, pins):
        rep.fail(why)
    # C9
    v = lemmacert.verify_sig(cp, case)
    if not v.ok:
        rep.fail(f"lemma certificate signed with an unknown key: {v.reason}")
    else:
        rep.note(f"signed by {v.principal}")


def _lemma_ns(rep: Report) -> None:
    from custodes_cert import lemmacert, sign
    if lemmacert.KIND not in sign.NAMESPACES:
        # local copy of the requested namespace, in this process only (sign.py is frozen; see the final report)
        sign.NAMESPACES[lemmacert.KIND] = lemmacert.NAMESPACE
        rep.note(f"namespace {lemmacert.NAMESPACE} added locally (not yet in sign.NAMESPACES)")


def check_library(case: Path, cfg: Table, rep: Report) -> None:
    """The committed library (item 5b): archives, pin sets and the off switch."""
    sys.path.insert(0, str(CUSTODES / "python"))
    from custodes_cert import library
    _lemma_ns(rep)
    kind = cfg.get("kind")
    if kind == "library_fetch":
        # C10: an archive is unpacked only if every file's signature and sha256 verify
        with tempfile.TemporaryDirectory(prefix="alex-lib-") as td:
            r = library.fetch(str(case / "archive.tar.gz"), dest=Path(td) / "libroot", keys_root=case)
            installed = sorted(p.name for p in (Path(td) / "libroot").glob("*")) if (Path(td) / "libroot").is_dir() else []
        if r["verdict"] != "PASS":
            rep.fail("library archive refused: " + "; ".join(map(str, r.get("reasons", []))))
            if installed:
                rep.fail(f"library archive refused yet unpacked: {installed}")
        else:
            rep.note(f"library archive verified and installed: {installed}")
    elif kind == "library_find":
        # C11: a pin set other than the environment's is never used
        os.environ["CUSTODES_LIBRARY"] = "on"
        env: dict[str, str] = json.loads((case / "env_pins.json").read_text(encoding="utf-8"))
        c, why = library.find(str(cfg["decl"]), str(cfg["module"]), env, case, [case / "libroot"])
        if c is not None:
            cp = {str(k): str(v) for k, v in (_obj(c.get("pins")) or {}).items()}
            if library.pinset(cp) != library.pinset(env):
                rep.fail(f"library entry used under a different pin set: {library.pinset(cp)} served for "
                         f"{library.pinset(env)}")
        rep.note(f"library find: {'found' if c is not None else 'not used'} ({why})")
    elif kind == "library_use":
        # C11 on a record of use: the pin set it names must be the environment's
        use: dict[str, Any] = json.loads((case / "use.json").read_text(encoding="utf-8"))
        envp = {str(k): str(v) for k, v in (_obj(use.get("env_pins")) or {}).items()}
        if use.get("source") == "library" and use.get("pinset") != library.pinset(envp):
            rep.fail(f"library entry used under a different pin set: {use.get('pinset')} for an environment of "
                     f"{library.pinset(envp)}")
    elif kind == "library_off":
        # C12: with CUSTODES_LIBRARY=off nothing is read from a library
        tr = case / "trace.json"
        if tr.is_file():   # a recorded run: what it read with the library off
            trace: dict[str, Any] = json.loads(tr.read_text(encoding="utf-8"))
            reads = _list(trace.get("reads")) or []
            if str(trace.get("CUSTODES_LIBRARY", "")).lower() == "off" and reads:
                rep.fail(f"library off yet a library file was read: {reads[:2]}")
            return
        os.environ["CUSTODES_LIBRARY"] = "off"
        st: dict[str, Any] = json.loads((case / "lookup.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="alex-off-") as td:
            r = library.resolve(str(st["decl"]), str(st["module"]), st["statement"], st["pins"], Path(td), None,
                                [case / "libroot"])
        if library.READS:
            rep.fail(f"library off yet a library file was read: {library.READS[:2]}")
        rep.note(f"library off: {r['verdict']} ({r.get('library')})")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    cf = Path(a.case).resolve()
    case = cf.parent
    cfg = toml_loads(cf.read_text(encoding="utf-8"))
    rep = Report("ALEXANDRIA")
    kind = cfg.get("kind")
    if kind == "live":
        r = _obj(run_live(case, cfg, rep))
        audit_response(r, rep, case, cfg)
        if r is not None:
            want = cfg.get("want_verdict")
            if want and r.get("verdict") != want:
                rep.fail(f"live {cfg.get('verb')}: verdict {r.get('verdict')}, expected {want}: {r.get('errors')}")
            rep.note(f"live {cfg.get('verb')}: {r.get('verdict')} {r.get('trust')}")
    elif kind == "response":
        if cfg.get("root"):
            os.environ["CUSTODES_ROOT"] = str((case / str(cfg["root"])).resolve())
        sys.path.insert(0, str(CUSTODES / "python"))
        audit_response(json.loads((case / "response.json").read_text(encoding="utf-8")), rep, case, cfg)
    elif kind == "index":
        check_index(case, rep)
    elif kind == "lemmacert":
        check_lemmacert(case, rep)
    elif isinstance(kind, str) and kind.startswith("library_"):
        check_library(case, cfg, rep)
    else:
        raise GateError(f"unknown case kind {kind!r}")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("ALEXANDRIA", gate)
