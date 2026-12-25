"""What a declaration's key covers, and when a stored check counts (v0.1.9.1, repairs 1, 5 and 11 of its plan).

1. Every field of an exported declaration that says something about it changes its digest: the ordered universe
   parameters, an inductive type's counts, the reducibility hint, safety, mutual groups, recursor data. The Lean driver
   (gates/replay/OleanDigest.lean) computes the same digest from the .olean environment.
2. A record of the earlier digest scheme gives no key of this one: not by lookup, by key compatibility or by seeding;
   and the audit does not revoke it either.
3. A unit is reused whole only while the certificate files behind its nodes are intact, and a node only after its
   dependencies.
4. An axiom is permitted by its structured name, never by how the name reads when joined.

Throwaway keys and stores in pytest's temporary folder; nothing here reads or writes ~/.cache/custodes."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ALLOWED_AXIOMS, Report, CUSTODES, ELAN_BIN, GateError  # noqa: E402
from custodes_cert import decide, declcert, declledger as dl, declseed, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests.test_declledger import PINS, TC, Env, cert_rows, certify_all, closure, deps  # noqa: E402
from tests.test_declledger_release import World, run_g3  # noqa: E402

needs_lean = pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean toolchain (elan)")
needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
Doc = dict[str, Any]

# ------------------------------------------------------------------------------------------ 1. what a digest covers

META: Doc = {"meta": {"exporter": {"name": "lean4export", "version": "3.1.0"}, "format": {"version": "3.1.0"},
                      "lean": {"githash": "", "version": "4.35.0"}}}
WORDS = ("D", "u", "v", "E", "mk", "rec")                      # names 1 to 6
HEAD: list[Doc] = [META, *({"in": i, "str": {"pre": 0, "str": w}} for i, w in enumerate(WORDS, 1)),
                   {"il": 1, "param": 2}, {"il": 2, "succ": 1}, {"ie": 0, "sort": 2}, {"ie": 1, "sort": 1}]
LP = [2, 3]
RULE: Doc = {"ctor": 5, "nfields": 1, "rhs": 1}
DECLS: dict[str, Doc] = {
    "axiom": {"name": 1, "levelParams": LP, "type": 0, "isUnsafe": False},
    "def": {"name": 1, "levelParams": LP, "type": 0, "value": 1, "hints": {"regular": 1}, "safety": "safe", "all": [1]},
    "thm": {"name": 1, "levelParams": LP, "type": 0, "value": 1, "all": [1]},
    "opaque": {"name": 1, "levelParams": LP, "type": 0, "value": 1, "isUnsafe": False, "all": [1]},
    "quot": {"name": 1, "levelParams": LP, "type": 0, "kind": "type"},
    "types": {"name": 1, "levelParams": LP, "type": 0, "numParams": 1, "numIndices": 0, "all": [1], "ctors": [5],
              "numNested": 0, "isRec": False, "isUnsafe": False, "isReflexive": False},
    "ctors": {"name": 5, "levelParams": LP, "type": 0, "induct": 1, "cidx": 0, "numParams": 1, "numFields": 1,
              "isUnsafe": False},
    "recs": {"name": 6, "levelParams": LP, "type": 0, "all": [1], "numParams": 1, "numIndices": 0, "numMotives": 1,
             "numMinors": 1, "rules": [RULE], "k": False, "isUnsafe": False},
}
OTHER: Doc = {"hints": "abbrev", "safety": "partial", "all": [1, 4], "kind": "ctor", "ctors": [5, 4], "induct": 4,
              "type": 1, "value": 0, "rules": [{**RULE, "nfields": 2}]}
SUBJECT = {"ctors": ("mk",), "recs": ("rec",)}


def line(part: str, body: Doc) -> Doc:
    if part not in ("types", "ctors", "recs"):
        return {part: body}
    return {"inductive": {p: [body if p == part else DECLS[p]] for p in ("types", "ctors", "recs")}}


def digest(tmp: Path, part: str, body: Doc) -> tuple[str, str, str]:
    p = tmp / "x.ndjson"
    p.write_text("".join(json.dumps(x) + "\n" for x in [*HEAD, line(part, body)]), encoding="utf-8")
    return g3.digest_export(p)[SUBJECT.get(part, ("D",))]


def changed(field: str, value: Any) -> Any:
    if field in OTHER:
        return OTHER[field]
    return not value if isinstance(value, bool) else value + 1


FIELDS = [(part, f) for part, body in DECLS.items() for f in body if f not in ("name", "levelParams")]


@pytest.mark.parametrize("part", DECLS)
def test_the_ordered_universe_parameters_are_in_the_digest(part: str, tmp_path: Path) -> None:
    """`f.{u,v}` against `f.{v,u}`, and against `f.{u}` with the unused `v` gone."""
    got = {json.dumps(lp): digest(tmp_path, part, {**DECLS[part], "levelParams": lp}) for lp in ([2, 3], [3, 2], [2])}
    assert len(set(got.values())) == 3, got


@pytest.mark.parametrize(("part", "field"), FIELDS, ids=[f"{p}.{f}" for p, f in FIELDS])
def test_every_field_is_in_the_digest(part: str, field: str, tmp_path: Path) -> None:
    body = copy.deepcopy(DECLS[part])
    was = digest(tmp_path, part, body)
    body[field] = changed(field, body[field])
    assert digest(tmp_path, part, body) != was


@pytest.mark.parametrize("part", DECLS)
def test_a_field_the_digest_does_not_know_is_refused(part: str, tmp_path: Path) -> None:
    """A later export format must not bring a field that no key covers, nor drop one."""
    with pytest.raises(GateError, match="fields"):
        digest(tmp_path, part, {**DECLS[part], "new": 1})
    with pytest.raises(GateError, match="fields"):
        digest(tmp_path, part, {k: v for k, v in DECLS[part].items() if k != "levelParams"})


def test_a_declaration_exported_twice_is_refused(tmp_path: Path) -> None:
    """The later line would hide the earlier one from the cross-check."""
    p = tmp_path / "x.ndjson"
    p.write_text("".join(json.dumps(x) + "\n" for x in [*HEAD, {"def": DECLS["def"]}, {"thm": DECLS["thm"]}]),
                 encoding="utf-8")
    with pytest.raises(GateError, match="twice"):
        g3.digest_export(p)


def test_a_string_literal_depends_on_what_it_unfolds_to(tmp_path: Path) -> None:
    """The kernels read "a" as String.ofList [Char.ofNat 97], so both are dependencies of a declaration that holds one."""
    names = [("String", 0), ("ofList", 1), ("Char", 0), ("ofNat", 3), ("d", 0)]
    out: list[Doc] = [META, *({"in": i, "str": {"pre": p, "str": s}} for i, (s, p) in enumerate(names, 1)),
                      {"ie": 0, "sort": 0}, {"ie": 1, "strVal": "a"}]
    out += [{"def": {**DECLS["def"], "levelParams": [], "name": n, "all": [n], "type": 0, "value": 1 if n == 5 else 0}}
            for n in (1, 2, 4, 5)]
    p = tmp_path / "x.ndjson"
    p.write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    assert g3.export_deps(p)[("d",)][1] == {("String",), ("String", "ofList"), ("Char", "ofNat")}


SOURCE = """universe u v
def f.{a, b} (_ : Sort a) : Type b := PUnit.{b + 1}
abbrev g.{a, b} := f.{b, a}
theorem t.{a, b} (x : Sort a) (h : f.{a, b} x) : h = h := rfl
axiom ax.{a, b} : f.{a, b} PUnit
opaque op.{a, b} : f.{a, b} PUnit → Nat
inductive Vec (α : Type u) : Nat → Type u where
  | nil : Vec α 0
  | cons {n : Nat} (a : α) (as : Vec α n) : Vec α (n + 1)
mutual
inductive Ev : Nat → Prop where
  | zero : Ev 0
  | succ {n : Nat} : Od n → Ev (n + 1)
inductive Od : Nat → Prop where
  | succ {n : Nat} : Ev n → Od (n + 1)
end
inductive Rose (α : Type u) where
  | node (a : α) (kids : List (Rose α)) : Rose α
inductive Refl where
  | mk (f : Nat → Refl) : Refl
structure Two (α : Type u) (β : Type v) where
  a : α
  b : β
def word : String := "abc"
def cls (α : Sort u) (r : α → α → Prop) (a : α) : Quot r := Quot.mk r a
theorem k (a b : Nat) (h : a = b) : b = a := h ▸ rfl
"""


@pytest.mark.lean_kernel
@needs_lean
def test_the_lean_driver_computes_the_same_digests(tmp_path: Path) -> None:
    """Every kind of declaration, exported and read back from its .olean file; then the same export with one list of
    universe parameters turned round, which the cross-check must name."""
    host = CUSTODES / "lean"
    g3.compile_module(host, SOURCE, "KeyCoverage", tmp_path)
    exp, roots, dg = tmp_path / "x.ndjson", tmp_path / "x.roots", tmp_path / "x.digest"
    g3.export_modules(host, ["KeyCoverage"], tmp_path, exp, roots)
    g3.olean_digests(host, ["KeyCoverage"], tmp_path, dg, tmp_path)
    names: list[g3.Name] = [tuple(json.loads(x)) for x in roots.read_text(encoding="utf-8").splitlines() if x.strip()]
    rep = Report("T")
    g3.cross_check("u", exp, dg, names, rep)
    assert not rep.findings, rep.findings
    kinds = {k for k, _, _ in g3.digest_export(exp).values()}
    assert kinds == {"axiom", "def", "thm", "opaque", "quot", "inductive", "ctor", "rec"}

    scan = exp.read_text(encoding="utf-8").splitlines()
    table = {(x := json.loads(s))["in"]: x.get("str", {}).get("str") for s in scan if s.startswith('{"in"')}
    seen: set[str] = set()
    for i, s in enumerate(scan):
        if not s.startswith(('{"def"', '{"thm"', '{"axiom"', '{"opaque"')):
            continue
        (kind, body), = json.loads(s).items()
        name = str(table.get(body["name"]))
        if name not in ("f", "t", "ax", "op") or len(body["levelParams"]) != 2:
            continue
        seen.add(name)
        body["levelParams"].reverse()
        bad = tmp_path / "bad.ndjson"
        bad.write_text("\n".join([*scan[:i], json.dumps({kind: body}), *scan[i + 1:]]) + "\n", encoding="utf-8")
        rep = Report("T")
        g3.cross_check("u", bad, dg, names, rep)
        assert rep.findings == [f"u: export differs from .olean: type hash of {name}"], rep.findings
    assert seen == {"f", "t", "ax", "op"}


# ------------------------------------------------------------------------------ 2. records of the earlier scheme

def old_bundle(env: Env, policy: str | None) -> tuple[Path, dict[declcert.Name, str]]:
    """A signed bundle as v0.1.9 wrote it: no word on what its hashes cover."""
    keys = declcert.compute_keys(closure(), TC, PINS, policy)
    hdr: dict[str, object] = {"unit": "u", "run": "r", "toolchain": TC, "pins": PINS, "closure_sha256": "e" * 64,
                              "leanchecker": "PASS", "nanoda": "PASS", **({"policy": policy} if policy else {})}
    p = declcert.write_bundle(env.alex / "decls", REPO, hdr, closure(), keys)
    first, _, rest = p.read_text(encoding="utf-8").partition("\n")
    h = json.loads(first)
    h.pop("facts", None)
    p.write_bytes(declcert.canonical(h) + b"\n" + rest.encode())
    sign.sign(p, env.key, "declcert")
    return p, keys


def fingerprint_019() -> str:
    """The policy fingerprint as v0.1.9 spelled it, for the pins of these tests."""
    pol = {"permitted_axioms": sorted(ALLOWED_AXIOMS), "nanoda": dict(g3.NANODA_POLICY), "toolchain": TC, "pins": PINS}
    return dl.sha256_bytes(("custodes.declledger-policy/1" + canonical(pol)).encode())


def test_the_policy_names_what_the_hashes_cover() -> None:
    """The policy is in every node, unit and path B key, so no key of the earlier scheme can equal one of today, and
    keycompat, which recomputes old keys from today's policy, finds none."""
    now = dl.policy_fingerprint(sorted(ALLOWED_AXIOMS), g3.NANODA_POLICY, TC, PINS)
    assert now != fingerprint_019()
    old, new = (declcert.compute_keys(closure(), TC, PINS, p) for p in (fingerprint_019(), now))
    assert not set(old.values()) & set(new.values())


@needs_ssh
def test_old_bundles_are_neither_loaded_nor_seeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch)
    p, _ = old_bundle(env, None)
    ix = declcert.Index.load([p], env.root)
    assert not ix.bundles and "earlier" in ix.ignored[0][1], ix
    res = declseed.seed([p], env.alex, REPO, env.root, env.key, TC, PINS, "p", frozenset(ALLOWED_AXIOMS))
    assert not res.imported and not res.new_keys and "earlier" in res.refused[0][1], res


@needs_ssh
@pytest.mark.parametrize("policy", [None, "p"])
def test_the_audit_leaves_old_records_alone(policy: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A key that recomputes under its own policy is not a mismatch. A mismatch would write a revocation, which is for
    good, for every stored key, on the first run after the change."""
    env = Env(tmp_path, monkeypatch)
    p, keys = old_bundle(env, policy)
    if policy is None:                          # seeding gave it the policy of that day
        keys = declcert.compute_keys(closure(), TC, PINS, fingerprint_019())
    env.append([{"op": "batch", "file": f"decls/{p.name}", "cert": dl.sha256_file(p)}, *cert_rows(keys.values())])
    assert declseed.audit(env.open(), dl.policy_fingerprint(sorted(ALLOWED_AXIOMS), g3.NANODA_POLICY, TC, PINS)) == []


# --------------------------------------------------------------------------------------- 3. when a check counts

@needs_ssh
def test_a_dependency_must_be_reused_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dependency that the list does not hold, or holds later, blocks reuse: nothing showed that it is good."""
    env = Env(tmp_path, monkeypatch)
    keys, nd = deps(closure())
    certify_all(env, keys)
    f, g = keys[("f",)], keys[("g",)]
    assert dl.plan(env.open(), {g: nd[g]}).hits == set()
    late = dl.plan(env.open(), {g: nd[g], f: nd[f]})
    assert late.hits == {f} and dl.R_ORDER in late.misses[g]
    assert dl.plan(env.open(), nd).hits == set(keys.values())


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
@pytest.mark.parametrize("fault", ["changed", "missing"])
def test_whole_unit_reuse_checks_the_certificate_files(fault: str, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The unit record and every node key are alive, but the certificate file behind them is not the recorded one."""
    w = World(tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.key))
    monkeypatch.setenv(dl.OFF_ENV, "on")
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    case = tmp_path / "case"
    shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)
    with open(case / "target.toml", "a", encoding="utf-8") as fh:
        fh.write(f'signers_root = "{w.root}"\n')
    spy: list[str] = []
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)                              # untouched: reused whole
    assert code == 0 and spy == [] and any("REUSED BY KEY" in n for n in rep.notes), (rep.findings, rep.notes)
    (rel, _), = w.open().batches.values()
    cert = w.alex / rel
    if fault == "changed":
        cert.write_bytes(cert.read_bytes() + b"\n")
    else:
        cert.unlink()
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 1 and any(dl.R_CERT in f for f in rep.findings), (code, rep.findings, rep.notes)
    assert not any("REUSED BY KEY" in n for n in rep.notes), rep.notes


# ------------------------------------------------------------------------------------------ 4. names of axioms

IMITATIONS: list[tuple[str | int, ...]] = [("Classical.choice",), ("Quot.sound",)]


def axiom_export(p: Path, name: tuple[str | int, ...]) -> Path:
    out: list[Doc] = [META]
    for i, part in enumerate(name):
        out.append({"in": i + 1, **({"str": {"pre": i, "str": part}} if isinstance(part, str)
                                    else {"num": {"pre": i, "i": part}})})
    out += [{"ie": 0, "sort": 0}, {"axiom": {"name": len(name), "levelParams": [], "type": 0, "isUnsafe": False}}]
    p.write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    return p


@pytest.mark.parametrize("name", IMITATIONS, ids=[".".join(map(str, n)) for n in IMITATIONS])
def test_an_axiom_that_only_reads_like_a_permitted_one_is_refused(name: tuple[str | int, ...], tmp_path: Path) -> None:
    rep = Report("G3")
    g3.judge_copy("u", rep, g3.scan_export(axiom_export(tmp_path / "x.ndjson", name))["axioms"])
    assert rep.findings == [f"u: non-standard axioms in the closure: «{name[0]}»"]


def test_the_check_program_of_the_planted_cases_compares_names_by_their_parts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gates import declledger_check as check
    lines = check.EXPORT.read_text(encoding="utf-8").splitlines()
    last = max(json.loads(x)["in"] for x in lines if x.startswith('{"in"'))
    for part, code in ((None, 0), ("Classical.choice", 1)):
        extra = [] if part is None else [
            json.dumps({"in": last + 1, "str": {"pre": 0, "str": part}}, separators=(",", ":")),
            json.dumps({"axiom": {"name": last + 1, "levelParams": [], "type": 0, "isUnsafe": False}}, separators=(",", ":"))]
        monkeypatch.setattr(check, "EXPORT", tmp_path / f"{code}.ndjson")
        check.EXPORT.write_text("\n".join(lines + extra) + "\n", encoding="utf-8")
        rep = Report("declledger")
        check.run_axioms_case({}, rep, tmp_path)
        assert [f for f in rep.findings if "non-standard" in f] == (
            ["the copy: non-standard axioms in the closure: «Classical.choice»"] if code else []), rep.findings


def test_permitted_and_certified_axioms_pass_by_their_parts() -> None:
    good: list[g3.Name] = [tuple(a.split(".")) for a in ALLOWED_AXIOMS]
    rep = Report("G3")
    g3.judge_copy("u", rep, good)
    assert rep.findings == []
    certified: list[g3.Name] = [("A", "b"), ("A", 1)]
    changed = [f"C thm {i} 9 - 0 axiom {i} 9 0 0 thm 0 {decide.name(n)}" for i, n in enumerate(certified, 5)]
    used = [(0, certified[0]), (0, ("A.b",)), (1, certified[1]), (1, ("A", "1"))]
    a = decide.ask("copy", [f"F {'0' * 64} {'0' * 64}", "N 1 0 0 0", *g3.POLICY_LINES, *changed,
                            *(f"A {i} {decide.name(n)}" for i, n in used)])
    assert a.words["A"] == ["yes", "no", "yes", "no"] and not a.yes("copy")
    assert [g3.spelled(n) for _, n in used] == ["A.b", "«A.b»", "A.1", "A.«1»"]


@pytest.mark.lean_kernel
@needs_lean
def test_nanoda_compares_joined_text(tmp_path: Path) -> None:
    """Why G3 has to refuse such a name itself: nanoda's permitted list is a list of texts. If this test fails, nanoda
    has learned to tell them apart, and only the comment at judge_copy is out of date."""
    exp = axiom_export(tmp_path / "x.ndjson", IMITATIONS[0])
    cfg = tmp_path / "nanoda.json"
    for permitted, ok in ((["Classical.choice"], True), (["«Classical.choice»"], False), ([], False)):
        cfg.write_text(json.dumps({"export_file_path": str(exp), "use_stdin": False, "permitted_axioms": permitted,
                                   **g3.NANODA_POLICY, "print_success_message": True}), encoding="utf-8")
        r = subprocess.run([g3.tool(CUSTODES / "lean", "nanoda_bin"), str(cfg)], capture_output=True, text=True,
                           timeout=60)
        assert (r.returncode == 0) is ok, (permitted, r.returncode, r.stdout, r.stderr)
