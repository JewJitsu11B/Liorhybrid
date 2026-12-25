"""Cert Library of Alexandria, phase 3b (second half): lemma certificates, schema custodes.lemmacert/1.

A lemma certificate records that one declaration (a Custodes, Mathlib or Physlib lemma) was certified on first use:
its statement fingerprint (`Expr.hash` of its type and sha256 of the pretty-printed type), the axioms of its closure,
the pins it was checked under (Lean toolchain, the Mathlib and Physlib commits from lake-manifest.json, the G3
binary pins, and the sha256 of the exported closure) and the replay verdicts (Lean's kernel on the export,
nanoda on the export, leanchecker on the .olean). The reuse key is the sha256 of the canonical JSON of the
declaration, the statement fingerprint and every pin: any change voids it. `record_sha256` is the hash of everything
else in the certificate: it shows an edit, not a forger who computes it again.

    python -m custodes_cert.lemmacert certify DECL [--import MOD ...] [--physcheck DIR]

`certify` uses the G3 machinery (gates/g3_replay.py: check_pins, export_modules, olean_digests, check_export with its
comparison of the export and the .olean environment, check_olean) with an empty store and no signing key, so nothing is
reused and nothing is signed, on a one-theorem module `AlexLemma` whose only root is
`AlexRoot : type_of% @DECL := @DECL`, so the export is DECL's closure. It writes the lemma certificate (unsigned) to
`lemmas/<reuse key>.json` and the G3 run record to `g3_runs/<closure sha256>.json` in the Alexandria store
($CUSTODES_ALEXANDRIA, never the checkout). If that fails, the verdict and the exit code stand, stderr says so, and
`certstore missing` names the theorem until it is stored.

A notation or a macro of the project can make `@DECL`, or a printed type, stand for something else. So DECL itself has
to be in the export that the kernels read, the axioms are those of that export, and STATEMENT, a program that runs no
code of the project, reads the statement from the .olean files. It prints with the notations of Init, Std and Lean
only; a sum of Mathlib is printed as `s.sum fun x => f x`. As always in Lean, `statement_pp` leaves out instances and
implicit arguments, and `2 + 2 = 5` is true with a suitable instance: `statement_full` is the text with everything shown.
Lean's printer stops after 5,000 steps and writes `⋯` for what is left; `expr_hash` is that of the whole type. A name can
be written like a statement, and Lean does not always print its quotes: such a statement is an ERROR (`unclear`).

Code of the project runs when the root module is compiled, and can put it on another environment, in which DECL or an axiom
says something else. So the statement is read a second time from the root module, with all of Lean's own modules loaded
beside it: two declarations of one name that differ cannot be loaded together.

Exit codes: 0 both kernels accept, 1 refused, 2 no verdict.

Signing: `sign.py` with namespace custodes.lemmacert/1 once that namespace is added to `sign.NAMESPACES` (a request
to the integrating session; until then signing is refused and verification says why). Release runs never reuse a
lemma certificate (plan section 7, option (a))."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import api, schema, sign

SCHEMA = "custodes.lemmacert/1"
NAMESPACE = "custodes.lemmacert/1"
KIND = "lemmacert"
RUN_SCHEMA = "custodes.g3run/1"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
PINNED_BINARIES = ("lean", "leanchecker", "nanoda_bin")
KERNELS_NOTE = "leanchecker and nanoda accept"      # the end of check_export's note when both kernels passed
UNSEEN = ("Cc", "Cf", "Zl", "Zp")          # control and format characters: zero width, right to left, line ends
UNSEALED = "no record_sha256, so an edit could not be seen; certify it again, the key stays"     # as before v0.1.9


# ------------------------------------------------------------------ pins and keys

def _manifest_rev(manifest: Path, name: str) -> str:
    m: object = json.loads(manifest.read_text(encoding="utf-8"))
    pkgs: object = m.get("packages", []) if schema.is_obj(m) else []
    for p in pkgs if schema.is_list(pkgs) else []:
        if schema.is_obj(p) and p.get("name") == name:
            return str(p.get("rev") or "path")
    return "absent"


def env_pins(lean_dir: Path, physcheck: Path | None = None) -> dict[str, str]:
    """Pins of the environment (everything but the closure hash): toolchain, Mathlib and Physlib commits, and the
    G3 binary pins for this toolchain (gates/replay/binaries.toml; G3's check_pins compares them with the binaries
    actually run). physcheck takes the Mathlib of `lean_dir` by a path; another project may bring its own."""
    toolchain = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    theirs = _manifest_rev(physcheck / "lake-manifest.json", "mathlib") if physcheck else "path"
    pins = {"toolchain": toolchain, "mathlib": theirs if theirs not in ("path", "absent") else
            _manifest_rev(lean_dir / "lake-manifest.json", "mathlib"),
            "physlib": _manifest_rev(physcheck / "lake-manifest.json", "Physlib") if physcheck else "not used"}
    bins_toml = api.root() / "gates" / "replay" / "binaries.toml"
    table: dict[str, Any] = api.toml_loads(bins_toml.read_text(encoding="utf-8")).get(toolchain, {}) \
        if bins_toml.is_file() else {}
    for b in PINNED_BINARIES:
        pins[f"bin.{b}"] = str(table.get(b, "unpinned"))
    return pins


def reuse_key(decl: str, statement: dict[str, str], pins: dict[str, str]) -> str:
    return hashlib.sha256(schema.canonical({"decl": decl, "statement": statement, "pins": pins}).encode()).hexdigest()


def make(decl: str, module: str, statement: dict[str, str], axioms: list[str], pins: dict[str, str],
         replay: dict[str, Any]) -> dict[str, Any]:
    return {"schema": SCHEMA, "decl": decl, "module": module, "statement": statement, "axioms": sorted(axioms),
            "pins": pins, "replay": replay, "reuse_key": reuse_key(decl, statement, pins),
            "trust": "kernel+replay" if replay.get("leanchecker") == "PASS" and replay.get("nanoda") == "PASS"
            else "unchecked"}


def sealed(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The record with the hash of everything else in it."""
    d = {k: v for k, v in doc.items() if k != "record_sha256"}
    return d | {"record_sha256": hashlib.sha256(schema.canonical(d).encode()).hexdigest()}


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("a field stands twice in the file")
    return d


def parsed(text: str | bytes) -> Any:
    """json.loads for a stored record. A field that stands twice is an error: json.loads takes the last one, a reader of
    the file may take the first."""
    return json.loads(text, object_pairs_hook=_once)


def cert_path(store: Path, key: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError(f"not a reuse key: {key!r}")
    return store / "lemmas" / f"{key}.json"


# ------------------------------------------------------------------ signatures

def sign_cert(path: Path, key: Path) -> Path:
    if KIND not in sign.NAMESPACES:
        raise sign.SignError(f"namespace {NAMESPACE} is not in sign.NAMESPACES yet (requested); not signing")
    return sign.sign(path, key, KIND)


def verify_sig(path: Path, keys_root: Path) -> sign.Verdict:
    """The detached signature path.sig against keys_root/keys/allowed_signers, namespace custodes.lemmacert/1."""
    if KIND not in sign.NAMESPACES:
        return sign.Verdict(False, None, f"signature invalid: {KIND} (namespace {NAMESPACE} is not in "
                                         "sign.NAMESPACES yet)")
    return sign.verify(path, keys_root, KIND)


# ------------------------------------------------------------------ audit and reuse

def audit(cert: object, current_pins: dict[str, str] | None = None,
          current_statement: dict[str, str] | None = None) -> list[str]:
    """Every reason `cert` may not be reused now; empty when it may. Each reason starts with a fixed phrase."""
    if not schema.is_obj(cert):
        return ["malformed lemma certificate: not an object"]
    c: dict[str, Any] = cert
    out: list[str] = []
    if c.get("schema") != SCHEMA:
        out.append(f"malformed lemma certificate: schema {c.get('schema')!r}")
        return out
    rawp, raws = c.get("pins"), c.get("statement")
    if not (schema.is_obj(rawp) and schema.is_obj(raws) and isinstance(c.get("decl"), str)):
        return ["malformed lemma certificate: decl, statement or pins missing"]
    pins: dict[str, str] = {str(k): str(v) for k, v in rawp.items()}
    st: dict[str, str] = {str(k): str(v) for k, v in raws.items()}
    if reuse_key(str(c["decl"]), st, pins) != c.get("reuse_key"):
        out.append("reuse key mismatch: the recorded key is not the sha256 of the recorded decl, statement and pins")
    try:                    # fields that older certificates and the fixtures do not have
        if "record_sha256" in c and c["record_sha256"] != sealed(c)["record_sha256"]:
            out.append("the certificate was edited: record_sha256 is not the hash of its content")
        if "statement_pp" in c and hashlib.sha256(str(c["statement_pp"]).encode()).hexdigest() != st.get("pp_sha256"):
            out.append("the statement was edited: pp_sha256 is not the hash of statement_pp")
    except UnicodeError as e:
        out.append(f"malformed lemma certificate: {e}")
    rp: object = c.get("replay")
    if not (schema.is_obj(rp) and rp.get("leanchecker") == "PASS" and rp.get("nanoda") == "PASS"):
        out.append("not replayed: both kernels' PASS is required")
    axl: object = c.get("axioms")
    if not schema.is_list(axl) or not all(isinstance(a, str) for a in axl):   # no list of names is no audit
        out.append("no list of axiom names: the certificate does not say what the lemma rests on")
        axl = []
    bad_ax = sorted({str(a) for a in axl} - ALLOWED_AXIOMS)
    if bad_ax:
        out.append(f"non-standard axioms: {', '.join(bad_ax)}")
    if current_pins is not None:
        changed = sorted(k for k in set(pins) | set(current_pins) if str(pins.get(k)) != current_pins.get(k))
        if "closure_sha256" in changed:
            out.append("lemma certificate reused after its closure changed: closure_sha256 "
                       f"{pins.get('closure_sha256')} recorded, {current_pins.get('closure_sha256')} now")
        others = [k for k in changed if k != "closure_sha256"]
        if others:
            out.append("pins changed since certification: " + ", ".join(
                f"{k} {pins.get(k)} -> {current_pins.get(k)}" for k in others))
    if current_statement is not None and any(str(st.get(k)) != current_statement.get(k)
                                             for k in ("expr_hash", "pp_sha256")):
        out.append("statement changed since certification")
    return out


def reuse(decl: str, statement: dict[str, str], pins: dict[str, str], store: Path, keys_root: Path | None,
          release: bool = False) -> dict[str, Any]:
    """REUSED (with the key) only if a stored certificate's key equals the key of the current decl, statement and
    pins, it audits clean against them, and its signature verifies; without keys_root it has to hold the hash of itself
    instead. Otherwise MISS or REFUSED with the reasons; never PASS."""
    if release:
        return {"verdict": "REFUSED", "reasons": ["release runs never reuse lemma certificates (plan section 7, "
                                                  "option (a)); replay"]}
    key = reuse_key(decl, statement, pins)
    p = cert_path(store, key)
    if not p.is_file():
        return {"verdict": "MISS", "reuse_key": key, "reasons": ["no certificate under this key; certify"]}
    try:
        c: Any = parsed(p.read_text(encoding="utf-8"))
    except ValueError as e:
        return {"verdict": "REFUSED", "reuse_key": key, "reasons": [f"malformed lemma certificate: {e}"]}
    reasons = audit(c, pins, statement)
    if schema.is_obj(c) and c.get("reuse_key") != key:
        reasons.append("reuse key mismatch: the certificate filed under this key records another")
    if keys_root is not None:
        v = verify_sig(p, keys_root)
        if not v.ok:
            reasons.append(v.reason)
    elif schema.is_obj(c) and "record_sha256" not in c:
        reasons.append(UNSEALED)
    if reasons:
        return {"verdict": "REFUSED", "reuse_key": key, "reasons": reasons}
    return {"verdict": "REUSED", "trust": "kernel+replay", "reuse_key": key, "certificate": str(p)}


# ------------------------------------------------------------------ certify on first use (G3 machinery)

def _root_src(decl: str, imports: list[str], levels: list[str]) -> str:
    """The one-theorem module whose only root is DECL itself, at DECL's own universe parameters (named
    explicitly, so the root's type has no universe metavariables)."""
    u = (".{" + ", ".join(levels) + "}") if levels else ""
    return ("".join(f"import {m}\n" for m in imports) +
            f"\ntheorem AlexRoot{u} : type_of% @{decl}{u} := @{decl}{u}\n")


STATEMENT = r'''import Lean
open Lean

def ofToolchain (module : Name) : Bool := [`Init, `Std, `Lean].contains module.getRoot

/-- The environment as the printer sees it: every constant, and of the notations, aliases and other data beside them
those of the toolchain's own modules. No code of another module runs. -/
def forPrinting (env : Environment) : IO Environment := do
  let own := env.header.moduleNames.map ofToolchain
  let mut env := env
  for x in ← persistentEnvExtensionsRef.get do
    let s := x.toEnvExtension.getState (asyncMode := .sync) env
    let entries := s.importedEntries.mapIdx fun i es => if own[i]! then es else #[]
    let state ← x.addImportedFn entries { env, opts := {} }
    env := x.toEnvExtension.setState (asyncMode := .sync) env { s with importedEntries := entries, state }
  return env

/-- Whether Lean writes this name so that it reads as nothing but a name. It leaves the quotes away from a name with ✝, macro
scopes or `_inaccessible`, after # or ?, around a », and from a private name of another module (Name.toString, delabConst):
with `private def «∀ (x : Nat), 1 = 2 ∨ x» : Prop := True` that name reads `∀ (x : Nat), 1 = 2 ∨ x✝`. A number in a name reads
like a projection. -/
def clear (n : Name) : Bool :=
  let plain (s : String) := !s.isEmpty && isIdFirst s.front && s.toList.all isIdRest
  let quoted := ".".intercalate <| n.components.map fun
    | .str _ s => if plain s then s else s!"«{s}»" | .num _ i => toString i | .anonymous => ""
  let own := (privateToUserName n.eraseMacroScopes).components.map fun | .str _ s => some s | _ => none
  own.all (·.any plain) || (own.all (·.isSome) && n.toString == quoted)

/-- The names in a text about to be printed that are not `clear`. A literal of type `Lean.Name` is printed as a name too. -/
partial def unclear : Syntax → List String
  | .ident _ _ n _ => if clear n then [] else [reprStr n]
  | stx@(.node _ k args) =>
    if k == nameLitKind then
      let s := (stx.getArg 0).getAtomVal
      if stx.isNameLit?.any (fun n => s!"`{n}" == s) then [] else [s]
    else args.toList.flatMap unclear
  | _ => []

/-- The type as the kernels read it: the export has no metadata either, and a mark in it can hide half of a type. -/
partial def bare (e : Expr) : Expr := e.replace fun | .mdata _ b => some (bare b) | _ => none

def main (args : List String) : IO UInt32 := do
  let out :: path :: decl :: mods := args | IO.eprintln "usage: OUT LEAN_PATH DECL MODULE..."; return 2
  searchPathRef.set ((← getLibDir (← getBuildDir)) :: System.SearchPath.parse path)
  let env ← importModules ((`Lean :: mods.map String.toName).toArray.map ({ module := · })) {}
  let name := (decl.splitOn ".").foldl Name.str .anonymous
  let some ci := env.find? name | IO.eprintln s!"{decl} is not in the environment"; return 1
  let module := (env.getModuleIdxFor? name).elim .anonymous fun i => env.header.moduleNames[i.toNat]!
  let kind := match ci with
    | .thmInfo _ => "theorem" | .defnInfo _ => "def" | _ => "other"
  let env ← forPrinting env
  let text (options : Options) : IO String := do
    let print : MetaM Format := do      -- Meta.ppExpr, and a text that cannot be printed is an error
      let stx ← PrettyPrinter.delab (bare ci.type)
      if let n :: _ := unclear stx then
        throwError "the statement of {decl} holds a name that Lean prints without quotes, so that it can read as another \
          statement: {n}"
      PrettyPrinter.ppTerm stx
    let (pp, _) ← print.toIO { fileName := "<statement>", fileMap := default, options } { env }
    return toString pp
  IO.FS.writeFile out (Json.mkObj [("hash", toString ci.type.hash), ("pp", ← text {}), ("full", ← text (pp.all.set {} true)),
    ("kind", kind), ("module", module.toString), ("levels", toJson (ci.levelParams.map toString))]).compress
  return 0
'''


def imitated(axioms: Iterable[tuple[str | int, ...]]) -> list[str]:
    """Axioms that are only written like a permitted one: `axiom «Quot.sound» : False` has a name of one part. Gate G3
    refuses it too since v0.1.9.1; this says why, also for an axiom that G3 would let pass as a certified theorem."""
    own = {tuple(a.split(".")) for a in ALLOWED_AXIOMS}
    return sorted(".".join(f"«{x}»" if "." in str(x) else str(x) for x in n) for n in axioms
                  if n not in own and ".".join(map(str, n)) in ALLOWED_AXIOMS)


def refuse_doubles(host: Path, path: str, lean: str, *also: str) -> None:
    """Lean takes the first folder of its path that has the first part of a module's name, and the project's folders
    come before the toolchain's. With an Init of its own there, a project could give `1 = 2` another meaning."""
    from gates.common import GateError
    core = Path(lean).resolve().parents[1] / "lib" / "lean"
    own = {p.name.split(".")[0] for p in core.iterdir()} | set(also)        # Init, Std, Lean, Lake and others
    for d in (host / p for p in path.split(":") if p):
        same = [m for m in sorted(own) if (d / m).is_dir() or (d / f"{m}.olean").exists()]
        if same and d.resolve() != core:
            raise GateError(f"{d} holds modules named like those of the toolchain or of this check: {', '.join(same)}")


def _statement(decl: str, modules: list[str], host: Path, td: Path) -> dict[str, Any]:
    """What STATEMENT reads of DECL in these modules, of the project or of `td`. The pinned lean compiles and runs it
    without the project's LEAN_PATH, which is an argument of it. It has the toolchain's folder first and the export has it
    last, hence refuse_doubles. `td` comes after all of them, so a module AlexLemma of the project would be exported in
    place of the root."""
    from gates import g3_replay as g3
    from gates.common import GateError, run as grun
    lean, path = g3.tool(host, "lean"), g3.lean_path(host, None)
    refuse_doubles(host, path, lean, "AlexLemma")
    src, out = td / "AlexInfo.lean", td / "x.statement"
    src.write_text(STATEMENT, encoding="utf-8")
    out.unlink(missing_ok=True)
    r = grun(["env", "-u", "LEAN_PATH", lean, "--run", str(src), str(out), f"{path}:{td}", decl, *modules], host, 7200)
    if r.returncode != 0 or not out.is_file():
        raise GateError(f"reading {decl} failed (rc {r.returncode}): {(r.stdout + r.stderr)[-1500:]}")
    info: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    text = f"{info['pp']}{info['full']}".replace("\n", "")
    unseen = sorted({f"U+{ord(c):04X}" for c in text if unicodedata.category(c) in UNSEEN})
    if unseen:
        raise GateError(f"the statement of {decl} holds signs that nobody sees, or that turn its text around: "
                        f"{', '.join(unseen)}")
    return info


def _load(cp: Path, key: str) -> dict[str, Any] | None:
    """The certificate in the file if it has this key and is whole, else None. Without record_sha256, as before v0.1.9,
    an edit could not be seen, so it does not count; `certify` writes it again under the same key."""
    try:
        c: object = parsed(cp.read_text(encoding="utf-8"))
        if schema.is_obj(c) and c.get("reuse_key") == key and "record_sha256" in c and not audit(c):
            return c
    except (OSError, ValueError, RecursionError):
        pass
    return None


def holds(cp: Path, key: str) -> bool:
    """Whether the file is a whole certificate with this key that audits clean."""
    return _load(cp, key) is not None


def _says(c: Mapping[str, Any]) -> dict[str, Any]:
    """A certificate without its own hash and without the time and the notes of its run."""
    r: object = c.get("replay")
    said = {k: v for k, v in c.items() if k not in ("at", "record_sha256", "replay")}
    return said | {"replay": {k: v for k, v in r.items() if k != "notes"} if schema.is_obj(r) else r}


def _kept(cp: Path, cert: dict[str, Any]) -> bool:
    """Whether the file is whole and says what this run found. The key alone does not show it: module and axioms, among
    others, are not in it."""
    old = _load(cp, str(cert["reuse_key"]))
    return old is not None and _says(old) == _says(cert)


def _write(p: Path, doc: dict[str, Any], ascii_only: bool = False) -> None:
    """Whole or not at all."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=ascii_only), encoding="utf-8")
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def _store(cp: Path, cert: dict[str, Any]) -> None:
    """A whole certificate that says the same stays as it is, with its signature."""
    if not _kept(cp, cert):
        _write(cp, cert)


@contextmanager
def _alone(work: Path) -> Generator[None, None, None]:
    """The environment of certstore's module replay for the gate functions called here: a store and receipts below
    `work`, nothing reused, no signing key. Without it check_export would leave a declaration bundle, signed where a
    key exists, in the store before the .olean replay has passed."""
    from . import certstore     # not at the top: certstore imports this module
    new = {k: v for k, v in certstore.child_env(work).items() if os.environ.get(k) != v}
    held = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for k, v in held.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def certify(decl: str, imports: list[str], store: Path, physcheck: Path | None = None) -> dict[str, Any]:
    """Replay DECL's closure in both kernels (and leanchecker on the .olean) and store a lemma certificate. A check
    that could not be made is an ERROR and stores nothing. A PASS that could not be stored stays a PASS, without a
    `certificate` and with a `store_error`."""
    sys.path.insert(0, str(api.root()))
    from gates.common import GateError
    try:
        return _certify(decl, imports, store, physcheck)
    except GateError as e:
        return {"verdict": "ERROR", "reasons": [str(e)]}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:    # as uncaught, it would exit like a refusal
        return {"verdict": "ERROR", "reasons": [f"{type(e).__name__}: {e}"]}


def _certify(decl: str, imports: list[str], store: Path, physcheck: Path | None) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z_][\w.'₀-₉]*", decl) or not all(re.fullmatch(r"[A-Za-z_][\w.]*", m) for m in imports):
        return {"verdict": "ERROR", "reasons": [f"refusing an unusual declaration or module name: {decl!r}"]}
    from gates import g3_replay as g3
    from gates.common import GateError, Report, run as grun
    host = physcheck or (api.root() / "lean")
    rep = Report("ALEXANDRIA")
    t0 = time.monotonic()
    env = env_pins(api.root() / "lean", physcheck)
    if not g3.check_pins(host, g3.PINS, rep):
        return {"verdict": "ERROR", "reasons": rep.findings}
    with tempfile.TemporaryDirectory(prefix="alex-lemma-") as tds:
        td = Path(tds)
        info = _statement(decl, imports, host, td)
        if info.get("kind") != "theorem":
            return {"verdict": "ERROR", "reasons": [f"{decl} is a {info.get('kind')}, not a theorem; lemma "
                                                    "certificates are for theorems"]}
        src = td / "AlexLemma.lean"
        src.write_text(_root_src(decl, imports, [str(x) for x in info.get("levels", [])]), encoding="utf-8")
        r = grun(["lake", "env", "lean", f"--root={td}", str(src), "-o", str(td / "AlexLemma.olean")], host, 7200)
        if r.returncode != 0:
            return {"verdict": "ERROR", "reasons": [f"compiling the root module failed (rc {r.returncode}): "
                                                    f"{(r.stdout + r.stderr)[-1500:]}"]}
        exp, roots, dg = td / "x.ndjson", td / "x.roots", td / "x.digest"
        with _alone(td / "alone"):
            g3.export_modules(host, ["AlexLemma"], td, exp, roots)
            closure_sha = hashlib.sha256(exp.read_bytes()).hexdigest()
            found = g3.scan_export(exp)
            names, axioms = [g3.dotted(n) for n in found["decls"]], sorted({g3.dotted(n) for n in found["axioms"]})
            if tuple(decl.split(".")) not in {tuple(n) for n in found["decls"]}:    # not `names`: «a.b» is another name
                rep.fail(f"lemma {decl}: the export that the kernels read does not hold this declaration")
            for a in imitated(found["axioms"]):
                rep.fail(f"lemma {decl}: the axiom {a} is only written like a permitted one")
            # check_export compares the export with the .olean environment and refuses to run without this list (PR 63)
            g3.olean_digests(host, ["AlexLemma"], td, dg, td)
            if _statement(decl, ["AlexLemma"], host, td) != info:
                raise GateError(f"the root module, which the kernels read, holds another {decl}: the project was built again "
                                "meanwhile, or its own code changed the root")
            g3.check_export(f"lemma {decl}", exp, roots, rep, td, None, host, time.monotonic() - t0, dg)
            exp.unlink()
            g3.check_olean(f"lemma {decl}", host, ["AlexLemma"], td, False, rep, td)
        if hashlib.sha256((td / "kernel-export.ndjson").read_bytes()).hexdigest() != closure_sha:
            rep.fail(f"lemma {decl}: the kernels read another export than the one the key names")
        if not rep.findings and (rep.reused or not any(n.endswith(KERNELS_NOTE) for n in rep.notes)):
            rep.fail(f"lemma {decl}: no record that both kernels ran and accepted")
    # the declaration bundle and the gate's own run record went to the folder that is gone now
    notes = [n for n in rep.notes if not n.startswith((f"lemma {decl}: declaration bundle ", f"lemma {decl}: G3 run record "))]
    statement = {"expr_hash": str(info["hash"]), "pp_sha256": hashlib.sha256(str(info["pp"]).encode()).hexdigest()}
    passed = not rep.findings
    replay = {"leanchecker": "PASS" if passed else "FAIL", "nanoda": "PASS" if passed else "FAIL",
              "olean": "PASS" if passed else "FAIL", "closure_decls": len(names), "notes": notes,
              "findings": rep.findings}
    now = env_pins(api.root() / "lean", physcheck)
    changed = sorted(k for k in env if env[k] != now[k])
    if changed:             # the key would name pins that the kernels did not run under
        return {"verdict": "ERROR", "reasons": [f"changed while the check ran: {', '.join(changed)}"], "findings": rep.findings}
    pins = env | {"closure_sha256": closure_sha}
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec = {"schema": RUN_SCHEMA, "unit": f"lemma {decl}", "closure_sha256": closure_sha,
           "leanchecker": replay["leanchecker"], "nanoda": replay["nanoda"], "olean": replay["olean"], "pins": pins,
           "decls": names, "at": when, "host": str(host),
           "producer": "custodes_cert.lemmacert.certify (gates/g3_replay.py check_pins, export_modules, "
                       "olean_digests, check_export, check_olean)"}
    cert = sealed(make(decl, str(info["module"]), statement, axioms, pins, replay) | {
        "at": when, "kind": info["kind"], "statement_pp": str(info["pp"]), "statement_full": str(info["full"])})
    rp, cp, error = store / "g3_runs" / f"{closure_sha}.json", cert_path(store, cert["reuse_key"]), ""
    try:
        _write(rp, rec, ascii_only=True)
        if passed:          # R040: a failed replay leaves its run record, never a certificate
            _store(cp, cert)
    except Exception as e:  # noqa: BLE001 - the verdict stands whatever the store does; the failure is named
        error = f"{type(e).__name__}: {e}"
    kept = passed and _kept(cp, cert)       # read back: nothing else is called stored
    if passed:
        from . import certstore     # not at the top: certstore imports this module
        command = certstore.theorem_command(decl, imports, physcheck)
        if kept:
            certstore.theorem_stored(command)
        else:
            error = error or f"{cp} does not hold what was written"
            certstore.theorem_not_stored(decl, cert["reuse_key"], error, command)
    return {"verdict": "PASS" if passed else "REJECT", "trust": cert["trust"],
            "certificate": str(cp) if kept else None, "run_record": None if error else str(rp),
            "reuse_key": cert["reuse_key"], "closure_decls": len(names), "axioms": axioms, "findings": rep.findings,
            "seconds": round(time.monotonic() - t0, 1), **({"store_error": error} if error else {})}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.lemmacert", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("certify")
    c.add_argument("decl")
    c.add_argument("--import", dest="imports", action="append", default=[])
    c.add_argument("--physcheck", type=Path)
    a = ap.parse_args(argv)
    try:
        r = certify(a.decl, a.imports, api.store_dir(), a.physcheck)
    except RuntimeError as e:       # a store inside the checkout: nothing was checked
        r = {"verdict": "ERROR", "reasons": [str(e)]}
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return {"PASS": 0, "REJECT": 1}.get(str(r["verdict"]), 2)


if __name__ == "__main__":
    sys.exit(main())
