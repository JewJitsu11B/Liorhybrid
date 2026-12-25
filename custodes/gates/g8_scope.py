"""G8: scope certificates (custodes.toolcert/1). Proof that each tool was used in scope.

Usage: g8_scope.py --cert <toolcert.json> [--root DIR] [--no-waivers]

The project root (paths in the certificate, steps.toml, custodiet.toml, overrides.toml and
.custodiet/overrides.log.jsonl) is --root, else the nearest directory at or above the certificate
holding steps.toml or custodiet.toml. A G0 fixture case is therefore a self-contained root.

Checks (TOOLS_AND_RUNNER_PLAN.md section 2b):
 0. structure, and the registry: scope_declared, interpreter and pin equal steps.toml's;
 1. scope_actual equals scope_declared: no file or family missing, none extra; coverage complete;
 2. out-of-scope rules: Beartype never in the shipped package; Mutmut never on the randomized scripts;
    Sage and CrossHair never in the 3.14t process; Z3 only on unique_solve, posdef, farkas, lp, games;
    jaxtyping and Pint only on their allowed files;
 3. version equals pin; the interpreter is 3.14t with the GIL off, or the tool's declared separate one;
 4. every file hash matches the current tree (a certificate from an older checkout is stale);
 5. the certificate's own sha256.
Before all of these (v0.1.8 step 4): once the root has keys/allowed_signers, the certificate's detached
signature toolcert.json.sig must verify over its exact bytes, in namespace custodes.toolcert/1, by a key
allowed that namespace (custodes_cert.sign). A missing, foreign or wrong-namespace signature is a failure that
no override can waive. Without keys/allowed_signers the gate notes that signing is not enabled.
Then overrides (a covered violation is WAIVED, never PASS; --no-waivers makes it a failure), then the
override log: hash chain intact, a `created` line per override, an `applied` line per waiver of this
run, the certificate's log_head present, and hook failures of this run (fatal when hook_required). With signing
enabled, the latest signed receipt (.custodiet/receipt.json) must verify, and its override-log head must still be a
line of the log: the log only grows, so a missing head means it was truncated or rewritten (attack A16)."""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import fnmatch
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (CUSTODES, GateError, Report, Table, TOMLDecodeError, main_wrapper,  # noqa: E402
                          toml_loads)

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import overrides as ov, receipt, sign, toolcert  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

SINGULAR = {"families": "family", "items": "item"}
Z3_FAMILIES = {"unique_solve", "posdef", "farkas", "lp", "games", "moderation", "voting", "sat", "f0", "imaging"}
MUTMUT_ALLOWED = ("python/custodes_cert/**", "gates/**")
RANDOMIZED = ("python/check_*.py",)
ALLOW_ONLY = {  # tool -> the only files it may run on
    "jaxtyping": ("python/check_marginal.py", "python/check_posters.py"),
    "pint": ("python/check_mediation_example.py",),
}
SEPARATE = {  # tools that run outside the 3.14t process, and the interpreter each must declare
    "sage": {"sage"}, "crosshair": {"subprocess"}, "cadabra": {"cadabra"},
    "clippy": {"cargo"}, "pyright": {"node"},
}
NAMES = {"sage": "Sage", "crosshair": "CrossHair", "z3": "Z3", "mutmut": "Mutmut", "beartype": "Beartype",
         "jaxtyping": "jaxtyping", "pint": "Pint"}


@dataclass
class V:
    rule: str
    item: str
    msg: str
    value: str | None = None   # for a non-file item: the string an override's bound_to hashes

    def line(self, step: str) -> str:
        return f"[{step}] {self.rule} {self.item}: {self.msg}"


def match(rel: str, pat: str) -> bool:
    if "**" not in pat:
        return fnmatch.fnmatch(rel, pat)
    if sys.version_info >= (3, 13):
        return PurePosixPath(rel).full_match(pat)
    # the checkers run at python_version 3.10; the gate runs on 3.14t. Fail closed, never guess.
    raise GateError(f"pattern {pat!r} needs PurePosixPath.full_match (Python 3.13+)")


def find_root(start: Path) -> Path:
    for d in [start, *start.parents]:
        if (d / "steps.toml").exists() or (d / "custodiet.toml").exists():
            return d
    raise GateError(f"no steps.toml or custodiet.toml at or above {start}")


def safe_rel(root: Path, rel: str) -> Path | None:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not rel:
        return None
    return root / rel


def declared_files(root: Path, scope: Table) -> set[str]:
    out: set[str] = set()
    for pat in scope.get("paths", []):
        for p in root.glob(pat):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if not any(match(rel, x) for x in scope.get("exclude", [])):
                    out.add(rel)
    return out


def unmatched_patterns(root: Path, scope: Table) -> list[str]:
    """Declared path patterns that match no file in the tree. A missing literal path would otherwise
    drop out of the declared set silently, so a scope could name a file that does not exist and pass."""
    pats: list[str] = scope.get("paths", [])
    return [pat for pat in pats if not any(p.is_file() for p in root.glob(pat))]


def shipped_files(root: Path) -> list[Path]:
    pp = root / "pyproject.toml"
    if not pp.exists():
        return []
    m: Table = toml_loads(pp.read_text()).get("tool", {}).get("maturin", {})
    pkg = root / m.get("python-source", ".") / m.get("module-name", "")
    return sorted(pkg.rglob("*.py")) if m.get("module-name") and pkg.is_dir() else []


def imports_beartype(p: Path) -> bool | None:
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return None
    for n in ast.walk(tree):
        names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
            [n.module or ""] if isinstance(n, ast.ImportFrom) else list[str]()
        if any(x == "beartype" or x.startswith("beartype.") for x in names):
            return True
    return False


def check(cert: Table, root: Path) -> list[V]:
    vs: list[V] = []
    step, tool = cert["step"], cert["tool"]
    name = NAMES.get(tool, tool)
    # 5. own sha256
    if not toolcert.sha_ok(cert):
        vs.append(V("sha256", "toolcert.json", "certificate sha256 does not match its canonical content (tampered)"))
    # 0. registry
    reg_p = root / "steps.toml"
    reg = toml_loads(reg_p.read_text()) if reg_p.exists() else None
    reg_steps: list[Table] = (reg or {}).get("step", [])
    entry = next((s for s in reg_steps if s.get("id") == step), None)
    if reg is None:
        vs.append(V("registry", "steps.toml", "no step registry at the root; the declared scope cannot be checked"))
    elif entry is None:
        vs.append(V("registry", step, "step is not in steps.toml"))
    else:
        if canonical(entry.get("scope", {})) != canonical(cert["scope_declared"]):
            vs.append(V("registry", step, "scope_declared differs from the scope in steps.toml"))
        if entry.get("interpreter") != cert["interpreter"]:
            vs.append(V("interpreter", step, f"certificate interpreter {cert['interpreter']!r} differs from "
                                             f"steps.toml's {entry.get('interpreter')!r}"))
        reg_pin = reg.get("tool", {}).get(tool, {}).get("pin")
        if reg_pin is None:
            vs.append(V("registry", tool, f"steps.toml has no [tool.{tool}] pin"))
        elif reg_pin != cert["pin"]:
            vs.append(V("registry", tool, f"certificate pin {cert['pin']} differs from steps.toml's {reg_pin}"))
    # 1. scope equality
    decl, act = cert["scope_declared"], cert["scope_actual"]
    dfiles, afiles = declared_files(root, decl), set(act["files"])
    for pat in unmatched_patterns(root, decl):
        vs.append(V("scope_missing", pat, "declared path matches no file in the tree", f"paths:{pat}"))
    for f in sorted(dfiles - afiles):
        vs.append(V("scope_missing", f, "declared in scope but not processed (narrowed scope)"))
    for f in sorted(afiles - dfiles):
        vs.append(V("scope_extra", f, "processed but not declared (scope creep)"))
    for key in ("families", "items"):
        d, a = set(decl.get(key, [])), set(act.get(key, []))
        for x in sorted(d - a):
            vs.append(V("scope_missing", x, f"{SINGULAR[key]} declared in scope but not processed (narrowed scope)", f"{key}:{x}"))
        for x in sorted(a - d):
            vs.append(V("scope_extra", x, f"{SINGULAR[key]} processed but not declared (scope creep)", f"{key}:{x}"))
    cov = cert["coverage"]
    if cov.get("checked") != cov.get("in_scope"):
        vs.append(V("coverage", "coverage", f"checked {cov.get('checked')} of {cov.get('in_scope')} in scope",
                    canonical(cov)))
    # 2. out-of-scope rules
    if tool == "z3":
        for fam in sorted(set(act.get("families", [])) - Z3_FAMILIES):
            vs.append(V("out_of_scope", fam, f"Z3 run on family {fam}; Z3 is allowed only on "
                                             f"{', '.join(sorted(Z3_FAMILIES))}", f"families:{fam}"))
    if tool == "mutmut":
        for f in sorted(afiles):
            if any(match(f, p) for p in RANDOMIZED):
                vs.append(V("out_of_scope", f, "Mutmut run on a randomized script"))
            elif not any(match(f, p) for p in MUTMUT_ALLOWED):
                vs.append(V("out_of_scope", f, "Mutmut run outside custodes_cert and gates"))
    if tool in ALLOW_ONLY:
        for f in sorted(afiles):
            if not any(match(f, p) for p in ALLOW_ONLY[tool]):
                vs.append(V("out_of_scope", f, f"{name} is allowed only on {', '.join(ALLOW_ONLY[tool])}"))
    if tool == "beartype":
        pp = root / "pyproject.toml"
        if pp.exists():
            proj: Table = toml_loads(pp.read_text()).get("project", {})
            optional: dict[str, list[str]] = proj.get("optional-dependencies", {})
            deps: list[str] = list(proj.get("dependencies", [])) + \
                [d for ds in optional.values() for d in ds]
            for dep in deps:
                if dep.lower().startswith("beartype"):
                    vs.append(V("out_of_scope", "pyproject.toml", f"Beartype in the shipped package: dependency {dep!r}"))
        for sp in shipped_files(root):
            rel = sp.relative_to(root).as_posix()
            r = imports_beartype(sp)
            if r is None:
                vs.append(V("out_of_scope", rel, "shipped file does not parse; cannot rule out Beartype"))
            elif r:
                vs.append(V("out_of_scope", rel, "Beartype in the shipped package: this file imports beartype"))
    # 3. version, interpreter
    if cert["version"] != cert["pin"]:
        vs.append(V("version_pin", tool, f"{name} version {cert['version']} does not equal pin {cert['pin']}",
                    f"{tool}@{cert['version']}"))
    interp = cert["interpreter"]
    if tool in SEPARATE:
        if interp not in SEPARATE[tool]:
            vs.append(V("interpreter", tool, f"{name} ran in interpreter {interp!r}; it must run in "
                                             f"{sorted(SEPARATE[tool])}, never imported into the 3.14t process"))
    elif interp != "venv":
        vs.append(V("interpreter", tool, f"interpreter {interp!r}; {name} must run on the 3.14t venv"))
    elif not cert["gil_off"]:
        vs.append(V("interpreter", tool, "the GIL was on; the 3.14t venv must run with the GIL off"))
    # 4. staleness
    for f, h in sorted(act["files"].items()):
        p = safe_rel(root, f)
        if p is None:
            vs.append(V("stale_hash", f, "path is absolute or leaves the root"))
        elif not p.is_file():
            vs.append(V("stale_hash", f, "file in the certificate is missing from the current tree (stale certificate)"))
        elif hashlib.sha256(p.read_bytes()).hexdigest() != h:
            vs.append(V("stale_hash", f, "sha256 in the certificate does not match the current tree (stale certificate)"))
    return vs


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert", required=True)
    ap.add_argument("--root")
    ap.add_argument("--no-waivers", action="store_true")
    a = ap.parse_args()
    cert_path = Path(a.cert).resolve()
    root = Path(a.root).resolve() if a.root else find_root(cert_path.parent)
    rep = Report("G8")
    # the signature first, over the file's bytes, before anything in it is read
    if sign.enabled(root):
        try:
            sv = sign.verify(cert_path, root, "toolcert")
        except sign.SignError as e:
            raise GateError(str(e)) from e
        if sv.ok:
            rep.note(f"signature: {cert_path.name} signed by {sv.principal} ({sign.NAMESPACES['toolcert']})")
        else:
            rep.fail(f"{sv.reason} (cannot be overridden)")
    else:
        rep.note(f"signing not enabled: no {sign.ALLOWED_REL.as_posix()} in {root.name} (v0.1.8 step 4)")
    try:
        cert = toolcert.load(cert_path)
    except toolcert.ToolcertError as e:
        raise GateError(str(e)) from e
    probs = toolcert.structure_problems(cert)
    if probs:
        for p in probs:
            rep.fail(f"schema: {p}")
        return rep.finish()
    step = cert["step"]
    rep.note(f"{step}: tool {cert['tool']} {cert['version']}, {len(cert['scope_actual']['files'])} files, "
             f"families {sorted(cert['scope_actual'].get('families', []))}, coverage "
             f"{cert['coverage'].get('checked')}/{cert['coverage'].get('in_scope')}")
    t = dt.datetime.fromisoformat(cert["time"])
    t = t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    if t > dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5):
        rep.fail(f"[{step}] schema time: certificate time {cert['time']} is in the future")
    at = t.date()   # overrides are judged as of the run that produced the certificate

    entries, refusals = ov.load(root / "overrides.toml")
    for r in refusals:
        rep.fail(f"override refused: {r}")
    by_key = {e.key(): e for e in entries}
    used: set[tuple[str, str, str]] = set()
    waived: list[tuple[V, ov.Override]] = []
    for v in check(cert, root):
        o = by_key.get((step, v.rule, v.item))
        if v.rule in ov.NON_OVERRIDABLE:
            rep.fail(v.line(step) + ("" if o is None else f"; override refused: rule {v.rule} cannot be overridden"))
            continue
        if o is None:
            rep.fail(v.line(step))
            continue
        used.add(o.key())
        try:
            cur = ov.item_digest(root, v.item, value=v.value)
        except ov.OverrideError as e:
            rep.fail(v.line(step) + f"; override refused: {e}")
            continue
        why = ov.status(o, at=at, current=cur)
        if why:
            rep.fail(v.line(step) + f"; override refused: {why}")
        else:
            waived.append((v, o))
    for ent in entries:
        if ent.step == step and ent.key() not in used:
            rep.note(f"override for {ent.rule} {ent.item} matched no violation (unused)")

    # the override log
    lines, lprobs = ov.read_log(root)
    lprobs += ov.verify_chain(lines)
    if (entries or waived) and not ov.log_path(root).exists():
        lprobs.append(f"{ov.LOG_REL.as_posix()} is missing but overrides exist")
    events = [{k: v for k, v in d.items() if k != "_n"} for d in lines]
    for ent in entries:
        if not any(x.get("event") == "created" and (x.get("step"), x.get("rule"), x.get("item")) == ent.key()
                   and x.get("bound_to") == ent.bound_to for x in events):
            lprobs.append(f"override {ent.step} {ent.rule} {ent.item} has no `created` line in the log")
    for v, o in waived:
        if not any(x.get("event") == "applied" and (x.get("step"), x.get("rule"), x.get("item")) == o.key()
                   and x.get("run_id") == cert["run_id"] for x in events):
            lprobs.append(f"waiver {o.rule} {o.item} has no `applied` line for run {cert['run_id']}")
    if lines and cert["log_head"] not in {x.get("sha256") for x in events}:
        lprobs.append(f"certificate log_head {str(cert['log_head'])[:12]} is not in the log (lines removed after the run)")
    latest = root / receipt.LATEST_REL
    if sign.enabled(root) and latest.is_file():
        rv = sign.verify(latest, root, "receipt")
        if not rv.ok:
            lprobs.append(f"latest receipt {receipt.LATEST_REL.as_posix()}: {rv.reason}")
        else:
            try:
                head_problem = receipt.log_head_problem(receipt.load(latest), root)
            except (OSError, ValueError) as e:
                head_problem = f"latest receipt unreadable: {e}"
            if head_problem:
                lprobs.append(head_problem)
            else:
                rep.note(f"override log extends the log head of the latest signed receipt ({rv.principal})")
    for p in lprobs:
        rep.fail(f"log: {p} (cannot be overridden)")
    try:
        hook_required = ov.load_hooks(root)["hook_required"]
    except (ov.OverrideError, TOMLDecodeError) as e:
        rep.fail(f"hook: custodiet.toml [hooks] invalid: {e}")
        hook_required = True
    for x in events:
        if x.get("run_id") == cert["run_id"] and ov.hook_failed(x):
            bad = "; ".join(f"{h['command']!r} {h['detail']}" for h in x.get("hook", []) if not h.get("ok"))
            msg = f"hook failed on {x.get('event')} {x.get('rule')} {x.get('item')}: {bad}"
            if hook_required or x.get("hook_required"):
                rep.fail(f"hook: {msg} (hook_required = true)")
            else:
                rep.note(f"{msg} (hook_required = false, reported, not fatal)")

    for v, o in waived:
        print(f"WAIVED G8: {v.line(step)} | reason: {o.reason} | by {o.by} | expires {o.expires}")
        if a.no_waivers:
            rep.fail(f"{v.line(step)}; waived, and --no-waivers refuses waivers")
    if waived and not a.no_waivers:
        print(f"WAIVERS G8: {len(waived)} violation(s) waived, not passed; see the WAIVED lines above")
    src = cert["result"].get("reused_from")
    if src is not None:   # a reused step (stepreuse.py): the tool did not run in this run
        rep.note(f"{step}: REUSED, not run: the result is of run {src['run']}, {src['date']}")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G8", gate)
