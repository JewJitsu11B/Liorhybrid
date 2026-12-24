"""FAMSCOPE: the G8 scope declarations of the certificate kinds against the spec registry and the Z3 scope.

Usage: python3 gates/famscope_check.py --case CASE/case.toml

    [famscope]
    declarations = "decl.toml"     # relative to the case; omitted: gates/g8_family_scope.toml (the shipped file)
    drop_z3_allowed = ["voting"]   # planted: a family taken out of g8_scope.Z3_FAMILIES for this case
    texts = ["paper.md"]           # relative to the case; omitted: the documents [scope_texts] declares
    trusted = ["gate.py"]          # relative to the case; omitted: the trusted-path files [trusted_path] declares
    recheck = ["recheck.rs"]       # relative to the case; omitted: rust/custodes-check/src/recheck.rs

Refuses, each for a named reason: a spec id registered under a family's prefix with no scope text
(`undeclared`), a spec id that no family covers, by its list or by its prefix (`uncovered`), a declared id that is
not registered (`unregistered`), a spec decided by a Z3 family other than the declared one (`z3_mismatch`), a
declared Z3 family G8 does not allow (`z3_not_allowed`), a family with no claim or no stated limit, or whose limits
are not a list (`no_limits`), a kind that is listed more than once (`listed_twice`).
A family without a prefix covers the kinds it lists; one that lists none either is refused (`undeclared`).

F3b (s18c): a document that cites a `B.arrow_base` certificate as Arrow's theorem without the cited reduction
(`arrow-base-scope`, the rule of custodes_cert.specs_sat.scope_violations, run over every declared document); an
untrusted producer tool whose declared pin differs from tools/sat/pins.toml (`tool_pin`), a pinned tool with no
declaration (`tool_undeclared`), or a tool named in a file on a gate's trusted path (`tool_trusted_path`: the gate
scripts, the independent re-checks).

v0.1.9 step 0: a registry spec with no entry in the Rust `RECHECKED` table of rust/custodes-check/src/recheck.rs
(`no_rust_recheck`), or an entry there naming no registered spec (`unregistered`).

v0.1.9 step 0d: a document that cites an image-equality theorem of lean/Custodes/Dynamics/ImageDynamics.lean for the
same process, dynamics, trajectory or history without a clock theorem (`image-not-dynamics`, a rule of
custodes_cert.scope_rules, run over the same documents); a [[library_family]] (library theorems without a registry spec)
whose module, theorems, planted faults, claim or limits are missing, or that has neither a scope rule nor a stated reason
for having none, or both (`library_family`).

v0.1.9 step 13a: a document that cites a theorem of Semiotics.Readings, Semiotics.Histories or Games.Signaling and speaks
of what a sign or a message means without the denial (`structure-not-meaning`). Every rule of scope_rules.RULES is run.

A [scope_texts] exclusion that is not one of KNOWN_EXCLUDES (`scope_exclude`): the exclude list cannot grow
without a change here, reviewed with its reason.

Exit 0 all declarations hold, 1 a finding, 2 the case could not run.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GATES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402
from gates.g8_scope import Z3_FAMILIES  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
sys.path.insert(0, str(CUSTODES / "tools" / "independent"))
from custodes_cert import scope_rules, specs, specs_sat  # noqa: E402
from z3_certs import FAMILY_OF  # type: ignore[import-not-found]  # noqa: E402  # on sys.path above

SHIPPED = GATES / "g8_family_scope.toml"
PINS = CUSTODES / "tools" / "sat" / "pins.toml"

# The only documents the arrow-base-scope rule may leave out ([scope_texts] exclude), each with its reason. An
# exclusion not listed here is refused (`scope_exclude`), so an added exclusion cannot quietly hide a claim. A
# generated entry names its generator: its file must be byte-identical to the generator's output, so no
# hand-written text can enter it (tests/test_famscope_exclusions.py compares the bytes).
KNOWN_EXCLUDES: dict[str, str] = {
    "docs/plans/**": "working notes (one of them states the rule itself)",
    "docs/manual/deprecated/**": "deprecated manuals, frozen",
    "FEATURES_AND_FIXTURES.md": "generated inventory (tools/audit/feature_audit.py)",
}
GENERATED_EXCLUDES: dict[str, str] = {"FEATURES_AND_FIXTURES.md": "tools/audit/feature_audit.py"}


def check_excludes(exclude: list[str], rep: Report) -> None:
    """Every [scope_texts] exclusion must be one of KNOWN_EXCLUDES."""
    n0 = len(rep.findings)
    for pat in exclude:
        if pat not in KNOWN_EXCLUDES:
            rep.fail(f"scope_exclude: {pat} is not a known scope exclusion (gates/famscope_check.py, "
                     "KNOWN_EXCLUDES); an exclusion must not hide a document from the arrow-base-scope rule")
    if len(rep.findings) == n0:
        rep.note(f"scope exclusions: {len(exclude)}, all known")


def check(decl: Table, registry: set[str], z3_of: dict[str, str], allowed: set[str], rep: Report) -> None:
    fams: list[Table] = decl.get("family", [])
    if not fams:
        rep.fail("no_limits: the declarations list no family")
    for f in fams:
        n0 = len(rep.findings)
        fid, prefix = str(f.get("id", "?")), str(f.get("prefix", ""))
        listed = set(f.get("specs", []))
        if not prefix and not listed:
            rep.fail(f"undeclared: family {fid} names no prefix and lists no kind, so it covers none")
        raw: object = f.get("limits")   # a text instead of a list would count each of its letters as a limit
        entries = cast("list[object]", raw) if isinstance(raw, list) else []
        limits = [x for x in entries if isinstance(x, str) and x.strip()]
        if not str(f.get("claims", "")).strip() or not limits:
            rep.fail(f"no_limits: family {fid} states no claim or no limit")
        for s in sorted({r for r in registry if prefix and r.startswith(prefix)} - listed):
            rep.fail(f"undeclared: {s} is registered under {prefix} but family {fid} gives it no scope text")
        for s in sorted(listed - registry):
            rep.fail(f"unregistered: {s} is declared in family {fid} but no spec of that id is registered")
        z3 = str(f.get("z3", ""))
        if z3 and z3 not in allowed:
            rep.fail(f"z3_not_allowed: family {fid} declares Z3 family {z3}, which G8 does not allow")
        for s in sorted(listed & registry):
            if z3_of.get(s, "") != z3:
                rep.fail(f"z3_mismatch: {s} is decided by Z3 family {z3_of.get(s, '') or 'none'}, "
                         f"family {fid} declares {z3 or 'none'}")
        if len(rep.findings) == n0:
            rep.note(f"{fid}: {len(listed)} kinds declared, {len(limits)} limits, Z3 {z3 or 'none'}")
    homes = [(str(s), str(f.get("id", "?"))) for f in fams for s in f.get("specs", [])]
    covered = {s for s, _ in homes}
    for s in sorted(covered):
        if len(ids := [fid for k, fid in homes if k == s]) > 1:
            rep.fail(f"listed_twice: {s} is listed in {' and '.join(ids)}; one scope text has to speak for a kind")
    prefixes = tuple(p for p in (str(f.get("prefix", "")) for f in fams) if p)
    for s in sorted(registry - covered):
        if not s.startswith(prefixes):   # under a prefix: undeclared, above
            rep.fail(f"uncovered: {s} is registered but no family covers it, so it has no scope text")
    if registry <= covered:
        rep.note(f"scope texts: all {len(registry)} registered kinds have one")


SELFTEST_OUTPUT_PREFIX = "custodiet-selftest"   # the self-tests' own output files (gitignored); see _globbed


def _globbed(root: Path, include: list[str], exclude: list[str]) -> list[Path]:
    out = {p for pat in include for p in root.glob(pat) if p.is_file()}
    out -= {p for pat in exclude for p in root.glob(pat)}
    # The self-tests write their reports into the checkout root (custodiet-selftest-advanced-report.md, gitignored),
    # and those reports quote the refusal text of the rule below. Reading them made a failed self-test fail the next
    # FAMSCOPE run, and that run's own log poisoned the one after (19 Dec 2026 cold battery, G0). They are output, not
    # documents of the repository, and the tools that walk the tree (selftest_sample, selftest_advanced) skip them by
    # the same prefix. This is not an exclusion of a document: KNOWN_EXCLUDES stays closed.
    out = {p for p in out if not p.name.startswith(SELFTEST_OUTPUT_PREFIX)}
    return sorted(out)


def check_texts(files: list[Path], root: Path, rep: Report) -> None:
    """The F3b scope rule (specs_sat.scope_violations) over every document."""
    if not files:
        rep.fail("arrow-base-scope: no document to check (the declared text set is empty)")
    n0 = len(rep.findings)
    for p in files:
        for v in specs_sat.scope_violations(p.read_text(encoding="utf-8", errors="replace")):
            rel = p.relative_to(root) if p.is_relative_to(root) else p.name
            rep.fail(f"{v.split(':', 1)[0]}: {rel}:{v.split(':', 1)[1]}")
    if len(rep.findings) == n0:
        rep.note(f"arrow-base-scope: {len(files)} documents checked, none cites B.arrow_base as Arrow's theorem "
                 "without the reduction")


# what the note says of a rule that no document breaks
RULE_KEPT = {"image-not-dynamics": "none cites equal images as equal dynamics",
             "structure-not-meaning": "none cites a theorem about a structure for what a sign means"}


def check_rule_texts(files: list[Path], root: Path, rep: Report) -> None:
    """Every rule of scope_rules.RULES over every document: all rules read one document before the next, since they share
    the reading of it. An empty document set is refused by check_texts, which reads the same files."""
    broken: set[str] = set()
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        for rule, function in scope_rules.RULES.items():
            found: list[str] = getattr(scope_rules, function)(text, tex=p.suffix == ".tex")
            for v in found:
                broken.add(rule)
                rel = p.relative_to(root) if p.is_relative_to(root) else p.name
                rep.fail(f"{v.split(':', 1)[0]}: {rel}:{v.split(':', 1)[1]}")
    for rule in scope_rules.RULES:
        if rule not in broken:
            rep.note(f"{rule}: {len(files)} documents checked, {RULE_KEPT.get(rule, 'none breaks the rule')}")


LEAN_COMMENT_RE = re.compile(r"/-.*?-/|--[^\n]*", re.S)
LEAN_THEOREM_RE = re.compile(r"^\s*(?:theorem|lemma)\s+([^\s:({\[]+)", re.M)


def planted_names(script: Path) -> list[str]:
    """The names of the built-in faults of a re-check script: the first field of each row of its literal PLANTED."""
    for node in ast.parse(script.read_text(encoding="utf-8")).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
        if isinstance(value, ast.List) and any(isinstance(t, ast.Name) and t.id == "PLANTED" for t in targets):
            return [str(e.elts[0].value) for e in value.elts
                    if isinstance(e, ast.Tuple) and e.elts and isinstance(e.elts[0], ast.Constant)]
    return []


def check_library_families(decl: Table, root: Path, rep: Report) -> None:
    """Every [[library_family]]: the text of its module states each declared theorem (a text check: whether the module
    compiles is for its Lean build to show), its re-check script has planted faults, its scope rule is one of
    scope_rules.RULES, and it states a claim and a limit. A family that no known wording overstates has `no_scope_rule`
    with the reason in place of `scope_rule`, never beside it. At least one family is declared for every rule, so a rule
    cannot lose its declaration."""
    fams: list[Table] = decl.get("library_family", [])
    for rule in sorted(set(scope_rules.RULES) - {str(f.get("scope_rule", "")) for f in fams}):
        rep.fail(f"library_family: no [[library_family]] declares the scope rule {rule}")
    for f in fams:
        n0 = len(rep.findings)
        fid = str(f.get("id", "?"))
        module, script = root / str(f.get("module", "")), root / str(f.get("recheck", ""))
        names = [str(x) for k in ("theorems", "clock_theorems") for x in f.get(k, [])]
        if not module.is_file():
            rep.fail(f"library_family: {fid} names the module {f.get('module', '')!r}, which does not exist")
        else:
            body = LEAN_COMMENT_RE.sub("", module.read_text(encoding="utf-8"))
            for x in sorted(set(names) - set(LEAN_THEOREM_RE.findall(body))):
                rep.fail(f"library_family: {fid} declares the theorem {x}, which the text of {module.name} "
                         "does not state")
        if not f.get("theorems"):
            rep.fail(f"library_family: {fid} declares no theorem")
        faults = planted_names(script) if script.is_file() else []
        if not faults:
            rep.fail(f"library_family: {fid} has no planted fault (PLANTED of {f.get('recheck', '') or 'no script'})")
        reason: object = f.get("no_scope_rule")
        stated = isinstance(reason, str) and any(ch.isalnum() for ch in reason)
        if "no_scope_rule" in f:
            if not stated:
                rep.fail(f"library_family: {fid} has a no_scope_rule that states no reason ({reason!r})")
            if "scope_rule" in f:
                rep.fail(f"library_family: {fid} has the scope rule {f.get('scope_rule')!r} and a reason for having none; "
                         "one of the two has to go")
        elif str(f.get("scope_rule", "")) not in scope_rules.RULES:
            rep.fail(f"library_family: {fid} names the scope rule {f.get('scope_rule', '')!r}, which "
                     "custodes_cert/scope_rules.py does not define")
        limits = [x for x in f.get("limits", []) if isinstance(x, str) and x.strip()]
        if not str(f.get("claims", "")).strip() or not limits:
            rep.fail(f"library_family: {fid} states no claim or no limit")
        if len(rep.findings) == n0:
            rule_text = f"no scope rule: {reason}" if "no_scope_rule" in f else f"scope rule {f.get('scope_rule')}"
            rep.note(f"library family {fid}: {len(names)} theorems stated (text check, no proof checked), "
                     f"{len(faults)} planted faults, {rule_text}, {len(limits)} limits")


def check_tools(decl: Table, pins: Table, trusted: list[Path], rep: Report) -> None:
    """Untrusted producer tools: declared with the pins of tools/sat/pins.toml, every pinned tool declared, and
    none named in a file on a gate's trusted path."""
    tools: list[Table] = decl.get("untrusted_tool", [])
    declared = {str(t.get("name", "")): t for t in tools}
    n0 = len(rep.findings)
    for name in sorted(set(pins) - set(declared)):
        rep.fail(f"tool_undeclared: {name} is pinned in tools/sat/pins.toml but not declared as an untrusted tool")
    for name, t in sorted(declared.items()):
        raw: object = pins.get(name)
        if not isinstance(raw, dict):
            rep.fail(f"tool_pin: {name} is declared but tools/sat/pins.toml does not pin it")
            continue
        entry = cast(Table, raw)
        pin: dict[str, str] = {k: str(v) for k, v in entry.items()}
        for k in ("commit", "tag"):
            if k in pin and str(t.get(k, "")) != pin[k]:
                rep.fail(f"tool_pin: {name} {k} {t.get(k, '')!r} differs from the pin {pin[k]!r}")
    texts = {p: p.read_text(encoding="utf-8", errors="replace").lower() for p in trusted}
    for name in sorted(declared):
        for p, body in texts.items():
            if name and re.search(rf"(?<![\w-]){re.escape(name.lower())}(?![\w-])", body):
                rep.fail(f"tool_trusted_path: the untrusted tool {name} is named in {p.name}, a file on a gate's "
                         "trusted path")
    if len(rep.findings) == n0:
        rep.note(f"untrusted tools: {', '.join(sorted(declared))} declared with their pins; none named in the "
                 f"{len(trusted)} trusted-path files")


# The Rust re-check table (v0.1.9 step 0b.5): `pub const RECHECKED: [(&str, Arm); N] = [("Q.x", arm), ...];` in
# rust/custodes-check/src/recheck.rs. Comments are stripped first, so a commented-out entry is not an entry.
RECHECK_RS = CUSTODES / "rust" / "custodes-check" / "src" / "recheck.rs"
RECHECKED_RE = re.compile(r"\bRECHECKED\s*:[^=]*=\s*\[(.*?)\n\s*\];", re.S)
RUST_ENTRY_RE = re.compile(r'\(\s*"((?:Q|QI|Fin|B)\.[A-Za-z_0-9]+)"\s*,')


def rust_recheck_ids(text: str) -> set[str] | None:
    """The spec ids of the RECHECKED table, or None when the file has no such table."""
    blocks = RECHECKED_RE.findall(re.sub(r"//[^\n]*", "", text))
    if not blocks:
        return None
    return {i for b in blocks for i in RUST_ENTRY_RE.findall(b)}


def check_rust_recheck(registry: set[str], recheck: Path, rep: Report) -> None:
    """Every registry spec has a Rust re-check (an entry of RECHECKED), and RECHECKED names no unregistered id."""
    if not recheck.is_file():
        rep.fail(f"no_rust_recheck: {recheck.name} is missing, so no registry spec has a Rust re-check")
        return
    ids = rust_recheck_ids(recheck.read_text(encoding="utf-8", errors="replace"))
    if ids is None:
        rep.fail(f"no_rust_recheck: {recheck.name} has no RECHECKED table")
        return
    n0 = len(rep.findings)
    for s in sorted(registry - ids):
        rep.fail(f"no_rust_recheck: {s} is registered but has no entry in RECHECKED")
    for s in sorted(ids - registry):
        rep.fail(f"unregistered: {s} has an entry in RECHECKED but no spec of that id is registered")
    if len(rep.findings) == n0:
        rep.note(f"rust re-check: all {len(registry)} registry specs have an entry in RECHECKED")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    case = Path(a.case).resolve()
    cfg: Table = toml_loads(case.read_text()).get("famscope", {})
    path = case.parent / cfg["declarations"] if cfg.get("declarations") else SHIPPED
    if not path.is_file():
        raise GateError(f"declarations file {path} missing")
    rep = Report("FAMSCOPE")
    allowed = set(Z3_FAMILIES) - set(cfg.get("drop_z3_allowed", []))
    decl = toml_loads(path.read_text())
    check(decl, set(specs.SPECS), dict(FAMILY_OF), allowed, rep)
    recheck = case.parent / str(cfg["recheck"][0]) if cfg.get("recheck") else RECHECK_RS
    check_rust_recheck(set(specs.SPECS), recheck, rep)
    st: Table = decl.get("scope_texts", {})
    check_excludes([str(x) for x in st.get("exclude", [])], rep)
    texts = ([case.parent / t for t in cfg["texts"]] if "texts" in cfg
             else _globbed(CUSTODES, list(st.get("include", [])), list(st.get("exclude", []))))
    check_texts(texts, CUSTODES, rep)
    check_rule_texts(texts, CUSTODES, rep)
    check_library_families(decl, CUSTODES, rep)
    tp: Table = decl.get("trusted_path", {})
    trusted = ([case.parent / t for t in cfg["trusted"]] if "trusted" in cfg
               else _globbed(CUSTODES, list(tp.get("include", [])), list(tp.get("exclude", []))))
    if not trusted:
        rep.fail("tool_trusted_path: no trusted-path file to check (the declared set is empty)")
    check_tools(decl, toml_loads(PINS.read_text()), trusted, rep)
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("FAMSCOPE", gate)
