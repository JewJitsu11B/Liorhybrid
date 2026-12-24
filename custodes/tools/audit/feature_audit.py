#!/usr/bin/env python3
"""Generate FEATURES_AND_FIXTURES.md and FEATURES_AND_FIXTURES.pdf: the feature and fixture audit of Custodiet.

Usage:
  feature_audit.py [--root ROOT] [--out FILE] [--check] [--no-pdf] [--source-sha SHA]

  --root    the custodes folder to audit (default: the one holding this script)
  --out     the Markdown file to write (default: ROOT/FEATURES_AND_FIXTURES.md; the PDF goes beside it)
  --check   do not write; exit 1 if the Markdown file is missing or differs from a fresh generation
  --no-pdf  write only the Markdown file
  --source-sha  state this commit id in the Markdown and the PDF (CI); omitted: no commit id

The output is untracked (R039): CI generates it from each commit with --source-sha and publishes it.

Everything is read from the repository: the spec registry (imported in a separate process with the checked
folder's own python/ on the path), the Lean sources, gates/gates.toml and the gate fixtures, steps.toml, the
package sources, the fault, corpus and attack folders, tests/baseline_counts.json, docs/explainer/claims.toml,
G5's value corruptions of its example certificates (enumerated by the probe, nothing is run against the kernel),
the recorded mutation scores (tools/audit/mutation_scores.json, checker modules per family in
tools/audit/checker_modules.toml), the declared conditions and fault tags (python/faults/conditions.toml), the
Rust re-check match arms (rust/custodes-check/src), the library families (`[[library_family]]` of
gates/g8_family_scope.toml, their rules in python/custodes_cert/scope_rules.py), and `pytest --collect-only -q` over tests/ (collection only,
nothing is run). Every gap kind is a constant K_* listed in GAP_KINDS; tests/test_audit_fixtures.py plants one
instance of each in tests/fixtures/audit/fake_repo and sabotages each rule. Descriptions are one line read
from each source (docstring, TOML field, leading comment). Output is deterministic (no dates; a commit id only when --source-sha is given),
so an unchanged tree gives byte-identical Markdown. The PDF is rendered by tools/repo_map/repo_map.py's
`write_pdf` and rebuilt only when the Markdown changes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Union, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the custodes/ folder, as tools/sat/arrow_lean.py does
from tools.repo_map import repo_map  # noqa: E402  (the REPO_MAP renderer, reused for the PDF)
from tools.audit import conditions_adapter as ca  # noqa: E402  (reader of python/faults/conditions.toml)

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, Any]:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
else:  # pyproject's floor is 3.10, where tomllib does not exist
    def load_toml(path: Path) -> dict[str, Any]:
        raise RuntimeError(f"feature_audit needs Python 3.11+ (tomllib) to read {path}")

OUT_MD, OUT_PDF = "FEATURES_AND_FIXTURES.md", "FEATURES_AND_FIXTURES.pdf"
TITLE = "Custodiet Scientiam: feature and fixture audit"
SCRIPT_REL = "tools/audit/feature_audit.py"
COLLECT_TIMEOUT_S = 600
PROBE_TIMEOUT_S = 300

# The spec probe runs in a separate interpreter with ROOT/python first on the path, so the registry audited is
# the checked folder's own, never this script's checkout. It prints one JSON object.
PROBE = r"""
import json
from custodes_cert import specs
try:
    from custodes_cert import api
except Exception as ex:  # an api that does not import is reported, not fatal
    api = None
    api_error = f"{type(ex).__name__}: {ex}"
else:
    api_error = ""
rows = []
for sid, s in specs.SPECS.items():
    fam = api.family(sid) if api is not None else ""
    rows.append({"spec_id": sid, "field": str(s.field), "module": type(s).__module__, "check": str(s.check),
                 "sound": str(s.sound), "family": str(fam)})
rechecks = {str(k): str(v) for k, v in getattr(api, "PY_RECHECKS", {}).items()} if api is not None else {}
# G5's value corruptions of the example certificates its target names: re-sealed changes of a result, witness or
# input that only a check reading the mathematics can refuse (gates/g5_certs.py). Absent G5: none.
import os, pathlib, sys
g5_rows, g5_error = [], ""
if os.path.isfile(os.path.join("gates", "g5_certs.py")):
    try:
        sys.path.insert(0, os.getcwd())
        import tomllib
        from gates import g5_certs
        with open(os.path.join("targets", "custodes.toml"), "rb") as fh:
            dirs = tomllib.load(fh).get("certs", {}).get("dirs", [])
        for d in dirs:
            for p in sorted(pathlib.Path(d).glob("*.json")):
                cert = json.loads(p.read_text(encoding="utf-8"))
                for name, _ in g5_certs.value_mutations(cert):
                    g5_rows.append({"spec_id": str(cert.get("spec_id", "")), "fault": f"{p.stem}/{name}",
                                    "cert": p.as_posix(), "kind": "value"})
                for name, _ in getattr(g5_certs, "structural_mutations", lambda c: [])(cert):
                    g5_rows.append({"spec_id": "", "fault": f"{p.stem}/{name}", "cert": p.as_posix(),
                                    "kind": "structural"})
    except Exception as ex:
        g5_error = f"{type(ex).__name__}: {ex}"
print(json.dumps({"specs": rows, "py_rechecks": rechecks, "api_error": api_error, "g5": g5_rows,
                  "g5_error": g5_error}))
"""

# ------------------------------------------------------------------------------------------------ gap rules
# One kind per rule, each emitted by exactly one `f.gap(K_..., ...)` call. tests/test_audit_fixtures.py plants
# one instance of every kind in tests/fixtures/audit/fake_repo and disables each call in turn (a copy named
# *_sabotage_tmp): the planted instance must then disappear and the fixture test must fail.
K_LEAN = "spec without a Lean module"
K_RECHECK = "spec without a re-check script"
K_Z3 = "spec without a Z3 decision procedure"
K_RUST_FORM = "spec without a Rust form check"
K_RUST_RECHECK = "spec without a Rust re-check"
K_FAULTS = "spec without planted faults"
K_GATE_DIR = "gate without a fixture folder"
K_GATE_FAIL = "gate without a sabotage case"
K_GATE_PASS = "gate without a must-pass case"
K_TIMEOUT = "step without a timeout"
K_EXIT_GUI = "exit code without a GUI bottom line"
K_API = "API verbs not readable"
K_BASELINE = "re-check script without a baseline count"
K_GENERATOR = "corpus without a generator script"
K_ZERO_TESTS = "test file collecting 0 tests"
K_COLLECT = "test file that could not be collected"
K_CLAIMS = "re-check script not in the claim map"
K_MUT_NONE = "spec checker not under mutation testing"
K_MUT_RATE = "spec checker below the mutation kill rate"
K_MUT_SURV = "spec checker with survivors not listed as equivalent"
K_COND_NONE = "spec without declared conditions"
K_COND_ALONE = "condition without a fault that breaks it alone"
K_COND_UNTAGGED = "planted fault without a condition tag"
K_COND_STALE = "stale or unknown condition tag"
K_LIBRARY = "library family without theorems, planted faults, or a scope rule or a reason for none"
GAP_KINDS = (K_LEAN, K_RECHECK, K_Z3, K_RUST_FORM, K_RUST_RECHECK, K_FAULTS, K_GATE_DIR, K_GATE_FAIL, K_GATE_PASS,
             K_TIMEOUT, K_EXIT_GUI, K_API, K_BASELINE, K_GENERATOR, K_ZERO_TESTS, K_COLLECT, K_CLAIMS, K_MUT_NONE,
             K_MUT_RATE, K_MUT_SURV, K_COND_NONE, K_COND_ALONE, K_COND_UNTAGGED, K_COND_STALE, K_LIBRARY)

# Kill-rate floor for a spec's checker modules: killed / mutants, equivalent mutants NOT counted as killed (so a
# long equivalence list cannot carry a module). Basis: the lowest per-module ratio of the measured distribution in
# tools/audit/mutation_scores.json as first recorded (v0.1.8.2 battery, mutmut 3.10.0, 7 modules:
# custodes_cert.gen 146/151 = 0.967, reduce 141/144 = 0.979, g8_scope 987/996 = 0.991, schema 148/149 = 0.993,
# games 691/693 = 0.997, emit 50/50 and lp 244/244 = 1). No module may fall below the worst one measured then.
KILL_RATE_FLOOR = Fraction(146, 151)
CHECKER_MODULES_REL = "tools/audit/checker_modules.toml"
MUTATION_SCORES_REL = "tools/audit/mutation_scores.json"
EQUIVALENT_REL = "tools/mutmut_equivalent.toml"
CONDITIONS_REL = "python/faults/conditions.toml"
G5_SOURCE = "gates/g5_certs.py"
FAMILY_SCOPE_REL = "gates/g8_family_scope.toml"
SCOPE_RULES_REL = "python/custodes_cert/scope_rules.py"

Cell = str
Block = Union[str, "Table"]


@dataclass
class Table:
    head: list[str]
    rows: list[list[Cell]] = field(default_factory=lambda: [])


@dataclass
class Section:
    title: str
    total: str
    blocks: list[Block] = field(default_factory=lambda: [])


# ------------------------------------------------------------------------------------------------ helpers

def rel(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


def one_line(text: str, limit: int = 200) -> str:
    """Whitespace collapsed to single spaces, long dashes as '-' (house style: no em dashes), cut at `limit`."""
    s = re.sub(r"\s+", " ", text).strip().replace("—", "-").replace("–", "-")
    return s if len(s) <= limit else s[: limit - 3].rstrip() + "..."


def py_doc(path: Path, limit: int = 200) -> str:
    """First paragraph of a Python module docstring, on one line; '' if none."""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    except (OSError, SyntaxError, ValueError):
        return ""
    if not doc:
        return ""
    return one_line(doc.split("\n\n")[0], limit)


def describe(path: Path) -> str:
    """One-line description of any file: the Python docstring, a Markdown heading, or the first leading comment
    (shell, TOML and the like; a shebang is skipped). Names keep their underscores."""
    if path.suffix == ".py":
        return py_doc(path)
    lines = text_of(path).splitlines()[:40]
    if path.suffix == ".md":
        return next((one_line(ln.lstrip("#")) for ln in lines if ln.startswith("#")), "")
    for ln in lines:
        s = ln.strip()
        if s.startswith("#!"):
            continue
        if s.startswith(("#", "//")):
            return one_line(s.lstrip("#/! "))
        if s:
            break
    return ""


def literal(path: Path, name: str) -> Any:
    """The literal value assigned to a top-level `name` in a Python file, or None."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if value is not None and any(isinstance(t, ast.Name) and t.id == name for t in targets):
            try:
                return ast.literal_eval(value)
            except ValueError:
                return None
    return None


def text_of(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def as_list(v: Any) -> list[Any]:
    if isinstance(v, (list, tuple)):
        return list(cast("Iterable[Any]", v))
    return []


def as_dict(v: Any) -> dict[str, Any]:
    if isinstance(v, dict):
        items = cast("Iterable[tuple[Any, Any]]", v.items())
        return {str(k): x for k, x in items}
    return {}


def subdirs(d: Path) -> list[Path]:
    """Case folders of a fixture directory: its subfolders, without helper folders starting with '_'."""
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def expect_of(case: Path) -> tuple[str, str]:
    """(expected verdict, named reason) from a case's `expect` file: first line, then the further lines."""
    e = case / "expect"
    if not e.is_file():
        return "(no expect file)", ""
    lines = [ln.strip() for ln in text_of(e).splitlines() if ln.strip()]
    if not lines:
        return "(empty expect file)", ""
    return lines[0], "; ".join(lines[1:])


def plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


# ------------------------------------------------------------------------------------------------ indexes

@dataclass
class LeanIndex:
    modules: dict[str, Path]                       # module name -> file
    theorems: dict[str, int]                       # module name -> theorem and lemma count
    decls: dict[str, set[str]]                     # short declaration name -> modules defining it


DECL_RE = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|partial|nonrec)\s+)*"
                     r"(theorem|lemma|def|abbrev|structure|inductive|instance|class)\s+([^\s:({\[]+)", re.M)


def strip_lean_comments(src: str) -> str:
    out: list[str] = []
    i, depth, n = 0, 0, len(src)
    while i < n:
        if src.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and src.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            i += 1
        elif src.startswith("--", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def lean_index(root: Path) -> LeanIndex:
    lean = root / "lean"
    files = sorted(p for p in lean.rglob("*.lean") if ".lake" not in p.parts) if lean.is_dir() else []
    idx = LeanIndex({}, {}, {})
    for f in files:
        mod = ".".join(f.relative_to(lean).with_suffix("").parts)
        body = strip_lean_comments(text_of(f))
        idx.modules[mod] = f
        n = 0
        for m in DECL_RE.finditer(body):
            kind, name = m.group(1), m.group(2)
            if kind in ("theorem", "lemma"):
                n += 1
            idx.decls.setdefault(name.split(".")[-1], set()).add(mod)
        idx.theorems[mod] = n
    return idx


def probe_specs(root: Path) -> dict[str, Any]:
    env = dict(os.environ, PYTHONPATH=str(root / "python"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", PROBE], cwd=root, env=env, capture_output=True, text=True,
                       timeout=PROBE_TIMEOUT_S)
    if r.returncode:
        raise SystemExit(f"feature_audit: the spec probe failed in {root}:\n{r.stderr[-3000:]}")
    out: dict[str, Any] = json.loads(r.stdout.strip().splitlines()[-1])
    return out


class CollectionFailed(RuntimeError):
    """An input the audit counts could not be collected; the audit is not written (rule R011)."""


def collect_tests(root: Path) -> tuple[dict[str, int], list[str]]:
    """Per test file, the number of tests `pytest --collect-only -q` collects; and the collection errors."""
    # Collection must depend on the source tree alone. Some tests parametrize over machine-local state (the G3
    # wrapper regression test lists the units of ~/.cache/custodes/alexandria/ledger), so collection runs with an
    # empty temporary HOME and without the CUSTODES_REGRESS_* overrides; otherwise the committed count differs
    # between a maintainer's machine and CI.
    with tempfile.TemporaryDirectory(prefix="feature_audit_home_") as home:
        env = {k: v for k, v in os.environ.items() if not k.startswith("CUSTODES_REGRESS_")}
        env.update(PYTHONPATH=str(root / "python"), PYTHONDONTWRITEBYTECODE="1", HOME=home)
        r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                            "tests"], cwd=root, env=env, capture_output=True, text=True, timeout=COLLECT_TIMEOUT_S)
    counts: Counter[str] = Counter()
    errors: list[str] = []
    for ln in r.stdout.splitlines():
        if "::" in ln and not ln.startswith(("ERROR", "FAILED")):
            counts[ln.split("::", 1)[0]] += 1
        m = re.match(r"ERROR (tests/\S+)", ln)
        if m and m.group(1) not in errors:
            errors.append(m.group(1))
    files = sorted(p for p in (root / "tests").glob("test_*.py"))
    if files and not counts:
        # Rule R011 (owner, 2026-12-19): a generator that cannot collect an input it counts fails and writes
        # nothing. Collection under an interpreter without pytest reported 0 tests in every file and was committed.
        raise CollectionFailed(
            f"pytest collected 0 tests from {len(files)} test files under {sys.executable} (rc {r.returncode}): "
            f"{(r.stderr or r.stdout).strip().splitlines()[-1:] or ['no output']}; run the generator with the "
            "project interpreter (one with pytest), e.g. ~/.venvs/custodes/bin/python")
    return {rel(root, p): counts.get(rel(root, p), 0) for p in files}, sorted(errors)


# ------------------------------------------------------------------------------------------------ sections

@dataclass(frozen=True)
class Fault:
    """One planted fault of any source, with the id a condition tag names it by (s0_conditions_format.md)."""
    source: str          # path relative to the custodes folder: a manifest, a fixture folder or a script
    fault: str           # the id inside that source
    spec_id: str         # the spec it is planted against ('' when the source names none)
    refused: str         # refused by / expected verdict
    reason: str          # the named reason, one line
    kind: str            # manifest, folder, rust-sabotage, g5, builtin


@dataclass
class Facts:
    """Facts several sections share, gathered once."""
    root: Path
    specs: list[dict[str, str]]
    py_rechecks: dict[str, str]
    api_error: str
    lean: LeanIndex
    z3_ids: set[str]
    z3_prefixes: set[str]
    rust_ids: set[str]
    faults_by_spec: Counter[str]
    rust_recheck_ids: set[str] = field(default_factory=lambda: set[str]())
    faults: list[Fault] = field(default_factory=lambda: [])
    g5_error: str = ""
    gaps: list[tuple[str, str]] = field(default_factory=lambda: [])

    def gap(self, kind: str, what: str) -> None:
        if kind not in GAP_KINDS:
            raise ValueError(f"unregistered gap kind {kind!r}")
        self.gaps.append((kind, what))


SPEC_ID_RE = re.compile(r'"((?:Q|QI|Fin|B)\.[a-z_0-9]+)"')
# A Rust re-check is an entry of the `RECHECKED` table in rust/custodes-check/src (`("Q.x", arm)`, the table
# `ExactRecheck` dispatches on, v0.1.9 step 0b.5); a spec id named anywhere else there (a test, a message) is not
# one.
RECHECKED_RE = re.compile(r"\bRECHECKED\s*:[^=]*=\s*\[(.*?)\n\s*\];", re.S)
RUST_ENTRY_RE = re.compile(r'\(\s*"((?:Q|QI|Fin|B)\.[a-z_0-9]+)"\s*,')


def string_ids(paths: Iterable[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        out |= set(SPEC_ID_RE.findall(text_of(p)))
    return out


def rust_recheck_table(paths: Iterable[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        for block in RECHECKED_RE.findall(re.sub(r"//[^\n]*", "", text_of(p))):
            out |= set(RUST_ENTRY_RE.findall(block))
    return out


def lean_modules_for(f: Facts, spec: Mapping[str, str]) -> tuple[list[str], list[str]]:
    """(soundness theorem names, Lean modules defining them or the checker) of one spec."""
    names: list[str] = []
    mods: set[str] = set()
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*", spec["sound"]):
        if "." not in tok and "_" not in tok:
            continue
        short = tok.split(".")[-1]
        if short in f.lean.decls:
            if tok not in names:
                names.append(tok)
            mods |= f.lean.decls[short]
    check = spec["check"].split()[0] if spec["check"].split() else ""
    if check.split(".")[-1] in f.lean.decls:
        mods |= f.lean.decls[check.split(".")[-1]]
    return names, sorted(mods)


def recheck_scripts(f: Facts, spec: Mapping[str, str]) -> list[str]:
    fam_script = f.py_rechecks.get(spec["family"])
    if fam_script:
        return [fam_script]
    sid = spec["spec_id"]
    hits = [p.name for p in sorted((f.root / "python").glob("check_*.py")) if f'"{sid}"' in text_of(p)]
    return hits


def has_z3(f: Facts, sid: str) -> bool:
    return sid in f.z3_ids or any(sid.startswith(p) for p in f.z3_prefixes)


def corpus_counts(root: Path) -> Counter[str]:
    c: Counter[str] = Counter()
    for p in sorted((root / "python" / "corpus").glob("*/*.json")):
        try:
            sid = json.loads(text_of(p)).get("spec_id")
        except ValueError:
            continue
        if isinstance(sid, str):
            c[sid] += 1
    return c


def sec_specs(f: Facts) -> Section:
    corpus = corpus_counts(f.root)
    t = Table(["spec", "family", "field", "Python module", "Lean module(s)", "soundness theorem", "re-check",
               "Z3", "Rust form", "Rust re-check", "corpus", "planted faults"])
    fams: Counter[str] = Counter()
    for s in f.specs:
        sid = s["spec_id"]
        names, mods = lean_modules_for(f, s)
        rc = recheck_scripts(f, s)
        z3 = has_z3(f, sid)
        rust = sid in f.rust_ids
        rrc = sid in f.rust_recheck_ids
        fams[s["family"]] += 1
        t.rows.append([f"`{sid}`", s["family"] or "-", s["field"], s["module"].rsplit(".", 1)[-1],
                       ", ".join(mods) or "(not found)", ", ".join(names) or f"(not found: {one_line(s['sound'], 60)})",
                       ", ".join(rc) or "none", "yes" if z3 else "no", "yes" if rust else "no", "yes" if rrc else "no",
                       str(corpus.get(sid, 0)), str(f.faults_by_spec.get(sid, 0))])
        if not mods:
            f.gap(K_LEAN, f"`{sid}`: soundness `{one_line(s['sound'], 80)}` not found under lean/")
        if not rc:
            f.gap(K_RECHECK, f"`{sid}` (family {s['family'] or '-'})")
        if not z3:
            f.gap(K_Z3, f"`{sid}` (family {s['family'] or '-'})")
        if not rust:
            f.gap(K_RUST_FORM, f"`{sid}` (family {s['family'] or '-'})")
        if not rrc:
            f.gap(K_RUST_RECHECK, f"`{sid}` (family {s['family'] or '-'}): not in the `RECHECKED` table of "
                  "`rust/custodes-check/src/`")
        if not f.faults_by_spec.get(sid):
            f.gap(K_FAULTS, f"`{sid}` (family {s['family'] or '-'}): no planted fault of section 9 names it")
    fam_t = Table(["family", "specs"], [[k or "-", str(v)] for k, v in sorted(fams.items())])
    blocks: list[Block] = [
        "Family is `custodes_cert.api.family` of the spec id; the re-check is `api.PY_RECHECKS` of the family, "
        "else every `python/check_*.py` naming the spec id. Z3: the spec id (or a prefix of it) is named in "
        "`tools/independent/z3_certs.py`. Rust form: named in `rust/custodes-cert/src/`. Rust re-check: an "
        "entry of the `RECHECKED` table in `rust/custodes-check/src/` (what `custodiet cert recheck` dispatches on). Corpus: "
        "certificates in `python/corpus/*/` with that spec id. Planted faults: faults of section 9 naming the spec "
        "(manifests, G5 value corruptions, re-check scripts' built-in `PLANTED` faults)."]
    if f.api_error:
        blocks.append(f"`custodes_cert.api` did not import ({f.api_error}); families are blank.")
    blocks += [fam_t, t]
    return Section("Families and specs", f"{plural(len(f.specs), 'spec')} in {plural(len(fams), 'family', 'families')}.",
                   blocks)


def library_families(f: Facts) -> Table:
    """The `[[library_family]]` entries: library theorems without a registry spec. Each needs at least one theorem and every
    declared one in its module, planted faults built into its re-check script, and either a scope rule that `RULES` of
    scope_rules.py defines, with a G0 case that must fail for that rule, or a stated reason for having none
    (`no_scope_rule`), but not both."""
    root = f.root
    src = root / FAMILY_SCOPE_REL
    rules = as_dict(literal(root / SCOPE_RULES_REL, "RULES"))
    refused = {why.split(":", 1)[0] for g in gate_rows(root) for c in subdirs(root / "gates" / str(g.get("fixtures", "")))
               for verdict, why in [expect_of(c)] if verdict == "fail"}
    t = Table(["library family", "Lean module", "theorems", "clock theorems", "planted faults", "scope rule"])
    for e in map(as_dict, as_list(load_toml(src).get("library_family")) if src.is_file() else []):
        fid, module, script, rule = (str(e.get(k, "")) for k in ("id", "module", "recheck", "scope_rule"))
        thms, clocks = [str(x) for x in as_list(e.get("theorems"))], [str(x) for x in as_list(e.get("clock_theorems"))]
        mod = ".".join(Path(module).with_suffix("").parts[1:])
        planted = [x.fault for x in f.faults if x.kind == "builtin" and x.source == script]
        missing = [f"theorem `{x}` not found in `{module}`" for x in thms + clocks if mod not in f.lean.decls.get(x, set())]
        if not thms:
            missing.append("no theorem declared")
        if not planted:
            missing.append(f"no planted fault in `{script}`")
        shown = f"`{rule}`"
        if "no_scope_rule" in e:
            reason = e["no_scope_rule"]
            if not isinstance(reason, str) or not any(map(str.isalnum, reason)):
                missing.append("`no_scope_rule` states no reason")
            if "scope_rule" in e:
                missing.append(f"scope rule `{rule}` and a reason for having none")
            else:
                shown = "none (reason stated)"
        elif rule not in rules:
            missing.append(f"scope rule `{rule}` not in `{SCOPE_RULES_REL}`")
        elif rule not in refused:
            missing.append(f"no G0 case refused by `{rule}`")
        t.rows.append([f"`{fid}`", f"`{module}`", ", ".join(f"`{x}`" for x in thms) or "none",
                       ", ".join(f"`{x}`" for x in clocks) or "none", str(len(planted)), shown])
        for w in missing:
            f.gap(K_LIBRARY, f"`{fid}`: {w}")
    return t


def sec_lean(f: Facts) -> Section:
    root = f.root
    by_folder: dict[str, list[str]] = {}
    for mod in sorted(f.lean.modules):
        parts = mod.split(".")
        folder = ".".join(parts[:2]) if parts[0] == "Custodes" and len(parts) > 2 else "(lean/ and lean/Custodes/ files)"
        by_folder.setdefault(folder, []).append(mod)
    t = Table(["folder", "modules", "theorems and lemmas", "modules (theorem count)"])
    for folder, mods in sorted(by_folder.items()):
        pre = folder + "."
        t.rows.append([folder, str(len(mods)), str(sum(f.lean.theorems[m] for m in mods)),
                       ", ".join(f"{m[len(pre):] if m.startswith(pre) else m} ({f.lean.theorems[m]})" for m in mods)])
    lake = root / "lean" / "lakefile.toml"
    lk = load_toml(lake) if lake.is_file() else {}
    ex = Table(["lean_exe", "root"], [[str(as_dict(e).get("name", "")), str(as_dict(e).get("root", ""))]
                                       for e in as_list(lk.get("lean_exe"))])
    libs = ", ".join(str(as_dict(e).get("name", "")) for e in as_list(lk.get("lean_lib")))
    total_thm = sum(f.lean.theorems.values())
    fams = library_families(f)
    return Section("Lean library",
                   f"{plural(len(f.lean.modules), 'module')}, {total_thm} theorems and lemmas, "
                   f"{plural(len(ex.rows), 'lean_exe target')}, "
                   f"{plural(len(fams.rows), 'library family', 'library families')}.",
                   ["Modules under `lean/` (the `.lake` build folder excluded). Theorem counts are `theorem` and "
                    f"`lemma` declarations outside comments. lean_lib: {libs or 'none'}.", t, ex,
                    "### Library families\n\nTheorems with a scope rule and no registry spec, declared in "
                    f"`{FAMILY_SCOPE_REL}` (`[[library_family]]`); the gate FAMSCOPE holds each to its module, its planted "
                    "faults and its rule.", fams])


def gate_rows(root: Path) -> list[dict[str, Any]]:
    gt = root / "gates" / "gates.toml"
    return [as_dict(g) for g in as_list(load_toml(gt).get("gate"))] if gt.is_file() else []


def sec_gates(f: Facts) -> Section:
    root = f.root
    t = Table(["gate", "driver", "what it checks (driver docstring)", "fixtures", "cases", "fail", "pass"])
    total = 0
    gates = gate_rows(root)
    for g in gates:
        gid, script, fx = str(g.get("id", "")), str(g.get("script", "")), str(g.get("fixtures", ""))
        cases = subdirs(root / "gates" / fx)
        verdicts = [expect_of(c)[0] for c in cases]
        nf, np_ = verdicts.count("fail"), verdicts.count("pass")
        total += len(cases)
        t.rows.append([gid, f"`gates/{script}`", py_doc(root / "gates" / script), f"`gates/{fx}`", str(len(cases)),
                       str(nf), str(np_)])
        if not (root / "gates" / fx).is_dir():
            f.gap(K_GATE_DIR, f"{gid}: `gates/{fx}` does not exist")
        if nf == 0:
            f.gap(K_GATE_FAIL, f"{gid}: no case expects `fail`")
        if np_ == 0:
            f.gap(K_GATE_PASS, f"{gid}: no case expects `pass`")
    return Section("Gates", f"{plural(len(gates), 'gate')} in `gates/gates.toml`, {plural(total, 'planted case')}.",
                   ["Every gate G0 supervises, in `gates/gates.toml` order; cases are the subfolders of its fixture "
                    "folder (helper folders starting with `_` excluded), split by the first line of `expect`.", t])


def _func_returns(path: Path, fn: str) -> list[int]:
    try:
        tree = ast.parse(text_of(path))
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            return sorted({int(n.value.value) for n in ast.walk(node)
                           if isinstance(n, ast.Return) and isinstance(n.value, ast.Constant)
                           and isinstance(n.value.value, int)})
    return []


def sec_runner(f: Facts) -> Section:
    root = f.root
    pkg = root / "python" / "custodes_cert"
    st = root / "steps.toml"
    data = load_toml(st) if st.is_file() else {}
    steps = [as_dict(s) for s in as_list(data.get("step"))]
    t = Table(["step", "group", "kind", "tools", "timeout_s", "record-only", "scope", "fixtures"])
    for s in steps:
        sid = str(s.get("id", ""))
        kind = str(s.get("kind", "decide"))
        scope = as_dict(s.get("scope"))
        sc = "; ".join(f"{k}: {', '.join(map(str, as_list(v))) if isinstance(v, list) else v}"
                       for k, v in sorted(scope.items()))
        to = s.get("timeout_s")
        t.rows.append([f"`{sid}`", str(s.get("group", "")), kind, ", ".join(map(str, as_list(s.get("needs")))),
                       str(to) if to is not None else "none", "yes" if kind == "record" else "no", sc or "-",
                       str(s.get("fixtures", "")) or "-"])
        if to is None:
            f.gap(K_TIMEOUT, f"`{sid}`")
    tools = Table(["tool", "pin"], [[k, str(as_dict(v).get("pin", ""))] for k, v in sorted(as_dict(data.get("tool")).items())])

    codes = Table(["source", "code", "meaning"])
    runner_codes = _func_returns(pkg / "runner.py", "_exit_code")
    bottom = as_dict(literal(pkg / "gui.py", "BOTTOM_LINES"))
    for c in sorted(set(runner_codes) | {int(k) for k in bottom}):
        codes.rows.append(["runner (`_exit_code`, GUI bottom line)", str(c), str(bottom.get(str(c), "(no GUI bottom line)"))])
        if c in runner_codes and str(c) not in bottom:
            f.gap(K_EXIT_GUI, f"runner exit code {c} (`runner._exit_code`) has no entry in `gui.BOTTOM_LINES`")
    for src, name in (("api.py", "EXIT"), ("run.py", "EXIT")):
        d = as_dict(literal(pkg / src, name))
        for verdict, c in sorted(d.items(), key=lambda kv: (int(kv[1]), kv[0])):
            codes.rows.append([f"`{src}` {name}", str(c), verdict])

    ns = as_dict(literal(pkg / "sign.py", "NAMESPACES"))
    nst = Table(["kind", "namespace"], [[f"`{k}`", f"`{v}`"] for k, v in ns.items()])

    pre = text_of(pkg / "preflight.py")
    checks = list(dict.fromkeys(re.findall(r'timed\("([a-z0-9-]+)"', pre)))
    reasons = re.findall(r'^([RG]_[A-Z_]+) = "([^"]+)"', pre, re.M)
    pt = Table(["preflight check"], [[f"`{c}`"] for c in checks])
    rt = Table(["reason constant", "named reason"], [[f"`{k}`", v] for k, v in reasons])

    rdoc = py_doc(pkg / "receipt.py")
    fields_m = re.search(r"\{\"schema\": \"custodes\.receipt/1\"(.*?)\}", text_of(pkg / "receipt.py"), re.S)
    rfields = list(dict.fromkeys(re.findall(r'"([a-z_0-9]+)"', fields_m.group(0)))) if fields_m else []
    ledger = pkg / "passledger.py"
    ldoc = py_doc(ledger) if ledger.is_file() else "not present at this commit (no python/custodes_cert/passledger.py)"
    blocks: list[Block] = [
        f"Steps of `steps.toml`, in file order ({plural(len(steps), 'step')}). Kind is `decide` unless the step "
        "declares `kind = \"record\"` (record-only).", t, "### Tools pinned in steps.toml", tools,
        "### Exit codes", codes,
        f"### Receipts\n\n{rdoc} Fields: {', '.join(f'`{x}`' for x in rfields) or '(not found)'}.",
        f"### Signing namespaces (`sign.NAMESPACES`, {len(ns)})", nst,
        f"### Pass ledger\n\n{ldoc}",
        f"### Preflight checks ({len(checks)}, in order of `preflight.py`)", pt,
        f"### Preflight named reasons ({len(reasons)})", rt]
    return Section("Runner", f"{plural(len(steps), 'step')}, {plural(len(codes.rows), 'exit code row')}, "
                   f"{plural(len(ns), 'signing namespace')}, {plural(len(checks), 'preflight check')}.", blocks)


def sec_cli(f: Facts) -> Section:
    root = f.root
    main_rs = text_of(root / "rust" / "custodes-cli" / "src" / "main.rs")
    m = re.search(r"let code = match a\.as_slice\(\) \{(.*?)\n\s*_ =>", main_rs, re.S)
    arms = re.findall(r'^\s*\[((?:"[a-z-]+",? ?)+)', m.group(1), re.M) if m else []
    usage_m = re.search(r'const USAGE: &str = "\\\n(.*?)";', main_rs, re.S)
    usage = usage_m.group(1) if usage_m else ""
    entries: list[str] = []          # one USAGE entry per command: its first line and the indented continuation
    for ln in usage.splitlines():
        if re.match(r"^  \S", ln):
            entries.append(ln.strip())
        elif entries and re.match(r"^\s{4,}\S", ln):
            entries[-1] += " " + ln.strip()
        elif not ln.strip() and entries:
            entries.append("")
    cmds: list[str] = []
    for a in arms:
        words = " ".join(re.findall(r'"([a-z-]+)"', a))
        if words not in cmds:
            cmds.append(words)
    t = Table(["subcommand", "usage (from the USAGE text)"])
    for c in cmds:
        hit = next((e for e in entries if e == c or e.startswith(c + " ")), "")
        t.rows.append([f"`custodiet {c}`", one_line(hit, 240) or "(no usage entry)"])
    at = Table(["api verb", "trust ceiling"])
    api_src = text_of(root / "python" / "custodes_cert" / "api.py")
    cm = re.search(r"^CEILING[^=]*= \{(.*?)^\}", api_src, re.M | re.S)
    # CEILING maps each verb to frozenset({...}) of trust labels; not a literal, so it is read as text
    block = cm.group(1) if cm else ""
    for verb, labels in re.findall(r'"([a-z_]+)": frozenset\(\{([^}]*)\}\)', block):
        at.rows.append([f"`{verb}`", ", ".join(sorted(re.findall(r'"([a-z+]+)"', labels)))])
    read = {r[0].strip("`") for r in at.rows}
    unread = [v for v in dict.fromkeys(re.findall(r'^\s*"([a-z_]+)"\s*:', block, re.M)) if v not in read]
    if not at.rows or unread:
        f.gap(K_API, "`custodes_cert.api.CEILING` " + (f"entries not in the expected form: {', '.join(unread)}"
                                                       if at.rows else "not found or not in the expected form"))
    tabs = re.findall(r'notebook\.add\([^,]+, text="([^"]+)"\)', text_of(root / "python" / "custodes_cert" / "gui.py"))
    gt = Table(["GUI tab"], [[x] for x in tabs])
    return Section("CLI and API", f"{plural(len(cmds), 'subcommand')}, {plural(len(at.rows), 'api verb')}, "
                   f"{plural(len(tabs), 'GUI tab')}.",
                   ["Subcommands are the match arms of `rust/custodes-cli/src/main.rs`; usage lines are its USAGE text. "
                    "API verbs and their trust ceilings are `custodes_cert.api.CEILING`.", t, at, gt])


def baseline(root: Path) -> dict[str, str]:
    p = root / "tests" / "baseline_counts.json"
    try:
        d = as_dict(json.loads(text_of(p))) if p.is_file() else {}
    except ValueError:
        d = {}
    out: dict[str, str] = {}
    for name, v in as_dict(d.get("scripts")).items():
        m = re.search(r"PASS=(\d+)", str(as_dict(v).get("summary", "")))
        out[name] = m.group(1) if m else ""
    return out


def sec_rechecks(f: Facts) -> Section:
    root = f.root
    base = baseline(root)
    t = Table(["script", "baseline PASS", "what it checks"])
    total = 0
    scripts = sorted((root / "python").glob("check_*.py"))
    for p in scripts:
        n = base.get(p.name, "")
        if n:
            total += int(n)
        else:
            f.gap(K_BASELINE, f"`python/{p.name}` is not in tests/baseline_counts.json")
        t.rows.append([f"`python/{p.name}`", n or "(none)", py_doc(p)])
    ind = root / "tools" / "independent"
    it = Table(["independent checker", "what it checks", "fixtures"])
    files = sorted(p for p in ind.rglob("*") if p.is_file() and p.suffix in (".py", ".sh")
                   and "fixtures" not in p.relative_to(ind).parts) if ind.is_dir() else []
    for p in files:
        stem = p.stem.split("_")[0]
        fx = ind / "fixtures" / stem
        nfx = len([x for x in fx.iterdir() if x.is_file()]) if fx.is_dir() else 0
        it.rows.append([f"`{rel(root, p)}`", describe(p), f"`{rel(root, fx)}` ({nfx} files)" if fx.is_dir() else "-"])
    return Section("Independent re-checks",
                   f"{plural(len(scripts), 'python/check_*.py script')} with {total} baseline PASS checks in all; "
                   f"{plural(len(files), 'file')} under tools/independent.",
                   ["Baseline PASS counts are the `summary` of `tests/baseline_counts.json`.", t, it])


def sec_tools(f: Facts) -> Section:
    root = f.root
    tools = root / "tools"
    skip = {"fixtures", "independent", "__pycache__"}
    files = sorted(p for p in tools.rglob("*") if p.is_file() and not (set(p.relative_to(tools).parts[:-1]) & skip)
                   and p.suffix not in (".pyc",)) if tools.is_dir() else []
    t = Table(["file", "purpose (read from the file)"], [[f"`{rel(root, p)}`", describe(p) or "(no description in the file)"]
                                                        for p in files])
    pkg = root / "python" / "custodes_cert"
    mods = sorted(pkg.glob("*.py"))
    mt = Table(["package module", "purpose (docstring)"], [[f"`{p.name}`", py_doc(p) or "(no docstring)"] for p in mods])
    return Section("Tools", f"{plural(len(files), 'file')} under tools/ (independent checkers in section 6), "
                   f"{plural(len(mods), 'module')} in the custodes_cert package.", [t, "### custodes_cert package", mt])


def sec_planted_cases(f: Facts) -> Section:
    root = f.root
    blocks: list[Block] = []
    total = 0
    for g in gate_rows(root):
        gid, fx = str(g.get("id", "")), str(g.get("fixtures", ""))
        cases = subdirs(root / "gates" / fx)
        total += len(cases)
        t = Table(["case", "expected", "named reason (further lines of expect)"])
        for c in cases:
            v, why = expect_of(c)
            t.rows.append([f"`{c.name}`", v, one_line(why, 220) or "-"])
        blocks += [f"### {gid} (`gates/{fx}`, {plural(len(cases), 'case')})", t]
    return Section("G0 planted cases per gate", f"{plural(total, 'case')}.", blocks)


def fault_entries(root: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for p in sorted((root / "python" / "faults").glob("*/faults.toml")) + \
            sorted((root / "tools" / "independent" / "fixtures").glob("*/faults.toml")):
        out.append((rel(root, p), [as_dict(x) for x in as_list(load_toml(p).get("fault"))]))
    return out


def fault_spec(root: Path, src: str, e: Mapping[str, Any]) -> str:
    sid = str(e.get("spec_id", ""))
    if sid or str(e.get("kind", "cert")) != "cert" or "file" not in e:
        return sid
    base = root if e.get("repo_path") else (root / src).parent
    try:
        return str(as_dict(json.loads(text_of(base / str(e["file"])))).get("spec_id", ""))
    except ValueError:
        return ""


def builtin_planted(root: Path) -> list[Fault]:
    """The built-in planted faults of the re-check scripts: a top-level literal `PLANTED` of tuples
    (corpus certificate stem, corruption, named reason) in `python/check_*.py`. The certificate is looked up in the
    corpus folders the script names (`"corpus" / "<folder>"`), else in every corpus folder; its spec id is the
    fault's spec when the stem resolves to exactly one certificate."""
    out: list[Fault] = []
    for p in sorted((root / "python").glob("check_*.py")):
        rows = [as_list(x) for x in as_list(literal(p, "PLANTED"))]
        if not rows:
            continue
        named = re.findall(r'"corpus"\s*/\s*"([A-Za-z0-9_.-]+)"', text_of(p))
        for r in rows:
            if len(r) < 2:
                continue
            stem, how = str(r[0]), str(r[1])
            want = str(r[2]) if len(r) > 2 else ""
            hits = [root / "python" / "corpus" / d / f"{stem}.json" for d in named]
            hits = [h for h in hits if h.is_file()] or sorted((root / "python" / "corpus").glob(f"*/{stem}.json"))
            sid = ""
            if len(hits) == 1:
                try:
                    sid = str(as_dict(json.loads(text_of(hits[0]))).get("spec_id", ""))
                except ValueError:
                    sid = ""
            out.append(Fault(rel(root, p), f"{stem}/{how}", sid, f"`{p.stem}` (built in)", want, "builtin"))
    return out


# The case tables of a Rust sabotage script: CASES (the form check) and RECHECK_CASES (the exact re-checks of
# rust/custodes-check/src/recheck, v0.1.9 step 0b.5). RECHECK_CASES builds file paths with `R + "x.rs"`, so it is
# not a literal; each case's label is the string constant first in its tuple.
RUST_SABOTAGE_TABLES = ("CASES", "RECHECK_CASES")


def rust_sabotage_labels(path: Path) -> list[str]:
    """The labels of every case of a Rust sabotage script, in file order."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return []
    out: list[str] = []
    for node in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if value is None or not isinstance(value, ast.List) or not any(
                isinstance(t, ast.Name) and t.id in RUST_SABOTAGE_TABLES for t in targets):
            continue
        for elt in value.elts:
            if isinstance(elt, ast.Tuple) and elt.elts and isinstance(elt.elts[0], ast.Constant) \
                    and isinstance(elt.elts[0].value, str):
                out.append(elt.elts[0].value)
    return out


def all_faults(root: Path, g5: Sequence[Mapping[str, Any]]) -> list[Fault]:
    """Every planted fault, in the order section 9 lists them."""
    out: list[Fault] = []
    for src, entries in fault_entries(root):
        for e in entries:
            refused = ", ".join(map(str, as_list(e.get("refused_by")))) or str(e.get("expect", ""))
            reason = next((str(v) for k, v in sorted(e.items()) if k.startswith("reason")), "") or str(e.get("why", ""))
            out.append(Fault(src, str(e.get("id", "")), fault_spec(root, src, e), refused, reason, "manifest"))
    for d in sorted(p for p in (root / "tools" / "independent" / "fixtures").glob("*") if p.is_dir()):
        if (d / "faults.toml").is_file():
            continue
        for x in sorted(x for x in d.iterdir() if x.is_file()):
            out.append(Fault(rel(root, d), x.stem, "", "", "", "folder"))
    for p in sorted((root / "tools").glob("rust_*sabotage*.py")):
        for label in rust_sabotage_labels(p):
            out.append(Fault(rel(root, p), label, "", "", "", "rust-sabotage"))
    for g in g5:
        if g.get("kind") == "structural":
            out.append(Fault(G5_SOURCE, str(g.get("fault", "")), "", "ERROR before the kernel (G5)",
                             "structural corruption of " + str(g.get("cert", "")), "g5-structural"))
        else:
            out.append(Fault(G5_SOURCE, str(g.get("fault", "")), str(g.get("spec_id", "")), "kernel REJECT (G5)",
                             "re-sealed value corruption of " + str(g.get("cert", "")), "g5"))
    out += builtin_planted(root)
    return out


def sec_faults(f: Facts) -> Section:
    root = f.root
    blocks: list[Block] = []
    total = 0
    for src, entries in fault_entries(root):
        mine = [x for x in f.faults if x.kind == "manifest" and x.source == src]
        total += len(mine)
        t = Table(["fault", "spec", "refused by / expect", "reason or why"],
                  [[f"`{x.fault}`", x.spec_id or "-", x.refused or "-", one_line(x.reason, 160)] for x in mine])
        blocks += [f"### `{src}` ({plural(len(entries), 'fault')})", t]
    loose = Table(["fixture folder", "files", "names"])
    folders = list(dict.fromkeys(x.source for x in f.faults if x.kind == "folder"))
    for d in folders:
        names = [x.fault for x in f.faults if x.kind == "folder" and x.source == d]
        total += len(names)
        loose.rows.append([f"`{d}`", str(len(names)), ", ".join(names)])
    blocks += ["### Independent-checker fixture folders without a faults.toml (each file is one planted case)", loose]
    rt = Table(["sabotage script", "cases", "labels"])
    for p in sorted((root / "tools").glob("rust_*sabotage*.py")):
        labels = [x.fault for x in f.faults if x.kind == "rust-sabotage" and x.source == rel(root, p)]
        total += len(labels)
        rt.rows.append([f"`{rel(root, p)}`", str(len(labels)), "; ".join(labels) or "(CASES not a literal)"])
    blocks += ["### Rust spec sabotage (each case weakens one condition of the Rust form check or of a Rust re-check)",
               rt]
    g5 = [x for x in f.faults if x.kind == "g5"]
    total += len(g5)
    gt = Table(["fault (example/role:key)", "spec", "refused by"], [[f"`{x.fault}`", x.spec_id or "-", x.refused]
                                                                    for x in g5])
    g5_note = f" The probe could not enumerate them: {f.g5_error}." if f.g5_error else ""
    blocks += [f"### G5 value corruptions (`{G5_SOURCE}`, {plural(len(g5), 'fault')})\n\nEach example certificate "
               "of the G5 target (`targets/custodes.toml` [certs] dirs) with one result, witness or input value "
               "changed and the sha256 re-sealed; G5 requires the kernel to REJECT each (seeded generated "
               "certificates are not counted)." + g5_note, gt]
    g5s = [x for x in f.faults if x.kind == "g5-structural"]
    total += len(g5s)
    blocks += [f"### G5 structural corruptions (`{G5_SOURCE}`, {plural(len(g5s), 'fault')})\n\nStale sha256, schema "
               "version, unknown or relabelled spec id, non-canonical rational, float, dropped row: each must be "
               "refused before the kernel (ERROR). They break no spec condition (a condition tag marks them out of "
               "scope): " + (", ".join(f"`{x.fault}`" for x in g5s) or "none") + "."]
    bi = [x for x in f.faults if x.kind == "builtin"]
    total += len(bi)
    bt = Table(["script", "fault (certificate/corruption)", "spec", "named reason"],
               [[f"`{x.source}`", f"`{x.fault}`", x.spec_id or "-", x.reason or "-"] for x in bi])
    blocks += [f"### Re-check scripts' built-in faults (`PLANTED` of `python/check_*.py`, {plural(len(bi), 'fault')})",
               bt]
    fam: Counter[str] = Counter()
    fam_of = {s["spec_id"]: s["family"] for s in f.specs}
    for sid, n in f.faults_by_spec.items():
        fam[fam_of.get(sid, "(spec id not in the registry: an out-of-scope fault)")] += n
    blocks.insert(0, "Planted faults are the entries of every `faults.toml`, the files of the independent-checker "
                  "fixture folders without one, the cases of `tools/rust_*sabotage*.py`, G5's value and structural "
                  "corruptions of the example certificates, and the `PLANTED` faults built into `python/check_*.py`. The "
                  "self-test's corrupted copies are not counted here (G0 cases are section 8).")
    blocks.insert(1, Table(["family", "faults naming a spec of it"], [[k or "-", str(v)] for k, v in sorted(fam.items())]))
    return Section("Planted faults per family", f"{plural(total, 'planted fault')}.", blocks)


# ------------------------------------------------------------------------------------------------ adequacy

def spec_modules(root: Path) -> list[str]:
    """The custodes_cert modules that define spec classes (`class X(TypedSpec[...])`)."""
    return [f"custodes_cert.{p.stem}" for p in sorted((root / "python" / "custodes_cert").glob("*.py"))
            if re.search(r"^class \w+\(TypedSpec\[", text_of(p), re.M)]


def mutation_facts(root: Path) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, dict[str, Any]], set[str],
                                        str]:
    """(family -> checker modules, spec id -> checker modules (overrides), module -> measured scores, equivalent
    mutant ids, source label of the scores)."""
    cm = root / CHECKER_MODULES_REL
    data = load_toml(cm) if cm.is_file() else {}
    fam = {k: [str(x) for x in as_list(v)] for k, v in as_dict(data.get("family")).items()}
    spec = {k: [str(x) for x in as_list(v)] for k, v in as_dict(data.get("spec")).items()}
    ms = root / MUTATION_SCORES_REL
    try:
        scores = as_dict(json.loads(text_of(ms))) if ms.is_file() else {}
    except ValueError:
        scores = {}
    mods = {k: as_dict(v) for k, v in as_dict(scores.get("modules")).items()}
    eq = root / EQUIVALENT_REL
    equiv = {str(as_dict(m).get("id", "")) for m in as_list(load_toml(eq).get("mutant"))} if eq.is_file() \
        else set[str]()
    return fam, spec, mods, equiv, str(scores.get("source", ""))


def sec_mutation(f: Facts) -> Section:
    root = f.root
    fam_mods, spec_mods, measured, equiv, source = mutation_facts(root)
    mt = Table(["module", "file", "mutants", "killed", "equivalent", "survived", "kill rate", "source now"])
    for m, d in sorted(measured.items()):
        n, k = int(d.get("mutants", 0)), int(d.get("killed", 0))
        p = root / str(d.get("file", ""))
        now = "unchanged" if p.is_file() and str(d.get("sha256", "")) == sha256_of(p) else \
            ("changed since measured" if p.is_file() else "file not found")
        mt.rows.append([f"`{m}`", f"`{d.get('file', '')}`", str(n), str(k), str(d.get("equivalent", 0)),
                        str(d.get("survived", 0)), f"{k}/{n}" if n else "-", now])
    st = Table(["spec", "family", "checker modules", "mutants", "killed", "kill rate", "survivors not equivalent"])
    measured_specs = 0
    not_measured: list[str] = []
    for s in f.specs:
        sid = s["spec_id"]
        mods = spec_mods.get(sid) or fam_mods.get(s["family"], [])
        missing = [m for m in mods if m not in measured]
        if not mods or missing:
            st.rows.append([f"`{sid}`", s["family"] or "-", ", ".join(f"`{m}`" for m in mods) or "(none declared)",
                            "-", "-", "-", "-"])
            not_measured.append(f"`{sid}`: " + (f"no mutation result for {', '.join(f'`{m}`' for m in missing)}"
                                                if mods else f"no checker module declared in `{CHECKER_MODULES_REL}`"))
            continue
        measured_specs += 1
        n = sum(int(measured[m].get("mutants", 0)) for m in mods)
        k = sum(int(measured[m].get("killed", 0)) for m in mods)
        surv = sorted(str(x) for m in mods for x in as_list(measured[m].get("survivors")) if str(x) not in equiv)
        st.rows.append([f"`{sid}`", s["family"] or "-", ", ".join(f"`{m}`" for m in mods), str(n), str(k),
                        f"{k}/{n}" if n else "-", ", ".join(f"`{x}`" for x in surv) or "none"])
        if not n or Fraction(k, n) < KILL_RATE_FLOOR:
            f.gap(K_MUT_RATE, f"`{sid}`: {k}/{n} killed, below the floor {KILL_RATE_FLOOR.numerator}/"
                  f"{KILL_RATE_FLOOR.denominator}")
        if surv:
            f.gap(K_MUT_SURV, f"`{sid}`: {', '.join(f'`{x}`' for x in surv)}")
    # The stated limit: spec modules (rendering and decoding of a family's certificates) that no mutation run mutates.
    # A declared one is named as a limit, never counted as measured; an undeclared one is a gap.
    cm = root / CHECKER_MODULES_REL
    limit = as_dict((load_toml(cm) if cm.is_file() else {}).get("limit"))
    declared = {str(m) for m in as_list(limit.get("modules"))}
    unmutated = [m for m in spec_modules(root) if m not in measured]
    limited = [m for m in unmutated if m in declared]
    not_measured += [f"`{m}`: defines specs, has no mutation result and is not in `[limit]` of `{CHECKER_MODULES_REL}`"
                     for m in unmutated if m not in declared]
    for item in not_measured:
        f.gap(K_MUT_NONE, item)
    limit_text = (f"Stated limit, not closed: {plural(len(limited), 'family spec module')} not mutated by any run: "
                  f"{', '.join(f'`{m}`' for m in limited) or 'none'}. {one_line(str(limit.get('reason', '')), 600)}")
    return Section("Mutation score per spec checker",
                   f"{plural(len(measured), 'measured module')}, {measured_specs} of {plural(len(f.specs), 'spec')} "
                   f"with every checker module measured; {plural(len(limited), 'family spec module')} not mutated "
                   "(stated limit).",
                   [f"Checker modules per family (or per spec) are declared in `{CHECKER_MODULES_REL}`; scores are the "
                    f"recorded mutmut result in `{MUTATION_SCORES_REL}` (source: {source or 'none recorded'}; "
                    "rewrite it with `tools/audit/mutation_snapshot.py`). Kill rate is killed / mutants with "
                    "equivalent mutants not counted as killed; the floor is "
                    f"{KILL_RATE_FLOOR.numerator}/{KILL_RATE_FLOOR.denominator}, the lowest per-module rate of the "
                    "first recorded distribution. A survivor counts unless `tools/mutmut_equivalent.toml` lists it.",
                    limit_text, mt, st])


def sha256_of(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sec_conditions(f: Facts) -> Section:
    root = f.root
    decl, tags, problems = ca.load(root / CONDITIONS_REL)
    registry = {s["spec_id"] for s in f.specs}
    defined = {(x.source, x.fault) for x in f.faults}
    # tagging applies to faults planted against a registry spec, and to every Rust sabotage case (it weakens a
    # spec's form check); fixture files of other tools and out-of-registry faults have no spec to tag against
    taggable = [x for x in f.faults if x.spec_id in registry or x.kind == "rust-sabotage"]
    tagged = {(t.source, t.fault) for t in tags}
    ct = Table(["spec", "condition", "kind", "implied by", "faults breaking it alone", "faults breaking it with others"])
    implied = 0
    for s in f.specs:
        sid = s["spec_id"]
        if sid not in decl:
            f.gap(K_COND_NONE, f"`{sid}`: no `[[spec]]` entry in `{CONDITIONS_REL}`")
            continue
        for c in decl[sid]:
            alone = [t.fault for t in tags if t.spec_id == sid and t.alone and t.breaks == (c.name,)]
            joint = [t.fault for t in tags if t.spec_id == sid and c.name in t.breaks and not
                     (t.alone and t.breaks == (c.name,))]
            ct.rows.append([f"`{sid}`", f"`{c.name}`", c.kind, ", ".join(f"`{x}`" for x in c.implied_by) or "-",
                            str(len(alone)), str(len(joint))])
            if c.implied_by:        # a consequence of other conditions: no fault can break it alone
                implied += 1
            elif not alone:
                f.gap(K_COND_ALONE, f"`{sid}`: `{c.name}`")
    for x in taggable:
        if (x.source, x.fault) not in tagged:
            f.gap(K_COND_UNTAGGED, f"`{x.source}` `{x.fault}`" + (f" ({x.spec_id})" if x.spec_id else ""))
    stale = list(problems)
    for t in tags:
        if (t.source, t.fault) not in defined:
            stale.append(f"`{t.source}` `{t.fault}`: no source defines this fault")
        if t.out_of_scope:
            continue
        if t.spec_id not in decl:
            stale.append(f"`{t.source}` `{t.fault}`: spec `{t.spec_id}` has no `[[spec]]` entry")
        else:
            names = {c.name for c in decl[t.spec_id]}
            stale += [f"`{t.source}` `{t.fault}`: `{t.spec_id}` declares no condition `{b}`" for b in t.breaks
                      if b not in names]
    for sid in sorted(set(decl) - registry):
        stale.append(f"`[[spec]]` `{sid}` is not a registry spec")
    for w in stale:
        f.gap(K_COND_STALE, w)
    nc = sum(len(v) for v in decl.values())
    oos = sum(1 for t in tags if t.out_of_scope)
    return Section("Conditions and fault tags",
                   f"{plural(nc, 'condition')} declared for {plural(len(decl), 'spec')} ({implied} implied by "
                   f"others), {plural(len(tags), 'tag')} ({oos} out of scope) on {len(taggable)} taggable faults.",
                   [f"Read from `{CONDITIONS_REL}` (format: v0.1.9 step 0, `s0_conditions_format.md`). A condition is "
                    "covered when some tag of its spec breaks it alone (`breaks` is that one condition, `alone` not "
                    "false); a condition with `implied_by` follows from other conditions of its spec and is exempt. "
                    "Taggable faults: those of section 9 planted against a registry spec, and every Rust sabotage "
                    "case; a tag with `out_of_scope` (a reason, no conditions) marks a fault that breaks no spec "
                    "condition.", ct])


def sec_corpora(f: Facts) -> Section:
    root = f.root
    t = Table(["corpus", "certificates", "sidecars", "specs (count)", "generator"])
    total = 0
    gens = sorted((root / "python").glob("gen_*.py"))
    for d in sorted(p for p in (root / "python" / "corpus").glob("*") if p.is_dir()):
        certs = sorted(d.glob("*.json"))
        metas = sorted(d.glob("*.meta.toml"))
        total += len(certs)
        c: Counter[str] = Counter()
        for p in certs:
            try:
                c[str(as_dict(json.loads(text_of(p))).get("spec_id", "?"))] += 1
            except ValueError:
                c["(unreadable)"] += 1
        gen = [g.name for g in gens if g.name == f"gen_{d.name}_corpus.py"] or \
              [g.name for g in gens if f'"{d.name}"' in text_of(g) and "corpus" in text_of(g)]
        t.rows.append([f"`python/corpus/{d.name}`", str(len(certs)), str(len(metas)),
                       ", ".join(f"{k} ({v})" for k, v in sorted(c.items())), ", ".join(f"`python/{g}`" for g in gen) or "none"])
        if not gen:
            f.gap(K_GENERATOR, f"`python/corpus/{d.name}`")
    other = Table(["bundled set", "certificates"])
    for d in (root / "python" / "examples", root / "python" / "custodes_cert" / "selftest_certs"):
        n = len(list(d.glob("*.json"))) if d.is_dir() else 0
        other.rows.append([f"`{rel(root, d)}`", str(n)])
    return Section("Corpora", f"{plural(total, 'corpus certificate')} in {plural(len(t.rows), 'corpus folder')}.",
                   [t, "### Bundled known-correct certificates", other])


def sec_attacks(f: Facts) -> Section:
    root = f.root
    t = Table(["id", "attack", "refused by", "on case", "expected reason"])
    for d in subdirs(root / "gates" / "fixtures" / "attacks"):
        c = d / "case.toml"
        data = load_toml(c) if c.is_file() else {}
        chk = as_dict(data.get("check"))
        t.rows.append([str(data.get("id", d.name)), one_line(str(data.get("title", "")), 140),
                       f"`{chk.get('script', '')}`", f"`{chk.get('case', '')}`", f"`{data.get('reason', '')}`"])
    return Section("Attack catalogue", f"{plural(len(t.rows), 'entry', 'entries')} in `gates/fixtures/attacks/`.",
                   ["Read from each entry's `case.toml`; `docs/ATTACKS.md` is generated from the same entries.", t])


def sec_tests(f: Facts) -> Section:
    counts, errors = collect_tests(f.root)
    # Three states (rule R011): collected n (n may be 0), or unknown when collection of that file failed. A failed
    # observation is never reported as zero, never counted in the total, and never reported as a 0-test gap.
    failed = set(errors)
    t = Table(["test file", "tests collected"],
              [[f"`{k}`", "unknown (collection error)" if k in failed else str(v)] for k, v in counts.items()])
    for k, v in counts.items():
        if k in failed:
            f.gap(K_COLLECT, f"`{k}`")
        elif v == 0:
            f.gap(K_ZERO_TESTS, f"`{k}`")
    blocks: list[Block] = ["Counted by `pytest --collect-only -q tests` (collection only; nothing is run).", t]
    if errors:
        blocks.append("Collection errors: " + ", ".join(f"`{e}`" for e in errors) + ".")
    known = {k: v for k, v in counts.items() if k not in failed}
    total = f"{plural(sum(known.values()), 'test')} in {plural(len(known), 'file')}"
    if failed:
        total += f"; {plural(len(failed), 'file')} could not be collected (count unknown)"
    return Section("Test suite", total + ".", blocks)


def sec_claims(f: Facts) -> Section:
    root = f.root
    p = root / "docs" / "explainer" / "claims.toml"
    data = load_toml(p) if p.is_file() else {}
    ct = Table(["count claim", "scripts"])
    assigned: set[str] = set()
    for e in map(as_dict, as_list(data.get("count"))):
        ss = [str(x) for x in as_list(e.get("scripts"))]
        assigned |= set(ss)
        ct.rows.append([f"`{e.get('id', '')}`", ", ".join(ss)])
    tt = Table(["total claim", "parts"], [[f"`{as_dict(e).get('id', '')}`", ", ".join(map(str, as_list(as_dict(e).get('parts'))))]
                                          for e in as_list(data.get("total"))])
    nit = as_dict(data.get("not_in_total"))
    nt = Table(["not in any total", "why"], [[f"`{k}`", str(v)] for k, v in nit.items()])
    muts = [as_dict(m) for m in as_list(data.get("mutant"))]
    layers = Counter(str(m.get("layer", "")) for m in muts)
    mt = Table(["mutant layer", "mutants"], [[k, str(v)] for k, v in sorted(layers.items())])
    for s in sorted((root / "python").glob("check_*.py")):
        if s.stem not in assigned and s.stem not in nit:
            f.gap(K_CLAIMS, f"`python/{s.name}`: in no `count` of claims.toml and not in `not_in_total`")
    return Section("Self-test pool and claim map",
                   f"{plural(len(ct.rows), 'count claim')}, {plural(len(tt.rows), 'total claim')}, "
                   f"{plural(len(muts), 'mutant')}, {len(nit)} scripts not in any total.",
                   ["Read from the working copy of `docs/explainer/claims.toml` (the manifest of "
                    "`tools/selftest_advanced.py`).", ct, tt, nt, mt])


def sec_gaps(f: Facts) -> Section:
    order = {k: i for i, k in enumerate(dict.fromkeys(k for k, _ in f.gaps))}
    t = Table(["kind", "item"], [[k, w] for k, w in sorted(f.gaps, key=lambda g: order[g[0]])])
    kinds = Counter(k for k, _ in f.gaps)
    summary = Table(["gap kind", "count"], [[k, str(v)] for k, v in sorted(kinds.items())])
    return Section("Gaps found while auditing", f"{plural(len(f.gaps), 'gap')} of {plural(len(kinds), 'kind')}.",
                   ["Found by the generator while reading the sections above; listed, not fixed (each is an "
                    "integration request).", summary, t])


# ------------------------------------------------------------------------------------------------ rendering

def md_cell(s: str) -> str:
    return s.replace("\n", " ").replace("|", "\\|")


def render_md(sections: Sequence[Section]) -> str:
    out = [f"# {TITLE}", "",
           f"*Generated by `{SCRIPT_REL}`; do not edit by hand. Every count and description is read from the "
           "repository at generation time; descriptions are one line from each source. Regenerate with "
           f"`python {SCRIPT_REL}`; `--check` fails when this file differs from a fresh generation "
           "(tests/test_feature_audit.py).*", "",
           "Features: sections 1 to 7. Fixtures: sections 8 to 13. Adequacy: sections 14 and 15. Gaps: section 16.",
           ""]
    for i, s in enumerate(sections, 1):
        out.append(f"- {i}. {s.title}: {s.total}")
    out.append("")
    for i, s in enumerate(sections, 1):
        out += [f"## {i}. {s.title}", "", f"**Total:** {s.total}", ""]
        for b in s.blocks:
            if isinstance(b, Table):
                out.append("| " + " | ".join(md_cell(h) for h in b.head) + " |")
                out.append("|" + "|".join(" --- " for _ in b.head) + "|")
                for r in b.rows:
                    out.append("| " + " | ".join(md_cell(c) for c in r) + " |")
                if not b.rows:
                    out.append("| " + " | ".join("(none)" if j == 0 else "" for j in range(len(b.head))) + " |")
            else:
                out.append(b)
            out.append("")
    return "\n".join(out)


def pdf_rows(sections: Sequence[Section]) -> list[repo_map.Row]:
    rows: list[repo_map.Row] = []
    plain = re.compile(r"[`*]")
    for i, s in enumerate(sections, 1):
        rows.append(("dir", 0, f"{i}. {s.title}", s.total))
        for b in s.blocks:
            if isinstance(b, Table):
                for r in b.rows:
                    rest = "; ".join(f"{h}: {plain.sub('', c)}" for h, c in zip(b.head[1:], r[1:]) if c)
                    rows.append(("file", 1, plain.sub("", r[0]), rest))
            elif b.startswith("### "):
                head, _, body = b[4:].partition("\n\n")
                rows.append(("dir", 1, plain.sub("", head), plain.sub("", body)))
            else:
                rows.append(("more", 1, plain.sub("", b), ""))
    return rows


def build(root: Path) -> tuple[list[Section], str]:
    probe = probe_specs(root)
    specs = [{str(k): str(v) for k, v in as_dict(s).items()} for s in as_list(probe.get("specs"))]
    z3_text = text_of(root / "tools" / "independent" / "z3_certs.py")
    z3_lits = set(re.findall(r'"((?:Q|QI|Fin|B)\.[a-z_0-9]*)"', z3_text))
    facts = Facts(root=root, specs=specs, py_rechecks={str(k): str(v) for k, v in as_dict(probe.get("py_rechecks")).items()},
                  api_error=str(probe.get("api_error", "")), lean=lean_index(root),
                  z3_ids={x for x in z3_lits if not x.endswith("_")}, z3_prefixes={x for x in z3_lits if x.endswith("_")},
                  rust_ids=string_ids(sorted((root / "rust" / "custodes-cert" / "src").glob("*.rs"))),
                  faults_by_spec=Counter(),
                  rust_recheck_ids=rust_recheck_table(sorted((root / "rust" / "custodes-check" / "src").rglob("*.rs"))),
                  g5_error=str(probe.get("g5_error", "")))
    facts.faults = all_faults(root, [as_dict(g) for g in as_list(probe.get("g5"))])
    for x in facts.faults:
        if x.spec_id and x.kind in ("manifest", "g5", "builtin"):   # certificate faults (not check sabotage)
            facts.faults_by_spec[x.spec_id] += 1
    sections = [sec_specs(facts), sec_lean(facts), sec_gates(facts), sec_runner(facts), sec_cli(facts),
                sec_rechecks(facts), sec_tools(facts), sec_planted_cases(facts), sec_faults(facts), sec_corpora(facts),
                sec_attacks(facts), sec_tests(facts), sec_claims(facts), sec_mutation(facts), sec_conditions(facts)]
    sections.append(sec_gaps(facts))
    return sections, render_md(sections)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent.parent))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--source-sha", type=repo_map.sha_arg,
                    help="state this commit id in the output (CI); without it the output has no commit id")
    a = ap.parse_args(argv)
    source_sha: str | None = a.source_sha
    root = Path(str(a.root)).resolve()
    md_path = Path(str(a.out)).resolve() if a.out else root / OUT_MD
    pdf_path = md_path.with_suffix(".pdf")
    sections, md = build(root)
    if source_sha:
        md = repo_map.stamp_md(md, source_sha)
    old = md_path.read_text(encoding="utf-8") if md_path.is_file() else None
    if a.check:
        if old != md:
            print(f"feature_audit: {md_path} is stale; run {SCRIPT_REL}", file=sys.stderr)
            return 1
        print(f"feature_audit: {md_path.name} is current")
        return 0
    changed = old != md
    if changed:
        with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(md)
    if not a.no_pdf and (changed or not pdf_path.exists()):
        note = f"Generated by {SCRIPT_REL}; do not edit by hand. {len(sections)} sections." \
            + (f" Source commit {source_sha}." if source_sha else "")
        repo_map.write_pdf(pdf_rows(sections), TITLE, "fs", 0, str(pdf_path), note=note)
    print(f"feature_audit: {'updated' if changed else 'unchanged'} {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
