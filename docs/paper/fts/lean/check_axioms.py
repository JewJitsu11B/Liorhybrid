"""Axiom check for every Lean identifier cited in the two "Field Theoretic Self-Attention" editions.

1. Extract the cited identifiers from both PDFs (pdftotext, raw and -layout): every token inside a
   "[Lean ...]" block, and every token containing "_" anywhere in the text, that is the short name of a
   declaration in canonicalization/lean/CalChecks (declarations read from the .lean sources, independently
   of Lean).  Both editions must cite the same set.
2. Match each cited short name to exactly one "#print axioms" line of Axioms.lean, and each line back to a
   cited name (the one extra line is the PartialOrder instance on Event, cited as "Event (its PartialOrder)").
3. Run Axioms.lean with `lake env lean`; each printed name must be reported exactly once, with axioms
   contained in {propext, Classical.choice, Quot.sound}, and with no error.
4. Negative controls: an unknown name appended to the real Lean file is reported as an error; a synthetic
   sorryAx dependency, a duplicated report, a missing report and a dropped #print line are all rejected.

Prints PASS/FAIL per check and a final line "PASS n / FAIL m"; exits 1 on any FAIL.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
LEAN_DIR = os.path.join(REPO, "canonicalization", "lean")
LIB_DIR = os.path.join(LEAN_DIR, "CalChecks")
AXIOMS_LEAN = os.path.join(HERE, "Axioms.lean")
PDF_DIR = os.path.join(REPO, "docs", "paper", "fts", "pdf")
EDITIONS: dict[str, str] = {
    "Matrix": "FieldTheoretic_SelfAttention_Born_Lorentz_Killing_Matrix_5.pdf",
    "Category": "FieldTheoretic_SelfAttention_Born_Lorentz_Killing_Category_3.pdf",
}
ALLOWED: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
# Mathematical symbols that pdftotext's column interleaving puts inside a "[Lean ...]" block; they are
# also names of library declarations (e.g. CalChecks.Category.H3) but the papers use them as symbols.
NOT_CITATIONS: frozenset[str] = frozenset({"H3", "S", "c"})
EXTRA_PRINTS: frozenset[str] = frozenset({"CalChecks.Category.instPartialOrderEvent"})
UNKNOWN = "CalChecks.NoSuchDeclaration_negative_control"
EXPECTED_CHECKS: int = 11   # checks before the count check, the self-test included

TOKEN = re.compile(r"[A-Za-z_][\w'.]*")
DECL = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|nonrec)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|instance|inductive|class)\s+([^\s:({\[]+)",
    re.M,
)
REPORT = re.compile(r"'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", re.S)
ERROR = re.compile(r"(?m)^\S*:\d+:\d+: error|^error:")


@dataclass
class Tally:
    passed: int = 0
    failed: int = 0
    notes: list[str] = field(default_factory=list)

    def check(self, ok: bool, label: str) -> None:
        print(self.record(ok, label))

    def record(self, ok: bool, label: str) -> str:
        """Count one claim; return its PASS/FAIL line."""
        if ok:
            self.passed += 1
            return f"PASS {label}"
        self.failed += 1
        return f"FAIL {label}"


def exit_code(failed: int) -> int:
    return 1 if failed else 0


def tally_selftest() -> bool:
    """The bookkeeping on a scratch Tally: two passes, two fails, the lines, the exit codes."""
    s = Tally()
    lines = [s.record(c, lab) for c, lab in ((True, "a"), (False, "b"), (True, "c"), (False, "d"))]
    return ([s.passed, s.failed, lines, [exit_code(0), exit_code(1), exit_code(3)]]
            == [2, 2, ["PASS a", "FAIL b", "PASS c", "FAIL d"], [0, 1, 1]])


def library_short_names() -> set[str]:
    names: set[str] = set()
    for root, _dirs, files in os.walk(LIB_DIR):
        for f in files:
            if f.endswith(".lean"):
                with open(os.path.join(root, f), encoding="utf-8") as fh:
                    names.update(m.split(".")[-1] for m in DECL.findall(fh.read()))
    return names


def pdf_text(pdf: str, layout: bool) -> str:
    args = ["pdftotext"] + (["-layout"] if layout else []) + [pdf, "-"]
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def cited_in(text: str, lib: set[str]) -> set[str]:
    out: set[str] = set()
    for w in (t.rstrip(".") for t in TOKEN.findall(text)):
        if "_" in w and w in lib:
            out.add(w)
    for block in re.findall(r"\[Lean\b(.*?)\]", text, flags=re.S):
        for w in (t.rstrip(".") for t in TOKEN.findall(block.split("sympy")[0])):
            if w in lib:
                out.add(w)
    return out - NOT_CITATIONS


def printed_names(lean_source: str) -> list[str]:
    return re.findall(r"(?m)^#print axioms (\S+)\s*$", lean_source)


def run_lean(path: str) -> tuple[int, str]:
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.elan/bin") + os.pathsep + env.get("PATH", "")
    p = subprocess.run(["lake", "env", "lean", path], cwd=LEAN_DIR, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def parse_reports(output: str) -> dict[str, list[frozenset[str]]]:
    rep: dict[str, list[frozenset[str]]] = {}
    for name, axs in REPORT.findall(output):
        s = frozenset(a.strip() for a in axs.replace("\n", " ").split(",") if a.strip())
        rep.setdefault(name, []).append(s)
    return rep


def audit(expected: list[str], rc: int, output: str) -> tuple[bool, list[str]]:
    """True iff rc == 0, no error, and every expected name is reported exactly once and clean."""
    problems: list[str] = []
    if rc != 0:
        problems.append(f"lean exit code {rc}")
    if ERROR.search(output):
        problems.append("error in lean output")
    rep = parse_reports(output)
    for n in expected:
        got = rep.get(n, [])
        if len(got) != 1:
            problems.append(f"{n}: reported {len(got)} times")
        elif not got[0] <= ALLOWED:
            problems.append(f"{n}: axioms {sorted(got[0])}")
    for n in rep:
        if n not in expected:
            problems.append(f"{n}: unexpected report")
    return not problems, problems


def coverage(cited: set[str], printed: list[str]) -> tuple[bool, list[str]]:
    """Every cited short name matches exactly one printed name; every printed name is cited or an extra."""
    problems: list[str] = []
    for s in sorted(cited):
        hits = [p for p in printed if p.split(".")[-1] == s]
        if len(hits) != 1:
            problems.append(f"{s}: {len(hits)} #print lines")
    for p in printed:
        if p.split(".")[-1] not in cited and p not in EXTRA_PRINTS:
            problems.append(f"{p}: printed but not cited")
    if len(set(printed)) != len(printed):
        problems.append("duplicate #print lines")
    return not problems, problems


def main() -> None:
    t = Tally()
    lib = library_short_names()
    sets: dict[str, set[str]] = {}
    for ed, fname in EDITIONS.items():
        pdf = os.path.join(PDF_DIR, fname)
        sets[ed] = cited_in(pdf_text(pdf, False), lib) | cited_in(pdf_text(pdf, True), lib)
        print(f"{ed}: {len(sets[ed])} cited Lean identifiers")
    t.check(sets["Matrix"] == sets["Category"], "both editions cite the same identifiers")
    cited = sets["Matrix"] | sets["Category"]

    with open(AXIOMS_LEAN, encoding="utf-8") as fh:
        src = fh.read()
    printed = printed_names(src)
    ok, probs = coverage(cited, printed)
    t.check(ok, f"Axioms.lean covers all {len(cited)} cited names exactly once ({len(printed)} #print lines)")
    for p in probs:
        print("   ", p)

    rc, out = run_lean(AXIOMS_LEAN)
    ok, probs = audit(printed, rc, out)
    rep = parse_reports(out)
    t.check(ok, f"{len(rep)} names printed, all axioms within {{propext, Classical.choice, Quot.sound}}")
    for p in probs:
        print("   ", p)

    # negative control 1 (real Lean run): an unknown name must surface as an error
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "AxiomsNegative.lean")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(src + f"#print axioms {UNKNOWN}\n")
        rc2, out2 = run_lean(bad)
    ok2, probs2 = audit(printed + [UNKNOWN], rc2, out2)
    t.check(not ok2, "negative control: unknown name is detected [1/3]")
    t.check([p for p in probs2 if UNKNOWN in p] == [f"{UNKNOWN}: reported 0 times"], "negative control: the unknown name has no report [2/3]")
    t.check(rc2 != 0, "negative control: Lean exits with an error on the unknown name [3/3]")
    # negative controls 2-4 (synthetic output): sorryAx, duplicate report, missing report
    first = printed[0]
    dirty = out.replace(f"'{first}' depends on axioms: [", f"'{first}' depends on axioms: [sorryAx, ", 1)
    t.check(audit(printed, 0, dirty) == (False, [f"{first}: axioms {sorted(rep[first][0] | {'sorryAx'})}"]),
            "negative control: a sorryAx dependency is rejected (exactly that problem)")
    dup = out + f"\n'{first}' depends on axioms: [propext]\n"
    t.check(audit(printed, 0, dup) == (False, [f"{first}: reported 2 times"]), "negative control: a duplicated report is rejected (exactly that problem)")
    t.check(audit(printed + ["CalChecks.Missing"], 0, out) == (False, ["CalChecks.Missing: reported 0 times"]),
            "negative control: a missing report is rejected (exactly that problem)")
    # negative control 5: dropping a #print line breaks coverage
    t.check(coverage(cited, printed[1:]) == (False, [f"{printed[0].split('.')[-1]}: 0 #print lines"]),
            "negative control: a dropped #print line is detected (exactly that problem)")

    t.check(tally_selftest(), "harness self-test (counting, PASS/FAIL lines, exit codes)")
    t.check(t.passed + t.failed == EXPECTED_CHECKS, f"{EXPECTED_CHECKS} checks were run")
    print(f"PASS {t.passed} / FAIL {t.failed}")
    sys.exit(exit_code(t.failed))


if __name__ == "__main__":
    main()
