"""G1: forbidden-token scan over every .lean file of the target (libraries and strays).

Comments, docstrings and string literals are stripped first, so prose like "no sorry" passes. A file whose text is not
plain is read by Lean, and refused where Lean cannot read it (gates/lean_text.py).
G2 is authoritative for axioms; G1 catches what an axiom audit cannot see
(implemented_by, extern, unsafe, skipKernelTC, ...).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import Report, all_lean_files, load_target, main_wrapper, target_arg  # noqa: E402
from gates.lean_text import host_of, read_all, refusal  # noqa: E402

FORBIDDEN = {
    "sorry": r"\bsorry\b",
    "admit": r"\badmit\b",
    "native_decide": r"\bnative_decide\b",
    "axiom": r"\baxiom\b",
    "implemented_by": r"\bimplemented_by\b",
    "extern": r"@\[\s*extern\b|\bextern\b",
    "unsafe": r"\bunsafe\b",
    "skipKernelTC": r"\bskipKernelTC\b",
    "ofReduceBool": r"\bofReduceBool\b",
    "trustCompiler": r"\btrustCompiler\b",
}


def forbidden(code: str) -> list[tuple[int, str]]:
    """(line, token) for every forbidden token of a code."""
    return [(n, tok) for n, line in enumerate(code.split("\n"), 1) for tok, rx in FORBIDDEN.items() if re.search(rx, line)]


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G1")
    files = all_lean_files(t)
    t.refuse_empty(rep, "lean_files", len(files), "no .lean files found: nothing was scanned")
    read = read_all({p: p.read_text(encoding="utf-8") for p in files}, host_of(t.root, t.lean()))
    for p, r in read.items():
        if r.refused:
            rep.fail(refusal(str(p.relative_to(t.root)), r))
        for lineno, tok in forbidden(r.code):
            rep.fail(f"{p.relative_to(t.root)}:{lineno}: forbidden token `{tok}`")
    rep.note(f"scanned {len(files)} .lean files, {sum(bool(r.why) for r in read.values())} of them read by Lean")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G1", gate)
