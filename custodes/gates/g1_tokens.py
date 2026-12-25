"""G1: forbidden-token scan over every .lean file of the target (libraries and strays).

The unchanged text of every file is searched. For a file with one of the words Lean itself says where each of them stands:
in a comment or a literal, so prose like "no sorry" passes, or in code. A file with a word that Lean cannot read is refused
(gates/lean_text.py; what no search of the text can see is written there too).
G2 is authoritative for axioms; G1 catches what an axiom audit cannot see
(implemented_by, extern, unsafe, skipKernelTC, ...).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import Report, all_lean_files, glob_files, load_target, main_wrapper, target_arg  # noqa: E402
from gates.lean_text import Found, host_of, read_all, refusal, source  # noqa: E402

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


def forbidden(found: list[Found]) -> list[tuple[int, str]]:
    """(line, token) for every forbidden token among the words that are code."""
    return sorted({(f.line, tok) for f in found for tok, rx in FORBIDDEN.items() if re.search(rx, f.word)})


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G1")
    files = all_lean_files(t)
    t.refuse_empty(rep, "lean_files", len(files), "no .lean files found: nothing was scanned")
    read = read_all({p: source(p) for p in files}, FORBIDDEN, host_of(t.root, t.lean()),
                    fragments=glob_files(t.root, t.lean().get("templates", [])))
    for p, r in read.items():
        if r.refused:
            rep.fail(refusal(str(p.relative_to(t.root)), r))
            continue
        for lineno, tok in forbidden(r.found):
            rep.fail(f"{p.relative_to(t.root)}:{lineno}: forbidden token `{tok}`")
    rep.note(f"scanned {len(files)} .lean files, {sum(r.asked for r in read.values())} of them with a word for Lean to place")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G1", gate)
