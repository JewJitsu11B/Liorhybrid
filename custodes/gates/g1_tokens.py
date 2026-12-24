"""G1: forbidden-token scan over every .lean file of the target (libraries and strays).

Comments, docstrings and string literals are stripped first, so prose like "no sorry" passes.
G2 is authoritative for axioms; G1 catches what an axiom audit cannot see
(implemented_by, extern, unsafe, skipKernelTC, ...).
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import Report, all_lean_files, load_target, main_wrapper, target_arg  # noqa: E402
from gates.lean_text import code_only, own_symbols  # noqa: E402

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


def strip_comments_and_strings(src: str, symbols: Iterable[str] = ()) -> str:
    """The code of a Lean source: comments, string and character literals as spaces (gates/lean_text.py)."""
    return code_only(src, symbols)


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G1")
    files = all_lean_files(t)
    t.refuse_empty(rep, "lean_files", len(files), "no .lean files found: nothing was scanned")
    texts = {p: p.read_text(encoding="utf-8") for p in files}
    symbols = {s for src in texts.values() for s in own_symbols(src)}     # a notation of one file holds in another
    for p in files:
        code = strip_comments_and_strings(texts[p], symbols)
        for lineno, line in enumerate(code.splitlines(), 1):
            for tok, rx in FORBIDDEN.items():
                if re.search(rx, line):
                    rep.fail(f"{p.relative_to(t.root)}:{lineno}: forbidden token `{tok}`")
    rep.note(f"scanned {len(files)} .lean files")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G1", gate)
