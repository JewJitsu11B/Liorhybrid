"""G1: forbidden-token scan over every .lean file of the target (libraries and strays).

Comments, docstrings and string literals are stripped first, so prose like "no sorry" passes.
G2 is authoritative for axioms; G1 catches what an axiom audit cannot see
(implemented_by, extern, unsafe, skipKernelTC, ...).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import Report, all_lean_files, load_target, main_wrapper, target_arg  # noqa: E402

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


def strip_comments_and_strings(src: str) -> str:
    """Replace comments (nested /- -/, --) and string/char literals with spaces, keeping newlines."""
    out: list[str] = []
    i, n, depth = 0, len(src), 0
    while i < n:
        c2 = src[i:i + 2]
        if depth > 0:
            if c2 == "/-":
                depth += 1; out.append("  "); i += 2
            elif c2 == "-/":
                depth -= 1; out.append("  "); i += 2
            else:
                out.append("\n" if src[i] == "\n" else " "); i += 1
            continue
        if c2 == "/-":
            depth = 1; out.append("  "); i += 2
        elif c2 == "--":
            j = src.find("\n", i)
            j = n if j == -1 else j
            out.append(" " * (j - i)); i = j
        elif src[i:i + 3] == "'\"'":  # the char literal '"'
            out.append("   "); i += 3
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            out.append(" " * (min(j, n - 1) - i + 1)); i = j + 1
        elif src[i] == "«":  # quoted identifiers may contain anything
            j = src.find("»", i)
            j = n - 1 if j == -1 else j
            out.append("x" * (j - i + 1)); i = j + 1
        else:
            out.append(src[i]); i += 1
    return "".join(out)


def gate() -> int:
    t = load_target(target_arg())
    rep = Report("G1")
    files = all_lean_files(t)
    if not files:
        rep.note("no .lean files found")
    for p in files:
        code = strip_comments_and_strings(p.read_text(encoding="utf-8"))
        for lineno, line in enumerate(code.splitlines(), 1):
            for tok, rx in FORBIDDEN.items():
                if re.search(rx, line):
                    rep.fail(f"{p.relative_to(t.root)}:{lineno}: forbidden token `{tok}`")
    rep.note(f"scanned {len(files)} .lean files")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G1", gate)
