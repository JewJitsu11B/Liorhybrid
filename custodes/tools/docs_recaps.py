"""Page recap staleness check: flag every page recap whose key terms are mostly absent from the page it is keyed to.

    python tools/docs_recaps.py SRC_DIR --pdf PDF [--threshold 0.5]

The recaps are the \\pagerecap{N}{text} entries of the source folder (page_recaps.tex in the field manual), keyed by
printed page number. The page text comes from `pdftotext -layout`, one page at a time; the printed number is read
from the footer ("Page N of M") when there is one, else the PDF page index is used. The footer itself, which
prints the recap, is cut off first (from the line "Page recap." on), so a recap is never found in its own copy.

Key terms of a recap: its words of four or more letters (or with a digit, such as G3 or v0.1.9), lowercased, minus
common words, with a light stem (plural and -ing/-ed endings dropped). A term is present when a word of the page
has the same stem or one stem begins the other. Coverage = present terms / key terms; a recap with coverage below
the threshold is flagged. A recap with no page, and a page with no text, are flagged too.

Recaps are never rewritten here: they are flagged only. Rewriting one needs a language model (the docs hook
dispatch, which waits on ANTHROPIC_API_KEY, the owner's to set; docs/plans/DOC_HOUSEKEEPING.md).

Exit codes: 0 nothing flagged, 1 recaps flagged, 2 setup error. Standard library only.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

STOP = frozenset("""
about above after again against also among another because been before being below between both built but
cannot could does doing down during each either else every first from further have having here into itself just
least less like made make many more most much must near never next none only other over same shall should since
some still such than that their them then there these they this those though through under until upon very
what when where whether which while whom whose will with within without would your page pages continued
the and for are was were its has had not nor one two three four five six seven eight nine ten how who why
""".split())


class SetupError(Exception):
    """pdftotext, the PDF or the recaps are missing."""


@dataclass(frozen=True)
class Flag:
    page: int
    coverage: float
    missing: list[str]
    recap: str

    def show(self) -> str:
        return (f"page {self.page}: recap coverage {self.coverage:.2f}; absent from the page: "
                f"{', '.join(self.missing[:8])}{' ...' if len(self.missing) > 8 else ''} | {self.recap}")


def balanced(s: str, i: int) -> int:
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise SetupError(f"unbalanced braces at offset {i}")


def parse_recaps(tex: str) -> dict[int, str]:
    tex = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())
    out: dict[int, str] = {}
    for m in re.finditer(r"\\pagerecap\s*\{(\d+)\}\s*(?=\{)", tex):
        e = balanced(tex, m.end())
        out[int(m.group(1))] = tex[m.end() + 1:e - 1]
    return out


def plain(tex: str) -> str:
    """Recap TeX as plain words."""
    s = re.sub(r"\\(?:code|lean|texttt)\{([^}]*)\}", r" \1 ", tex)
    s = re.sub(r"\\[A-Za-z@]+\*?", " ", s)
    s = s.replace("~", " ").replace("{", " ").replace("}", " ").replace("\\", " ")
    return s


def stem(w: str) -> str:
    w = w.lower().strip(".,;:()[]'\"`")
    if w.endswith("'s"):
        w = w[:-2]
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)] + rep
    return w


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9]*(?:[.\-][A-Za-z0-9]+)*", text)


def key_terms(recap_tex: str) -> list[str]:
    out: list[str] = []
    for w in words(plain(recap_tex)):
        lw = w.lower()
        if lw in STOP:
            continue
        if len(w) >= 4 or any(ch.isdigit() for ch in w):
            s = stem(w)
            if s not in out:
                out.append(s)
    return out


def page_stems(page_text: str) -> set[str]:
    t = re.sub(r"-\n\s*", "", page_text)   # words hyphenated across lines
    out: set[str] = set()
    for w in words(t):
        out.add(stem(w))
        for part in re.split(r"[.\-]", w):
            if part:
                out.add(stem(part))
    return out


def present(term: str, stems: set[str]) -> bool:
    if term in stems:
        return True
    if len(term) < 4:
        return False
    return any(len(s) >= 4 and (s.startswith(term) or term.startswith(s)) for s in stems)


def coverage(recap_tex: str, page_text: str) -> tuple[float, list[str]]:
    terms = key_terms(recap_tex)
    if not terms:
        return 1.0, []
    stems = page_stems(page_text)
    missing = [t for t in terms if not present(t, stems)]
    return 1.0 - len(missing) / len(terms), missing


def check(recaps: dict[int, str], pages: dict[int, str], threshold: float = 0.5) -> list[Flag]:
    flags: list[Flag] = []
    for n, recap in sorted(recaps.items()):
        text = pages.get(n)
        if text is None or not text.strip():
            flags.append(Flag(n, 0.0, ["(no page text)"], recap))
            continue
        cov, missing = coverage(recap, text)
        if cov < threshold:
            flags.append(Flag(n, cov, missing, recap))
    return flags


def strip_footer(text: str) -> str:
    i = text.rfind("Page recap.")
    return text[:i] if i >= 0 else text


def pdf_pages(pdf: Path) -> dict[int, str]:
    """Printed page number -> page text without its footer."""
    exe, info = shutil.which("pdftotext"), shutil.which("pdfinfo")
    if exe is None or info is None:
        raise SetupError("pdftotext and pdfinfo (poppler-utils) are needed")
    if not pdf.is_file():
        raise SetupError(f"{pdf}: no such PDF")
    r = subprocess.run([info, str(pdf)], capture_output=True, text=True, check=False)
    m = re.search(r"^Pages:\s+(\d+)", r.stdout, re.M)
    if m is None:
        raise SetupError(f"pdfinfo could not read {pdf}")
    out: dict[int, str] = {}
    for i in range(1, int(m.group(1)) + 1):
        t = subprocess.run([exe, "-layout", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True,
                           text=True, errors="replace", check=False).stdout
        foot = re.findall(r"Page (\d+) of \d+", t)
        out[int(foot[-1]) if foot else i] = strip_footer(t)
    return out


def recaps_of(src: Path) -> dict[int, str]:
    files = [src] if src.is_file() else sorted(src.rglob("*.tex"))
    out: dict[int, str] = {}
    for f in files:
        out.update(parse_recaps(f.read_text(encoding="utf-8", errors="replace")))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("src", type=Path, help="the source folder (or the recaps file)")
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args(argv)
    try:
        recaps = recaps_of(a.src)
        if not recaps:
            print("docs_recaps: no \\pagerecap entries; nothing to check")
            return 0
        flags = check(recaps, pdf_pages(a.pdf), a.threshold)
    except (SetupError, OSError) as e:
        print(f"setup error: {e}")
        return 2
    for f in flags:
        print(f"FLAG {f.show()}")
    print(f"docs_recaps: {len(flags)} of {len(recaps)} recap(s) flagged (threshold {a.threshold:.2f}); "
          "flagged recaps need rewriting by hand or by the docs hook")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
