"""Lint the TeX sources of the manual for the house rules a machine can keep: clock times, style, terminology,
number formats and plain-text cross-references.

    python tools/docs_lint.py PATH...                 report (PATH: .tex files or folders, searched recursively)
    python tools/docs_lint.py PATH... --fix           apply the mechanical fixes, then report what is left
    python tools/docs_lint.py PATH... --errors-only   report errors only (tools/drafts.py check)
    python tools/docs_lint.py PATH... --terms FILE    another terms list (default docs/manual/terms.toml)

Error class (fails tools/drafts.py check for an adopted draft):
  mst             a clock time not written as MST: a UTC time, "PM Arizona time", AM or PM, or a bare time
  em-dash         --- or the Unicode em dash
  emoji           any emoji
  second-person   you, your, yours, yourself (an owner quote and an allowed phrase are exempt)
  quote-altered   an \\OwnerQuote{...} whose text is not exactly one of the quotes registered in the terms file
Warning class (style variants; reported, never fail a check):
  term            a terminology variant from the terms file (preferred form given)
  number          number, unit and date formats (thousands separators, "638~s", GB rather than GiB, "\\%",
                  dates with their year, long durations as hours and minutes, "N PASS, M FAIL")
  xref            a plain-text cross-reference ("(below)", "the next section", "Fig. 9") that should be \\ref
  british         a British spelling (American English is the house style)

Never checked, never fixed: comments, math, verbatim, the arguments of \\code, \\lean, \\texttt, \\url, \\label,
\\ref, \\pageref, \\cite, \\input, \\includegraphics, \\usepackage, \\begin and \\end, every control word, the
phrases and words of the terms file's allow-list, and the text of every \\OwnerQuote{...}: --fix never edits
inside a quote, and refuses to write a file if a quote's bytes would change.

--fix applies only mechanical fixes: UTC and AM/PM times to MST (not when the conversion crosses midnight),
terminology variants that have a `replace`, British spellings, thousands separators, "N~s", "N~h~M~min",
"\\%", "N PASS, M FAIL". Em dashes, second person, bare times and references need a person and are only reported.

Exit codes: 0 no errors (warnings allowed), 1 errors, 2 setup error. Standard library only.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TERMS = Path("docs") / "manual" / "terms.toml"
ERROR_RULES = ("mst", "em-dash", "emoji", "second-person", "quote-altered")

if sys.version_info >= (3, 11):
    import tomllib

    def parse_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # pragma: no cover
    def parse_toml(text: str) -> dict[str, Any]:
        raise SetupError("tools/docs_lint.py needs Python 3.11+ to read TOML")


class SetupError(Exception):
    """The terms file or a source is missing or malformed."""


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    col: int
    rule: str
    message: str
    start: int
    end: int
    replacement: str | None = None

    @property
    def level(self) -> str:
        return "ERROR" if self.rule in ERROR_RULES else "WARN"

    def show(self) -> str:
        fix = f" [fix: {self.replacement!r}]" if self.replacement is not None else ""
        return f"{self.path}:{self.line}:{self.col}: {self.level} {self.rule}: {self.message}{fix}"


@dataclass
class Terms:
    terms: list[dict[str, Any]]
    quotes: list[str]
    allow_phrases: list[str]
    allow_words: list[str]


def load_terms(path: Path) -> Terms:
    if not path.is_file():
        raise SetupError(f"{path}: no terms file")
    data = parse_toml(path.read_text(encoding="utf-8"))
    if data.get("schema") != "custodes.docterms/1":
        raise SetupError(f"{path}: schema must be 'custodes.docterms/1'")
    terms: list[dict[str, Any]] = data.get("term", [])
    for t in terms:
        for key in ("id", "pattern", "preferred"):
            if key not in t:
                raise SetupError(f"{path}: a [[term]] has no `{key}`")
        try:
            re.compile(str(t["pattern"]))
        except re.error as e:
            raise SetupError(f"{path}: term {t['id']}: bad pattern: {e}") from e
    allow: dict[str, Any] = data.get("allow", {})
    return Terms(terms, [norm_quote(str(qq["text"])) for qq in data.get("quote", [])],
                 [str(p) for p in allow.get("phrases", [])], [str(w) for w in allow.get("words", [])])


def norm_quote(s: str) -> str:
    return " ".join(s.split())


# ---------------------------------------------------------------------------------------------------- masking

def group_end(s: str, i: int) -> int:
    """Index just past the balanced {...} or [...] group that opens at s[i] (len(s) when unbalanced)."""
    close = {"{": "}", "[": "]"}[s[i]]
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == s[i]:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return len(s)


PROTECTED_ARGS = ("code", "lean", "texttt", "url", "label", "ref", "pageref", "cref", "Cref", "eqref", "autoref",
                  "cite", "citep", "citet", "input", "include", "includegraphics", "usepackage", "documentclass",
                  "begin", "end", "bibliography", "bibliographystyle", "detokenize", "verb", "hyperlink",
                  "hypertarget", "newcommand", "renewcommand", "providecommand", "def", "csname", "Status",
                  "StatusDate", "StatusLabel", "lstinline", "path", "nolinkurl", "pagecolor", "color",
                  "textcolor", "definecolor", "colorlet", "setlength", "addtolength", "pathstops", "pathgo")
FIRST_ARG_ONLY = ("href", "textcolor", "pathgo")


def quote_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of the body of every \\OwnerQuote{...}."""
    out: list[tuple[int, int]] = []
    for m in re.finditer(r"\\OwnerQuote\s*(?=\{)", text):
        e = group_end(text, m.end())
        out.append((m.end() + 1, e - 1))
    return out


def protected_spans(text: str, terms: Terms) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"(?<!\\)%[^\n]*", text):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"\\begin\{(verbatim\*?|lstlisting|minted|comment|equation\*?|align\*?|gather\*?|"
                         r"multline\*?|displaymath|tikzpicture)\}.*?\\end\{\1\}", text, re.S):
        if m.group(1) == "tikzpicture":
            continue   # node text is prose; coordinates are guarded by the number rules' look-behinds
        spans.append((m.start(), m.end()))
    # math; \( and \[ only when not the tail of \\ (a line break such as \\[6pt])
    for pat in (r"(?<!\\)\$\$.*?\$\$", r"(?<!\\)\$(?:[^$\\]|\\.)*?\$", r"(?<!\\)\\\(.*?\\\)",
                r"(?<!\\)\\\[.*?\\\]"):
        for m in re.finditer(pat, text, re.S):
            spans.append((m.start(), m.end()))
    for m in re.finditer(r"\\([A-Za-z@]+)\*?", text):
        name = m.group(1)
        spans.append((m.start(), m.end()))
        if name in PROTECTED_ARGS or name in FIRST_ARG_ONLY:
            i = m.end()
            while i < len(text) and text[i] in " \t":
                i += 1
            if name == "verb" and i < len(text):
                e = text.find(text[i], i + 1)
                spans.append((m.end(), e + 1 if e > 0 else len(text)))
                continue
            # \newcommand{\name}[n][default]: the name and the argument count; the body is prose and is checked
            shape = "{[[" if name in ("newcommand", "renewcommand", "providecommand") else "[{"
            for want in shape:
                if i < len(text) and text[i] == want:
                    e = group_end(text, i)
                    spans.append((i, e))
                    i = e
                elif want == "{":
                    break
    for ph in terms.allow_phrases + terms.allow_words:
        for m in re.finditer(re.escape(ph), text):
            spans.append((m.start(), m.end()))
    spans.extend(quote_spans(text))   # an owner quote is never checked or fixed except by quote-altered
    return spans


def mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for a, b in spans:
        for k in range(a, min(b, len(chars))):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


# ---------------------------------------------------------------------------------------------------- rules

def shift(h: int, mi: str, dh: int) -> str | None:
    n = h + dh
    if n < 0 or n > 23:
        return None
    return f"{n:02d}:{mi}"


TIME = r"\d{1,2}:\d{2}(?::\d{2})?"
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)"   # an integer, with or without thousands separators
SEP = r"(?:\s*(?:,|and|to|--|-|~)\s*)"
ZONE_AFTER = re.compile(r"(?:" + SEP + r"?" + TIME + r")*" + SEP + r"?\s*~?(?:MST|UTC|GMT|AM|PM|a\.m\.|p\.m\.|"
                        r"Arizona)\b")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
COUNT_WORDS = ("PASS", "FAIL", "passed", "failed", "files", "mutants", "claims", "keys", "certificates", "faults",
               "steps", "tests", "declarations", "modules")
BRITISH = {
    "colour": "color", "colours": "colors", "coloured": "colored", "behaviour": "behavior",
    "behaviours": "behaviors", "favour": "favor", "favoured": "favored", "honour": "honor", "labour": "labor",
    "catalogue": "catalog", "catalogues": "catalogs", "catalogued": "cataloged", "analyse": "analyze",
    "analysed": "analyzed", "analysing": "analyzing", "organise": "organize", "organised": "organized",
    "recognise": "recognize", "recognised": "recognized", "realise": "realize", "realised": "realized",
    "centre": "center", "centres": "centers", "modelling": "modeling", "modelled": "modeled",
    "travelled": "traveled", "cancelled": "canceled", "programme": "program", "defence": "defense",
    "artefact": "artifact", "artefacts": "artifacts", "grey": "gray", "optimise": "optimize",
    "optimised": "optimized", "minimise": "minimize", "maximise": "maximize", "summarise": "summarize",
    "summarised": "summarized", "prioritise": "prioritize", "normalise": "normalize", "normalised": "normalized",
    "initialise": "initialize", "serialise": "serialize", "utilise": "utilize", "licence": "license",
    "fulfil": "fulfill", "judgement": "judgment", "neighbour": "neighbor", "neighbours": "neighbors",
    "honours": "honors", "favourite": "favorite", "standardise": "standardize", "formalise": "formalize",
    "formalised": "formalized", "generalise": "generalize", "characterise": "characterize",
    "characterised": "characterized", "parametrise": "parametrize", "visualise": "visualize",
}
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\uFE0F\u200D]")


def case_like(src: str, word: str) -> str:
    if src.isupper():
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def lint_text(text: str, path: str, terms: Terms) -> list[Finding]:
    spans = protected_spans(text, terms)
    mtext = mask(text, spans)
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    out: list[Finding] = []

    def add(rule: str, msg: str, a: int, b: int, rep: str | None = None) -> None:
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= a:
                lo = mid
            else:
                hi = mid - 1
        out.append(Finding(path, lo + 1, a - line_starts[lo] + 1, rule, msg, a, b, rep))

    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return not any(a < y and x < b for x, y in taken)

    # --- mst: UTC times (one or a list), then AM/PM, then "Arizona time", then bare times
    for m in re.finditer(r"(?<![\d:T])((?:" + TIME + SEP + r"?)+?)\s*~?UTC\b", mtext):
        times = list(re.finditer(r"(\d{1,2}):(\d{2})((?::\d{2})?)", m.group(1)))
        conv = [shift(int(t.group(1)), t.group(2) + t.group(3), -7) for t in times]
        rep: str | None = None
        if all(c is not None for c in conv):
            body = m.group(1)
            for t, c in reversed(list(zip(times, conv))):
                body = body[:t.start()] + str(c) + body[t.end():]
            rep = body.rstrip() + " MST"
        add("mst", f"UTC time {m.group(0).strip()!r}: write MST (UTC-7)"
            + ("" if rep else "; the conversion crosses midnight, fix the date by hand"), m.start(), m.end(), rep)
        taken.append((m.start(), m.end()))
    ampm = (r"(?<![\d:])(\d{1,2}):(\d{2})(?:(\s*(?:to|--|-|and)\s*)(\d{1,2}):(\d{2}))?\s*~?(AM|PM|a\.m\.|p\.m\.)"
            r"(?:\s+Arizona time|\s+MST)?")
    for m in re.finditer(ampm, mtext):
        if not free(m.start(), m.end()):
            continue
        pm = m.group(6).lower().startswith("p")
        h2 = int(m.group(4)) if m.group(4) else None
        h1 = int(m.group(1))

        def to24(h: int, is_pm: bool) -> int:
            return (h % 12) + (12 if is_pm else 0)
        first_pm = pm and not (h2 is not None and h1 > h2 and h1 != 12)
        rep = f"{to24(h1, first_pm):02d}:{m.group(2)}"
        if h2 is not None:
            rep += f"{m.group(3)}{to24(h2, pm):02d}:{m.group(5)}"
        add("mst", f"clock time {m.group(0).strip()!r}: write 24-hour MST", m.start(), m.end(), rep + " MST")
        taken.append((m.start(), m.end()))
    for m in re.finditer(r"(?<![\d:])(\d{1,2}:\d{2})\s+Arizona time", mtext):
        if free(m.start(), m.end()):
            add("mst", f"{m.group(0)!r}: write MST", m.start(), m.end(), f"{m.group(1)} MST")
            taken.append((m.start(), m.end()))
    for m in re.finditer(r"(?<![\d:\w+\-])(\d{1,2}):(\d{2})(?::\d{2})?(?![\d:])", mtext):
        if not free(m.start(), m.end()) or int(m.group(1)) > 23 or int(m.group(2)) > 59:
            continue
        if ZONE_AFTER.match(mtext, m.end()):
            continue
        add("mst", f"bare clock time {m.group(0)!r}: add MST (times are MST)", m.start(), m.end())
    # --- style errors
    for m in re.finditer(r"---|\u2014|\\textemdash\b", mtext):
        add("em-dash", "em dash: rewrite the sentence (a comma, colon or parentheses)", m.start(), m.end())
    for m in EMOJI.finditer(mtext):
        add("emoji", f"emoji U+{ord(m.group(0)):04X}", m.start(), m.end())
    for m in re.finditer(r"(?i)\b(you|your|yours|yourself|yourselves)\b", mtext):
        add("second-person", f"second person {m.group(0)!r}: write for a third-party reader", m.start(), m.end())
    for a, b in quote_spans(text):
        if norm_quote(text[a:b]) not in terms.quotes:
            add("quote-altered", "\\OwnerQuote text is not one of the registered owner quotes (terms file "
                "[[quote]]): a quote is reproduced verbatim or not at all", a, b)
    # --- warnings: terminology
    for term in terms.terms:
        flags = re.I if term.get("ignore_case") else 0
        for m in re.finditer(str(term["pattern"]), mtext, flags):
            rep = m.expand(str(term["replace"])) if "replace" in term else None
            add("term", f"{term['id']}: {m.group(0)!r}, preferred {term['preferred']!r}"
                + (f" ({term['note']})" if term.get("note") else ""), m.start(), m.end(), rep)
    for m in re.finditer(r"\b(" + "|".join(sorted(BRITISH, key=len, reverse=True)) + r")\b", mtext, re.I):
        w = m.group(1)
        add("british", f"British spelling {w!r}", m.start(), m.end(), case_like(w, BRITISH[w.lower()]))
    # --- warnings: numbers, units, dates
    for m in re.finditer(r"(?<![\w.,\\/:=#(\-^_{}+])(\d{4,})(?![\w.,/:%\-]|\d)", mtext):
        n = m.group(1)
        if n.startswith("0"):
            continue
        if len(n) == 4 and 1900 <= int(n) <= 2099:
            nxt = re.match(r"\s*~?(\w+)", mtext[m.end():])
            if nxt is None or nxt.group(1) not in COUNT_WORDS:
                continue   # a year
        add("number", f"{n}: thousands separator", m.start(), m.end(), f"{int(n):,}")
    for m in re.finditer(r"(?<![\w.,])(" + NUM + r"(?:\.\d+)?) s\b(?!['\w])", mtext):
        add("number", f"{m.group(0)!r}: tie the unit, as \"{m.group(1)}~s\"", m.start(), m.end(), f"{m.group(1)}~s")
    for m in re.finditer(r"(?<![\w.])(\d+) h (\d+) min\b", mtext):
        add("number", f"{m.group(0)!r}: tie the units", m.start(), m.end(), f"{m.group(1)}~h~{m.group(2)}~min")
    for m in re.finditer(r"\bPASS (" + NUM + r"), FAIL (" + NUM + r")\b", mtext):
        add("number", f"{m.group(0)!r}: count first, as elsewhere", m.start(), m.end(),
            f"{m.group(1)} PASS, {m.group(2)} FAIL")
    for m in re.finditer(r"(\d) percent\b", mtext):
        add("number", f"{m.group(0)!r}: write \\%", m.start(), m.end(), f"{m.group(1)}\\%")
    for m in re.finditer(r"\d(?:\.\d+)?\s*~?GiB\b", mtext):
        add("number", f"{m.group(0)!r}: one memory unit, GB, document-wide (confirm the source unit)",
            m.start(), m.end())
    for m in re.finditer(NUM + r"\s*~?KB\b", mtext):
        add("number", f"{m.group(0)!r}: give memory in GB (the KB reading may follow in parentheses)",
            m.start(), m.end())
    for m in re.finditer(r"\b\d{1,2}(?:~|\s)(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.", mtext):
        add("number", f"{m.group(0)!r}: write the month in full with its year", m.start(), m.end())
    for m in re.finditer(r"\b\d{1,2}(?:~|\s)(" + "|".join(MONTHS) + r")\b(?![\s~,]*\d{4})", mtext):
        add("number", f"{m.group(0)!r}: a date without its year", m.start(), m.end())
    for m in re.finditer(r"\b(\d+)(?:~|\s)minutes\b", mtext):
        if int(m.group(1)) >= 60:
            h, mi = divmod(int(m.group(1)), 60)
            add("number", f"{m.group(0)!r}: over an hour, as \"{h}~h~{mi}~min\"", m.start(), m.end())
    # --- warnings: plain-text cross-references
    for pat in (r"\((?:see )?(?:below|above)\)", r"\b(?:the )?(?:next|previous|following|preceding) "
                r"(?:section|page|figure|table)\b", r"\bthe (?:table|figure|plan|section|record|list) "
                r"(?:below|above)\b", r"\b[Ss]ee the \w+ (?:above|below)\b",
                r"\b(?:Section|Sec\.|Figure|Fig\.|Table|Tab\.)(?:~|\s)?\d+\b",
                r"\bof the (?:first|second|third|last) section\b"):
        for m in re.finditer(pat, mtext):
            add("xref", f"plain-text reference {m.group(0)!r}: use \\ref or \\pageref to a label",
                m.start(), m.end())
    out.sort(key=lambda f: (f.start, f.rule))
    return out


# ---------------------------------------------------------------------------------------------------- fix

def apply_fixes(text: str, findings: list[Finding]) -> tuple[str, int]:
    """Apply every fix that does not overlap an earlier one. Refuses (SetupError) when a quote's text would
    change, whatever the findings say."""
    chosen: list[Finding] = []
    end = -1
    for f in sorted((f for f in findings if f.replacement is not None), key=lambda f: f.start):
        if f.start >= end:
            chosen.append(f)
            end = f.end
    new = text
    for f in reversed(chosen):
        new = new[:f.start] + str(f.replacement) + new[f.end:]
    before = [text[a:b] for a, b in quote_spans(text)]
    after = [new[a:b] for a, b in quote_spans(new)]
    if before != after:
        raise SetupError("a fix would change the text of an \\OwnerQuote; nothing written")
    return new, len(chosen)


def tex_files(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out.extend(sorted(x for x in p.rglob("*.tex") if x.name not in ("status.tex", "docbuild.tex")))
        elif p.is_file():
            out.append(p)
        else:
            raise SetupError(f"{p}: no such file or folder")
    return out


def lint_paths(paths: list[Path], terms: Terms, fix: bool = False) -> tuple[list[Finding], int]:
    findings: list[Finding] = []
    fixed = 0
    for f in tex_files(paths):
        text = f.read_text(encoding="utf-8")
        found = lint_text(text, str(f), terms)
        if fix:
            new, n = apply_fixes(text, found)
            if n:
                f.write_text(new, encoding="utf-8", newline="")
                fixed += n
                found = lint_text(new, str(f), terms)
        findings.extend(found)
    return findings, fixed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--terms", type=Path, default=ROOT / TERMS)
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--errors-only", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="the summary line only")
    a = ap.parse_args(argv)
    try:
        terms = load_terms(a.terms)
        findings, fixed = lint_paths(a.paths, terms, a.fix)
    except SetupError as e:
        print(f"setup error: {e}")
        return 2
    errors = [f for f in findings if f.level == "ERROR"]
    warns = [f for f in findings if f.level == "WARN"]
    if not a.quiet:
        for f in (errors if a.errors_only else findings):
            print(f.show())
    by_rule: dict[str, int] = {}
    for f in findings:
        by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
    detail = ", ".join(f"{k} {v}" for k, v in sorted(by_rule.items()))
    print(f"docs_lint: {len(errors)} error(s), {len(warns)} warning(s)"
          + (f" ({detail})" if detail else "") + (f"; {fixed} fix(es) applied" if a.fix else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
