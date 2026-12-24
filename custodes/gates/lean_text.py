"""What of a Lean source is code: the one reader G1 and G2 share.

`code_only` gives the text back at the same length and with the same line breaks, and with spaces for comments, string
literals and character literals. What stays is what Lean reads as code, so a text search over it can be trusted in both
directions. The rules are those of Lean's own tokenizer (Lean/Parser/Basic.lean, tokenFnAux; Init/Meta/Defs.lean for the
letters of a name; Lean/Parser/StrInterpolation.lean), v4.35:

- comments: `--` to the end of the line, `/- -/` nested. Lean steps over the character after an opening `/-`, so
  `/-/- x -/` is closed; and it reads what follows `/--` or `/-!` as space first, so in `/-- -- -/` the `-/` belongs to a
  line comment and the block goes on;
- symbols: one that ends where a comment mark or a character would seem to begin is read whole (`//-1`, `<--1`, `⁻¹'`);
- strings: `"..."` with escapes; raw strings `r"..."`, `r#"..."#` without; a string right after a name (`bar"..."`,
  `a.r"..."`) is an ordinary one, since the `r` belongs to the name;
- characters: `'"'`, `'\\"'`, `'\\x22'`; the prime of a name (`h'`) and the two of `f '' s` begin none;
- interpolated strings (`s!`, `f!`, `m!`, `throwError`, `trace[...]` and the others of INTERPOLATED): the parts in
  braces are code, with strings and comments of their own;
- any other string may still be given to a macro that interpolates it, and only Lean knows. Its parts in braces are left
  to be seen as well, so a forbidden word there is found; a plain string that holds one in braces is refused too;
- a quoted name: `«axiom»` is the name `axiom`, so a quoted part that is one word is left to be seen without its quotes;
  any other is written as x's.

Not covered: a notation of the audited project itself that ends or holds such a mark (_SYMBOLS has those of Lean and
Mathlib), and syntax that the project defines with a reader of its own. G2's audit of what was built and G3's kernels do not read text.

This file is outside every G3 reuse key: G3 does not use it."""
from __future__ import annotations

import re

_LETTER = ("\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1\u03a2\u03a4-\u03a9\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f"
           "\U0001d49c-\U0001d59f\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f")
_WORD = f"[A-Za-z_{_LETTER}][A-Za-z0-9_'!?{_LETTER}\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c]*"
_PART = f"(?:{_WORD}|«[^»]*»?)"
_SYMBOLS = ("//", "<-", "\\/", "''", "]'", "⁻¹'", "×'", "Σ'", "Σₗ'", "∏'", "∑'", "∘'", "⊕'", "⟧'")
_TOKEN = re.compile(
    r"(?P<line>--[^\n]*)|(?P<block>/-)"
    rf"|(?P<quoted>`+{_PART}(?:\.{_PART})*)"            # before the raw string: `r"x" is the name r and a string
    r'|(?P<raw>r(?P<marks>#*)")'
    rf"|(?P<name>{_PART}(?:\.{_PART})*)"
    r'|(?P<string>")'
    r"|(?P<char>'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^\\'])')"
    rf"|(?P<space>\s+)|(?P<other>{'|'.join(map(re.escape, _SYMBOLS))}|[0-9]+|.)", re.DOTALL)
_BLOCK = re.compile(r"/-|-/")
_GAP = re.compile(r"(?:\s|--[^\n]*)*")
_STRING = re.compile(r'(?:\\.|[^"\\])*', re.DOTALL)
_PIECE = re.compile(r'(?:\\.|[^"\\{])*', re.DOTALL)
_BRACE = re.compile(r"\\.|[{}]", re.DOTALL)
_QUOTED = re.compile(r"«([^»]*)»?")

INTERPOLATED = frozenset({"s!", "f!", "m!", "println!", "throwError", "dbg_trace", "reportIssue!", "reportDbgIssue!",
                          "reportEMatchIssue!"})
_TRACE = ("trace", "trace_goal", "Macro.trace", "Lean.Macro.trace")     # then [ name ]
_AT = ("throwErrorAt",)                                                 # then a term; read here if it is one name


def _interpolates(before: list[str]) -> bool:
    """Whether the string after these tokens is one that Lean reads as interpolated."""
    return (before[-1:] != [] and before[-1] in INTERPOLATED
            or len(before) >= 4 and before[-1] == "]" and before[-3] == "[" and before[-4] in _TRACE
            or len(before) >= 2 and before[-2] in _AT)


def _in_braces(text: str) -> list[tuple[int, int]]:
    """The spans of a plain string's content that stand in braces, as far as this string shows: from an opening brace
    without its partner to the end, and from the beginning to a closing one without."""
    out: list[tuple[int, int]] = []
    depth = start = 0
    for m in _BRACE.finditer(text):
        if m.group() == "{":
            start = m.end() if depth == 0 else start
            depth += 1
        elif m.group() == "}":
            if depth <= 1:
                out.append((start if depth else 0, m.start()))
            depth = max(depth - 1, 0)
    return out + ([(start, len(text))] if depth else [])


def _block_end(src: str, i: int) -> int:
    """Where the block comment that begins at `i` ends (finishCommentBlock and whitespace, Lean/Parser/Basic.lean)."""
    end = i + 3
    if src[i + 2:i + 3] in ("-", "!"):          # a doc comment: a token of its own, with the space after it
        while True:
            gap = _GAP.match(src, end)
            end = gap.end() if gap is not None else end
            if not src.startswith("/-", end) or src[end + 2:end + 3] in ("-", "!"):
                break
            end = _block_end(src, end)
    depth = 1
    while depth and (mark := _BLOCK.search(src, end)) is not None:
        depth, end = depth + (1 if mark.group() == "/-" else -1), mark.end()
    return len(src) if depth else end


def code_only(src: str) -> str:
    out: list[str] = []
    n, i = len(src), 0
    before: list[str] = []              # the last tokens that are neither space nor comment
    holes: list[int] = []               # per interpolated string being read: the braces open in its code part

    def blank(a: int, b: int) -> None:
        out.append(re.sub(r"[^\n]", " ", src[a:b]))

    def piece(a: int) -> int:
        """The text part of an interpolated string from `a` on, with the mark that ends it: a quote ends the string, a
        brace begins its next code part."""
        end = _PIECE.match(src, a)
        assert end is not None          # the pattern matches the empty text
        stop = min(end.end() + 1, n)
        blank(a, stop)
        if src[end.end():stop] != "{":
            holes.pop()
            before.append('"')
        return stop

    while i < n:
        m = _TOKEN.match(src, i)
        assert m is not None            # its last branch matches any character
        kind, end = str(m.lastgroup), m.end()
        if kind == "marks":
            kind = "raw"
        if kind == "line":
            blank(i, end)
        elif kind == "block":
            end = _block_end(src, i)
            blank(i, end)
        elif kind == "raw":
            close = src.find('"' + m.group("marks"), end)
            end = n if close < 0 else close + 1 + len(m.group("marks"))
            blank(i, end)
            before.append('"')
        elif kind == "string" and _interpolates(before):
            blank(i, end)
            holes.append(0)
            end = piece(end)
        elif kind == "string":
            body = _STRING.match(src, end)
            assert body is not None     # as above
            at, stop = end, min(body.end() + 1, n)
            blank(i, at)
            for a, b in _in_braces(body.group()):
                blank(at, end + a)
                out.append(src[end + a:end + b])
                at = end + b
            blank(at, stop)
            end = stop
            before.append('"')
        elif kind == "char":
            blank(i, end)
            before.append("'")
        elif kind in ("name", "quoted"):
            out.append(_QUOTED.sub(lambda q: f" {q.group(1)} " if q.group().endswith("»") and re.fullmatch(
                _WORD, q.group(1)) else re.sub(r"[^\n]", "x", q.group()), m.group()))
            before.append(m.group())
        elif holes and m.group() == "}" and holes[-1] == 0:
            blank(i, end)
            end = piece(end)
        else:
            out.append(m.group())
            if holes and m.group() in ("{", "}"):
                holes[-1] += 1 if m.group() == "{" else -1
            if kind != "space":
                before.append(m.group())
        del before[:-4]
        i = end
    return "".join(out)
