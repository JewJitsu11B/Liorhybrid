"""What of a Lean source may be code: the one reader G1 and G2 share.

`code_only` gives the text back with the same line breaks, and with spaces for comments, string literals and character
literals. The rules are those of Lean's own tokenizer (Lean/Parser/Basic.lean, tokenFnAux; Init/Meta/Defs.lean for the
letters of a name; Lean/Parser/StrInterpolation.lean), v4.35.

How Lean splits a text depends on the symbols and macros in force at that place, which a text does not show for certain.
So this reader does not choose. Where more than one reading is possible it follows each of them, and a character is
hidden only if every reading hides it. A false alarm is possible that way; hidden code is not meant to be:

- strings: any string with an open brace may be given to a macro that interpolates it (`s!`, `throwErrorAt x[0]!`, one of
  the project's own). It is read as a plain string and as an interpolated one. No list of such macros is needed;
- symbols: Lean takes the longest one it knows, also where a name or a mark seems to begin (`#eval'"'`, `<--1`, `⊢r"\\"`).
  Read both ways: a prime and an `r"` in a name that follows a symbol without a space; a prime after a symbol; every
  symbol of _SYMBOLS; every string of the source itself that a notation could make a symbol (`own_symbols`);
- `r"..."` with no space before it: a raw string, or the name `r` and an ordinary string (after `x.` Lean reads a name).

What is read in one way only:

- comments: `--` to the end of the line, `/- -/` nested. Lean steps over the character after an opening `/-`, so
  `/-/- x -/` is closed; and it reads what follows `/--` or `/-!` as space first, so in `/-- -- -/` the `-/` belongs to a
  line comment and the block goes on;
- a quoted name: `«axiom»` is the name `axiom`, so a quoted part that is one word is shown without its quotes; any other
  is written as x's.

A word of WATCHED gets a space on both sides, since Lean needs none: `def x := 1axiom a : False`, `#whereaxiom a : False`
and `sorry²` are read as separate tokens, while a search for whole words would not find the word.

Not covered: a parser with a character reader of its own (that of ProofWidgets' JSX is known here), a symbol that
is not written as one string, and code that a program builds from strings. G2's audit of what was built and G3's kernels
do not read text.

This file is outside every G3 reuse key: G3 does not use it."""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_LETTER = ("\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1\u03a2\u03a4-\u03a9\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f"
           "\U0001d49c-\U0001d59f\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f")
_WORD = f"[A-Za-z_{_LETTER}][A-Za-z0-9_'!?{_LETTER}\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c]*"
_PART = f"(?:{_WORD}|«[^»]*»?)"
_TOKEN = re.compile(
    r"(?P<space>\s+)|(?P<line>--[^\n]*)|(?P<block>/-)"
    rf"|(?P<quoted>`+{_PART}(?:\.{_PART})*)"            # before the raw string: `r"x" is the name r and a string
    r'|(?P<raw>r(?P<marks>#*)")'
    rf"|(?P<name>{_PART}(?:\.{_PART})*)"
    r'|(?P<string>")'
    r"|(?P<char>'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^\\'])')"
    r"|(?P<number>0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+"
    r"|[0-9][0-9_]*(?:\.(?!\.)(?:[0-9][0-9_]*)?)?(?:[eE][+-]?[0-9][0-9_]*)?)"
    r"|(?P<other>//|<-|''|.)", re.DOTALL)               # symbols of the language itself, in force everywhere
_DIGITS = re.compile(r"[0-9]+")
_BLOCK = re.compile(r"/-|-/")
_GAP = re.compile(r"(?:\s|--[^\n]*)*")
_STRING = re.compile(r'(?:\\.|[^"\\])*', re.DOTALL)
_PIECE = re.compile(r'(?:\\.|[^"\\{])*', re.DOTALL)
_JSX_TEXT = re.compile(r"[^{<>}$]*")
_ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|(.))", re.DOTALL)
_RAW = re.compile(r'r(#*)"(.*?)"\1', re.DOTALL)
_NAME_ONLY = re.compile(f"{_PART}(?:\\.{_PART})*")
_PARTS = re.compile("«[^»]*»?|[^«]+")
_ENDS_ODDLY = re.compile(f"(?:{_WORD}|[-/])$")
# symbols of Lean and Mathlib that are longer than the pieces this reader would cut them into, with an effect on what
# follows (every such one of the token table of Mathlib under Lean 4.35; those that begin with # have a rule of their own)
_SYMBOLS = (r"\/ ⋙rq ⋙q →+*o →+o →ₗc →ₐc →*₀o →*o →r →o →qᵢ →g →bᵢ →Co →CO ↪o ↪r ↪g ∘L ∘SL ∣_ ⁻¹'o ≤i ≤s ≤m ≃+o ≃+*o ≃*o "
            "≃r ≃o ≃g ⊕g ⊤_ ⊥_ ⥤q ⥤rq ∫⋯∫⁻_ <i <m ~r 𝟭rq 𝟭q ×ℂ [MOD [PMOD [ZMOD [SMOD").split()
# the words the gates search for
WATCHED = ("sorry", "admit", "native_decide", "axiom", "implemented_by", "extern", "unsafe", "skipKernelTC",
            "ofReduceBool", "trustCompiler", "set_option", "maxHeartbeats", "unlock_limits")
_HAS_WATCHED = re.compile(rf"(?:^|[.«])(?:{'|'.join(WATCHED)})(?:$|[.»])")
_ENDS_WATCHED = re.compile(rf"(?:{'|'.join(WATCHED)})$")

_State = tuple[int, tuple[int, ...]]    # a place, and per interpolated string around it the braces open in its code part


def _text(literal: str) -> str:
    return _ESCAPE.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)) if m.group(3) is None else m.group(3), literal)


def own_symbols(src: str) -> frozenset[str]:
    """The strings of a source that a notation could make a symbol which this reader would cut otherwise. Taken from every
    quote on, whether or not a string begins there."""
    found = {m.group(2).strip() for m in _RAW.finditer(src)}
    for q in re.finditer('"', src):
        body = _STRING.match(src, q.end())
        if body is not None and body.end() - q.end() <= 80:
            found.add(_text(body.group()).strip())
    return frozenset(s for s in found if 1 < len(s) <= 40 and not re.search(r"\s", s) and s[:2] not in ("--", "/-")
                     and not re.match(r"[\"«0-9]|'(?!')", s) and not _NAME_ONLY.fullmatch(s)
                     and (re.search("--|/-|[\"'«{}]", s) or _ENDS_ODDLY.search(s)))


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


def _after_piece(src: str, a: int, holes: tuple[int, ...]) -> Iterator[_State]:
    """From `a` on, the text part of an interpolated string inside `holes`: a quote ends the string, a brace begins code."""
    m = _PIECE.match(src, a)
    if m is not None and m.end() < len(src):
        yield m.end() + 1, holes if src[m.end()] == '"' else (*holes, 0)


def _glued(src: str, i: int) -> bool:
    """Whether what begins at `i` may belong to a token before it. No symbol of Lean joins these brackets to it."""
    return i > 0 and not src[i - 1].isspace() and src[i - 1] not in "([{⟨,"


def _cuts(src: str, i: int, end: int) -> Iterator[int]:
    """Where a name from `i` to `end` that follows a symbol without a space may belong to that symbol in part."""
    if i == 0 or src[i - 1].isspace():
        return
    yield from (k for k in range(i + 1, end) if src[k] == "'")
    if src[end - 1] == "r" and end - 1 > i and re.compile('#*"').match(src, end):
        yield end - 1
    if src[i - 1] == "#" and (w := _ENDS_WATCHED.search(src[i:end])) is not None and w.start():
        yield i + w.start()


def code_only(src: str, symbols: Iterable[str] = ()) -> str:
    """`symbols`: those of `own_symbols` for the other files of the target, since a notation holds where it is imported."""
    n = len(src)
    starts: dict[str, list[str]] = {}
    for s in {*_SYMBOLS, *own_symbols(src), *symbols}:
        starts.setdefault(s[0], []).append(s)
    jsx = "Jsx" in src
    shown = bytearray(n)                # 0 hidden, 1 an x, 2 as it stands
    spaced: set[int] = set()
    todo: list[_State] = [(0, ())]
    seen: set[_State] = set(todo)

    def show(a: int, b: int, how: int = 2) -> None:
        for k in range(a, b):
            shown[k] = max(shown[k], how)

    while todo:
        i, holes = todo.pop()
        m = _TOKEN.match(src, i)
        if m is None:                   # the end of the text; its last branch matches any character
            continue
        kind, end = str(m.lastgroup), m.end()
        after: list[_State] = []
        if kind == "line":
            after.append((end, holes))
        elif kind == "block":
            after.append((_block_end(src, i), holes))
        elif kind in ("raw", "marks"):
            close = src.find('"' + m.group("marks"), end)
            after.append((n if close < 0 else close + 1 + len(m.group("marks")), holes))
            if _glued(src, i):
                after.append((i + 1, holes))
        elif kind == "string":
            body = _STRING.match(src, end)
            after.append((body.end() + 1 if body is not None else n, holes))
            after += _after_piece(src, end, holes)
        elif kind == "char":
            after.append((end, holes))
            if _glued(src, i):
                after.append((i + 1, holes))
        elif kind in ("name", "quoted"):
            for q in _PARTS.finditer(m.group()):
                a, b = i + q.start(), i + q.end()
                if not q.group().startswith("«"):
                    show(a, b)
                elif q.group().endswith("»") and re.fullmatch(_WORD, q.group()[1:-1]):
                    show(a + 1, b - 1)
                else:
                    show(a, b, 1)
            if _HAS_WATCHED.search(m.group().lstrip("`")):
                spaced |= {i, end}
            after += [(end, holes), *((k, holes) for k in _cuts(src, i, end))]
        elif kind == "number":
            show(i, end)
            spaced.add(end)
            digits = _DIGITS.match(src, i)
            after += [(end, holes), (digits.end() if digits is not None else end, holes)]
        elif kind == "other" and m.group() == "}" and holes and holes[-1] == 0:
            after += _after_piece(src, end, holes[:-1])
        else:
            if kind == "other":
                show(i, end)
                if holes and m.group() in ("{", "}"):
                    holes = (*holes[:-1], holes[-1] + (1 if m.group() == "{" else -1))
                if jsx and m.group() in (">", "}") and (text := _JSX_TEXT.match(src, end)) is not None:
                    after.append((text.end(), holes))
            after.append((end, holes))
            if m.group() == "''" and _glued(src, i):        # `x[0]''"'`: the symbol `]'` and a character
                after.append((i + 1, holes))
        if kind not in ("space", "line", "block"):
            for s in starts.get(src[i], ()):
                if src.startswith(s, i):
                    show(i, i + len(s))
                    after.append((i + len(s), holes))
        for state in after:
            if state not in seen:
                seen.add(state)
                todo.append(state)
        if len(seen) > 8 * n + 1000:    # too many readings to follow: nothing is certain, so nothing is hidden
            return re.sub("|".join(WATCHED), r" \g<0> ", src)

    out: list[str] = []
    for k, c in enumerate(src):
        if k in spaced:
            out.append(" ")
        out.append(c if c == "\n" or shown[k] == 2 else "x" if shown[k] else " ")
    return "".join(out)
