"""What of a Lean source is code: the one reader G1 and G2 share.

How Lean splits a text depends on the symbols and macros in force at each place, which the text alone does not show. Two
earlier versions of this file tried to be right about every text, and each was misled by the next one. This one decides
only what is plain, and leaves the rest to Lean:

1. A file is PLAIN if every comment, string and character literal in it begins where no symbol could swallow its first
   character, holds nothing a macro could take for code, and if no file of the target declares syntax that could change
   that. `scan` reads such a file; whatever it is not sure of it names as a doubt, and one doubt makes the file not plain.
2. A file that is not plain is read by Lean itself, with the file's own imports (tree_body.lean), and the words of its
   syntax trees are the code.
3. If Lean cannot do that (no toolchain, imports not built, an error in the file, no time left), there is no reading, and
   the gate refuses the file with that reason.

`read_all` does the three steps for the files of a target. A false doubt costs seconds of Lean; a missing one hides code.
So a new rule here may add doubts, and may remove one only for a form that every reading of Lean takes the same way.

Assumed of the pinned Lean and Mathlib (tests/test_lean_text.py asks Lean for its table of symbols): no symbol of theirs
holds a quote or a comment mark, begins with `.` or `!` and has a letter, or begins with a bracket and ends in `-` or `/`.
Not covered: code that a program builds
while the file is elaborated. G2's audit of what was built and G3's kernels do not read text.

This file and tree_body.lean are outside every G3 reuse key: G3 does not use them."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unicodedata
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from gates.common import CUSTODES, GATES, lean_env

# the letters of a name (Init/Meta/Defs.lean, isLetterLike and isSubScriptAlnum)
_LETTER = ("\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1\u03a2\u03a4-\u03a9\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f"
           "\U0001d49c-\U0001d59f\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f")
_WORD = f"[A-Za-z_{_LETTER}][A-Za-z0-9_'!?{_LETTER}\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c]*"
_PART = f"(?:{_WORD}|«[^»\n]*»)"
_NAME = re.compile(f"{_PART}(?:\\.{_PART})*")
_PARTS = re.compile("«[^»]*»|[^«]+")
_NUMBER = re.compile(r"[0-9][0-9A-Za-z_]*")
_CHAR = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^\\'])'", re.DOTALL)
_STRING = re.compile(r'(?:\\.|[^"\\])*', re.DOTALL)
_PIECE = re.compile(r'(?:\\.|[^"\\{])*', re.DOTALL)
_BLOCK = re.compile(r"/-|-/")
_SPACE = " \t\r\n"
_OPEN = _SPACE + "([{⟨,"            # after one of these a new symbol begins
# the words the gates search for
WATCHED = ("sorry", "admit", "native_decide", "axiom", "implemented_by", "extern", "unsafe", "skipKernelTC",
           "ofReduceBool", "trustCompiler", "set_option", "maxHeartbeats", "unlock_limits")
_ANY_WATCHED = re.compile("|".join(WATCHED))
# Words that declare syntax, or run a program that could, while the file is elaborated.
_SYNTAX = frozenset(("notation notation3 infix infixl infixr prefix postfix macro macro_rules syntax declare_syntax_cat elab "
                     "elab_rules by_elab rawIdent leading_parser trailing_parser ParserDescr TrailingParserDescr addToken "
                     "addParserTokens addParser parserExtension run_cmd run_elab run_meta initialize builtin_initialize").split())
# The declarations of syntax that are plain: one symbol, whose string shows all there is to it.
_SYMBOL = r"[^\s\"'\\{}«»()\[\]⟨⟩,]+(?<![-/])"
_PLAIN_SYNTAX = re.compile(r"(?:notation|infix[lr]?|prefix|postfix|macro)(?::[a-z0-9]+)?[ \n]+"
                           rf'"(?! *(?:--|/-)) *(?P<symbol>{_SYMBOL}) *"[ \n]*(?::[ \n]*(?:term|tactic|command)[ \n]*)?=>')
# what changes how comments and text are read, from the imports: ProofWidgets' JSX, and doc comments in the Verso format
_MODES = frozenset(("Jsx", "verso"))
LEAN_SECONDS = 1800                 # for one file, as for one audit (common.py)


@dataclass
class Scan:
    """The code of a source as the simple reader has it, and why that may be wrong (`doubts`; empty: it is certain).
    `mask` is as long as the source; in `code` a watched word has a space on both sides, since Lean needs none."""
    mask: str
    code: str
    doubts: list[str] = field(default_factory=list[str])


class _Scanner:
    def __init__(self, src: str) -> None:
        self.src, self.n = src, len(src)
        self.shown = [c if c == "\n" else " " for c in src]
        self.spaced: set[int] = set()
        self.doubts: list[str] = []

    def doubt(self, i: int, why: str) -> None:
        self.doubts.append(f"line {self.src.count(chr(10), 0, i) + 1}: {why}")

    def show(self, a: int, b: int) -> None:
        self.shown[a:b] = self.src[a:b]

    def fresh(self, i: int) -> bool:
        """Whether a new symbol begins at `i` for certain."""
        return i == 0 or self.src[i - 1] in _OPEN

    def block(self, i: int) -> int:
        """The end of the block comment that begins at `i`. Lean steps over the character after `/-`, and after `/--` and
        `/-!` it reads space and comments first; so a mark right there is read otherwise than it looks."""
        src, doc = self.src, self.src[i + 2:i + 3] in ("-", "!")
        body = src[i + (3 if doc else 2):i + 200].lstrip(_SPACE) if doc else src[i + 2:i + 4]
        if body.startswith(("-", "/")):
            self.doubt(i, "a comment that begins with a mark")
        depth, end = 1, i + 3
        while depth:
            m = _BLOCK.search(src, end)
            if m is None:
                self.doubt(i, "a comment that does not end")
                return self.n
            depth, end = depth + (1 if m.group() == "/-" else -1), m.end()
        return end

    def string(self, i: int) -> int:
        """The end of the plain string that begins at `i`. Any macro may take it for an interpolated one, so its braces
        must hold nothing that would then be code, or would end it elsewhere."""
        m = _STRING.match(self.src, i + 1)
        end = m.end() if m is not None else self.n
        if end >= self.n:
            self.doubt(i, "a string that does not end")
            return self.n
        text = re.sub(r"\\.", "  ", self.src[i + 1:end], flags=re.DOTALL)
        for hole in re.split(r"\{", text)[1:]:
            code, closed, _ = hole.partition("}")
            if not closed or re.search("--|/-|['«]", code) or _ANY_WATCHED.search(code):
                self.doubt(i, "a string with a brace that may hold code")
                break
        return end + 1

    def interpolated(self, i: int) -> int:
        """The end of the string that begins at `i` after `s!`, `m!` or `f!`: text, and code in braces."""
        while True:
            m = _PIECE.match(self.src, i + 1)
            i = m.end() if m is not None else self.n
            if i >= self.n:
                self.doubt(self.n, "a string that does not end")
                return self.n
            if self.src[i] == '"':
                return i + 1
            i = self.code(i + 1, inner=True)            # the place of the closing brace
            if i >= self.n:
                return self.n

    def name(self, i: int) -> int:
        """The name that begins at `i`, shown part by part. A quoted part is shown without its quotes if it is a
        word (`«axiom»` is the name `axiom`), else as x's."""
        m = _NAME.match(self.src, i)
        assert m is not None
        found = False
        for q in _PARTS.finditer(m.group()):
            a, b, part = i + q.start(), i + q.end(), q.group()
            if part.startswith("«"):
                part, a, b = part[1:-1], a + 1, b - 1
                if re.search("[\"'«]|--|/-|-/", part):
                    self.doubt(i, "a quoted name with a mark in it")
            if a > i + q.start() and re.fullmatch(f"{_WORD}(?:\\.{_WORD})*", part) is None:
                self.shown[a:b] = "x" * (b - a)         # `«sorry, not a word»` is one name, and none of its words
                continue
            self.show(a, b)
            for w in re.split(r"\.", part):
                found = found or w in WATCHED
                if w in _MODES:
                    self.doubt(i, f"`{w}`: text is read by rules of its own")
        if found:
            self.spaced |= {i, m.end()}
        elif _ANY_WATCHED.search(m.group()) and i > 0 and self.src[i - 1] not in _SPACE + "(" and not (
                self.src[i - 1] in ".!" and self.fresh(i - 1)):         # `| .axiomInfo v`, `!unsafeOrPartial c`
            self.doubt(i, f"`{m.group()}` right after another symbol")
        if self.src[m.end():m.end() + 1] == '"':        # `r"`, or a macro of one of the imports
            if m.group() in ("s!", "m!", "f!") and self.fresh(i):
                return self.interpolated(m.end())
            self.doubt(i, "a string right after a name")
        return m.end()

    def code(self, i: int, inner: bool = False) -> int:
        """Read code from `i` to the end, or (`inner`) to the closing brace of a string's code, whose place is given."""
        src, depth = self.src, 0
        while i < self.n:
            c, two = src[i], src[i:i + 2]
            if c in _SPACE:
                i += 1
            elif two in ("--", "/-"):
                if not self.fresh(i):
                    self.doubt(i, "a comment right after a symbol")
                i = self.block(i) if two == "/-" else src.find("\n", i) % (self.n + 1)      # -1: the end
            elif c == '"':
                if not self.fresh(i):
                    self.doubt(i, "a string right after a symbol")
                i = self.string(i)
            elif c == "'" and (m := _CHAR.match(src, i)) is not None:
                if self.fresh(i):
                    i = m.end()
                else:
                    if m.group()[1] in "\"\\«-/":
                        self.doubt(i, "a character right after a symbol")
                    self.show(i, i + 1)
                    i += 1
            elif _NAME.match(src, i) is not None:
                i = self.name(i)
            elif (m := _NUMBER.match(src, i)) is not None:
                self.show(i, m.end())
                if _ANY_WATCHED.search(m.group()):      # `1axiom` is a number and a word
                    self.doubt(i, "a word right after a number")
                i = m.end()
            else:
                if c == "«" or c.isspace() or unicodedata.category(c) in ("Cc", "Cf"):
                    self.doubt(i, f"the character U+{ord(c):04X}")
                if inner and c == "}" and depth == 0:
                    return i
                depth += (c == "{") - (c == "}")
                self.show(i, i + 1)
                i += 1
        if inner:
            self.doubt(self.n, "code in a string that does not end")
        return self.n


def scan(src: str) -> Scan:
    """The simple reader. Comments, strings and character literals become spaces; line breaks stay."""
    s = _Scanner(src)
    s.code(0)
    code = "".join((" " if k in s.spaced else "") + c for k, c in enumerate(s.shown)) + " "
    if not code.isascii() and len(_ANY_WATCHED.findall(unicodedata.normalize("NFKC", code))) != len(_ANY_WATCHED.findall(code)):
        s.doubts.append("a word in raised or lowered letters")          # `0ˢᵒʳʳʸ` (Mathlib's superscripts)
    return Scan("".join(s.shown), code, s.doubts)


def odd_syntax(src: str, seen: Scan) -> list[str]:
    """The declarations of syntax in a source that could change how a text is read. In a source that is certain only its
    code is searched, else all of it."""
    return [f"line {src.count(chr(10), 0, m.start()) + 1}: `{m.group()}`" for m in _NAME.finditer(src if seen.doubts else seen.mask)
            if any(p in _SYNTAX or p.endswith("_parser") for p in re.split("[.«»]", m.group()))
            and _PLAIN_SYNTAX.match(src, m.start()) is None]


@dataclass
class Read:
    """The code of one file, or why there is none (`refused`). `why`: what makes the file not plain; empty if it is."""
    code: str
    why: str = ""
    refused: str = ""


def by_lean(path: Path, host: Path) -> Read:
    """Lean's own reading of a file, in the Lake environment of the project `host`."""
    env = lean_env() | {"CUSTODES_TREE_FILE": str(path.resolve())}
    try:
        r = subprocess.run(["lake", "env", "lean", str(GATES / "tree_body.lean")], cwd=host, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=LEAN_SECONDS, env=env)
    except subprocess.TimeoutExpired:
        return Read("", refused=f"Lean was not done after {LEAN_SECONDS} s")
    except OSError as e:
        return Read("", refused=f"Lean did not start ({e})")
    lines: dict[int, list[str]] = {}
    ends = 0
    for row in r.stdout.splitlines():
        if row.startswith("CUSTODES_TREE {"):
            word = json.loads(row.removeprefix("CUSTODES_TREE "))
            lines.setdefault(max(1, int(word["line"])), []).append(str(word["text"]).replace("\n", " "))
        ends += row.startswith("CUSTODES_TREE_END ")
    out = r.stdout + r.stderr
    if r.returncode != 0 or ends != 1 or "PANIC" in out:
        said = next((x for x in out.splitlines() if "error" in x or "PANIC" in x), out.strip()[-300:] or "no output")
        return Read("", refused=f"exit code {r.returncode}: {said[:400]}")
    return Read("\n".join(" ".join(lines.get(k, [])) for k in range(max(lines, default=0) + 1)[1:]) + "\n")


def _imported(files: Mapping[Path, str]) -> list[Path]:
    """The files of the checkout's own library, for a target that imports it from outside."""
    lib = CUSTODES / "lean" / "Custodes"
    if any(p.is_relative_to(lib) for p in files) or not any(re.search(r"^\s*(?:public )?import +Custodes\b", s, re.M) for s in files.values()):
        return []
    return sorted(lib.rglob("*.lean"))


def _odd_project(host: Path | None) -> str:
    """An option of the Lake project that changes how every file is read. tree_body.lean does not know the project's
    options, so it cannot help."""
    for name in ("lakefile.toml", "lakefile.lean"):
        if host is not None and (host / name).is_file() and "verso" in (host / name).read_text(encoding="utf-8"):
            return f"{name} of the project names the Verso format of comments"
    return ""


def read_all(files: Mapping[Path, str], host: Path | None, lean: Callable[[Path, Path], Read] = by_lean) -> dict[Path, Read]:
    """The code of every file of a target. `host`: the Lake project whose environment has their imports."""
    seen = {p: scan(src) for p, src in files.items()}
    odd = [f"{p.name}, {x}" for p, src in files.items() for x in odd_syntax(src, seen[p])]
    for p in _imported(files):
        src = p.read_text(encoding="utf-8")
        odd += [f"{p.name}, {x}" for x in odd_syntax(src, scan(src))]
    if project := _odd_project(host):
        return {p: Read("", project, "it does not know the options of the project") for p in files}
    out: dict[Path, Read] = {}
    for p, s in seen.items():
        why = s.doubts[0] if s.doubts else f"the target declares syntax of its own ({odd[0]})" if odd else ""
        out[p] = Read(s.code if not why else "", why)
    rest = [p for p, r in out.items() if r.why]

    def one(p: Path) -> Read:
        return lean(p, host) if host is not None else Read("", refused="no Lean project to read it with")
    with ThreadPoolExecutor(max_workers=2) as ex:
        for p, r in zip(rest, ex.map(one, rest)):
            out[p] = Read(r.code, out[p].why, r.refused)
    return out


def read_text(src: str, host: Path | None, lean: Callable[[Path, Path], Read] = by_lean) -> Read:
    """The same for a source that is not a file of a target (what an emitter wrote)."""
    s = scan(src)
    if not s.doubts and not odd_syntax(src, s):
        return Read(s.code)
    with tempfile.TemporaryDirectory(prefix="custodes-text-") as d:
        p = Path(d) / "Source.lean"
        p.write_text(src, encoding="utf-8", newline=os.linesep if "\r\n" in src else "")
        return read_all({p: src}, host, lean)[p]


def host_of(root: Path, lean: Mapping[str, object]) -> Path:
    """The Lake project a target's files are read in: its own, or the checkout's for a target of single files."""
    project = lean.get("project")
    return root / project if lean.get("mode", "project") == "project" and isinstance(project, str) else CUSTODES / "lean"


def refusal(where: str, r: Read) -> str:
    return f"unreadable: {where}: not plain ({r.why}), and Lean did not read it: {r.refused}"
