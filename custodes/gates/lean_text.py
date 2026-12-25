"""Where the words the gates look for stand in a Lean source: the one reader G1 and G2 share.

Three earlier versions of this file took comments and strings out of a text and searched the rest. How Lean splits a text
depends on the symbols and macros in force at each place, so every one of them could be made to take out a word that was
code. This one takes nothing out:

1. RAW. The unchanged text is searched for the words (`WATCHED`), also as part of a longer name. A file without one is
   clean, whatever its comments, strings and symbols are. Letters that Lean or Mathlib may read as plain ones (raised,
   lowered, full width) count as the plain ones.
2. LEAN. Of a file with a word, Lean itself, with the file's own imports, says for each place whether it lies in a comment,
   in a literal or in code (place_body.lean, by positions). What it does not place for certain in a comment or a literal
   is code. A longer name that is code (`#print axioms`, `sorry_free`) is not the word, if Lean's own reader of names says
   where the name begins and ends.
3. If Lean cannot read the file (no toolchain, imports not built, an error in the file, no time or memory left), the gate
   refuses it with that reason.

A signed answer of Lean is stored in the receipt store of the audits, under the hashes of the text, of the compiler, of the
project's Lake files and of this reader; it counts only while every module the file imports, at any depth, has the bytes it
had. So an unchanged file is asked about once. The rules are those of the audit receipts (common.py): without signing
nothing is reused, a signature that does not verify is an error, and a cold run asks again.

What no search of the text can see: a word that a program puts together while the file is elaborated (`"ax" ++ "iom"` parsed
by a macro), a word inside a string or comment that a program of the file reads and runs, or an effect that has another
name (`Lean.Elab.Command.elabCommand` with a tree built by hand). For axioms, `sorry` and native_decide G2's audit of the
compiled environment and G3's kernels stand behind this; they do not read text. A HEARTBEAT LIMIT RAISED IN THAT WAY IS
FOUND BY NOTHING: the compiled file does not record the limits its proofs were checked under. Reading a file runs its
programs, as building it does: a source written to attack this reader from inside Lean is outside what it can answer for.

The number of a limit is the one `set_option` is given in the text. A file that has, or imports, a macro or an elaborator of
its own on `set_option` gets no number, since that may set another one. Nor does a `set_option` in a quotation, in a stretch
of which Lean keeps several readings, or inside a command, tactic or term that the project itself has a macro or an
elaborator for; and if it has one for a command, tactic or term of Lean or of a package that is more than a word, no number
of the file counts. The macros of its packages count as harmless there. A package is one that lake-manifest.json names with a
web address and a commit; what is required from a folder, or lies behind a link in or below the folder of the packages, is
the project's own, even Mathlib. That the folder of a package holds what the manifest says is not looked at here (G7 compares
the commits), and nobody compares the address: a repository of the project's own passes for a package if the manifest gives
it a web address, also by a `packagesDir` in the project or a name with `..`. A project that puts its own source into that
folder, or its build folder where the package has a file of the same name, passes for the package. The sources of a package
are looked for at its top, so the modules of one with a srcDir count as the project's. An attribute, a tactic or a term of
the file that runs a program beside the `set_option` (`run_tac`) is a program as above. Mathlib's `#count_heartbeats in` and
`guard_min_heartbeats in` set the limit to 0 for one command, so their names are watched like `unlock_limits`.

OPEN: a proof that is stored where it is written and run elsewhere, as the default of an argument or of a field
(`(h : True := by set_option ... in ..)`) or in a `notation`. Its number counts, though a command of the project's own that
uses it later may bring a macro on `set_option`. Measured: the option was 0 there, but the limit that stops Lean stayed that
of the command, 200000. The same holds for a step of the project's own in the simproc language of `sym =>`.

What would close the rest is not built: place_body.lean could report the limit in force at each command, for every file and
not only for those with a word.

This file and place_body.lean are outside every G3 reuse key: G3 does not use them."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import unicodedata
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from gates import common
from gates.common import CUSTODES, GATES, GateError, Table, lean_env

# the words that set a heartbeat limit (G2): the option, and the commands that lift it, of Lean and of Mathlib
LIMITS = ("maxHeartbeats", "unlock_limits", "count_heartbeats", "guard_min_heartbeats")
# every word a gate looks for: the forbidden ones of G1, and those
WATCHED = ("sorry", "admit", "native_decide", "axiom", "implemented_by", "extern", "unsafe", "skipKernelTC",
           "ofReduceBool", "trustCompiler", *LIMITS)
LEAN_SECONDS = 1800                 # for one file, as for one audit (common.py)
LEAN_MB = 12288                     # memory of one Lean process
LEAN_JOBS = 3                       # processes at a time
BODY = GATES / "place_body.lean"
_WEB = re.compile(r"(?:https?|ssh|git)://|[\w.-]+@[\w.-]+:")      # an address of git that is no folder


@dataclass(frozen=True)
class Hit:
    """One place of a watched word in the text of a file; `start` and `stop` count bytes, as Lean does."""
    word: str
    line: int
    start: int
    stop: int


@dataclass(frozen=True)
class Found:
    """A watched word that is code. `value`: the number `set_option` gives it, else empty."""
    word: str
    line: int
    value: str = ""


@dataclass
class Answer:
    """What Lean says of one file: a row of place_body.lean for every hit, and the modules it imports; or why nothing."""
    places: list[Table] = field(default_factory=list[Table])
    modules: list[list[str]] = field(default_factory=list[list[str]])
    refused: str = ""


@dataclass
class Read:
    """The words of one file that are code. `asked`: whether the raw text has any of them. `refused`: why there is no
    answer; `found` then holds every hit, since a word that is not placed counts as code."""
    found: list[Found] = field(default_factory=list[Found])
    asked: bool = False
    refused: str = ""


Lean = Callable[[Path, str, "list[Hit]", Path], Answer]


def source(path: Path) -> str:
    """The text of a file as it is; `Path.read_text` would change its line breaks."""
    return path.read_bytes().decode("utf-8")


def raw_hits(text: str, words: Collection[str] = WATCHED) -> list[Hit]:
    """Every place where one of the words stands in the text, whatever is around it."""
    plain = text
    at: list[int] = []                      # for each letter of `plain`, the character of the text it comes from
    if not text.isascii():
        letters: list[str] = []
        for k, c in enumerate(text):
            for x in c if c.isascii() else unicodedata.normalize("NFKC", c):
                letters.append(x)
                at.append(k)
        plain = "".join(letters)
    out: list[Hit] = []
    k = byte = line = 0                     # how far the text is counted
    for a, word in sorted((m.start(), w) for w in words for m in re.finditer(re.escape(w), plain)):
        first, last = (a, a + len(word) - 1) if not at else (at[a], at[a + len(word) - 1])
        byte, line, k = byte + len(text[k:first].encode()), line + text.count("\n", k, first), first
        out.append(Hit(word, line + 1, byte, byte + len(text[first:last + 1].encode())))
    return out


def packages(host: Path) -> list[str]:
    """The folders of the packages that are not the project's own: those its lake-manifest.json names with a web address and a
    commit. One required from a folder is the project's, wherever it lies, and so is everything in a folder around it. One
    that is a link, or lies behind one, may lead into the project; only the folder of all packages may be a link, wherever
    it leads."""
    p = host / "lake-manifest.json"
    try:
        doc: Table = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except ValueError:                      # Lake refuses the project then
        return []
    rows: list[Table] = doc.get("packages") or []
    at = (host / (doc.get("packagesDir") or ".lake/packages")).resolve()
    own = [host.resolve(), *((host / str(x.get("dir", ""))).resolve() for x in rows if x.get("type") != "git")]
    out = [Path(os.path.normpath(at / re.sub("[«»]", "", str(x.get("name"))) / str(x.get("subDir") or ""))) for x in rows
           if x.get("type") == "git" and _WEB.match(str(x.get("url"))) and re.fullmatch("[0-9a-f]{40}", str(x.get("rev")))]
    return [str(d) for d in out if d == d.resolve() and not any(o.is_relative_to(d) for o in own)]


def by_lean(path: Path, text: str, hits: list[Hit], host: Path) -> Answer:
    """Lean's own answer, in the Lake environment of the project `host`."""
    with tempfile.TemporaryDirectory(prefix="custodes-place-") as d:
        request, answer = Path(d) / "request.json", Path(d) / "answer.json"
        request.write_text(json.dumps({"file": str(path.resolve()), "text": text, "at": [[h.start, h.stop] for h in hits],
                                       "answer": str(answer), "packages": packages(host)}), encoding="utf-8")
        try:
            r = subprocess.run(["lake", "env", "lean", f"-M{LEAN_MB}", str(BODY)], cwd=host, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=LEAN_SECONDS,
                               env=lean_env() | {"CUSTODES_PLACE_REQUEST": str(request)})
        except subprocess.TimeoutExpired:
            return Answer(refused=f"Lean was not done after {LEAN_SECONDS} s")
        except OSError as e:
            return Answer(refused=f"Lean did not start ({e})")
        out = r.stdout + r.stderr
        if r.returncode != 0 or not answer.is_file() or "PANIC" in out:
            said = next((x for x in out.splitlines() if "error" in x or "PANIC" in x), out.strip()[-300:] or "no output")
            return Answer(refused=f"exit code {r.returncode}: {said[:400]}")
        doc: Table = json.loads(answer.read_text(encoding="utf-8"))
    if doc["bytes"] != len(text.encode()) or [p["at"] for p in doc["places"]] != [[h.start, h.stop] for h in hits]:
        return Answer(refused="Lean answered for another text")
    # relative to the project, so that a checkout elsewhere with the same modules finds the answer
    return Answer(doc["places"], [[name, os.path.relpath(p, host)] for name, p in doc["modules"]])


# ------------------------------------------------------------------------------------------------- stored answers

def _sha(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


def _sha_file(p: Path) -> str:
    if not p.is_file():
        return "absent"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _lean_binary(host: Path) -> Path:
    try:
        r = subprocess.run(["elan", "which", "lean"], cwd=host, capture_output=True, text=True, env=lean_env(), timeout=60)
    except OSError:
        return Path("absent")
    return Path(r.stdout.strip() or "absent")


class Store:
    """The signed answers, for one run of a gate and one project. The bytes of a module are hashed once in a run."""

    def __init__(self, host: Path) -> None:
        self.host, self.on = host, common.reuse_possible() or common.record_possible()
        self.sums: dict[str, str] = {}
        self.lock = threading.Lock()
        self.project: list[list[str]] = []
        if self.on:
            files = {f"lake:{n}": host / n for n in ("lakefile.toml", "lakefile.lean", "lake-manifest.json", "lean-toolchain")}
            files |= {"gate:place_body.lean": BODY, "gate:lean_text.py": Path(__file__).resolve()}
            files["bin:lean"] = _lean_binary(host)
            self.project = [["kind", "leantext/1"], *([k, _sha_file(p)] for k, p in files.items())]

    def inputs(self, text: str) -> list[list[str]]:
        return [["text", _sha(text)], *self.project]

    def imports(self, modules: list[list[str]]) -> str:
        """One hash over the bytes of these modules, in every part Lean wrote of each."""
        def one(p: str) -> str:
            parts = [q for q in (self.host / (p + end) for end in ("", ".server", ".private")) if q.is_file()]
            return _sha(json.dumps([[q.name, _sha_file(q)] for q in parts]))
        with self.lock:
            new = [p for _, p in modules if p not in self.sums]
            with ThreadPoolExecutor(max_workers=LEAN_JOBS) as ex:
                self.sums.update(zip(new, ex.map(one, new)))
        return _sha(json.dumps([[name, self.sums[p]] for name, p in modules]))

    def lookup(self, text: str) -> Answer | None:
        doc = common.audit_receipt_lookup(common.audit_key(self.inputs(text)))
        if doc is None:
            return None
        modules = self.modules(doc["modules"])
        if modules is None or self.imports(modules) != doc["imports"]:      # an import has changed, or is gone
            return None
        return Answer(doc["places"], modules)

    def modules(self, name: str) -> list[list[str]] | None:
        """The list of modules with this hash. Many files import the same thousands, so it is kept once beside them."""
        p = common.AUDIT_STORE / f"leantext-modules-{name}.json"
        raw = p.read_text(encoding="utf-8") if p.is_file() else ""
        out: list[list[str]] | None = json.loads(raw) if _sha(raw) == name else None
        return out

    def store(self, text: str, a: Answer) -> None:
        if not common.record_possible():
            return
        raw = json.dumps(a.modules, separators=(",", ":"))
        doc = {"places": a.places, "modules": _sha(raw), "imports": self.imports(a.modules)}
        common.audit_receipt_store(common.audit_key(self.inputs(text)), self.inputs(text), doc)
        if common.AUDIT_STORE.is_dir() and self.modules(_sha(raw)) is None:
            p = common.AUDIT_STORE / f"leantext-modules-{_sha(raw)}.json"
            tmp = p.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
            tmp.write_text(raw, encoding="utf-8")
            tmp.replace(p)


# ------------------------------------------------------------------------------------------------------- reading

def _odd_project(host: Path) -> str:
    """An option of the Lake project that changes how every file is read. place_body.lean does not know the project's
    options, so it cannot help."""
    for name in ("lakefile.toml", "lakefile.lean"):
        if (host / name).is_file() and "verso" in (host / name).read_text(encoding="utf-8"):
            return f"{name} of the project names the Verso format of comments"
    return ""


def _found(h: Hit, place: Table) -> Found | None:
    """The word, if this place of it is code and not a longer name."""
    if place["is"] in ("comment", "literal") or place["is"] == "code" and "name" in place and h.word not in place["name"]:
        return None
    return Found(h.word, h.line, str(place.get("value", "")))


# What common.py and g4_registry.py put into the fragments they splice, for reading a fragment alone.
_FILL = {"{{FILEMODE}}": "false", "{{MAIN}}": "false", "{{ROOTS}}": "[]", "{{HASH_ROOTS}}": "[]", "{{NAMES}}": "[]", "{{TAGS}}": "[]"}


def spliced(text: str) -> str:
    """A declared fragment (`templates` of a target) as Lean gets it: after `import Lean`, on its own lines."""
    for mark, value in _FILL.items():
        text = text.replace(mark, value)
    return "import Lean " + text


def read_all(files: Mapping[Path, str], words: Collection[str], host: Path | None, lean: Lean = by_lean,
             fragments: Collection[Path] = ()) -> dict[Path, Read]:
    """Which of `words` are code in each file. `host`: the Lake project whose environment has their imports; `fragments`:
    the files among them that are no source of their own."""
    out: dict[Path, Read] = {}
    todo: dict[Path, tuple[str, list[Hit]]] = {}
    for p, text in files.items():
        text = text.replace("\r\n", "\n")       # as Lean does before it counts places
        hits = raw_hits(text)
        out[p] = Read(asked=any(h.word in words for h in hits))
        if out[p].asked:
            if p in fragments and "{{" in text:
                text = spliced(text)
                if [(h.word, h.line) for h in raw_hits(text)] != [(h.word, h.line) for h in hits]:
                    raise GateError(f"{p}: the fragment has other words once it is filled in")
                hits = raw_hits(text)
            todo[p] = text, hits
    if not todo:
        return out
    odd = _odd_project(host) if host is not None else "no Lean project to read it with"
    store = Store(host) if host is not None and not odd else None

    def one(p: Path) -> Answer:
        text, hits = todo[p]
        if host is None or store is None:
            return Answer(refused=odd)
        a = store.lookup(text) if store.on else None
        if a is None:
            a = lean(p, text, hits, host)
            if store.on and not a.refused:
                store.store(text, a)
        return a
    with ThreadPoolExecutor(max_workers=LEAN_JOBS) as ex:
        for p, a in zip(todo, ex.map(one, todo)):
            hits = todo[p][1]
            if not a.refused and len(a.places) != len(hits):
                a = Answer(refused="Lean did not answer for every place")
            places = a.places if not a.refused else [{"is": "unknown"}] * len(hits)
            out[p].refused = a.refused
            out[p].found = [f for h, x in zip(hits, places) if h.word in words and (f := _found(h, x)) is not None]
    return out


def host_of(root: Path, lean: Mapping[str, object]) -> Path:
    """The Lake project a target's files are read in: its own, or the checkout's for a target of single files."""
    project = lean.get("project")
    return root / project if lean.get("mode", "project") == "project" and isinstance(project, str) else CUSTODES / "lean"


def refusal(where: str, r: Read) -> str:
    """Why a file is refused, and the first place of each word in it, all of which count as code."""
    if not r.found:
        return f"unreadable: {where}: {r.refused}"
    first = {f.word: f.line for f in reversed(r.found)}
    words = ", ".join(f"{where}:{n}: forbidden token `{w}`" if w not in LIMITS else
                      f"{where}:{n}: `{w}`" for w, n in sorted(first.items(), key=lambda x: x[1]))
    return f"unreadable: {where}: Lean did not read it ({r.refused}), so each of its words counts as code: {words}"
