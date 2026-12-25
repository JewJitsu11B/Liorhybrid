"""The one way to the program `custodes-decide` (lean/CustodesDecide.lean), which makes G3's reuse and ledger decisions.

`ask` writes a batch of facts, starts the program and reads its answer. The answer is taken only if all of this holds:
exit code 0; the program shows that it was built from the files on disk, by the Lean version this checkout names; the last
line states the right counts; every line is one the question can give, in its place and number, one for each fact; and an
answer about a ledger line names the line that was asked about. Anything else, a missing program included, raises
`DecideError`, whose text says how to build it. There is no second way in Python: without an answer nothing counts.

What the facts and the answers mean is described in the header of lean/CustodesDecide.lean. The file reads and compares
text; it knows no rule about keys, kernels or modules. It is in the reuse keys (g3_replay._code_hash), with the Lean files
named in `KEYED`."""
from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

LEAN = Path(__file__).resolve().parents[2] / "lean"
EXE = LEAN / ".lake" / "build" / "bin" / "custodes-decide"     # a fixed path: PATH is never searched for it
HEAD = "custodes-decide/1"
# what the program is built from, in the order its first line shows them. KEYED are those that go into the reuse keys:
# ReleaseReuse.lean can only take answers away, in a release, so no verdict that was recorded rests on it.
SOURCES = ("Custodes/Policy/Reuse.lean", "Custodes/Policy/ReleaseReuse.lean", "Custodes/Policy/Kernels.lean",
           "CustodesDecide.lean")
KEYED = tuple(s for s in SOURCES if s != "Custodes/Policy/ReleaseReuse.lean")
BUILD = "lake build custodes-decide in lean/"
TIMEOUT = 900       # seconds; the largest unit (205,622 keys, 25 December 2026) took under 2

_N = r"[0-9]{1,18}"
_REUSE = rf"not-certified|revoked|(?:not-listed|not-reusable|late) {_N}|file"
_VERDICT = rf"pass|fail|killed {_N}"
_YES = "yes|no"
_WORDS = {"N": rf"hit {_N}|{_REUSE}", "C": "ok|not-axiom|content|not-theorem|not-reusable", "A": _YES,
          "M": "reused|replay-new|replay-known", "W": _N}
_SAID = {"copy": _YES, "lean": _VERDICT, "nanoda": _VERDICT, "export": _YES, "certify": _YES,
         "pathb": rf"pass|nothing|rejected|killed {_N}|missing {_N}(?: [^ ]+)+", "covered": _YES, "append": _YES,
         "record": f"altered|{_YES}", "cached": _YES, "unit": _YES, "keys": _YES}
_KERNELS = ("copy", "lean", "nanoda", "export", "certify")
# question -> the facts that are answered one by one, and what is said at the end
_ANSWERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "plan": ("N", ()), "keys": ("N", ("keys",)), "unit": ("NM", ("record", "cached", "unit")), "copy": ("CA", ("copy",)),
    "certify": ("", _KERNELS), "pathb": ("M", ("pathb", "covered")), "append": ("M", (*_KERNELS, "pathb", "covered", "append"))}


class DecideError(RuntimeError):
    """custodes-decide gave no answer that can be used."""

    def __init__(self, why: str) -> None:
        super().__init__(f"custodes-decide {why}; without its answer nothing counts as checked ({BUILD})")


@dataclass
class Answer:
    """The words for each N, C, A and M line of the batch, the places of the keys to certify, and what was said (V)."""
    words: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    write: list[int] = field(default_factory=list[int])
    said: dict[str, str] = field(default_factory=dict[str, str])

    def yes(self, what: str) -> bool:
        return self.said[what] == "yes"


# ------------------------------------------------------------------------------------------------- facts as text

def opt(x: object) -> str:
    return "-" if x is None else str(x)


def flag(x: bool) -> str:
    return "1" if x else "0"


def sha(x: object) -> str:
    """A hash field: `x` if it is one, else `-` (nothing recorded)."""
    return x if isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) else "-"


def counted(xs: Iterable[object]) -> str:
    """A count and the fields themselves."""
    fields = [str(x) for x in xs]
    return " ".join([str(len(fields)), *fields])


def name(parts: Iterable[str | int]) -> str:
    """A Lean name by its parts. What is not text or a number of the format is refused by the program."""
    return counted(f"s{p.encode('utf-8', 'surrogatepass').hex()}" if isinstance(p, str) else f"n{p}" for p in parts)


# ------------------------------------------------------------------------------------------------- asking

def not_ours(first: str) -> str:
    """Empty if the first line of an answer is that of a program built from the files on disk, else what differs."""
    version = (LEAN / "lean-toolchain").read_text(encoding="utf-8").strip().rpartition(":v")[2]
    texts = [(LEAN / s).read_bytes().hex() for s in SOURCES]
    if first == " ".join([HEAD, version, str(len(SOURCES)), *(x for s, t in zip(SOURCES, texts) for x in (s, t))]):
        return ""
    got = first.split(" ")
    if got[0] != HEAD or got[3::2] != list(SOURCES):
        return "is another program"
    if got[1] != version:
        return f"was built by Lean {got[1][:20]}, not {version}"
    return "was built from another " + ", ".join(s for s, t, g in zip(SOURCES, texts, got[4::2]) if t != g)


def ask(question: str, facts: Sequence[str], release: bool = False, cold: bool = False) -> Answer:
    """The answer of the program to `question` about `facts`, or DecideError. `cold`: a cold release was asked for."""
    lines = [f"{HEAD} {question} {flag(release)} {flag(cold)}", *facts]
    batch = "".join(x + "\n" for x in [*lines, f"END {len(lines)}"]).encode("utf-8", "surrogatepass")
    try:
        r = subprocess.run([str(EXE)], input=batch, capture_output=True, timeout=TIMEOUT, env={}, check=False)
    except FileNotFoundError as e:
        raise DecideError("is not built") from e
    except subprocess.TimeoutExpired as e:
        raise DecideError(f"gave no answer in {TIMEOUT} s") from e
    except OSError as e:
        raise DecideError(f"cannot be started ({e})") from e
    try:
        out = r.stdout.decode("utf-8").split("\n")
        ours = not_ours(out[0])
    except (UnicodeDecodeError, OSError) as e:
        raise DecideError(f"cannot be compared with its sources ({e})") from e
    if r.returncode < 0:
        raise DecideError(f"was ended by signal {-r.returncode}")
    if ours:
        raise DecideError(ours)
    if r.returncode != 0:
        raise DecideError(f"refuses the facts (exit {r.returncode}): {' '.join(out[1:])[:300]}")
    if out[-1] != "" or out[-2] != f"END {len(lines)} {len(out) - 3}":
        raise DecideError("gave an answer that is cut off or belongs to other facts")
    return _read(question, facts, out[1:-2], release and cold)


def _read(question: str, facts: Sequence[str], answer: list[str], cold: bool) -> Answer:
    """The lines of an answer, each checked against the fact it is about."""
    each, said = _ANSWERS[question]
    if question in ("pathb", "append") and not any(f.startswith("B ") for f in facts):
        said = tuple(x for x in said if x != "pathb")
    out = Answer({k: [] for k in "NCAM"})
    rest = iter(answer)

    def line(tag: str, words: str) -> str:
        got = next(rest, "")
        if not re.fullmatch(f"{tag} (?:{words})", got):
            raise DecideError(f"gave an answer that is not one to this question: {got[:80]!r} in the place of {tag}")
        return got[len(tag) + 1:]

    for tag in each:
        for f in facts:
            if not f.startswith(tag + " "):
                continue
            w = line(tag, _WORDS[tag] if tag != "N" or question != "plan" or not cold else f"withheld|{_REUSE}")
            if w.startswith("hit ") and w[4:] != f.split(" ", 2)[1]:
                raise DecideError(f"answers for ledger line {w[4:]}, where line {f.split(' ', 2)[1]} was asked about")
            out.words[tag].append(w)
    if question == "append":
        n = sum(f.startswith("N ") for f in facts)
        out.write = [int(line("W", _N)) for _ in range(sum(a.startswith("W ") for a in answer))]
        if out.write != sorted(set(out.write)) or any(i >= n for i in out.write):
            raise DecideError("names keys to record that were not asked about")
    out.said = {what: line(f"V {what}", _SAID[what]) for what in said}
    if next(rest, None) is not None:
        raise DecideError("gave more answers than there are facts")
    if out.write and not out.yes("append"):
        raise DecideError("names keys to record and says that nothing may be recorded")
    return out
