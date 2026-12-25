"""The one way from Python to the step decisions of the `custodiet` program (v0.1.9.1).

What becomes of a step that ran or could not run, of a restored certificate, of the G8 step, of a receipt, of the exit
code and of the reuse of a whole step is decided in Rust (rust/custodes-core/src/decide.rs), the copy that ships. The
proved version is Lean (lean/Custodes/Policy/StepStatus.lean and StepReuse.lean); tools/decide_match.py compares the
two for every input. This file finds the program, starts it, hands it the facts and reads its answers. It decides
nothing.

    program = Program()
    status, code = program.ask([Step(...), Exit(...)])
    program.problem     # empty, or why there was no usable answer

An answer counts only if all of this holds: the program was found and ended by itself with exit code 0 in time; its
reply has exactly the expected form; the hash of the decision table it computed from its own answers is the one in the
package data (data/step_decisions.json); there is one answer for each question; each answer repeats its question as it
was asked; and the answer is one the decision can give. Otherwise every answer is the failing one of its question
(`refusal`): a step is ERROR, or SKIP if it is record-only, because ERROR would count as a step that ran; a certificate
or receipt is refused; nothing is reused; the exit code is 1. There is no second way in Python. A `Program` that failed
once stays failed, so that no later answer makes the exit code of its run 0.

The hash shows an old or changed program. It does not show a forged one: whoever can replace the program can replace
this file too.

Standard library only, Python 3.10 syntax."""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from .schema import canonical, is_list, is_obj, loads

REFERENCE = Path(__file__).resolve().parent / "data" / "step_decisions.json"   # written by tools/decide_match.py
REFERENCE_SCHEMA = "custodes.step-decisions/1"
ASK = "custodes.decide/1"
ANSWERS = "custodes.decide.answers/1"
TIMEOUT_S = 60.0        # a batch takes well under a second; this is for a machine under load
STATUSES = ("PASS", "FAIL", "SKIP", "ERROR", "WAIVED", "REUSED")
HOW_IN_CHECKOUT = "To get it: `cargo build --locked --release -p custodes-cli` in the folder rust/ of the checkout"
HOW_INSTALLED = "To get it: `pip install --force-reinstall custodiet-scientiam`, which brings the program with the package"
MOST_INPUTS = 1_000_000     # of one block of the package data; a damaged number must not fill the memory
# What a damaged installation, file or reply can raise: a folder that may not be read or is gone, a loop of links
# (RuntimeError before Python 3.13), text nested too deep, a number that is too large, a Python without its own files.
# TypeError and AttributeError are not here: they are faults of the calling code and stay visible.
BROKEN = (OSError, ValueError, LookupError, ArithmeticError, RuntimeError, MemoryError, ImportError)


class DecideError(RuntimeError):
    """There is no usable answer."""


# ------------------------------------------------------------------------------------------------- the questions

class Question(ABC):
    """The facts of one decision. The defaults of the subclasses are the bad values: a fact that nobody established
    never helps."""
    block: ClassVar[str]

    @abstractmethod
    def facts(self) -> list[tuple[str, object]]:
        """Name and value of each fact, in the order of the decision table (the FIELDS line of the block)."""

    @abstractmethod
    def refusal(self) -> str:
        """The answer when there is no usable program."""

    def json(self) -> dict[str, object]:
        return {"block": self.block, **dict(self.facts())}

    def text(self) -> str:
        """The question as the decision table writes it."""
        return " ".join(_word(v) for _, v in self.facts())


def _word(value: object) -> str:
    return ("1" if value else "0") if isinstance(value, bool) else str(value)


def _set(order: Sequence[str], given: Iterable[str]) -> str:
    """What occurs, in the order of the table: number and order of the items do not count."""
    there = set(given)
    return " ".join(x for x in order if x in there) or "-"


@dataclass(frozen=True)
class G8Run:
    """One run of G8 on one certificate."""
    stopped: bool = True        # it could not start, ran out of time or was canceled
    zero: bool = False          # its exit code is 0
    waived: bool = False        # it printed a WAIVED line

    def facts(self) -> list[tuple[str, object]]:
        return [("g8-stopped", self.stopped), ("g8-zero", self.zero), ("waived-line", self.waived)]


@dataclass(frozen=True)
class Cert:
    """The certificate of a tool step."""
    result: str = "missing"             # missing, unreadable, not-object, no-pin, read
    certificate: str = "not-built"      # not-built, not-signed, written
    g8: G8Run = G8Run()

    def facts(self) -> list[tuple[str, object]]:
        return [("result", self.result), ("certificate", self.certificate), *self.g8.facts()]


@dataclass(frozen=True)
class Step(Question):
    """The verdict of a step: one of STATUSES. `start` is "ran" if its program was started, else why it is not known to
    have started: no-tool, build-failed, canceled, no-mark, no-start or crashed. The other facts count only for "ran"."""
    block: ClassVar[str] = "step"
    record: bool
    start: str = "crashed"
    stopped: bool = True
    exit: str = "other"                 # see `exit_word`
    reused_line: bool = False
    tool: bool = True
    cert: Cert = Cert()

    def facts(self) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = [("kind", "record" if self.record else "decide"), ("start", self.start)]
        if self.start == "ran":
            out += [("stopped", self.stopped), ("exit", self.exit), ("reused-line", self.reused_line),
                    ("tool-step", self.tool), *self.cert.facts()]
        return out

    def refusal(self) -> str:
        return "SKIP" if self.record else "ERROR"


@dataclass(frozen=True)
class Restored(Question):
    """Whether the restored certificate of a reused step counts: accept or refuse."""
    block: ClassVar[str] = "restored"
    named: bool = False                 # the restored result names the run it came from
    cert: Cert = Cert()

    def facts(self) -> list[tuple[str, object]]:
        return [("source-named", self.named), *self.cert.facts()]

    def refusal(self) -> str:
        return "refuse"


@dataclass(frozen=True)
class G8Step(Question):
    """The verdict of the G8 step, from its runs: PASS, FAIL, SKIP or WAIVED."""
    block: ClassVar[str] = "g8"
    canceled: bool
    runs: Sequence[G8Run] = ()

    def facts(self) -> list[tuple[str, object]]:
        return [("canceled", self.canceled), ("runs", [dict(r.facts()) for r in self.runs])]

    def text(self) -> str:
        kinds = [f"{n:03b}" for n in range(8)]
        return f"{_word(self.canceled)} {_set(kinds, (''.join(_word(v) for _, v in r.facts()) for r in self.runs))}"

    def refusal(self) -> str:
        return "ERROR"


@dataclass(frozen=True)
class Receipt(Question):
    """ACCEPT, or REFUSE with the findings, separated by commas. The checks of the signer are asked in their order, so
    those after the first that does not hold may keep their defaults."""
    block: ClassVar[str] = "receipt"
    found: bool = False
    report_wanted: bool = True
    report_there: bool = False
    problems: bool = True               # receipt.problems found something
    release: str = "unsaid"             # the field `release`: true, false, unsaid; or unreadable, not-object
    signers_file: bool = False
    plain_lines: bool = False
    release_lines: str = "0"            # see `count_word`
    namespace: bool = False
    pin: bool = False
    signature: bool = False
    principal: bool = False
    key_in_signature: bool = False
    signer_field: bool = False

    def facts(self) -> list[tuple[str, object]]:
        if not self.found:
            return [("receipt", "absent")]
        return [("receipt", "found"), ("report-wanted", self.report_wanted), ("report-there", self.report_there),
                ("problems", self.problems), ("release-field", self.release), ("signers-file", self.signers_file),
                ("plain-lines", self.plain_lines), ("release-lines", self.release_lines),
                ("namespace", self.namespace), ("pin", self.pin), ("signature", self.signature),
                ("principal", self.principal), ("key-in-signature", self.key_in_signature),
                ("signer-field", self.signer_field)]

    def refusal(self) -> str:
        return "REFUSE no-decision"


@dataclass(frozen=True)
class Exit(Question):
    """The exit code of a run: "0", "1", "3", "4" or "5". One pair for each step: its status, as it stands in the
    outcome, and whether the step is record-only. A word that is no verdict gives 1."""
    block: ClassVar[str] = "exit"
    verdicts: Sequence[tuple[str, bool]] = ()

    def facts(self) -> list[tuple[str, object]]:
        return [("verdicts", [{"word": w, "record": r} for w, r in self.verdicts])]

    def text(self) -> str:
        order = [r + w for r in ("", "r:") for w in (*STATUSES, "?")]
        return _set(order, (("r:" if r else "") + (w if w in STATUSES else "?") for w, r in self.verdicts))

    def refusal(self) -> str:
        return "1"


@dataclass(frozen=True)
class Reuse(Question):
    """Whether a whole step may take over an earlier verdict: "reuse", or "run <reason>". The fields are the facts
    that `stepreuse.look` establishes."""
    block: ClassVar[str] = "reuse"
    warm: bool = False
    listed: bool = False
    signer: bool = False
    inputs: bool = False
    entry: str = "absent"               # absent, unreadable, read
    signature: str = "missing"          # valid, missing, invalid, not-allowed
    names: bool = False
    key: bool = False
    verdict: str = "other"              # PASS, FAIL, ERROR, TIMEOUT, REUSED, other
    record_only: bool = True
    evidence: bool = False
    doubt: bool = True

    def facts(self) -> list[tuple[str, object]]:
        return [("mode", "warm" if self.warm else "cold"), ("listed", self.listed), ("signer", self.signer),
                ("inputs", self.inputs), ("entry", self.entry), ("signature", self.signature), ("names", self.names),
                ("key", self.key), ("verdict", self.verdict), ("record-only", self.record_only),
                ("evidence", self.evidence), ("doubt", self.doubt)]

    def refusal(self) -> str:
        return "run no-decision"


@dataclass(frozen=True)
class Final(Question):
    """The status of a step after the decision on its reuse: REUSED, ERROR, or RUN if it has to run."""
    block: ClassVar[str] = "final"
    decision: str
    g8_accepts: bool = False
    unchanged: bool = False

    def facts(self) -> list[tuple[str, object]]:
        return [("decision", self.decision), ("g8-accepts", self.g8_accepts), ("unchanged", self.unchanged)]

    def refusal(self) -> str:
        return "ERROR"


def exit_word(code: int | None) -> str:
    """The fact `exit` of a step. None: the program has no exit code."""
    return str(code) if code in (0, 1) else "other"


def count_word(n: int) -> str:
    """The fact `release_lines` of a receipt."""
    return str(n) if n in (0, 1) else "2+"


# ------------------------------------------------------------------------------------------------- the package data

@dataclass(frozen=True)
class Block:
    name: str
    fields: str
    sha256: str                 # of the lines of the block, each with its line feed
    answers: tuple[str, ...]    # the answer to each input, in the order of the table


@dataclass(frozen=True)
class Reference:
    """The decision table as Lean printed it, without the text of the inputs."""
    title: str
    sha256: str                 # of the whole table without its last line
    blocks: tuple[Block, ...]

    def words(self, block: str) -> frozenset[str]:
        return frozenset(a for b in self.blocks if b.name == block for a in b.answers)


def reference(path: Path | None = None) -> Reference:
    """The package data, or DecideError."""
    path = path or REFERENCE
    try:
        doc = loads(path.read_text(encoding="utf-8"))
        if not is_obj(doc) or doc["schema"] != REFERENCE_SCHEMA or not is_list(doc["blocks"]):
            raise ValueError("it has another schema")
        blocks: list[Block] = []
        for b in doc["blocks"]:
            if not is_obj(b) or not is_list(b["answers"]) or not is_list(b["runs"]):
                raise ValueError("a block is not readable")
            words = [str(a) for a in b["answers"]]
            answers: list[str] = []
            for run in " ".join(str(r) for r in b["runs"]).split(" "):
                which, _, count = run.partition("x")
                if not 0 <= int(count) <= MOST_INPUTS - len(answers):
                    raise ValueError(f"block {b['name']} has a run of impossible length")
                answers += [words[int(which)]] * int(count)
            if len(answers) != b["count"]:
                raise ValueError(f"block {b['name']} has {len(answers)} answers, not {b['count']}")
            blocks.append(Block(str(b["name"]), str(b["fields"]), str(b["sha256"]), tuple(answers)))
        return Reference(str(doc["title"]), str(doc["sha256"]), tuple(blocks))
    except BROKEN as e:
        raise DecideError(f"the package data {path} cannot be used ({type(e).__name__}: {e})") from e


# ------------------------------------------------------------------------------------------------- the program

def _name() -> str:
    return "custodiet.exe" if os.name == "nt" else "custodiet"


def own_program() -> Path | None:
    """The program as cargo builds it from the checkout this file lies in, whether it is there or not. None: this is an
    installation, whose program `find` looks for. It goes by this file and not by the folder that is being checked,
    because the program has to fit the package data beside this file."""
    rust = Path(__file__).resolve().parents[2] / "rust"
    return rust / "target" / "release" / _name() if os.path.isfile(rust / "Cargo.toml") else None


def find() -> Path:
    """The program of this installation: $CUSTODIET_EXE if it is set, else `custodiet` in `bin` beside the package (pip
    install --target; first, because no other installation puts one there), beside this Python, or in the folder where
    pip puts programs for it or for this user. The search path is not looked at: what stands there may belong to another
    installation. DecideError if there is none. A folder that may not be read has none: os.path.isfile says so under every
    Python, while Path.is_file raises PermissionError before 3.14."""
    try:
        return _find()
    except DecideError:
        raise
    except BROKEN as e:
        raise DecideError(f"the program cannot be looked for ({type(e).__name__}: {e})") from e


def _find() -> Path:
    given = os.environ.get("CUSTODIET_EXE")
    if given:
        if not os.path.isfile(given):
            raise DecideError(f"$CUSTODIET_EXE names no file: {given}")
        return Path(given).resolve()
    if not sys.executable:
        raise DecideError("this Python does not know where it is (sys.executable is empty)")
    folders = [Path(__file__).resolve().parents[1] / "bin", Path(sys.executable).parent, Path(sysconfig.get_path("scripts")),
               Path(sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user")))]
    for d in folders:
        if os.path.isfile(d / _name()):
            return d / _name()
    raise DecideError(f"there is no {_name()} in " + ", ".join(str(d) for d in dict.fromkeys(folders)))


@dataclass
class Program:
    """The program for one run. `exe`: None finds that of this installation."""
    exe: Path | None = None
    timeout_s: float = TIMEOUT_S
    problem: str = field(default="", init=False)

    @property
    def missing(self) -> str:
        """For the reader: what is missing and how to get it; empty while there is no problem."""
        how = HOW_INSTALLED if own_program() is None else HOW_IN_CHECKOUT
        return f"{self.problem}. {how}" if self.problem else ""

    def ask(self, questions: Sequence[Question]) -> list[str]:
        """One answer for each question, in order. Never raises for want of a usable program: see `problem`."""
        if questions and not self.problem:
            try:
                return self._ask(questions)
            except BROKEN as e:         # DecideError is one of them
                why = str(e) if isinstance(e, DecideError) else f"{type(e).__name__}: {e}"
                self.problem = f"no usable answer from the program custodiet: {why}"
        return [q.refusal() for q in questions]

    def _ask(self, questions: Sequence[Question]) -> list[str]:
        want = reference()
        exe = (self.exe or find()).absolute()
        try:
            batch = canonical({"schema": ASK, "questions": [q.json() for q in questions]}).encode("utf-8")
        except (TypeError, ValueError) as e:
            raise DecideError(f"the facts cannot be written as JSON ({e})") from e
        # nothing of the caller's environment changes the answer; Windows starts no program without SYSTEMROOT
        env = {k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"}
        try:
            r = subprocess.run([str(exe), "decide"], input=batch, capture_output=True, timeout=self.timeout_s, env=env,
                               check=False)
        except subprocess.TimeoutExpired as e:
            raise DecideError(f"{exe} gave no answer in {self.timeout_s:g} s") from e
        except (OSError, ValueError) as e:
            raise DecideError(f"{exe} cannot be started ({e})") from e
        if r.returncode != 0:
            said = r.stderr.decode("utf-8", "replace").strip()[:300]
            if said.startswith("usage:"):      # its whole help text would hide the reason
                said = "it does not know the command `decide`, so it is of an older version"
            raise DecideError(f"{exe} ended with {r.returncode}{f': {said}' if said else ''}")
        try:
            doc: object = loads(r.stdout.decode("utf-8"))
        except (ValueError, RecursionError) as e:
            raise DecideError(f"the reply of {exe} is not readable ({e})") from e
        if not is_obj(doc) or set(doc) != {"schema", "table", "answers"} or doc["schema"] != ANSWERS:
            raise DecideError(f"the reply of {exe} has another form")
        if doc["table"] != want.sha256:
            raise DecideError(f"{exe} decides otherwise than this package expects: its decision table is "
                              f"{str(doc['table'])[:16]}, not {want.sha256[:16]}; it was built from another source")
        answers = doc["answers"]
        if not is_list(answers) or len(answers) != len(questions):
            raise DecideError(f"{exe} did not answer each question once")
        words = {b: want.words(b) for b in {q.block for q in questions}}
        return [_answer(q, a, words[q.block], i) for i, (q, a) in enumerate(zip(questions, answers))]


def _answer(q: Question, a: object, words: frozenset[str], i: int) -> str:
    if not is_obj(a) or set(a) != {"block", "input", "answer"}:
        raise DecideError(f"answer {i} has another form")
    if a["block"] != q.block or a["input"] != q.text():
        raise DecideError(f"answer {i} is about {a['block']} {a['input']!r}; asked was {q.block} {q.text()!r}")
    said = a["answer"]
    if not isinstance(said, str) or said not in words:
        raise DecideError(f"answer {i} is {said!r}, which is no answer of the decision {q.block}")
    return said
