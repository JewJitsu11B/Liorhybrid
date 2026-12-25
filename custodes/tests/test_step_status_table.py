"""The step verdicts, the acceptance of a receipt and the exit code: the Lean of lean/Custodes/Policy/StepStatus.lean
against the functions of the runner, v0.1.9.1.

`custodes-policy --decision-table` prints the Lean answer for every input of seven decisions. The runner decides none of
them: it establishes the facts, asks the custodiet program and carries the answer out. So the test arranges the facts of
each input and calls the runner's own function: `_run_step`, `_run_pool`, `_run_wave` and `run` for a step, `_reuse_step`
for a restored certificate, `_run_g8_step`, `accept_receipt`, `_exit_code`. A fact that is established wrongly, or an
answer that is not carried out, gives another result than the table. What a program prints, what ssh-keygen says and what
`receipt.problems` and `release_pin.problem` find is put in their place, since these are the facts. The answers come from
the committed table (`FromTable`), because 20 ms for each input would be too long; some inputs of each block go through
the real program. That the program gives these answers to all inputs is the test of tools/decide_match.py. For the blocks
`reuse` and `final` tests/test_stepreuse.py arranges the facts; here only their table is compared.

Faults are planted in the table and in the runner and must be seen."""
# pyright: reportPrivateUsage=false
from __future__ import annotations

import functools
import itertools
import json
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import IO, Any, Literal, NamedTuple

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import incidents, passledger, receipt, release_pin, runner, sign, stepdecide, stepreuse  # noqa: E402
from tests import test_runner as tr  # noqa: E402
from tools import decide_match  # noqa: E402

EXE = REPO / runner.POLICY_EXE
SOURCE = REPO / "lean" / "Custodes" / "Policy" / "StepStatus.lean"
OLEAN = REPO / "lean" / ".lake" / "build" / "lib" / "lean" / "Custodes" / "Policy" / "StepStatus.olean"
needs_exe = pytest.mark.skipif(not EXE.is_file(), reason="custodes-policy is not built (lake build custodes-policy)")
TITLE = "custodes-policy decision-table/1"
COUNTS = {"step": 5772, "restored": 240, "g8": 512, "receipt": 30721, "exit": 16384, "reuse": 36864, "final": 52}
BITS = ("0", "1")
RESULTS = ("missing", "unreadable", "not-object", "no-pin", "read")
CERTS = ("not-built", "not-signed", "written")
KINDS = ("decide", "record")
STEP_IDS = {("decide", "0"): "plain", ("decide", "1"): "toy", ("record", "0"): "noted", ("record", "1"): "noted_toy"}
# a record-only step that is not known to have started, where a deciding one is ERROR
NOT_STARTED = ("record build-failed", "record no-mark", "record no-start", "record crashed")
G8_RUNS = tuple("".join(b) for b in itertools.product(BITS, repeat=3))      # stopped, exit code 0, a WAIVED line
WAIVED = "WAIVED G8: [toy] scope_extra data/x: outside | reason: planted | by nobody | expires 2099-01-01"
Answers = dict[str, dict[str, str]]                                         # block -> input -> answer


@functools.cache
def committed() -> Answers:
    """The committed table, whose hash the program has to give before an answer of it counts."""
    asked = decide_match.questions()
    return {b.name: {q.text(): a for q, a in zip(asked[b.name], b.answers)} for b in stepdecide.reference().blocks}


class FromTable(stepdecide.Program):
    """The program, without starting it."""

    def ask(self, questions: Sequence[stepdecide.Question]) -> list[str]:
        return [committed()[q.block][q.text()] for q in questions]


def real_program() -> stepdecide.Program:
    return stepdecide.Program(stepdecide.own_program())


# ---------------------------------------------------------------------------------------- the runner, with given facts

class Ctx(runner._Ctx):
    """The context of a run whose programs are not started: `program` is how the step's own ends, `g8` how the runs of
    G8 end, in their order."""
    program: runner._Exec | OSError = runner._Exec(None, [], "never set", False)
    g8: Sequence[str] = ()

    def exec(self, step_id: str, argv: list[str], log: IO[str], kind: Literal["line", "g8"],
             timeout_s: int | None = None, copy: stepreuse.Prepared | None = None) -> runner._Exec:
        if kind == "line":
            if isinstance(self.program, OSError):
                raise self.program
            return self.program
        now, self.g8 = self.g8[0], self.g8[1:]
        return ended(now[0], "0" if now[1] == "1" else "other", [WAIVED] if now[2] == "1" else [])


def ended(stopped: str, exit_code: str, lines: list[str]) -> runner._Exec:
    return runner._Exec({"0": 0, "1": 1, "other": 2}[exit_code], lines, "timeout after 1 s" if stopped == "1" else None, True)


def result_file(result: str, cert: str, named: bool = False) -> bytes | None:
    if result in ("missing", "unreadable", "not-object"):
        return {"missing": None, "unreadable": b"{", "not-object": b"[]"}[result]
    body: dict[str, object] = {"pass": 1}
    if named:
        body["reused_from"] = {"run": "r", "date": "d", "key": "k", "signer": "s"}
    doc: dict[str, object] = {
        "tool": "faketool" if result == "read" else "nobody", "command": ["toy"], "scope_actual": {"files": {}},
        "coverage": {"checked": 1, "in_scope": 1}, "result": body, "gil_off": True}
    if cert != "not-built":
        doc["version"] = "1.0"          # toolcert.build refuses a result without it
    return json.dumps(doc).encode()


class Lab:
    """A checkout with a plain step and a tool step, each deciding and record-only, and G8, and a context for it."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.mp = mp
        record = 'kind = "record"'
        steps = "".join(
            tr.step(plain, "pass", extra=extra)
            + tr.step(toy, "pass", extra=extra).replace('"pass"]', '"pass", "{result}"]')
            + tr.step(f"lacking_{plain}", "pass", needs='["absent"]', extra=extra)
            + tr.step(f"unstartable_{plain}", "pass", extra=extra).replace('"{python}"', '"/nonexistent/program"')
            for plain, toy, extra in (("plain", "toy", ""), ("noted", "noted_toy", record)))
        self.root = tr.checkout(tmp, '[tool.faketool]\npin = "1.0"\nversion_cmd = ["{python}", "-c", "print(1.0)"]\n'
                                'setup = "none"\n\n[tool.absent]\npin = "1"\nversion_cmd = ["/nonexistent/tool"]\n'
                                'setup = "none"\n\n' + steps + tr.step("g8", "pass", group="Proof checks"))
        self.reg = runner.load_registry(self.root)
        cfg = runner.RunConfig(report_dir=self.root / "rep")
        runner._prepare_report_dir(cfg.report_dir)
        self.ctx = Ctx(self.reg, cfg, self.root, cfg.report_dir, "r" * 32, 1, None, threading.Event(),
                       decider=FromTable())
        self.result = cfg.report_dir / "results" / "toy.result.json"

        def no_signature(path: Path, key: Path, kind: str) -> Path:
            raise sign.SignError("planted: no signature")
        mp.setattr(sign, "sign", no_signature)

    def step(self, sid: str) -> runner.Step:
        s = self.reg.step(sid)
        assert s is not None
        return s

    def certificate(self, cert: str, g8: str) -> None:
        self.ctx.signing_key = self.root / "key" if cert == "not-signed" else None
        self.ctx.g8 = (g8,)

    def ran(self, given: str, other: runner._Exec | None = None) -> str:
        """The status of a step that was started, for the input of a line of the table."""
        kind, start, stopped, code, reused, tool, result, cert, *g8 = given.split(" ")
        assert start == "ran"
        step = self.step(STEP_IDS[kind, tool])
        assert step.kind == kind
        place = self.ctx.report_dir / "results" / f"{step.id}.result.json"
        self.ctx.program = other or ended(stopped, code, ["REUSED G3: planted", "last"] if reused == "1" else ["last"])
        self.certificate(cert, "".join(g8))
        data = result_file(result, cert)
        if data is None:
            place.unlink(missing_ok=True)
        else:
            place.write_bytes(data)
        return runner._run_step(self.ctx, step).status

    def restored(self, words: Sequence[str]) -> str:
        """Whether the runner takes a restored certificate: `_reuse_step` with a ledger that says `reuse`."""
        named, result, cert, *g8 = words
        self.certificate(cert, "".join(g8))
        data = result_file(result, cert, named == "1")

        def look(*a: object, **k: object) -> stepreuse.Answer:
            return stepreuse.Answer(stepreuse.REUSE, "planted")

        def with_source(*a: object) -> bytes:
            return data or b""
        self.result.unlink(missing_ok=True)
        with self.mp.context() as mp:
            mp.setattr(stepreuse, "look", look)
            mp.setattr(stepreuse, "with_source", with_source)
            place = Unwritten(self.result) if data is None else self.result
            copy = stepreuse.Prepared("toy", stepreuse.Spec((), no_weakness), self.root, self.root, "", {}, {}, None)
            with open(self.root / "restored.log", "w", encoding="utf-8") as log:
                out = runner._reuse_step(self.ctx, self.step("toy"), copy, place, log, 0.0)
        assert out is None or out.status == "REUSED"
        assert (out is None) == (not self.result.is_file())      # nothing of a refused reuse stays
        return "refuse" if out is None else "accept"

    def g8_step(self, canceled: str, runs: Sequence[str]) -> str:
        """`_run_g8_step` with one certificate for each entry of `runs`."""
        certs = self.ctx.report_dir / "toolcerts"
        have = sorted(certs.glob("*.toolcert.json"))
        for f in have[len(runs):]:
            f.unlink()
        for i in range(len(have), len(runs)):
            (certs / f"{i:03}.toolcert.json").write_text("{}", encoding="utf-8")
        self.ctx.g8 = tuple(runs)
        (self.ctx.cancel.set if canceled == "1" else self.ctx.cancel.clear)()
        status = runner._run_g8_step(self.ctx, self.step("g8")).status
        self.ctx.cancel.clear()
        return status

    def alone(self, sid: str) -> runner.StepOutcome:
        """The outcome of `sid` in a run of its own, with the runner's own context."""
        cfg = runner.RunConfig(steps=[sid], report_dir=self.root / "other", incidents=False)
        return runner.run(self.reg, cfg, self.root).outcomes[0]

    def not_started(self, kind: str) -> dict[str, str]:
        """The steps that are not known to have started, each through the function that gives the status."""
        plain, out = self.step(STEP_IDS[kind, "0"]), dict[str, str]()
        assert plain.kind == kind
        self.ctx.program = runner._Exec(0, [], None, True)
        out["no-tool"] = self.alone(f"lacking_{plain.id}").status
        with self.mp.context() as mp:
            def broken(*a: object) -> str:
                return "planted: the build failed"
            mp.setattr(runner, "_build", broken)
            out["build-failed"] = self.alone(plain.id).status
        self.ctx.cancel.set()
        out["canceled"] = runner._run_step(self.ctx, plain).status
        self.ctx.cancel.clear()
        with self.mp.context() as mp:
            def refuse(*a: object, **k: object) -> stepreuse.StepMark:
                raise stepreuse.ReuseError("planted")
            mp.setattr(stepreuse, "SPECS", {plain.id: None})
            mp.setattr(stepreuse, "prepare", refuse)
            mp.setattr(stepreuse, "begin", refuse)
            out["no-mark"] = runner._run_step(self.ctx, plain).status
        unstartable = self.alone(f"unstartable_{plain.id}")
        assert unstartable.summary.startswith("cannot start /nonexistent/program: ")
        out["no-start"] = unstartable.status
        self.ctx.program = OSError("planted")
        pool, wave = dict[str, runner.StepOutcome](), dict[str, runner.StepOutcome]()
        runner._run_pool(self.ctx, [plain], pool)
        runner._run_wave(self.ctx, [plain], wave)
        assert pool[plain.id].status == wave[plain.id].status
        out["crashed"] = pool[plain.id].status
        return {f"{kind} {k}": v for k, v in out.items()}


def no_weakness(result: bytes, tree: Path) -> str | None:
    return None


class Unwritten(Path):
    """The place of a result file that never appears."""

    def write_bytes(self, data: object) -> int:
        return 0


# ------------------------------------------------------------------------------------------ the receipt

class Now(NamedTuple):
    """The facts of a receipt that programs or other modules find, for the call that is running."""
    problems: bool = False
    signers: bool = True
    plain: bool = True
    lines: int = 1
    space: bool = True
    pin: bool = True
    signature: bool = True
    principal: bool = True
    key: bool = True


class Receipts:
    """`runner.accept_receipt` on receipts of every kind."""
    BODIES: dict[str, str | dict[str, object]] = {
        "unreadable": "{", "not-object": "[]", "true": {"release": True}, "false": {"release": False}, "unsaid": {}}
    # what a release refusal says -> its name in the table; "pin" and "key" stand for the texts of release_pin
    REASONS = (("no keys/allowed_signers to verify against", "no-signers"), (release_pin.R_SIGNERS, "not-plain"),
               ("exactly one is required", "lines"), ("is not allowed the namespace", "namespace"),
               ("planted pin", "pin"), ("planted signature", "signature"), ("signed by battery@test, not", "principal"),
               ("planted key", "key"), ("the receipt names signer", "named"))

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.now = tmp, Now()
        self.program: stepdecide.Program = FromTable()
        (tmp / "absent").mkdir()
        for report, (body, doc), named in itertools.product(BITS, self.BODIES.items(), BITS):
            d = self.place(report, body, named)
            d.mkdir()
            who = {"signer": runner.RELEASE_PRINCIPAL if named == "1" else "somebody"}
            text = doc if isinstance(doc, str) else json.dumps({**doc, **who})
            (d / "receipt.json").write_text(text, encoding="utf-8")
            if report == "1":
                (d / "report.json").write_text("{}", encoding="utf-8")

        def problems(path: Path, root: Path, *, report_json: Path | None = None, check_tree: bool = True) -> list[str]:
            return ["planted problem"] if self.now.problems else []

        def enabled(root: Path) -> bool:
            return self.now.signers

        def signer_lines(root: Path) -> list[release_pin.SignerLine]:
            if not self.now.plain:
                raise ValueError("planted line")
            ns = frozenset({sign.NAMESPACES["receipt" if self.now.space else "toolcert"]})
            line = release_pin.SignerLine(runner.RELEASE_PRINCIPAL, ns, "ssh-ed25519", "AAAA")
            return [line._replace(principal="battery@test"), *[line] * self.now.lines]

        def pin(root: Path) -> tuple[str, str] | None:
            return None if self.now.pin else (release_pin.R_DIFFERS, "planted pin")

        def verify(path: Path, root: Path, kind: str) -> sign.Verdict:
            if not self.now.signature:
                return sign.Verdict(False, None, "planted signature")
            return sign.Verdict(True, runner.RELEASE_PRINCIPAL if self.now.principal else "battery@test", "")

        def key(path: Path) -> tuple[str, str] | None:
            return None if self.now.key else (release_pin.R_OTHER_KEY, "planted key")
        for where, name, what in ((receipt, "problems", problems), (sign, "enabled", enabled), (sign, "verify", verify),
                                  (release_pin, "signer_lines", signer_lines), (release_pin, "problem", pin),
                                  (release_pin, "signer_key_problem", key)):
            mp.setattr(where, name, what)

    def place(self, report: str, body: str, named: str) -> Path:
        return self.tmp / f"{report}-{body}-{named}"

    def name_of(self, problem: str) -> str:
        for text, name in (("signature missing: no receipt.json", "no-receipt"), ("planted problem", "problems"),
                           ("report missing: ", "no-report"), ("receipt unreadable", "unreadable"),
                           ("the receipt is no JSON object", "not-object")):
            if problem.startswith(text):
                return name
        found = [name for text, name in self.REASONS if text in problem]
        assert len(found) == 1, problem
        return f"release-{found[0]}"

    def answer(self, words: Sequence[str]) -> str:
        if words[0] == "absent":
            place, wanted = self.tmp / "absent", True
        else:
            _, want, report, problems, body, *rest, named = words
            signers, plain, lines, *more = rest
            self.now = Now(problems == "1", signers == "1", plain == "1", {"0": 0, "1": 1, "2+": 2}[lines],
                           *(x == "1" for x in more))
            place, wanted = self.place(report, body, named), want == "1"
        return self.shown(runner.accept_receipt(place, self.tmp, report=wanted, program=self.program))

    def shown(self, probs: list[str]) -> str:
        return "REFUSE " + ",".join(map(self.name_of, probs)) if probs else "ACCEPT"


# ------------------------------------------------------------------------------------------ every input, every answer

def lines_of(*choices: Iterable[str]) -> Iterator[str]:
    return map(" ".join, itertools.product(*choices))


def subsets(items: Sequence[str]) -> list[list[str]]:
    """In the order of `subsets` in StepStatus.lean."""
    if not items:
        return [[]]
    rest = subsets(items[1:])
    return rest + [[items[0], *s] for s in rest]


def verdict_code(words: Sequence[str], program: stepdecide.Program) -> str:
    """`_exit_code` for a set of words: `r:` marks a record-only step, `?` is a word that is no verdict."""
    outs = [runner.StepOutcome(w, w.removeprefix("r:").replace("?", "PASSED"), 0.0, None, "", None, []) for w in words]
    return str(runner._exit_code(program, outs, frozenset(w for w in words if w.startswith("r:"))))


def python_answers(tmp: Path, mp: pytest.MonkeyPatch) -> Answers:
    """What the runner says to every input, the inputs listed here and not taken from the table."""
    (tmp / "lab").mkdir()
    (tmp / "receipts").mkdir()
    out: Answers = {}
    with mp.context() as m:
        lab = Lab(tmp / "lab", m)
        g8 = (BITS, BITS, BITS)
        out["step"] = {}
        for kind in KINDS:
            out["step"] |= lab.not_started(kind)
            out["step"] |= {x: lab.ran(x) for x in lines_of(
                [kind], ["ran"], BITS, ("0", "1", "other"), BITS, BITS, RESULTS, CERTS, *g8)}
        out["restored"] = {x: lab.restored(x.split(" ")) for x in lines_of(BITS, RESULTS, CERTS, *g8)}
        out["g8"] = {f"{c} {' '.join(s) or '-'}": lab.g8_step(c, s) for c in BITS for s in subsets(G8_RUNS)}
    with mp.context() as m:
        rec = Receipts(tmp / "receipts", m)
        given = ["absent", *lines_of(["found"], BITS, BITS, BITS, Receipts.BODIES, BITS, BITS, ("0", "1", "2+"),
                                     *[BITS] * 6)]
        out["receipt"] = {x: rec.answer(x.split(" ")) for x in given}
    verdicts = [r + w for r in ("", "r:") for w in ("PASS", "FAIL", "SKIP", "ERROR", "WAIVED", "REUSED", "?")]
    out["exit"] = {" ".join(s) or "-": verdict_code(s, FromTable()) for s in subsets(verdicts)}
    out |= {name: committed()[name] for name in ("reuse", "final")}
    return out


def table_problems(text: str, python: Answers) -> list[str]:
    """Where a printed table is not complete, or not what the runner says (empty: neither)."""
    lines = text.split("\n")
    if len(lines) < 3 or lines[0] != TITLE or lines[-1] != "":
        return ["no table"]
    body, last = lines[:-2], lines[-2]
    size = sum(len(x.encode()) + 1 for x in body)
    if last != f"HASH-INPUT the {len(body)} lines above, UTF-8, each with its line feed: {size} bytes":
        return [f"the last line does not fit: {last[:120]}"]
    out: list[str] = []
    heads = [i for i, x in enumerate(body) if x.startswith("BLOCK ")]
    if [body[i] for i in heads] != [f"BLOCK {n} {c}" for n, c in COUNTS.items()]:
        out.append(f"other blocks: {[body[i] for i in heads]}")
    for i, end in zip(heads, [*heads[1:], len(body)]):
        name = body[i].split(" ")[1]
        rows = [x.partition(" -> ") for x in body[i + 2:end]]
        want = python.get(name, {})
        if not body[i + 1].startswith("FIELDS ") or [r[0] for r in rows] != list(want):
            out.append(f"{name}: not every input once, in order ({len(rows)} lines)")
        out += [f"{name}: {given}: the table says {said}, the runner {want.get(given)}" for given, _, said in rows
                if want.get(given) != said]
    return out


@pytest.fixture(scope="module")
def python(tmp_path_factory: pytest.TempPathFactory) -> Answers:
    with pytest.MonkeyPatch.context() as mp:
        return python_answers(tmp_path_factory.mktemp("facts"), mp)


@pytest.fixture(scope="module")
def table() -> str:
    """The committed table in the form in which Lean prints it, so this file needs no Lean build."""
    lines = [stepdecide.reference().title]
    for b in stepdecide.reference().blocks:
        rows = [f"{given} -> {said}" for given, said in committed()[b.name].items()]
        lines += [f"BLOCK {b.name} {len(rows)}", f"FIELDS {b.fields}", *rows]
    return sealed(lines)


@needs_exe
def test_lean_prints_the_committed_table(table: str) -> None:
    r = subprocess.run([str(EXE), "--decision-table"], capture_output=True, timeout=120, check=False)
    assert r.returncode == 0, f"custodes-policy is older than its source: {r.stderr.decode()[:300]}"
    assert r.stdout.decode("utf-8") == table


def test_every_input_is_asked(python: Answers) -> None:
    assert {n: len(a) for n, a in python.items()} == COUNTS


def test_every_answer_is_that_of_the_runner(table: str, python: Answers) -> None:
    found = table_problems(table, python)
    assert not found, (len(found), found[:5])


# ------------------------------------------------------------------------------------------ planted faults

def sealed(lines: list[str]) -> str:
    """A table with a last line that fits, so that only the planted fault can be seen."""
    size = sum(len(x.encode()) + 1 for x in lines)
    last = f"HASH-INPUT the {len(lines)} lines above, UTF-8, each with its line feed: {size} bytes"
    return "\n".join([*lines, last, ""])


def block_at(lines: list[str], name: str) -> tuple[int, int]:
    first = lines.index(f"BLOCK {name} {COUNTS[name]}")
    return first, first + 2 + COUNTS[name]


def other_answer(lines: list[str], at: int) -> None:
    given, _, said = lines[at].partition(" -> ")
    others = {"PASS": "REUSED", "ACCEPT": "REFUSE problems", "accept": "refuse", "refuse": "accept", "0": "5", "1": "0",
              "reuse": "run key", "RUN": "REUSED"}
    lines[at] = f"{given} -> {others.get(said, 'ACCEPT' if said.startswith('REFUSE') else 'PASS')}"


@pytest.mark.parametrize("name", COUNTS)
def test_one_fault_in_a_block_is_seen(table: str, python: Answers, name: str) -> None:
    body = table.split("\n")[:-2]
    assert sealed(body) == table
    first, end = block_at(body, name)
    for at in (first + 2, (first + 2 + end) // 2, end - 1):
        lines = list(body)
        other_answer(lines, at)
        assert lines[at] != body[at]
        assert len(table_problems(sealed(lines), python)) == 1, lines[at]
    assert table_problems(sealed(body[:first] + body[end:]), python)                        # the block is missing
    assert table_problems(sealed(body[:end - 1] + body[end:]), python)                      # one line is missing
    renumbered = [*body[:first], f"BLOCK {name} {COUNTS[name] - 1}", *body[first + 1:end - 1], *body[end:]]
    assert table_problems(sealed(renumbered), python)                                       # and the count says so
    assert table_problems(sealed([*body[:end - 1], body[end - 2], *body[end:]]), python)    # one line stands twice


def test_a_step_that_did_not_start(table: str, python: Answers) -> None:
    """The facts "record-only" and "did not start". Planted: ERROR for a record-only step of NOT_STARTED, SKIP for the
    deciding step in the same place, and a table that forgets which steps are record-only."""
    body = table.split("\n")[:-2]
    for given in NOT_STARTED:
        deciding = given.replace("record", "decide")
        for step, right, wrong in ((given, "SKIP", "ERROR"), (deciding, "ERROR", "SKIP")):
            lines = list(body)
            lines[lines.index(f"{step} -> {right}")] = f"{step} -> {wrong}"
            assert len(table_problems(sealed(lines), python)) == 1, step
    first, end = block_at(body, "step")
    half = body[first + 2:(first + 2 + end) // 2]
    forgotten = [*body[:first + 2], *half, *(x.replace("decide", "record", 1) for x in half), *body[end:]]
    assert len(table_problems(sealed(forgotten), python)) == len(NOT_STARTED)


def test_a_short_table_is_seen(table: str, python: Answers) -> None:
    lines = table.split("\n")
    for text in ("", "\n", TITLE + "\n", table[:-1], table[:len(table) // 2], "\n".join(lines[:-2]) + "\n",
                 "\n".join(lines[:100] + lines[101:]), sealed([TITLE])):
        assert table_problems(text, python)


def test_the_empty_run_fails(table: str, python: Answers) -> None:
    """A run without a step ends with 1. A table that says 0 is refused, and so is a runner that does."""
    first, _ = block_at(table.split("\n"), "exit")
    assert table.split("\n")[first + 2] == "- -> 1" and verdict_code([], real_program()) == "1"
    loose = {**python, "exit": {**python["exit"], "-": "0"}}
    assert table_problems(table, loose) == ["exit: -: the table says 1, the runner 0"]


# ------------------------------------------------------------------------------------------ what the table leaves out

def test_a_receipt_that_is_no_object_is_refused_by_itself(python: Answers) -> None:
    """The decision names it, also where receipt.problems should miss it."""
    said = {k: v for k, v in python["receipt"].items() if k.startswith("found ") and k.split(" ")[4] == "not-object"}
    assert len(said) == 6144 and all(v.endswith("not-object") for v in said.values())
    assert receipt.structure_problems([]) == ["receipt is not a JSON object"]


@pytest.mark.parametrize("how", ["no-start", "crashed", "build-failed"])
def test_a_record_only_step_that_did_not_start_is_skip_and_its_cause_is_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """Beside a deciding PASS the run ended with 0, because ERROR of a record-only step counts as one that ran. Now it is
    SKIP and the exit code is 3; the incident log and the pass ledger still get the cause."""
    noted = tr.step("noted", "pass", extra='kind = "record"')
    root = tr.checkout(tmp_path, tr.step("a", "pass") + (
        noted.replace('"{python}"', '"/nonexistent/program"') if how == "no-start" else noted))
    tr.signing(tmp_path, root, monkeypatch)
    captured: list[dict[str, object]] = []
    entries: list[tuple[object, ...]] = []

    def capture(**k: object) -> str:
        captured.append(k)
        return "INC-1"

    def record(where: Path, name: str, inputs: object, verdict: str, **k: object) -> tuple[None, str]:
        entries.append((name, verdict, k.get("record_only")))
        return None, "planted"
    monkeypatch.setattr(incidents, "capture", capture)
    monkeypatch.setattr(passledger, "record", record)
    if how == "crashed":
        real = runner._Ctx.exec

        def failing(self: runner._Ctx, step_id: str, *a: Any, **k: Any) -> runner._Exec:
            if step_id == "noted":
                raise OSError("planted")
            return real(self, step_id, *a, **k)
        monkeypatch.setattr(runner._Ctx, "exec", failing)
    if how == "build-failed":
        def broken(*a: object) -> str:
            return "planted: the build failed"
        monkeypatch.setattr(runner, "_build", broken)
    rep = runner.run(runner.load_registry(root), runner.RunConfig(report_dir=root / "rep"), root)
    got = {o.step: (o.status, o.fault) for o in rep.outcomes}
    assert got["noted"] == ("SKIP", True)
    if how == "build-failed":
        assert got["a"] == ("ERROR", True) and rep.exit_code == 1 and len(captured) == 1
    else:
        assert got["a"] == ("PASS", False) and rep.exit_code == 3
        assert [c["step"] for c in captured] == ["noted"]
        assert captured[0]["category"] == ("E-LAUNCH" if how == "no-start" else None)
    assert ("runner:noted", "ERROR", True) in entries


def test_other_values_of_the_same_facts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, python: Answers) -> None:
    """The table names kinds of values. More values of a kind get the answer of the kind: exit codes, signals, reasons
    of a stop, several G8 runs of a kind in any order, a release field that is no boolean."""
    lab = Lab(tmp_path, monkeypatch)
    kind = "decide ran 0 other 0 0 read written 0 1 0"
    for code in (2, 3, 124, 137, -9, -15, None):
        assert lab.ran(kind, runner._Exec(code, [], None, True)) == python["step"][kind], code
    stopped = "record ran 1 other 0 1 read written 0 1 0"
    for why in ("cancelled while running", "timeout after 5 s"):
        assert lab.ran(stopped, runner._Exec(None, [], why, True)) == python["step"][stopped], why
    good, waived, refused = "010", "011", "000"
    for runs in ([good] * 3, [waived, good, good], [good, waived, waived], [good, refused, waived, refused]):
        for order in itertools.permutations(runs):
            assert lab.g8_step("0", order) == python["g8"][f"0 {' '.join(x for x in G8_RUNS if x in runs)}"]


def test_a_release_field_that_is_no_boolean_is_a_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Receipts(tmp_path, monkeypatch)
    rec.now = Now(pin=False)
    values: list[object] = [None, 0, "", "false", [], {}]
    for value in values:
        (rec.place("1", "unsaid", "1") / "receipt.json").write_text(json.dumps({"release": value}), encoding="utf-8")
        assert rec.answer("found 1 1 0 unsaid 1 1 1 1 0 1 1 1 1".split(" ")) == "REFUSE release-pin", value


def test_a_changed_runner_is_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, python: Answers) -> None:
    """One planted fault for each kind of fact that the runner establishes: its result is another one."""
    def seen(where: object, name: str, other: object, ask: Callable[[], str], want: str) -> None:
        assert ask() == want
        with monkeypatch.context() as mp:
            mp.setattr(where, name, other)
            assert ask() != want, name

    def no_line(ex: runner._Exec) -> None:
        return None

    def good_g8(ex: runner._Exec, waivers: object) -> stepdecide.G8Run:
        return stepdecide.G8Run(False, True, False)

    def good_cert(*a: object, **k: object) -> runner._Certified:
        return runner._Certified(stepdecide.Cert("read", "written", stepdecide.G8Run(False, True, False)), named=True)

    def no_problems(*a: object, **k: object) -> list[str]:
        return []

    def good_code(code: int | None) -> str:
        return "0"

    def good_signer(q: stepdecide.Receipt, path: Path, root: Path) -> tuple[stepdecide.Receipt, str]:
        return replace(q, signers_file=True, plain_lines=True, release_lines="1", namespace=True, pin=True, signature=True,
                       principal=True, key_in_signature=True, signer_field=True), ""
    lab = Lab(tmp_path, monkeypatch)

    def step(name: str, other: object, given: str, where: object = runner) -> None:
        seen(where, name, other, lambda: lab.ran(given), python["step"][given])
    step("_reused_line", no_line, "decide ran 0 0 1 0 read written 0 1 0")
    step("exit_word", good_code, "decide ran 0 1 0 0 read written 0 1 0", stepdecide)
    step("_g8_run", good_g8, "decide ran 0 0 0 1 read written 0 0 0")
    step("_g8_run", good_g8, "decide ran 0 0 0 1 read written 0 1 1")
    step("_certify", good_cert, "decide ran 0 0 0 1 missing not-built 0 1 0")
    restored = "1 read written 0 1 1"
    seen(runner, "_g8_run", good_g8, lambda: lab.restored(restored.split(" ")), python["restored"][restored])
    seen(runner, "_g8_run", good_g8, lambda: lab.g8_step("0", ("010", "000")), python["g8"]["0 000 010"])
    (tmp_path / "receipts").mkdir()
    rec = Receipts(tmp_path / "receipts", monkeypatch)      # from here on signing counts as enabled
    unsigned = "found 1 1 0 true 1 1 1 1 1 0 1 1 1"
    seen(runner, "_signer_facts", good_signer, lambda: rec.answer(unsigned.split(" ")), python["receipt"][unsigned])
    seen(receipt, "problems", no_problems, lambda: rec.answer("found 1 1 1 false 1 1 1 1 1 1 1 1 1".split(" ")),
         "REFUSE problems")


def test_the_real_program_behind_the_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, python: Answers) -> None:
    """Some inputs of each block once more, with the program of this checkout in place of the committed table."""
    program = real_program()
    lab = Lab(tmp_path, monkeypatch)
    lab.ctx.decider = program

    def some(block: str, n: int) -> list[str]:
        given = [x for x in python[block] if block != "step" or " ran " in x]
        return given[::len(given) // n]
    for x in some("step", 40):
        assert lab.ran(x) == python["step"][x], x
    for x in some("restored", 15):
        assert lab.restored(x.split(" ")) == python["restored"][x], x
    for x in some("g8", 15):
        canceled, *runs = x.split(" ")
        assert lab.g8_step(canceled, [r for r in runs if r != "-"]) == python["g8"][x], x
    for x in some("exit", 40):
        assert verdict_code([w for w in x.split(" ") if w != "-"], program) == python["exit"][x], x
    (tmp_path / "receipts").mkdir()
    rec = Receipts(tmp_path / "receipts", monkeypatch)
    rec.program = program
    for x in some("receipt", 40):
        assert rec.answer(x.split(" ")) == python["receipt"][x], x
    assert not program.problem


# ------------------------------------------------------------------------------------------ the theorems

@pytest.mark.lean_kernel
@pytest.mark.skipif(not OLEAN.is_file(), reason="Custodes.Policy.StepStatus is not built (lake build in lean/)")
def test_theorems_and_their_axioms(tmp_path: Path) -> None:
    """Every theorem of the module, those of the brief among them, rests on the three standard axioms at most."""
    names = re.findall(r"^theorem (\S+)", SOURCE.read_text(encoding="utf-8"), re.M)
    assert {"stepStatus_pass_iff", "reusedLine_ne_pass", "refused_cert", "waived_ne_pass", "reused_needs_cert",
            "g8Status_pass_iff", "g8Status_in_table", "acceptReceipt_iff", "exitCode_empty", "exitCode_unknown",
            "exitCode_congr", "exitCode_eq_zero_iff", "record_skip_iff", "record_same", "run_eq_zero_iff",
            "run_zero_means", "not_started_refuses", "exitCode_in_table", "release_exitCode", "cold_release_exitCode",
            "block_counts"} <= set(names)
    src = tmp_path / "Axioms.lean"
    src.write_text("import Custodes.Policy.StepStatus\n"
                   + "".join(f"#print axioms Custodes.Policy.StepStatus.{n}\n" for n in names), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(src)], cwd=REPO / "lean", capture_output=True, text=True,
                       timeout=600, check=False)
    lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("'Custodes.Policy.StepStatus.")]
    assert r.returncode == 0 and len(lines) == len(names), r.stdout + r.stderr
    for ln in lines:
        axioms = ln.split("axioms: [", 1)[1].rstrip("]").split(", ") if "axioms: [" in ln else []
        assert set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}, ln
