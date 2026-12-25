"""The step decisions of the `custodiet` program, the way to them (python/custodes_cert/stepdecide.py) and their
comparison with Lean (tools/decide_match.py), v0.1.9.1.

Three layers. Without a program: the questions, the package data, and the comparison on faulty tables. With programs
that only pretend to be `custodiet`: every reply but the right one gives the failing answers, never 0. With the real
program, built here from the checkout where cargo and its packages are at hand: all inputs, batches it has to refuse, and
a build with planted answers."""
# pyright: reportPrivateUsage=false
from __future__ import annotations

import errno
import itertools
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any, NoReturn, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner  # noqa: E402
from custodes_cert import stepdecide as sd  # noqa: E402
from tests.decisions import exit_code  # noqa: E402
from tools import decide_match as dm  # noqa: E402

Doc = dict[str, object]
GOOD_CERT = sd.Cert("read", "written", sd.G8Run(False, True, False))
GOOD_STEP = sd.Step(False, "ran", False, "0", False, True, GOOD_CERT)
GOOD_RECEIPT = sd.Receipt(True, True, True, False, "true", True, True, "1", *[True] * 6)
GOOD_REUSE = sd.Reuse(True, True, True, True, "read", "valid", True, True, "PASS", False, True, False)
# one question of each block with its best answer: what a caller must never get from a program that is not usable
BEST: list[tuple[sd.Question, str]] = [
    (GOOD_STEP, "PASS"), (sd.Restored(True, GOOD_CERT), "accept"), (sd.G8Step(False, [GOOD_CERT.g8]), "PASS"),
    (GOOD_RECEIPT, "ACCEPT"), (sd.Exit([("PASS", False)]), "0"), (GOOD_REUSE, "reuse"),
    (sd.Final("reuse", True, True), "REUSED")]
ASKED = [q for q, _ in BEST]
PYTHON = sys.executable      # one test replaces the value in sys
posix = pytest.mark.skipif(os.name == "nt", reason="the stand-ins are scripts with a #! line")


@pytest.fixture(scope="module")
def inputs() -> dict[str, list[sd.Question]]:
    return dm.questions()


@pytest.fixture(scope="module")
def table(inputs: dict[str, list[sd.Question]]) -> list[str]:
    return dm.expected(sd.reference(), inputs)


# ------------------------------------------------------------------------------------------ the questions

def test_the_facts_have_the_names_and_the_order_of_the_table() -> None:
    fields = {b.name: b.fields.split(" ") for b in sd.reference().blocks}
    for q in (GOOD_STEP, sd.Restored(True, GOOD_CERT), GOOD_RECEIPT, GOOD_REUSE, sd.Final("reuse", True, True)):
        assert [name for name, _ in q.facts()] == fields[q.block]
    assert set(fields) == {q.block for q in ASKED}


# Attribute -> name of its fact in the decision table, both in their order; a class stands for its own facts. Written by
# hand and not taken from stepdecide.py. All other tests fill the questions by position, and so do the inputs of
# decide_match.py: two attributes exchanged in the declaration and in `facts()` alike are seen only here.
NAMES: dict[type, dict[str, str | type]] = {
    sd.G8Run: {"stopped": "g8-stopped", "zero": "g8-zero", "waived": "waived-line"},
    sd.Cert: {"result": "result", "certificate": "certificate", "g8": sd.G8Run},
    sd.Step: {"record": "kind", "start": "start", "stopped": "stopped", "exit": "exit", "reused_line": "reused-line",
              "tool": "tool-step", "cert": sd.Cert},
    sd.Restored: {"named": "source-named", "cert": sd.Cert},
    sd.Receipt: {"found": "receipt", "report_wanted": "report-wanted", "report_there": "report-there",
                 "problems": "problems", "release": "release-field", "signers_file": "signers-file",
                 "plain_lines": "plain-lines", "release_lines": "release-lines", "namespace": "namespace", "pin": "pin",
                 "signature": "signature", "principal": "principal", "key_in_signature": "key-in-signature",
                 "signer_field": "signer-field"},
    sd.Reuse: {"warm": "mode", "listed": "listed", "signer": "signer", "inputs": "inputs", "entry": "entry",
               "signature": "signature", "names": "names", "key": "key", "verdict": "verdict",
               "record_only": "record-only", "evidence": "evidence", "doubt": "doubt"},
    sd.Final: {"decision": "decision", "g8_accepts": "g8-accepts", "unchanged": "unchanged"}}
# without these a question has fewer facts, or none
BASE: dict[type, dict[str, object]] = {
    sd.Step: {"record": False, "start": "ran"}, sd.Receipt: {"found": True}, sd.Final: {"decision": "reuse"}}
WORDS = {"kind": ("decide", "record"), "mode": ("cold", "warm")}      # facts that write a bool as a word


def flat(cls: type) -> list[str]:
    return [name for fact in NAMES[cls].values() for name in ([fact] if isinstance(fact, str) else flat(fact))]


def filled(cls: Callable[..., Any]) -> dict[str, object]:
    """Every attribute with its default, or with the value of BASE."""
    made: Any = cls(**BASE.get(cast(type, cls), {}))
    return {f.name: getattr(made, f.name) for f in fields(made)}


def name_faults(cls: type, make: Callable[..., Any], declared: Sequence[str]) -> list[str]:
    """What is wrong with the names of a class: `make` takes its attributes by name, `declared` is their order."""
    out = [] if list(declared) == list(NAMES[cls]) else ["the order of the declaration"]
    base = filled(cls)

    def facts(**given: object) -> dict[str, object]:
        return dict(make(**{**base, **given}).facts())
    if list(facts()) != flat(cls):
        return [*out, "the facts"]
    for attr, fact in NAMES[cls].items():
        if attr in ("found", "start"):      # each other value leaves facts out: see the test
            continue
        if isinstance(fact, str):
            name, first, old = fact, "", base[attr]
        else:                               # it holds another class, whose first attribute stands for it
            first = next(iter(NAMES[fact]))
            name, old = flat(fact)[0], filled(fact)[first]
        plain: tuple[object, object] = (False, True) if isinstance(old, bool) else ("one", "two")
        values = plain if isinstance(fact, str) else tuple(fact(**{first: v}) for v in plain)
        one, two = (facts(**{attr: v}) for v in values)
        moved = [n for n in one if one[n] != two.get(n)]
        if moved != [name] or (one[name], two[name]) != WORDS.get(name, plain):
            out.append(f"{attr} sets {', '.join(moved) or 'nothing'}, not {name}")
    return out


def exchanged(cls: Callable[..., Any], a: str, b: str) -> Callable[..., Any]:
    """The class with `a` and `b` exchanged in the declaration and in `facts()`: filled by position it is the same."""
    def make(**given: object) -> Any:
        return cls(**{{a: b, b: a}.get(k, k): v for k, v in given.items()})
    return make


def declared(cls: type) -> list[str]:
    return [f.name for f in fields(cls)]


def test_each_attribute_sets_the_fact_of_its_own_name(table: list[str]) -> None:
    for cls in NAMES:
        assert name_faults(cls, cls, declared(cls)) == [], cls
    assert {*sd.Question.__subclasses__(), sd.G8Run, sd.Cert} == {*NAMES, sd.G8Step, sd.Exit}
    # the names in the table that Lean printed, and those of the JSON question
    in_table = {b.name: b.fields for b in sd.reference().blocks}
    for q in (GOOD_STEP, sd.Restored(), GOOD_RECEIPT, GOOD_REUSE, sd.Final("reuse")):
        assert in_table[q.block].split(" ") == flat(type(q)) and list(q.json()) == ["block", *flat(type(q))]
    assert in_table["g8"] == f"canceled {{{','.join(flat(sd.G8Run))} of each kind of G8 run that occurs}}"
    # the questions and values that `name_faults` leaves out
    assert sd.Step(record=True, start="no-mark").facts() == [("kind", "record"), ("start", "no-mark")]
    assert sd.Receipt(found=False).facts() == [("receipt", "absent")] and GOOD_RECEIPT.facts()[0] == ("receipt", "found")
    refused_g8 = sd.G8Run(stopped=False, zero=False, waived=True)
    assert sd.G8Step(canceled=True, runs=[refused_g8]).json() == {
        "block": "g8", "canceled": True, "runs": [{"g8-stopped": False, "g8-zero": False, "waived-line": True}]}
    assert sd.Exit(verdicts=[("PASS", True), ("FAIL", False)]).json() == {
        "block": "exit", "verdicts": [{"word": "PASS", "record": True}, {"word": "FAIL", "record": False}]}
    # a certificate that G8 refused, with a WAIVED line: with zero and waived exchanged its step was PASS
    step = sd.Step(record=False, start="ran", stopped=False, exit="0", tool=True,
                   cert=sd.Cert(result="read", certificate="written", g8=refused_g8))
    assert f"{step.text()} -> FAIL" in table


def test_two_attributes_exchanged_in_the_whole_class_are_seen() -> None:
    """Every pair with values of one type. With another type the exchange breaks the annotations."""
    n = 0
    for cls, names in NAMES.items():
        value = filled(cls)
        for a, b in itertools.combinations(names, 2):
            if type(value[a]) is not type(value[b]):
                continue
            order = [{a: b, b: a}.get(x, x) for x in declared(cls)]
            both = name_faults(cls, exchanged(cls, a, b), order)
            assert "the order of the declaration" in both and len(both) > 1, (cls, a, b)
            assert name_faults(cls, exchanged(cls, a, b), declared(cls)), (cls, a, b)     # by the facts alone
            n += 1
    assert n == 3 + 1 + 7 + 0 + 67 + 39 + 1       # in the order of NAMES
    # filled by position the exchanged class gives the same facts: no other test can see it
    assert exchanged(sd.G8Run, "zero", "waived")(stopped=False, waived=True, zero=False).facts() == GOOD_CERT.g8.facts()
    assert name_faults(sd.G8Run, exchanged(sd.G8Run, "zero", "waived"), declared(sd.G8Run)) == [
        "zero sets waived-line, not g8-zero", "waived sets g8-zero, not waived-line"]


def test_a_fact_nobody_established_never_helps(table: list[str]) -> None:
    rows = {name: dict(x.split(" -> ") for x in lines[2:]) for name, lines in dm.rows_of(table).items() if name}
    for q, want in ((sd.Step(False), "ERROR"), (sd.Step(True), "SKIP"), (sd.Step(False, "ran"), "ERROR"),
                    (sd.Step(False, "ran", False, "0"), "FAIL"), (sd.Restored(), "refuse"), (sd.Restored(True), "refuse"),
                    (sd.G8Step(False), "SKIP"), (sd.G8Step(False, [sd.G8Run()]), "FAIL"),
                    (sd.Receipt(), "REFUSE no-receipt"), (sd.Exit(), "1"), (sd.Reuse(), "run cold"),
                    (sd.Reuse(True), "run not-listed"), (sd.Final("reuse"), "RUN")):
        assert rows[q.block][q.text()] == want, q
    assert rows["receipt"][sd.Receipt(True).text()].startswith("REFUSE problems,")


def test_values_become_words() -> None:
    codes: list[int | None] = [0, 1, 2, 137, -9, None]
    assert [sd.exit_word(c) for c in codes] == ["0", "1", "other", "other", "other", "other"]
    assert [sd.count_word(n) for n in (0, 1, 2, 7)] == ["0", "1", "2+", "2+"]
    assert sd.Exit([("REUSED", True), ("PASSED", False), ("PASS", False), ("REUSED", True)]).text() == "PASS ? r:REUSED"
    assert sd.G8Step(True, [sd.G8Run(), GOOD_CERT.g8, sd.G8Run()]).text() == "1 010 100"


def test_the_failing_answers_fail() -> None:
    for q, best in BEST:
        assert q.refusal() != best
    words = [(sd.Step(record).refusal(), record) for record in (False, True)]
    assert words == [("ERROR", False), ("SKIP", True)]
    for word, record in words:      # with either in a run its exit code is not 0, even if a program answers again
        out = runner.StepOutcome("x", word, 0.0, None, "", None, [])
        assert exit_code([out], frozenset({"x"} if record else ())) != 0


# ------------------------------------------------------------------------------------------ the package data

def test_the_committed_table_is_small_and_whole(table: list[str]) -> None:
    assert sd.REFERENCE.stat().st_size < 20_000
    assert (len(table), sum(len(x.encode()) + 1 for x in table)) == (90560, 5281946)
    assert [(b.name, len(b.answers)) for b in sd.reference().blocks] == dm.proved_counts()


def test_a_damaged_committed_table_is_refused(tmp_path: Path, inputs: dict[str, list[sd.Question]]) -> None:
    place = tmp_path / "t.json"
    text = sd.REFERENCE.read_text(encoding="utf-8")

    def used(changed: str) -> list[str]:
        place.write_text(changed, encoding="utf-8")
        return dm.expected(sd.reference(place), inputs)
    assert used(text)
    doc = json.loads(text)
    for block in range(7):
        for what in ("one answer moved", "two answers exchanged", "one answer less"):
            new = json.loads(text)
            b = new["blocks"][block]
            runs = " ".join(b["runs"]).split(" ")
            if what == "one answer moved":          # the border between two runs moves by one input
                (w0, n0), (w1, n1) = (r.split("x") for r in runs[:2])
                runs[:2] = [f"{w0}x{int(n0) + 1}", f"{w1}x{int(n1) - 1}"]
            elif what == "two answers exchanged":
                b["answers"][:2] = b["answers"][1::-1]
            else:
                w0, n0 = runs[-1].split("x")
                runs[-1] = f"{w0}x{int(n0) - 1}"
            b["runs"] = runs
            with pytest.raises((sd.DecideError, dm.SetupError)):
                used(json.dumps(new))
    doc["sha256"] = "0" * 64
    for bad in (json.dumps(doc), text[:-200], "", "[]", "{}", text.replace("0x6 ", "99x6 ", 1), text.replace("0x6 ", "0y6 ", 1)):
        assert bad != text
        with pytest.raises((sd.DecideError, dm.SetupError)):
            used(bad)


# ------------------------------------------------------------------------------------------ the comparison

def test_faulty_tables_and_replies_are_seen(table: list[str], inputs: dict[str, list[sd.Question]],
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    asked = [q for block in inputs.values() for q in block]
    answers = [a for b in sd.reference().blocks for a in b.answers]
    assert dm.table_problems(dm.sealed(table), table) == [] == dm.reply_problems(asked, answers, answers)
    n, missed = dm.faults_not_seen(table, asked, answers)
    assert (n, missed) == (47, [])
    at = table.index("reuse 1 1 -> REUSED")
    one = [*table[:at], "reuse 1 1 -> ERROR", *table[at + 1:]]
    assert dm.table_problems(dm.sealed(one), table) == [
        "final: the table says 'reuse 1 1 -> ERROR', expected 'reuse 1 1 -> REUSED'"]
    crlf = dm.sealed(table).replace("\n", "\r\n")
    assert dm.table_problems(crlf, table)

    def blind(*a: object) -> list[str]:
        return []
    monkeypatch.setattr(dm, "table_problems", blind)        # a comparison that sees nothing is itself found out
    assert len(dm.faults_not_seen(table, asked, answers)[1]) == 38
    monkeypatch.setattr(dm, "reply_problems", blind)
    assert len(dm.faults_not_seen(table, asked, answers)[1]) == 47


def test_the_label_says_what_was_compared() -> None:
    here = Path(sys.executable)
    with_lean, without = dm.label(True, 5, here), dm.label(False, 5, here)
    assert with_lean.startswith("Exhaustively matched: Lean and this program") and "no proof" in with_lean
    assert "Exhaustively" not in without and "Lean was not asked in this run" in without
    assert all(dm.platform_name() in x and "platforms were not compared here" in x for x in (with_lean, without))


def test_without_a_program_or_lean_there_is_no_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    assert dm.main(["--without-lean", "--exe", str(tmp_path / "none")]) == 2
    monkeypatch.setenv("PATH", str(tmp_path))
    assert dm.main(["--exe", sys.executable]) == 2          # never quietly the weaker comparison
    said = capsys.readouterr()
    assert "atched" not in said.out and "--without-lean" in said.err


@posix
def test_lake_is_not_called_when_it_would_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    """Lake fetches a missing package even with --no-build. The only programs on the search path are a `lake` that
    leaves a mark and a `git` that names one revision, so nothing here can reach the network."""
    lean, tools, called = tmp_path / "lean", tmp_path / "tools", tmp_path / "called"
    packages = lean / ".lake" / "packages"
    lean.mkdir()
    tools.mkdir()
    for name, does in (("lake", f"open({str(called)!r}, 'w').close(); raise SystemExit(1)"), ("git", "print('a' * 40)")):
        (tools / name).write_text(f"#!{PYTHON} -IS\n{does}\n", encoding="utf-8")
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setattr(dm, "LEAN", lean)

    def manifest(**revs: str) -> None:
        listed = [{"name": n, "type": "git", "rev": r, "url": "https://example.invalid"} for n, r in revs.items()]
        (lean / "lake-manifest.json").write_text(json.dumps({"packages": listed}), encoding="utf-8")

    def says(why: str) -> None:
        with pytest.raises(dm.SetupError, match="Lake was not called, because it would download packages") as e:
            dm.lean_print()
        assert why in str(e.value) and "--without-lean" in str(e.value) and not called.exists()
    manifest(one="a" * 40, two="a" * 40)
    says("there is no folder")
    for how in ([], ["--write"]):       # as a command; --write must not touch the committed table either
        before = sd.REFERENCE.read_bytes()
        assert dm.main([*how, *([] if how else ["--exe", sys.executable])]) == 2
        said = capsys.readouterr()
        assert "there is no folder" in said.err and "atched" not in said.out and not called.exists()
        assert sd.REFERENCE.read_bytes() == before
    packages.parent.mkdir()
    packages.symlink_to(tmp_path / "gone")
    says("there is no folder")
    packages.unlink()
    (packages / "one").mkdir(parents=True)
    says("two: missing")
    (packages / "two").mkdir()
    manifest(one="a" * 40, two="b" * 40)
    says("manifest pins " + "b" * 40)
    (lean / "lake-manifest.json").write_text("{", encoding="utf-8")
    says("cannot be checked")
    for form in ("[]", "null", "1", '{"packages": null}', '{"packages": 1}', '{"packages": [1]}'):
        (lean / "lake-manifest.json").write_text(form, encoding="utf-8")
        # as a program of its own, without beartype (-I), under which the wrong form is another error
        r = subprocess.run([sys.executable, "-I", "-c", f"import pathlib, sys; sys.path[:0] = {[str(REPO), str(REPO / 'python')]}; "
                            f"from tools import decide_match as dm; dm.LEAN = pathlib.Path({str(lean)!r}); "
                            "sys.exit(dm.main(['--exe', sys.executable]))"], capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and "Lake was not called" in r.stderr and "Traceback" not in r.stderr, (form, r.stderr)
    manifest(one="a" * 40, two="a" * 40)
    with pytest.raises(dm.SetupError, match="custodes-policy is not current"):      # all there: now Lake is asked
        dm.lean_print()
    assert called.exists()


# ------------------------------------------------------------------------------------------ programs that pretend

def right_answers() -> list[Doc]:
    return [{"block": q.block, "input": q.text(), "answer": a} for q, a in BEST]


def right_reply() -> Doc:
    return {"schema": sd.ANSWERS, "table": sd.reference().sha256, "answers": right_answers()}


def stand_in(folder: Path, says: str | bytes, end: str = "") -> Path:
    """A program that writes `says` whatever it is asked, then runs `end`."""
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "custodiet"
    data = says if isinstance(says, bytes) else says.encode()
    (folder / "says").write_bytes(data)
    exe.write_text(f"#!{PYTHON} -IS\nimport os, signal, sys, time\nsys.stdin.buffer.read()\n"
                   f"sys.stdout.buffer.write(open({str(folder / 'says')!r}, 'rb').read())\nsys.stdout.flush()\n{end}\n",
                   encoding="utf-8")
    exe.chmod(0o755)
    return exe


def refused(program: sd.Program, why: str) -> None:
    """Every answer is the failing one, `problem` says why, and a later question gets no other answer."""
    assert program.ask(ASKED) == [q.refusal() for q in ASKED]
    assert why in program.problem, program.problem
    assert program.ask([sd.Exit([("PASS", False)])]) == ["1"]


@posix
def test_the_right_reply_counts(tmp_path: Path) -> None:
    program = sd.Program(stand_in(tmp_path, json.dumps(right_reply())))
    assert program.ask(ASKED) == [a for _, a in BEST] and program.problem == ""


def changed(**fields: object) -> str:
    return json.dumps({**right_reply(), **fields})


def answers_with(at: int, **fields: object) -> str:
    answers = right_answers()
    answers[at] = {**answers[at], **fields}
    return changed(answers=answers)


def replies() -> list[tuple[str, str | bytes, str, str]]:
    good = json.dumps(right_reply())
    listed = right_answers()
    return [
        ("another source", changed(table="0" * 64), "", "built from another source"),
        ("no hash", changed(table=None), "", "built from another source"),
        ("exit code 1", good, "sys.exit(1)", "ended with 1"),
        ("exit code 2", good, "sys.exit(2)", "ended with 2"),
        ("killed", good, "os.kill(os.getpid(), signal.SIGKILL)", "ended with -9"),
        ("slow", good, "time.sleep(60)", "gave no answer in"),
        ("nothing", "", "", "not readable"),
        ("cut off", good[:-1], "", "not readable"),
        ("half", good[:len(good) // 2], "", "not readable"),
        ("twice", good + good, "", "not readable"),
        ("no UTF-8", b"\xff" + good.encode(), "", "not readable"),
        ("a field twice", good[:-1] + ', "table": "' + sd.reference().sha256 + '"}', "", "not readable"),
        ("very deep", "[" * 200_000, "", "not readable"),
        ("a list", "[]", "", "another form"),
        ("another schema", changed(schema=sd.ASK), "", "another form"),
        ("one field more", changed(remark=1), "", "another form"),
        ("no answers", changed(answers=None), "", "each question once"),
        ("one answer less", changed(answers=listed[:-1]), "", "each question once"),
        ("one answer more", changed(answers=[*listed, listed[0]]), "", "each question once"),
        ("another order", changed(answers=listed[::-1]), "", "asked was"),
        ("another input", answers_with(4, input="PASS r:PASS"), "", "asked was"),
        ("another block", answers_with(4, block="final"), "", "asked was"),
        ("an answer that is none", answers_with(4, answer="2"), "", "no answer of the decision exit"),
        ("an answer of another block", answers_with(4, answer="PASS"), "", "no answer of the decision exit"),
        ("a number", answers_with(4, answer=0), "", "no answer of the decision exit"),
        ("an answer without input", changed(answers=[{"block": "step", "answer": "PASS"}, *listed[1:]]), "", "another form"),
        ("an answer that is a text", changed(answers=["PASS", *listed[1:]]), "", "another form")]


@posix
@pytest.mark.parametrize(("says", "end", "why"), [r[1:] for r in replies()], ids=[r[0] for r in replies()])
def test_any_other_reply_fails(tmp_path: Path, says: str | bytes, end: str, why: str) -> None:
    refused(sd.Program(stand_in(tmp_path, says, end), timeout_s=1.0 if "sleep" in end else 30.0), why)


@posix
def test_a_program_that_failed_once_is_not_asked_again(tmp_path: Path) -> None:
    """The first run ends with 1, each later one is right: the answers stay the failing ones."""
    seen = tmp_path / "seen"
    exe = stand_in(tmp_path, json.dumps(right_reply()), f"if not os.path.exists({str(seen)!r}):\n"
                                                        f"    open({str(seen)!r}, 'w').close()\n    sys.exit(1)")
    program = sd.Program(exe)
    for _ in range(2):
        assert program.ask(ASKED) == [q.refusal() for q in ASKED] and "ended with 1" in program.problem
    assert seen.is_file() and sd.Program(exe).ask(ASKED) == [a for _, a in BEST]


@posix
def test_no_program_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refused(sd.Program(tmp_path / "none"), "cannot be started")
    refused(sd.Program(tmp_path), "cannot be started")
    exe = stand_in(tmp_path / "a", json.dumps(right_reply()))
    exe.chmod(0o644)
    refused(sd.Program(exe), "cannot be started")
    (tmp_path / "text").write_text("custodiet", encoding="utf-8")
    (tmp_path / "text").chmod(0o755)
    refused(sd.Program(tmp_path / "text"), "cannot be started")
    monkeypatch.setattr(sd, "REFERENCE", tmp_path / "no.json")
    exe.chmod(0o755)
    refused(sd.Program(exe), "package data")


def planted(error: BaseException) -> Callable[..., Any]:
    def fails(*a: object, **k: object) -> Any:
        raise error
    return fails


def test_an_error_while_looking_for_the_program_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each error is planted, because the Python versions differ in what they raise: Path.is_file raises PermissionError
    before 3.14, Path.resolve RuntimeError for a loop of links before 3.13."""
    real = os.stat

    def closed(path: Any, *a: Any, **k: Any) -> os.stat_result:
        if Path(os.fsdecode(path)).name in ("custodiet", "custodiet.exe"):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path, *a, **k)
    given = str(tmp_path / "custodiet")
    (tmp_path / "custodiet").write_text("", encoding="utf-8")
    for env, why in ((given, "$CUSTODIET_EXE names no file"), (None, "there is no custodiet")):
        with monkeypatch.context() as m:
            m.delenv("CUSTODIET_EXE", raising=False)
            if env:
                m.setenv("CUSTODIET_EXE", env)
            m.setattr(os, "stat", closed)
            m.setattr(Path, "is_file", planted(PermissionError(errno.EACCES, "Permission denied")))
            refused(sd.Program(), why)
    places: list[tuple[object, str, BaseException]] = [
        (Path, "resolve", RuntimeError("Symlink loop from 'custodiet'")), (Path, "resolve", OSError(errno.ELOOP, "loop")),
        (Path, "resolve", FileNotFoundError(errno.ENOENT, "gone")), (sysconfig, "get_path", KeyError("scripts")),
        (sysconfig, "get_path", ModuleNotFoundError("_sysconfigdata")), (sysconfig, "get_path", MemoryError())]
    for owner, name, error in places:
        with monkeypatch.context() as m:
            m.delenv("CUSTODIET_EXE", raising=False)
            m.setattr(owner, name, planted(error))
            with pytest.raises(sd.DecideError, match="cannot be looked for"):
                sd.find()
            refused(sd.Program(), type(error).__name__)
    for nowhere in ("", None):
        with monkeypatch.context() as m:
            m.delenv("CUSTODIET_EXE", raising=False)
            m.setattr(sys, "executable", nowhere)
            refused(sd.Program(), "does not know where it is")


@posix
def test_closed_folders_loops_and_vanished_folders_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same without a planted error, as this Python and this system do it."""
    right = json.dumps(right_reply())
    (tmp_path / "loop").symlink_to(tmp_path / "pool")
    (tmp_path / "pool").symlink_to(tmp_path / "loop")
    refused(sd.Program(tmp_path / "loop"), "cannot be started")
    monkeypatch.setenv("CUSTODIET_EXE", str(tmp_path / "loop"))
    refused(sd.Program(), "$CUSTODIET_EXE names no file")
    exe = stand_in(tmp_path / "closed", right)
    monkeypatch.setenv("CUSTODIET_EXE", str(exe))
    assert sd.Program().ask(ASKED) == [a for _, a in BEST]
    if os.geteuid() != 0:               # root reads everything
        exe.parent.chmod(0)
        try:
            refused(sd.Program(), "$CUSTODIET_EXE names no file")
            refused(sd.Program(exe), "cannot be started")
        finally:
            exe.parent.chmod(0o755)
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    refused(sd.Program(Path("custodiet")), "FileNotFoundError")


def test_damaged_package_data_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = sd.REFERENCE.read_text(encoding="utf-8")
    place = tmp_path / "t.json"
    monkeypatch.setattr(sd, "REFERENCE", place)
    long = "has a run of impossible length"
    # 10**15 answers are more than any address space: without the limit this is a MemoryError at once and fills nothing
    huge = [(text.replace("0x6 ", f"0x{n} ", 1), long) for n in (10**15, 10**30, -1)]
    many = text.replace("0x6 ", "0x900000 " * 3, 1)       # each run alone would be possible
    for bad, why in (("[" * 200_000, "RecursionError"), ('{"schema":' * 200_000, "RecursionError"), *huge, (many, long),
                     (text.replace("0x6 ", f"{10**30}x6 ", 1), "IndexError")):
        assert bad != text
        place.write_text(bad, encoding="utf-8")
        with pytest.raises(sd.DecideError, match=f"package data .*{why}"):
            sd.reference()
        refused(sd.Program(Path(PYTHON)), "package data")
    place.write_text(text, encoding="utf-8")
    assert sd.reference().title == dm.TITLE
    for error in (RecursionError("too deep"), MemoryError(), PermissionError(errno.EACCES, "closed"), OverflowError("large")):
        with monkeypatch.context() as m:
            m.setattr(sd, "loads", planted(error))
            refused(sd.Program(Path(PYTHON)), f"package data {place} cannot be used ({type(error).__name__}")


def test_an_error_while_asking_fails_and_a_fault_of_the_caller_stays_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    for error in (MemoryError(), RecursionError("too deep"), BlockingIOError(errno.EAGAIN, "no process left")):
        with monkeypatch.context() as m:
            m.setattr(subprocess, "run", planted(error))
            refused(sd.Program(Path(PYTHON)), "no usable answer from the program custodiet: ")
        with monkeypatch.context() as m:
            m.setattr(sd, "canonical", planted(error))
            refused(sd.Program(Path(PYTHON)), "no usable answer from the program custodiet: ")
    with monkeypatch.context() as m:
        m.setattr(sd, "canonical", planted(AttributeError("a fault of the code")))
        with pytest.raises(AttributeError):
            sd.Program(Path(PYTHON)).ask(ASKED)


@posix
def test_a_program_on_the_search_path_is_not_taken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = stand_in(tmp_path / "path", json.dumps(right_reply()))
    empty = tmp_path / "python"
    empty.mkdir()

    def nowhere(*a: object) -> str:
        return str(empty)
    monkeypatch.setattr(sys, "executable", str(empty / "python"))
    monkeypatch.setattr(sysconfig, "get_path", nowhere)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("CUSTODIET_EXE", raising=False)
    refused(sd.Program(), "there is no custodiet in")
    monkeypatch.setenv("CUSTODIET_EXE", str(tmp_path / "gone"))
    refused(sd.Program(), "$CUSTODIET_EXE names no file")
    monkeypatch.setenv("CUSTODIET_EXE", str(exe))
    assert sd.Program().ask(ASKED) == [a for _, a in BEST]
    monkeypatch.delenv("CUSTODIET_EXE")
    shutil.copy(exe, empty / "custodiet")
    assert sd.Program().ask(ASKED) == [a for _, a in BEST]
    # an older program beside Python does not come before the one that was installed with this package (--target)
    stand_in(empty, json.dumps({**right_reply(), "table": "0" * 64}))
    refused(sd.Program(), "built from another source")
    (tmp_path / "inst" / "custodes_cert").mkdir(parents=True)
    stand_in(tmp_path / "inst" / "bin", json.dumps(right_reply()))
    monkeypatch.setattr(sd, "__file__", str(tmp_path / "inst" / "custodes_cert" / "stepdecide.py"))
    assert sd.Program().ask(ASKED) == [a for _, a in BEST]


@posix
def test_a_text_that_is_no_text_never_reaches_an_answer(tmp_path: Path) -> None:
    program = sd.Program(stand_in(tmp_path, json.dumps(right_reply())))
    assert program.ask([sd.Exit([("\ud800", False)])]) == ["1"] and "cannot be written" in program.problem
    assert program.ask([]) == []


# ------------------------------------------------------------------------------------------ the real program

def unbuildable(why: str) -> NoReturn:
    """A skip on a machine without Rust, and a failure where the crates were fetched for these tests: the CI job sets
    the variable, because a skip there would leave the shipped program uncompared behind a green run."""
    if os.environ.get("CUSTODES_CARGO_REQUIRED"):
        pytest.fail(f"{why}, and CUSTODES_CARGO_REQUIRED is set")
    pytest.skip(why)


def cargo(args: Sequence[str], target: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Cargo in rust/, without the network. Where cargo or a package is not on the machine: see `unbuildable`."""
    env = dict(os.environ)
    env["PATH"] = env.get("PATH", "") + os.pathsep + str(Path.home() / ".cargo" / "bin")
    env["CARGO_TARGET_DIR"] = str(target or REPO / "rust" / "target")
    exe = shutil.which("cargo", path=env["PATH"])
    if exe is None:
        unbuildable("no cargo")
    r = subprocess.run([exe, *args, "--locked", "--offline"], cwd=REPO / "rust", capture_output=True, text=True,
                       timeout=900, env=env, check=False)
    if r.returncode != 0 and ("--offline" in r.stderr or "offline mode" in r.stderr):
        unbuildable("cargo has not all packages on this machine")
    return r


@pytest.fixture(scope="module")
def exe() -> Path:
    """The program as the runner builds it; nothing is done when it is current."""
    r = cargo(["build", "--release", "-p", "custodes-cli"])
    assert r.returncode == 0, r.stderr[-1500:]
    return dm.EXE


@pytest.fixture(scope="module")
def planted_exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("planted")
    r = cargo(["build", "-p", "custodes-cli", "--features", "planted-answers"], target)
    assert r.returncode == 0, r.stderr[-1500:]
    return target / "debug" / dm.EXE.name


def test_rust_gives_the_committed_answers(exe: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dm.main(["--without-lean", "--exe", str(exe)]) == 0
    said = capsys.readouterr().out
    assert said.count("PASS ") == 4 and "all 90545 inputs in one batch" in said and "Lean was not asked" in said


@pytest.mark.lean_kernel
def test_rust_and_lean_give_the_same_answers(exe: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = dm.main(["--exe", str(exe)])
    said = capsys.readouterr()
    assert code == 0, said.out + said.err
    assert said.out.count("PASS ") == 6 and "Exhaustively matched" in said.out


def test_planted_answers_are_seen(exe: Path, planted_exe: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dm.main(["--expect-planted", "--exe", str(planted_exe)]) == 0
    assert dm.main(["--expect-planted", "--exe", str(exe)]) == 1
    capsys.readouterr()
    assert dm.main(["--without-lean", "--exe", str(planted_exe)]) == 1
    said = capsys.readouterr().out
    assert "FAIL the print of Rust and the committed table: 7 difference(s)" in said and "atched" not in said


def test_a_release_build_refuses_planted_answers(tmp_path: Path) -> None:
    r = cargo(["check", "--release", "-p", "custodes-core", "--features", "planted-answers"], tmp_path)
    assert r.returncode != 0 and "never for a release build" in r.stderr


def swap(names: tuple[str, str], real: Callable[[sd.Receipt], list[tuple[str, object]]],
         ) -> Callable[[sd.Receipt], list[tuple[str, object]]]:
    a, b = names

    def facts(q: sd.Receipt) -> list[tuple[str, object]]:
        return [({a: b, b: a}.get(n, n), v) for n, v in real(q)]
    return facts


def test_two_names_exchanged_in_python_are_seen(exe: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q = sd.Receipt(True, True, True, False, "true", True, True, "1", True, False, *[True] * 4)
    assert sd.Program(exe).ask([q]) == ["REFUSE release-pin"]
    monkeypatch.setattr(sd.Receipt, "facts", swap(("namespace", "pin"), sd.Receipt.facts))
    program = sd.Program(exe)
    assert program.ask([q]) == [q.refusal()] and "asked was" in program.problem


def malformed() -> list[str | bytes]:
    """Batches of one good question and one fault, or no batch at all."""
    good = [q.json() for q in ASKED]
    whole = {"schema": sd.ASK, "questions": good}
    text = json.dumps(whole)
    out: list[str | bytes] = [
        "", " ", "null", "[]", "{}", '"decide"', "0", text[:-1], text[1:], text + text, text + "x", "\ufeff" + text,
        b"\xff" + text.encode(), text.encode("utf-16"), "[" * 5000, text.replace("true", "True"), text.replace("true", "1"),
        text.replace("false", "null"), text.replace("false", '"false"'), text.replace('"', "'"), text[:-1] + ",}",
        text.replace('"unchanged": true', '"unchanged": false, "unchanged": true'),
        text.replace('"schema"', '"schema": "custodes.decide/1", "schema"')]
    changes: list[Doc] = [
        {"schema": "custodes.decide/2"}, {"schema": None}, {"schema": [sd.ASK]}, {"questions": None}, {"questions": {}},
        {"questions": []}, {"questions": "all"}, {"questions": [good]}, {"questions": [*good, None]},
        {"questions": [*good, {}]}, {"questions": [*good, {"block": "all"}]}, {"questions": [*good, {"block": 1}]},
        {"remark": True}]
    out += [json.dumps({**whole, **c}) for c in changes]
    out += [json.dumps({k: v for k, v in whole.items() if k != left}) for left in whole]
    wrong: list[tuple[int, Doc]] = [
        (0, {"kind": "deciding"}), (0, {"start": "started"}), (0, {"start": "no-tool"}), (0, {"exit": 0}),
        (0, {"exit": "2"}), (0, {"result": "READ"}), (0, {"certificate": ""}), (1, {"record": True}),
        (2, {"runs": None}), (2, {"runs": [{}]}), (2, {"runs": [[False, True, False]]}),
        (2, {"runs": [{**dict(GOOD_CERT.g8.facts()), "zero": True}]}), (3, {"receipt": "there"}), (3, {"receipt": "absent"}),
        (3, {"release-lines": 1}), (3, {"release-field": True}), (4, {"verdicts": ["PASS"]}),
        (4, {"verdicts": [{"word": None, "record": False}]}), (4, {"verdicts": [{"word": "PASS"}]}),
        (4, {"verdicts": [{"word": "PASS", "record": 0}]}), (5, {"mode": "WARM"}), (5, {"signature": True}),
        (6, {"decision": "run"}), (6, {"decision": "run no-decision"}), (6, {"g8_accepts": True})]
    for at, change in wrong:
        questions = [dict(q) for q in good]
        questions[at] |= change
        out.append(json.dumps({**whole, "questions": questions}))
    return out


def test_a_malformed_batch_is_refused_as_a_whole(exe: Path) -> None:
    def run(batch: str | bytes, *args: str) -> subprocess.CompletedProcess[bytes]:
        data = batch.encode() if isinstance(batch, str) else batch
        return subprocess.run([str(exe), "decide", *args], input=data, capture_output=True, timeout=60, check=False)
    fine = run(json.dumps({"schema": sd.ASK, "questions": [q.json() for q in ASKED]}))
    assert fine.returncode == 0 and [a["answer"] for a in json.loads(fine.stdout)["answers"]] == [a for _, a in BEST]
    batches = malformed()
    assert len(batches) > 60
    for batch in batches:
        r = run(batch)
        assert (r.returncode, r.stdout) == (2, b""), batch[:300]
        assert r.stderr.startswith(b"custodiet decide: ") and b"panicked" not in r.stderr, batch[:300]
    for args in (["--tables"], ["--table", "x"], ["x"]):
        r = run("", *args)
        assert (r.returncode, r.stdout) == (2, b"")


def test_the_command_is_not_in_the_help(exe: Path) -> None:
    r = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0 and "custodiet" in r.stdout
    assert not any(line.split()[:1] == ["decide"] for line in r.stdout.splitlines())
