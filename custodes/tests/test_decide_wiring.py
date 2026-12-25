"""G3 without a usable answer of custodes-decide: every unit fails, nothing is recorded, and the finding says how to build
the program (python/custodes_cert/decide.py). One plant for each way an answer can be no answer. The program is replaced
by a script that asks the real one and changes what it says; everything else runs as in tests/test_decide_side_by_side.py."""
from __future__ import annotations

import ast
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import decide, declledger as dl  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import GateError, Report  # noqa: E402
from tests.test_decide_side_by_side import Side, pytestmark as _marks  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402

pytestmark = _marks
H = "0" * 64
KEYS = [f"F {H} {H}", "N 3 0 0 0", "N - 0 - 0"]


def replaced(tmp: Path, change: str) -> Path:
    """A program that hands its input to the real one and then does `change` to `out` (its lines) or `code`."""
    p = tmp / "custodes-decide"
    p.write_text(f"#!{sys.executable} -I\nimport os, subprocess, sys, time\n"
                 f"r = subprocess.run([{str(decide.EXE)!r}], input=sys.stdin.buffer.read(), stdout=subprocess.PIPE)\n"
                 f"out, code = r.stdout.decode().split('\\n')[:-1], r.returncode\n{change}\n"
                 "sys.stdout.write(''.join(x + '\\n' for x in out)); sys.stdout.flush(); sys.exit(code)\n", encoding="utf-8")
    p.chmod(0o755)
    return p


# what the program does -> what the finding says
PLANTS = {
    "it was built from another source": ("a = out[0].split(' '); a[4] += '0a'; out[0] = ' '.join(a)",
                                         "was built from another Custodes/Policy/Reuse.lean"),
    "it was built from another release rule": ("a = out[0].split(' '); a[6] += '0a'; out[0] = ' '.join(a)",
                                               "was built from another Custodes/Policy/ReleaseReuse.lean"),
    "it was built by another Lean": ("a = out[0].split(' '); a[1] = '4.14.0'; out[0] = ' '.join(a)", "was built by Lean 4.14.0"),
    "it is another program": ("out[0] = 'hello'", "is another program"),
    "it says nothing": ("out = []", "is another program"),
    "the answer is cut off": ("out = out[:-1]", "cut off"),
    "the answer is cut in the middle": ("out = out[:len(out) // 2 + 1]", "cut off"),
    "the last line counts wrong": ("out[-1] = 'END 0 0'", "cut off"),
    "one answer is left out": ("del out[1]", "cut off"),
    "one hit too many": ("out[1:1] = ['N hit 3']; a = out[-1].split(' '); out[-1] = f'END {a[1]} {int(a[2]) + 1}'",
                         "one to this question|answers for ledger line"),
    "a hit where there was none": ("out = ['N hit 7' if x == 'N not-certified' else x for x in out]", "answers for ledger line 7"),
    "a hit without a line": ("out = ['N hit' if x.startswith('N ') else x for x in out]", "not one to this question"),
    "an unknown word": ("out = ['N perhaps' if x.startswith('N ') else x for x in out]", "not one to this question"),
    "an unknown line": ("out[1] = 'Q ' + out[1]", "not one to this question"),
    "it fails after a good answer": ("code = 3", "refuses the facts"),
    "it is killed": ("os.kill(os.getpid(), 9)", "ended by signal 9"),
    "it does not end": ("time.sleep(60)", "gave no answer in 2 s"),
    "it is not text": ("sys.stdout.buffer.write(b'\\xff\\n'); sys.stdout.flush()", "cannot be compared"),
}


@pytest.mark.parametrize("what", PLANTS)
def test_no_answer_from_a_program_that(what: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    change, says = PLANTS[what]
    assert decide.ask("plan", KEYS).words["N"] == ["hit 3", "not-certified"]          # the control
    monkeypatch.setattr(decide, "EXE", replaced(tmp_path, change))
    monkeypatch.setattr(decide, "TIMEOUT", 2)
    with pytest.raises(decide.DecideError, match=says) as e:
        decide.ask("plan", KEYS)
    assert decide.BUILD in str(e.value) and "nothing counts as checked" in str(e.value)


def test_a_replaced_program_that_changes_nothing_is_heard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The control of the plants above: the script itself is no reason."""
    monkeypatch.setattr(decide, "EXE", replaced(tmp_path, "pass"))
    assert decide.ask("plan", KEYS).words["N"] == ["hit 3", "not-certified"]


def folder(tmp: Path, name: str) -> Path:
    (tmp / name).mkdir()
    return tmp / name


def nothing_counts(w: Side, says: str) -> None:
    before = w.lines()
    r = w.release()
    assert r.code == 1 and says in r.findings and decide.BUILD in r.findings, r
    assert "REUSED BY KEY" not in r.notes and "leanchecker and nanoda accept" not in r.notes
    assert w.lines() == before


@pytest.mark.parametrize("verified", [False, True], ids=["empty ledger", "full ledger"])
@pytest.mark.parametrize("how", ["missing", "missing, one on PATH", "old", "no program"])
def test_the_whole_gate_fails_without_it(how: str, verified: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = Side(tmp_path / "w", monkeypatch, g3)
    if verified:
        w.verified()
    old, same = (replaced(folder(tmp_path, n), PLANTS["it was built from another source"][0] if n == "old" else "pass")
                 for n in ("old", "same"))
    monkeypatch.setattr(decide, "EXE", tmp_path / "nowhere" / "custodes-decide")
    says = "custodes-decide is not built"
    if how == "missing, one on PATH":
        monkeypatch.setenv("PATH", f"{same.parent}:/usr/bin:/bin")
        monkeypatch.chdir(same.parent)
    elif how == "old":
        monkeypatch.setattr(decide, "EXE", old)
        says = "was built from another"
    elif how == "no program":
        (tmp_path / "text").write_text("not a program\n", encoding="utf-8")
        monkeypatch.setattr(decide, "EXE", tmp_path / "text")
        says = "cannot be started"
    nothing_counts(w, says)


@pytest.mark.parametrize("question", ["plan", "copy", "certify", "append", "unit", "pathb", "keys"])
def test_each_question_left_open_fails_the_run(question: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The program ends at one question only: a finding there too, so that no place goes on without its answer."""
    w = Side(tmp_path / "w", monkeypatch, g3)
    if question == "unit":
        w.verified()
    ask = decide.ask

    def deaf(q: str, facts: Sequence[str], release: bool = False, cold: bool = False) -> decide.Answer:
        if q == question:
            raise decide.DecideError("is deaf")
        return ask(q, facts, release, cold)
    monkeypatch.setattr(decide, "ask", deaf)
    before = w.lines()
    r = w.release()
    assert r.code == 1 and "custodes-decide is deaf" in r.findings, r
    if question != "keys":                      # the last look comes after the append
        assert w.lines() == before


@pytest.mark.parametrize("other", ["fewer", "as many"])
def test_facts_of_another_unit_are_noticed(other: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The facts of one unit handed over for another: the answer names ledger lines that do not certify its keys."""
    w = Side(tmp_path / "w", monkeypatch, g3)
    w.verified()
    lg = dl.open_ledger(w.store, w.co, dl.checkpoints(w.store, w.co))
    keys = list(lg.certs)
    mine = {k: set[str]() for k in keys[:3]}
    theirs = {k: set[str]() for k in (keys[3:5] if other == "fewer" else [keys[0], keys[2], keys[1]])}
    assert dl.plan(lg, mine).hits == set(mine)
    real = dl.key_lines

    def swapped(ledger: dl.Ledger, _: object) -> list[str]:
        return real(ledger, theirs)
    monkeypatch.setattr(dl, "key_lines", swapped)
    with pytest.raises(decide.DecideError, match="answers for other keys|as many answers"):
        dl.plan(lg, mine)
    edit = w.project.host / "Own/B.lean"
    edit.write_text(edit.read_text(encoding="utf-8") + "theorem more : True := trivial\n", encoding="utf-8")
    nothing_counts(w, "custodes-decide ")


def test_sabotage_the_line_of_a_hit_not_compared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = Side(tmp_path / "w", monkeypatch, g3)
    w.verified()
    lg = dl.open_ledger(w.store, w.co, dl.checkpoints(w.store, w.co))
    a, b = list(lg.certs)[:2]
    lg.revoked[a] = (99, "planted")
    real = dl.key_lines

    def swapped(ledger: dl.Ledger, _: object) -> list[str]:
        return real(ledger, {b: set[str]()})
    monkeypatch.setattr(dl, "key_lines", swapped)
    with pytest.raises(decide.DecideError, match="answers for other keys"):
        dl.plan(lg, {a: set()})
    mutate(monkeypatch, dl, "_told", "if at != str(lg.cert_seq(k)):", "if False:")
    assert dl.plan(lg, {a: set()}).hits == {a}                  # a revoked key: the test above would fail


def test_no_answer_is_an_error_for_the_other_callers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """certbatch, certstore and lemmacert call check_export and check_olean themselves and catch a GateError."""
    monkeypatch.setattr(decide, "EXE", tmp_path / "nowhere")
    with pytest.raises(GateError, match="u: custodes-decide is not built"):
        g3.judge_copy("u", Report("G3"), [])


def python_files() -> list[Path]:
    return [p for d in ("gates", "python", "tools") for p in (REPO / d).rglob("*.py") if "fixtures" not in p.parts]


def test_the_reference_copy_is_used_by_tests_only() -> None:
    files = python_files()
    assert len(files) > 100
    named = [p for p in files if any(x in p.read_text(encoding="utf-8") for x in ("reference_decide", "31fe6529.py"))]
    assert named == []


def test_the_old_deciders_are_gone() -> None:
    """None of the functions that decided is defined again under its name in the program."""
    gone = {"batch_problem", "reuse_problem", "unit_alive", "pathb_alive", "release_covered", "release_hits", "temp_axioms",
            "unpermitted_axioms", "copy_unchanged"}
    found = [(p.name, n.name) for p in python_files() for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
             if isinstance(n, ast.FunctionDef) and n.name in gone]
    assert found == []
