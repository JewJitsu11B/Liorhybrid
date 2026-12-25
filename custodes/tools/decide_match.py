"""Compare the step decisions of the Rust program with those of Lean, for every input (v0.1.9.1).

    python tools/decide_match.py [--exe PROGRAM]                   # Lean print = committed table = Rust print
    python tools/decide_match.py --without-lean --exe PROGRAM      # committed table = Rust print (a machine without Lean)
    python tools/decide_match.py --expect-planted --exe PROGRAM    # a build with the feature planted-answers is seen
    python tools/decide_match.py --write                           # write the committed table from a fresh Lean print

The program is rust/target/release/custodiet unless --exe names another. What is compared, line by line:

    1. a fresh print of `custodes-policy --decision-table` (Lean) with the committed table. Lake first confirms, without
       building, that the program is current. The numbers of inputs are those of the theorem `block_counts`. If a package
       of lean/ is missing or at another revision, Lake is not called, because it would download it
    2. `custodiet decide --table` (Rust) with the committed table
    3. all inputs once more, in one batch, through python/custodes_cert/stepdecide.py and the JSON reader of the program,
       as the runner asks: a fact that the two sides put in different places is seen here and not in 2
    4. SAMPLES random lists of verdicts and of G8 runs, whose answer must be that of their set. This part is sampled

Then the comparison itself is tested on faulty tables and faulty replies made from the good ones: a changed answer in
each block, a missing block, a table one line short, an empty one. Each must be refused.

The committed table is python/custodes_cert/data/step_decisions.json. The full text has more than 5 MB, so it holds,
for each block, name, number, sha256 of the lines, the different answers, and which answer each input has, as runs in
the order of the inputs: `2x5` is five times answers[2]. No answer is left out. The inputs are made here (`questions`),
and the sha256 of the whole text shows that they are those of Lean.

Exit codes: 0 all equal and every fault seen, 1 a difference or a fault that was not seen, 2 the comparison could not be
made (no program, no Lean without --without-lean, an unreadable file). Standard library only."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import random
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TypeVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import stepdecide as sd  # noqa: E402
from custodes_cert.lakepkgs import check_revs  # noqa: E402

LEAN = ROOT / "lean"
POLICY = LEAN / ".lake" / "build" / "bin" / "custodes-policy"
SOURCE = LEAN / "Custodes" / "Policy" / "StepStatus.lean"
EXE = ROOT / "rust" / "target" / "release" / ("custodiet.exe" if sys.platform == "win32" else "custodiet")
TITLE = "custodes-policy decision-table/1"
SAMPLES = 2000
TIMEOUT_S = 300
SHOWN = 5       # differences printed for each comparison
BITS = (False, True)
T = TypeVar("T")


class SetupError(RuntimeError):
    """The comparison cannot be made."""


# ------------------------------------------------------------------------------------------------- the inputs

def questions() -> dict[str, list[sd.Question]]:
    """Every input of every block, in the order of the table (section 9 of StepStatus.lean): the first fact changes
    slowest."""
    runs = [sd.G8Run(*x) for x in itertools.product(BITS, repeat=3)]
    certs = [sd.Cert(*x) for x in itertools.product(("missing", "unreadable", "not-object", "no-pin", "read"),
                                                    ("not-built", "not-signed", "written"), runs)]
    not_started = ("no-tool", "build-failed", "canceled", "no-mark", "no-start", "crashed")
    steps: list[sd.Question] = []
    for record in BITS:
        steps += [sd.Step(record, why) for why in not_started]
        steps += [sd.Step(record, "ran", *x) for x in itertools.product(BITS, ("0", "1", "other"), BITS, BITS, certs)]
    receipts: list[sd.Question] = [sd.Receipt()]
    receipts += [sd.Receipt(True, wanted, there, problems, body, signers, plain, lines, space, pin, signature, principal,
                            key, named)
                 for wanted, there, problems in itertools.product(BITS, BITS, BITS)
                 for body in ("unreadable", "not-object", "true", "false", "unsaid")
                 for signers, plain in itertools.product(BITS, BITS)
                 for lines in ("0", "1", "2+")
                 for space, pin, signature, principal, key, named in itertools.product(BITS, BITS, BITS, BITS, BITS, BITS)]
    reuse: list[sd.Question] = []
    for warm, listed, signer, hashed in itertools.product(BITS, BITS, BITS, BITS):
        reuse += [sd.Reuse(warm, listed, signer, hashed, entry, sig, names, key, verdict, record, evidence, doubt)
                  for entry in ("absent", "unreadable", "read")
                  for sig in ("valid", "missing", "invalid", "not-allowed")
                  for names, key in itertools.product(BITS, BITS)
                  for verdict in ("PASS", "FAIL", "ERROR", "TIMEOUT", "REUSED", "other")
                  for record, evidence, doubt in itertools.product(BITS, BITS, BITS)]
    verdicts = [(w, r) for r in BITS for w in (*sd.STATUSES, "?")]
    decisions = ("reuse", *(f"run {why}" for why in (
        "cold", "not-listed", "no-signer", "no-inputs", "no-entry", "signature", "names", "key", "verdict", "record-only",
        "evidence", "doubt")))
    return {
        "step": steps,
        "restored": [sd.Restored(*x) for x in itertools.product(BITS, certs)],
        "g8": [sd.G8Step(c, s) for c in BITS for s in subsets(runs)],
        "receipt": receipts,
        "exit": [sd.Exit(s) for s in subsets(verdicts)],
        "reuse": reuse,
        "final": [sd.Final(*x) for x in itertools.product(decisions, BITS, BITS)]}


def subsets(items: Sequence[T]) -> Iterator[tuple[T, ...]]:
    """Every selection, the last item changing fastest."""
    return (tuple(itertools.compress(items, on)) for on in itertools.product((0, 1), repeat=len(items)))


# ------------------------------------------------------------------------------------------------- the table as text

def sha(lines: Sequence[str]) -> str:
    return hashlib.sha256("".join(f"{x}\n" for x in lines).encode()).hexdigest()


def sealed(body: Sequence[str]) -> str:
    """The text of a table: its lines and the last line, which counts them."""
    size = sum(len(x.encode()) + 1 for x in body)
    return "\n".join([*body, f"HASH-INPUT the {len(body)} lines above, UTF-8, each with its line feed: {size} bytes", ""])


def expected(ref: sd.Reference, inputs: dict[str, list[sd.Question]]) -> list[str]:
    """The lines of the committed table, with the inputs written out; SetupError if its own hashes do not fit."""
    out = [ref.title]
    for b in ref.blocks:
        asked = inputs.get(b.name, [])
        if len(asked) != len(b.answers):
            raise SetupError(f"the committed table has {len(b.answers)} answers in block {b.name}, for {len(asked)} inputs")
        rows = [f"{q.text()} -> {a}" for q, a in zip(asked, b.answers)]
        if sha(rows) != b.sha256:
            raise SetupError(f"block {b.name}: the sha256 of the committed table does not fit the lines written here: the "
                             "file is damaged, or stepdecide.py names the facts of an input in another way")
        out += [f"BLOCK {b.name} {len(rows)}", f"FIELDS {b.fields}", *rows]
    if sha(out) != ref.sha256:
        raise SetupError("the committed table is damaged: the sha256 of the whole does not fit")
    return out


def rows_of(body: Sequence[str]) -> dict[str, list[str]]:
    """The lines of each block, its BLOCK and FIELDS line included."""
    out: dict[str, list[str]] = {"": []}
    name = ""
    for x in body:
        if x.startswith("BLOCK "):
            name = x.split(" ")[1]
            out.setdefault(name, [])
        out[name].append(x)
    return out


def table_problems(text: str, want: Sequence[str]) -> list[str]:
    """Where a printed table is not the expected one (empty: it is, byte for byte). A changed answer is named with its
    input."""
    good = sealed(want)
    if text == good:
        return []
    if not text.startswith(f"{TITLE}\n") or not text.endswith("\n"):
        return [f"this is no whole table ({len(text)} characters)"]
    lines = text.split("\n")
    out: list[str] = []
    if "\n".join(lines[-2:]) != "\n".join(sealed(lines[:-2]).split("\n")[-2:]):
        out.append(f"the last line does not fit the lines above it: {lines[-2][:120]}")
    got, wanted = rows_of(lines[:-2]), rows_of(want)
    if list(got) != list(wanted):
        out.append(f"the blocks are {', '.join(got)[2:]}, not {', '.join(wanted)[2:]}")
    for name, rows in wanted.items():
        have = got.get(name, [])
        if have and len(have) != len(rows):
            out.append(f"{name}: {len(have)} lines, not {len(rows)}")
        elif have:
            out += [f"{name}: the table says {h!r}, expected {w!r}" for h, w in zip(have, rows) if h != w]
    return out or ["the texts differ"]


def reply_problems(asked: Sequence[sd.Question], said: Sequence[str], want: Sequence[str]) -> list[str]:
    """Where the answers of a batch are not those of the committed table."""
    if len(said) != len(want):
        return [f"{len(said)} answers to {len(want)} questions"]
    return [f"{q.block}: {q.text()}: the program says {s}, expected {w}" for q, s, w in zip(asked, said, want) if s != w]


# ------------------------------------------------------------------------------------------------- the sources

def output(argv: Sequence[str], cwd: Path | None = None) -> str:
    try:
        r = subprocess.run(list(argv), cwd=cwd, capture_output=True, timeout=TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SetupError(f"{argv[0]} gave no answer: {e}") from e
    if r.returncode != 0:
        said = (r.stderr or r.stdout).decode("utf-8", "replace").strip()
        raise SetupError(f"{' '.join(argv)} ended with {r.returncode}: {said[-400:]}")
    try:
        return r.stdout.decode("utf-8")
    except UnicodeDecodeError as e:
        raise SetupError(f"{argv[0]} printed no UTF-8: {e}") from e


def package_problems() -> list[str]:
    """The packages that Lake would download: it does so even with --no-build."""
    place = LEAN / ".lake" / "packages"
    if not place.is_dir():
        return [f"there is no folder {place}"]
    try:
        return check_revs(LEAN, place)
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as e:      # the last two: JSON of another form
        return [f"{place} cannot be checked ({type(e).__name__}: {e})"]


def lean_print() -> str:
    """The table of a `custodes-policy` that Lake calls current. Nothing is built and nothing is downloaded here."""
    bad = package_problems()
    if bad:
        raise SetupError(f"Lake was not called, because it would download packages: {'; '.join(bad)}. Get them first (lake "
                         "build custodes-policy in lean/); on a machine without Lean: --without-lean")
    try:
        output(["lake", "build", "--no-build", "custodes-policy"], cwd=LEAN)
    except SetupError as e:
        raise SetupError(f"custodes-policy is not current (lake build custodes-policy in lean/), or there is no Lean here "
                         f"(then --without-lean): {e}") from e
    return output([str(POLICY), "--decision-table"])


def proved_counts() -> list[tuple[str, int]]:
    """The numbers of inputs in the theorem `block_counts`, which the build of custodes-policy has checked."""
    m = re.search(r"^theorem block_counts : .*?=\n(.*?):= by$", SOURCE.read_text(encoding="utf-8"), re.M | re.S)
    found = [(str(n), int(c)) for n, c in re.findall(r'\("(\w+)", (\d+)\)', m.group(1))] if m else []
    if not found:
        raise SetupError(f"{SOURCE} has no theorem block_counts in the known form")
    return found


def write(text: str, inputs: dict[str, list[sd.Question]], place: Path) -> None:
    """The committed table from a print of Lean. Its inputs must be those made here."""
    lines = text.split("\n")
    body = lines[:-2]
    if sealed(body) != text or body[0] != TITLE:
        raise SetupError("Lean printed no whole table")
    blocks: list[dict[str, object]] = []
    for name, rows in rows_of(body).items():
        if not name:
            continue
        given, answers = zip(*(x.split(" -> ") for x in rows[2:]))
        if list(given) != [q.text() for q in inputs.get(name, [])]:
            raise SetupError(f"block {name}: the inputs of Lean are not those of this script")
        words = list(dict.fromkeys(answers))
        runs = " ".join(f"{words.index(a)}x{len(list(same))}" for a, same in itertools.groupby(answers))
        blocks.append({"name": name, "fields": rows[1].removeprefix("FIELDS "), "count": len(answers),
                       "sha256": sha(rows[2:]), "answers": words, "runs": textwrap.wrap(runs, 110)})
    doc = {"schema": sd.REFERENCE_SCHEMA,
           "about": "The decision table of lean/Custodes/Policy/StepStatus.lean, written by tools/decide_match.py --write; "
                    "how to read it stands there. sha256: of the table without its last line.",
           "title": body[0], "lines": len(body), "bytes": sum(len(x.encode()) + 1 for x in body), "sha256": sha(body),
           "blocks": blocks}
    place.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------- the comparisons

def other(answer: str, words: Sequence[str]) -> str:
    return next(w for w in words if w != answer)


def faulty_tables(want: Sequence[str]) -> Iterator[tuple[str, str]]:
    """Tables with one fault each. Apart from the last three, the last line fits, so that only the fault can be seen."""
    body = list(want)
    first = {x.split(" ")[1]: i for i, x in enumerate(body) if x.startswith("BLOCK ")}
    ends = [*list(first.values())[1:], len(body)]
    for (name, start), end in zip(first.items(), ends):
        words = sorted({x.partition(" -> ")[2] for x in body[start + 2:end]})
        for at in (start + 2, (start + 2 + end) // 2, end - 1):
            given, _, said = body[at].partition(" -> ")
            yield (f"{name}: another answer in line {at}",
                   sealed([*body[:at], f"{given} -> {other(said, words)}", *body[at + 1:]]))
        yield f"{name}: the block is missing", sealed([*body[:start], *body[end:]])
        yield f"{name}: one line short", sealed([*body[:end - 1], *body[end:]])
    yield "a table without its last line", "\n".join(body) + "\n"
    yield "half a table", sealed(body)[:len(sealed(body)) // 2]
    yield "an empty table", ""


def faults_not_seen(want: Sequence[str], asked: Sequence[sd.Question], answers: Sequence[str]) -> tuple[int, list[str]]:
    """How many faults were planted in tables and replies, and those that no comparison saw."""
    n, missed = 0, list[str]()
    for what, text in faulty_tables(want):
        n += 1
        if not table_problems(text, want):
            missed.append(what)
    replies: list[tuple[str, Sequence[str]]] = [("an empty reply", []), ("a reply one answer short", answers[:-1])]
    for block in dict.fromkeys(q.block for q in asked):
        at = next(i for i, q in enumerate(asked) if q.block == block)
        words = sorted({a for q, a in zip(asked, answers) if q.block == block})
        replies.append((f"{block}: another answer in a reply", [*answers[:at], other(answers[at], words), *answers[at + 1:]]))
    for what, reply in replies:
        n += 1
        if not reply_problems(asked, reply, answers):
            missed.append(what)
    return n, missed


def samples(inputs: dict[str, list[sd.Question]], ref: sd.Reference) -> tuple[list[sd.Question], list[str]]:
    """Random lists of verdicts and of G8 runs, with repeats and in any order, and the answer of their set. A word that
    is no verdict is written in several ways."""
    rng = random.Random(191)
    rows = {b.name: {q.text(): a for q, a in zip(inputs[b.name], b.answers)} for b in ref.blocks if b.name in ("exit", "g8")}
    asked: list[sd.Question] = []
    for _ in range(SAMPLES // 2):
        words = rng.sample((*sd.STATUSES, "?", "", "pass", "PASS ", "PASSED"), rng.randint(1, 4))
        asked.append(sd.Exit([(rng.choice(words), rng.random() < 0.3) for _ in range(rng.randint(0, 40))]))
        kinds = [sd.G8Run(rng.random() < 0.1, rng.random() < 0.9, rng.random() < 0.1) for _ in range(rng.randint(1, 4))]
        asked.append(sd.G8Step(rng.random() < 0.1, [rng.choice(kinds) for _ in range(rng.randint(0, 40))]))
    return asked, [rows[q.block][q.text()] for q in asked]


class Report:
    """Prints each comparison and keeps whether all were good."""

    def __init__(self) -> None:
        self.good = True

    def line(self, what: str, problems: Sequence[str]) -> None:
        self.good = self.good and not problems
        print(f"{'FAIL' if problems else 'PASS'} {what}" + (f": {len(problems)} difference(s)" if problems else ""))
        for p in problems[:SHOWN]:
            print(f"     {p}")


def platform_name() -> str:
    return f"{platform.system()} {platform.machine()}"


def label(with_lean: bool, inputs: int, exe: Path) -> str:
    """What an equal comparison shows, and what it does not."""
    program = f"this program ({exe.name}, sha256 {hashlib.sha256(exe.read_bytes()).hexdigest()[:16]}, {platform_name()})"
    if with_lean:
        return (f"Exhaustively matched: Lean and {program} gave the same answer to all {inputs} inputs. This is a "
                "comparison and no proof about the Rust. Other builds and platforms were not compared here.")
    return (f"Matched with the committed table: {program} gave the answers of that table to all {inputs} inputs. Lean was "
            "not asked in this run; that the table is Lean's is shown only by a run with Lean. Other builds and platforms "
            "were not compared here.")


def compare(exe: Path, with_lean: bool) -> bool:
    inputs = questions()
    ref = sd.reference()
    want = expected(ref, inputs)
    asked = [q for block in inputs.values() for q in block]
    answers = [a for b in ref.blocks for a in b.answers]
    rep = Report()
    if with_lean:
        rep.line("a fresh print of Lean and the committed table", table_problems(lean_print(), want))
        counts = [(b.name, len(b.answers)) for b in ref.blocks]
        rep.line("the numbers of inputs and the theorem block_counts",
                 [] if counts == proved_counts() else [f"{counts}, proved: {proved_counts()}"])
    rep.line("the print of Rust and the committed table", table_problems(output([str(exe), "decide", "--table"]), want))
    program = sd.Program(exe, TIMEOUT_S)

    def ask(what: str, qs: Sequence[sd.Question], right: Sequence[str]) -> None:
        said = program.ask(qs)
        rep.line(what, [program.problem] if program.problem else reply_problems(qs, said, right))
    ask(f"all {len(asked)} inputs in one batch, through Python and JSON", asked, answers)
    ask(f"{SAMPLES} random lists and their sets (sampled)", *samples(inputs, ref))
    n, missed = faults_not_seen(want, asked, answers)
    rep.line(f"{n} faults planted in tables and replies are seen", [f"not seen: {x}" for x in missed])
    print(label(with_lean, len(asked), exe) if rep.good else "No match: this program must not be released.")
    return rep.good


def planted(exe: Path) -> bool:
    """A build with the feature planted-answers: the table must differ in exactly one answer of each block, and the
    runner's way to the program must refuse it."""
    want = expected(sd.reference(), questions())
    found = table_problems(output([str(exe), "decide", "--table"]), want)
    blocks = [b.name for b in sd.reference().blocks]
    rep = Report()
    seen = [p.partition(":")[0] for p in found if " -> " in p]
    rep.line(f"one planted answer is seen in each of the {len(blocks)} blocks",
             [] if seen == blocks else [f"seen in: {', '.join(seen) or 'none'}", *found])
    program = sd.Program(exe, TIMEOUT_S)
    said = program.ask([sd.Exit([("PASS", False)])])
    rep.line("the runner's way to the program refuses the planted build",
             [] if "built from another source" in program.problem and said == ["1"] else [f"{said} {program.problem}"])
    return rep.good


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare the step decisions of Rust with those of Lean, for every input.")
    ap.add_argument("--exe", type=Path, default=EXE, help="the custodiet program (default: rust/target/release)")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--without-lean", action="store_true", help="compare with the committed table only")
    how.add_argument("--expect-planted", action="store_true", help="the program is a build with planted answers")
    how.add_argument("--write", action="store_true", help="write the committed table from a fresh Lean print")
    a = ap.parse_args(argv)
    exe: Path = a.exe
    try:
        if a.write:
            write(lean_print(), questions(), sd.REFERENCE)
            print(f"wrote {sd.REFERENCE} ({sd.REFERENCE.stat().st_size} bytes)")
            return 0
        if not exe.is_file():
            raise SetupError(f"there is no program {exe} (cargo build --locked --release -p custodes-cli in rust/)")
        run: Callable[[], bool] = (lambda: planted(exe)) if a.expect_planted else (lambda: compare(exe, not a.without_lean))
        return 0 if run() else 1
    except (SetupError, sd.DecideError, OSError) as e:
        print(f"ERROR: the comparison could not be made: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
