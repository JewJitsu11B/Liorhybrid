"""The program custodes-decide (lean/CustodesDecide.lean), which holds the reuse and ledger decisions of G3 as compiled
Lean, v0.1.9.1 orders 1, 3 and 4.

Four layers. The program against the Python functions it replaced (tests/reference_decide.py), on random cases and the hand-made ones that matter; where the
Lean rule is stricter on purpose, the test says so and checks that no case is looser. One planted fault for each rule,
beside a control that passes. Input that is not a batch: refused as a whole, without any answer. The axioms of the
theorems. What the kernels print, which files are hashed and what is a changed line stay facts from Python."""
from __future__ import annotations

import hashlib
import inspect
import json
import random
import re
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import declcert, declledger  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import Report  # noqa: E402
from tests import reference_decide as ref  # noqa: E402

LEAN = REPO / "lean"
EXE = LEAN / ".lake" / "build" / "bin" / "custodes-decide"
HEAD = "custodes-decide/1"
SOURCES = ("Custodes/Policy/Reuse.lean", "Custodes/Policy/ReleaseReuse.lean", "Custodes/Policy/Kernels.lean",
           "CustodesDecide.lean")
H, H2 = "a" * 64, "b" * 64


# ------------------------------------------------------------------------------------------------- the program

def run_bytes(data: bytes, args: Sequence[str] = ()) -> tuple[int, list[str]]:
    r = subprocess.run([str(EXE), *args], input=data, capture_output=True, timeout=120, check=False)
    return r.returncode, r.stdout.decode("utf-8").splitlines()


def problem_of(identity: str, lean: Path) -> str:
    """Empty if the program was built from the files in `lean`, else what differs."""
    head, version, count, *rest = identity.split(" ")
    pin = (lean / "lean-toolchain").read_text(encoding="utf-8").strip().rpartition(":v")[2]
    if head != HEAD or version != pin or int(count) != len(rest) // 2 or tuple(rest[::2]) != SOURCES:
        return f"another program: {head} {version} {rest[::2]}"
    return next((f"built from another {n}" for n, t in zip(rest[::2], rest[1::2])
                 if bytes.fromhex(t) != (lean / n).read_bytes()), "")


@pytest.fixture(scope="module", autouse=True)
def built() -> None:
    """The program of these sources, built here if it is missing or older (a run of the battery builds it before)."""
    if EXE.is_file():
        code, out = run_bytes(b"")
        if code == 2 and out and not problem_of(out[0], LEAN):
            return
    r = subprocess.run(["lake", "build", "custodes-decide"], cwd=LEAN, capture_output=True, text=True, timeout=1800,
                       check=False)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]


def batch(question: str, facts: Iterable[str], release: bool = False, cold: bool = False) -> bytes:
    lines = [f"{HEAD} {question} {int(release)} {int(cold)}", *facts]
    return "".join(x + "\n" for x in [*lines, f"END {len(lines)}"]).encode()


def ask(question: str, facts: Sequence[str], release: bool = False, cold: bool = False) -> list[str]:
    """The answer lines of a batch, without the first and the END line."""
    code, out = run_bytes(batch(question, facts, release, cold))
    assert code == 0, out[1:]
    assert not problem_of(out[0], LEAN)
    assert out[-1] == f"END {len(facts) + 1} {len(out) - 2}"
    return out[1:-1]


def value(answer: list[str], what: str) -> str:
    (v,) = [x.split(" ", 2)[2] for x in answer if x.startswith(f"V {what} ")]
    return v


def refused(data: bytes) -> str:
    code, out = run_bytes(data)
    assert code == 2 and len(out) == 2 and out[1].startswith("E "), (code, out[1:])
    return out[1]


def name(parts: Sequence[str | int]) -> str:
    return " ".join([str(len(parts)), *(f"s{p.encode().hex()}" if isinstance(p, str) else f"n{p}" for p in parts)])


def opt(x: object) -> str:
    return "-" if x is None else str(x)


POLICY = [f"P {name(n)}" for n in sorted(g3.ALLOWED_NAMES, key=str)]


def test_the_program_shows_its_sources(tmp_path: Path) -> None:
    """A program built before any change of one of the four files, or by another Lean, is recognized."""
    code, out = run_bytes(batch("plan", []))
    assert code == 0 and out[1:] == ["END 1 0"] and not problem_of(out[0], LEAN)
    for changed in SOURCES:
        for n in (*SOURCES, "lean-toolchain"):
            (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / n).write_bytes((LEAN / n).read_bytes() + (b" " if n == changed else b""))
        assert problem_of(out[0], tmp_path) == f"built from another {changed}"
    (tmp_path / "lean-toolchain").write_text("leanprover/lean4:v4.14.0\n", encoding="utf-8")
    assert problem_of(out[0], tmp_path).startswith("another program")


# ------------------------------------------------------------------------- keys, against the old declledger.plan

@dataclass
class World:
    """A ledger in memory over real certificate files, and the keys of one unit with their direct dependencies."""
    lg: declledger.Ledger
    deps: dict[str, set[str]]

    def facts(self, with_deps: bool = True) -> list[str]:
        """The F and N lines: what G3 will hand over."""
        batches = sorted(self.lg.batches)
        out = [f"F {self.lg.batches[b][1]} {found(self.lg.store.parent / self.lg.batches[b][0])}" for b in batches]
        at = {k: i for i, k in enumerate(self.deps)}
        for k, ds in self.deps.items():
            c = self.lg.certs.get(k)
            places = [at.get(d, len(at)) for d in ds] if with_deps else []
            file = batches.index(c[1]) if c is not None and c[1] in batches else None
            out.append(" ".join(["N", opt(c and c[0]), str(int(k in self.lg.revoked)), opt(file), str(len(places)),
                                 *map(str, places)]))
        return out


def found(p: Path) -> str:
    return declledger.sha256_file(p) if p.is_file() else "-"


def key(i: int) -> str:
    return hashlib.sha256(f"key {i}".encode()).hexdigest()


def random_world(rng: random.Random, root: Path, n: int, trouble: float) -> World:
    root.mkdir(parents=True, exist_ok=True)
    lg = declledger.Ledger(root / "ledger")
    for b in range(1, 4):
        p = root / f"bundle{b}"
        p.write_text(f"bundle {b}", encoding="utf-8")
        lg.batches[b] = (p.name, declledger.sha256_file(p))
        if rng.random() < trouble:
            p.unlink() if rng.random() < 0.5 else p.write_text("altered", encoding="utf-8")
    lines = list(range(4, 4 + n))
    for _ in range(int(n * trouble)):                       # some certified in another order than they are listed
        i, j = rng.randrange(n), rng.randrange(n)
        lines[i], lines[j] = lines[j], lines[i]
    deps: dict[str, set[str]] = {}
    for i in range(n):
        k = key(i)
        if rng.random() >= trouble:
            lg.certs[k] = (lines[i], rng.choice([1, 2, 3] + ([99] if rng.random() < trouble else [])))
        if rng.random() < trouble / 2:
            lg.revoked[k] = (4 + n + i, "planted")
        ds = {key(rng.randrange(i)) for _ in range(rng.randint(0, 3))} if i else set[str]()
        if rng.random() < trouble / 3:
            ds.add(key(rng.randint(i + 1, n + 3)))          # later in the list, or outside it
        deps[k] = ds
    return World(lg, deps)


def python_words(w: World, p: Any) -> list[str]:
    """The old plan of declledger in the words of the program, the named dependency included."""
    order = list(w.deps)
    out: list[str] = []
    for k in order:
        why = p.misses.get(k)
        if why is None:
            out.append(f"N hit {w.lg.cert_seq(k)}")
            continue
        m = re.search(r"dependency ([0-9a-f]{12}) (.*)", why)
        if m is None:
            out.append("N " + ("not-certified" if why == "not certified" else "revoked" if why.startswith("revoked")
                               else "file"))
            continue
        d = next((i for i, x in enumerate(order) if x.startswith(m[1])), len(order))
        # what stands in brackets at the end is the reason of the dependency
        word = "not-listed" if m[2].startswith("is not listed") else "late" if m[2].startswith("is certified on") else \
            "not-reusable"
        out.append(f"N {word} {d}")
    return out


@pytest.mark.parametrize("trouble", [0.0, 0.08, 0.3])
def test_the_plan_is_that_of_declledger(tmp_path: Path, trouble: float) -> None:
    """The same answer, reason and named dependency for every key of 200 random graphs, and of one with 400 keys."""
    rng = random.Random(int(100 * trouble))
    seen: set[str] = set()
    for i in range(201):
        w = random_world(rng, tmp_path / str(i), 400 if i == 200 else rng.randint(1, 14), trouble / (40 if i == 200 else 1))
        want = python_words(w, ref.plan(w.lg, w.deps))
        assert ask("plan", w.facts()) == want
        seen |= {x.split(" ")[1] for x in want}
    assert seen == ({"hit"} if trouble == 0 else
                    {"hit", "not-certified", "revoked", "not-listed", "not-reusable", "late", "file"})


def test_a_release_takes_what_release_hits_takes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A warm release takes the whole plan, a cold one nothing; `cold` without `release` means nothing."""
    rng = random.Random(7)
    for i in range(60):
        w = random_world(rng, tmp_path / str(i), rng.randint(1, 14), 0.1)
        hits = ref.plan(w.lg, w.deps).hits
        for cold in (False, True):
            monkeypatch.setenv(g3.RELEASE_COLD_ENV, str(int(cold)))
            kept = ref.release_hits(w.lg, w.deps, hits)
            got = ask("plan", w.facts(), release=True, cold=cold)
            assert {k for k, a in zip(w.deps, got) if a.startswith("N hit ")} == kept
            assert sum(a == "N withheld" for a in got) == len(hits) - len(kept)
        assert ask("plan", w.facts(), cold=True) == ask("plan", w.facts())


@pytest.mark.parametrize(("node", "answer"), [
    ("N 5 0 0 1 0", "N hit 5"),
    ("N 3 0 0 1 0", "N hit 3"),                 # a line may equal no other, but the rule is "no later"
    ("N - 0 - 1 0", "N not-certified"),
    ("N 5 1 0 1 0", "N revoked"),
    ("N 5 0 1 1 0", "N file"),                  # the file has another hash
    ("N 5 0 2 1 0", "N file"),                  # the file is missing
    ("N 5 0 3 1 0", "N file"),                  # neither hash is there: two missing hashes are not equal
    ("N 5 0 - 1 0", "N file"),                  # the ledger names no file
    ("N 2 0 0 1 0", "N late 0"),
    ("N 5 0 0 2 0 1", "N not-listed 1"),        # itself; Python leaves this one out before it asks
    ("N 5 0 0 2 0 7", "N not-listed 7"),        # outside the list
])
def test_each_rule_for_a_key(node: str, answer: str) -> None:
    files = [f"F {H} {H}", f"F {H} {H2}", f"F {H} -", "F - -"]
    first = "N 2 0 0 0" if node.startswith("N 3") else "N 3 0 0 0"
    assert ask("plan", [*files, first, node])[1] == answer
    # what uses a key that is not used again is not used again either
    after = ask("plan", [*files, first, node, "N 9 0 0 1 1", "N 10 0 0 1 2"])
    assert [x.startswith("N hit") for x in after[2:]] == [answer.startswith("N hit")] * 2


# ------------------------------------------------------------------------------------------------- whole units

CACHED = ("x.ndjson", "x.roots", "x.roots.skipped", "x.digest")
RUNS = ((False, False), (False, True), (True, False), (True, True))


def cached_export(store: Path, ukey: str, fault: str, at: int) -> tuple[dict[str, str], list[str]]:
    """The files of a cached export, the one at place `at` with a fault: what the unit record says of them, and the X
    lines."""
    folder = store / "exports" / ukey
    folder.mkdir(parents=True)
    for n in CACHED:
        (folder / n).write_text(n, encoding="utf-8")
    files = {n: found(folder / n) for n in CACHED}
    bad = folder / CACHED[at]
    if fault == "altered":
        bad.write_text("altered", encoding="utf-8")
    elif fault == "missing":
        bad.unlink()
    elif fault == "not recorded":
        del files[CACHED[at]]
    elif fault == "none recorded":
        return {}, []
    return files, [f"X {files.get(n, '-')} {found(folder / n)}" for n in CACHED]


def go_takes(lrun: Any, ukey: str) -> tuple[bool, bool]:
    """The lines of `go` in the old g3_replay from its call of cached_unit to its use of the record, run as they stand there:
    whether the run uses the unit record, and whether it may use the cached export."""
    src = inspect.getsource(ref.G3.replay)
    part = src[src.index("                rec, files_ok = cached_unit("):
               src.index("                if rec is not None:\n                    nodes = ")]
    env: dict[str, object] = {**vars(ref.G3), "lrun": lrun, "ukey": ukey, "label": "u", "urep": Report("G3")}
    exec(textwrap.dedent(part), env)
    return env["rec"] is not None, env["rec"] is not None and env["files_ok"] is True


def record_word(lrun: Any, ukey: str) -> str:
    """What the old cached_unit says of the record. The records here are well formed, so its only finding is an altered one."""
    rep = Report("G3")
    rec, _ = ref.G3.cached_unit(lrun, ukey, "u", rep)
    assert not (rec and rep.findings)
    return "yes" if rec is not None else "altered" if rep.findings else "no"


def test_record_and_cached_export_on_every_combination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The words `record` and `cached` against the old cached_unit and the condition of `go`, on every combination of the facts:
    the ledger line, the revocation and the file of the record, the keys, the cached files, the kind of run. Each single
    fault is among them, beside the good case; which cases get a yes is written out at the end."""
    lg = declledger.Ledger(tmp_path / "ledger")
    for b in (1, 2):
        p = tmp_path / f"bundle{b}"
        p.write_text(f"bundle {b}", encoding="utf-8")
        lg.batches[b] = (p.name, declledger.sha256_file(p))
    (tmp_path / "bundle2").write_text("altered", encoding="utf-8")
    good, uncertified, revoked, broken, both = (key(i) for i in range(5))
    lg.certs.update({good: (3, 1), revoked: (4, 1), broken: (5, 2)})
    lg.revoked.update({revoked: (6, "planted"), both: (7, "planted")})
    key_lists = {"good": [good], "none": [], "uncertified": [good, uncertified], "revoked": [revoked, good],
                 "broken file": [broken], "uncertified, revoked": [both]}
    faults = ("", "altered", "missing", "not recorded", "none recorded")
    lrun = ref.G3.LedgerRun(ref.ledger(lg), lg.store, tmp_path, [], threading.Lock(), set())
    (lg.store / "units").mkdir(parents=True)
    yes: set[tuple[object, ...]] = set()
    words: dict[tuple[object, ...], str] = {}
    for i, (keys, fault) in enumerate((k, f) for k in key_lists for f in faults):
        ukey, rel = key(1000 + i), f"units/{i}.json"
        files, x = cached_export(lg.store, ukey, fault, i % 4)
        p = lg.store / rel
        text = json.dumps({"key": ukey, "node_keys": key_lists[keys], "decls": 1, "files": files})
        want = hashlib.sha256(text.encode()).hexdigest()
        nodes = World(lg, {k: set[str]() for k in key_lists[keys]}).facts(False)
        for listed, dead, record in ((a, b, c) for a in (True, False) for b in (False, True)
                                     for c in ("intact", "altered", "missing")):
            p.unlink(missing_ok=True)
            if record != "missing":
                p.write_text(text + " " * (record == "altered"), encoding="utf-8")
            lg.units.pop(ukey, None)
            lg.revoked.pop(ukey, None)
            if listed:
                lg.units[ukey] = (900, rel, want)
            if dead:
                lg.revoked[ukey] = (901, "planted")
            line = f"U {900 if listed else '-'} {int(dead)} {want if listed else '-'} {found(p)}"
            for release, cold in RUNS:
                monkeypatch.setenv(g3.RELEASE_COLD_ENV, str(int(cold)))
                lrun.release = release
                case = (listed, dead, record, keys, fault, release, cold)
                got = ask("unit", [*nodes, line, *x], release, cold)
                words[case] = value(got, "record")
                assert words[case] == record_word(lrun, ukey), case
                assert (value(got, "cached") == "yes") == go_takes(lrun, ukey)[1], case
                if value(got, "cached") == "yes":
                    yes.add(case)
    assert len(words) == 2 * 2 * 3 * 6 * 5 * 4
    in_release = {"good", "none", "broken file"}
    assert yes == {(True, False, "intact", k, "", r, c) for k in key_lists for r, c in RUNS
                   if not (r and c) and (not r or k in in_release)}
    assert {c[:3] for c, w in words.items() if w == "altered"} == {(True, False, "altered")}
    assert {c[:3] for c, w in words.items() if w == "yes"} == {(True, False, "intact")}


def test_a_unit_is_reused_as_today_or_less(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Against the old cached_unit, reuse_problem and release_covered, as `go` in g3_replay put them together. Stricter on
    purpose in one place: a unit record without any key is not reused (today "all alive" holds for an empty list)."""
    rng = random.Random(11)
    seen: set[tuple[bool, bool]] = set()
    for i in range(150):
        w = random_world(rng, tmp_path / str(i), rng.randint(1, 5), rng.choice([0.0, 0.0, 0.1, 0.3]))
        if i % 10 == 0:
            w.deps.clear()
        ukey, rel = key(1000 + i), "units/u.json"
        p = w.lg.store / rel
        p.parent.mkdir(parents=True)
        files, x = cached_export(w.lg.store, ukey, rng.choice(["", "", "altered", "missing"]), rng.randrange(4))
        p.write_text(json.dumps({"key": ukey, "node_keys": list(w.deps), "decls": 1, "files": files}), encoding="utf-8")
        if rng.random() < 0.9:
            w.lg.units[ukey] = (900, rel, declledger.sha256_file(p))
        if rng.random() < 0.1:
            w.lg.revoked[ukey] = (901, "planted")
        if rng.random() < 0.1:
            p.write_text("{}", encoding="utf-8")
        elif rng.random() < 0.1:
            p.unlink()
        lrun = SimpleNamespace(lg=ref.ledger(w.lg), store=w.lg.store)
        u = w.lg.units.get(ukey)
        record = f"U {opt(u and u[0])} {int(ukey in w.lg.revoked)} {opt(u and u[2])} {found(p)}"
        for release, cold in ((False, False), (True, False), (True, True)):
            monkeypatch.setenv(g3.RELEASE_COLD_ENV, str(int(cold)))
            lrun.release = release
            taken, cached = go_takes(lrun, ukey)
            today = taken and all(ref.reuse_problem(w.lg, k) is None for k in w.deps)
            got = ask("unit", [*w.facts(False), record, *x], release, cold)
            assert value(got, "record") == record_word(lrun, ukey)
            assert (value(got, "cached") == "yes") == cached
            assert (value(got, "unit") == "yes") == (today and bool(w.deps))
            assert [x.startswith("N hit") for x in got if x.startswith("N ")] == \
                [ref.reuse_problem(w.lg, k) is None for k in w.deps]
            seen.add((today, bool(w.deps)))
        last = ask("keys", w.facts(False))
        assert (value(last, "keys") == "yes") == (bool(w.deps) and all(ref.reuse_problem(w.lg, k) is None for k in w.deps))
    assert seen == {(a, b) for a in (False, True) for b in (False, True)}


def test_each_rule_for_a_unit() -> None:
    good = [f"F {H} {H}", f"F {H} {H2}", "N 3 0 0 0", "N 4 0 0 0", f"U 9 0 {H} {H}", f"X {H} {H}"]

    def with_line(i: int, line: str) -> list[str]:
        return [*good[:i], *([line] if line else []), *good[i + 1:]]
    assert [value(ask("unit", good), x) for x in ("record", "cached", "unit")] == ["yes"] * 3
    cold = ask("unit", good, release=True, cold=True)
    assert [value(cold, x) for x in ("record", "cached", "unit")] == ["yes", "no", "no"]
    for i, bad in ((3, "N 4 1 0 0"), (3, "N - 0 - 0"), (3, "N 4 0 1 0"), (4, f"U - 0 {H} {H}"), (4, f"U 9 1 {H} {H}"),
                   (4, f"U 9 0 {H} {H2}"), (4, f"U 9 0 {H} -"), (4, "U 9 0 - -")):
        assert value(ask("unit", with_line(i, bad)), "unit") == "no", bad
    for bad in (f"X {H} {H2}", f"X {H} -", "X - -", ""):
        got = ask("unit", with_line(5, bad))
        assert (value(got, "cached"), value(got, "unit")) == ("no", "yes"), bad
    for bad, word in ((f"U 9 0 {H} {H2}", "altered"), (f"U 9 1 {H} {H2}", "no"), (f"U - 0 {H} {H2}", "no"),
                      (f"U - 0 {H} {H}", "no"), (f"U - 0 - {H}", "no"), (f"U 9 0 {H} -", "no"), ("U 9 0 - -", "no"), (f"U 9 1 {H} {H}", "no")):
        got = ask("unit", with_line(4, bad))
        assert (value(got, "record"), value(got, "cached")) == (word, "no"), bad
    for bad in ("N 4 1 0 0", "N - 0 - 0"):              # the cached export rests on the keys in a release only
        assert [value(ask("unit", with_line(3, bad), release=r), "cached") for r in (False, True)] == ["yes", "no"], bad
    assert value(ask("unit", [good[0], good[4]]), "unit") == "no"
    assert value(ask("keys", []), "keys") == "no"
    assert value(ask("keys", good[:4]), "keys") == "yes"


# ----------------------------------------------------------------------------------------- the changed export

NAMES: list[tuple[str | int, ...]] = [("T0",), ("T1",), ("A", "T2"), ("A.T2",), ("T", 4), ("propext",),
                                      ("Classical", "choice"), ("Classical.choice",)]


def row(line: dict[str, dict[str, object]]) -> str:
    ((kind, b),) = line.items()
    params = cast("list[object]", b["levelParams"])
    unsafe = b.get("isUnsafe")
    return " ".join([kind, str(b["name"]), str(b["type"]), "-" if unsafe is None else str(int(unsafe is True)),
                     str(len(params)), *map(str, params)])


def test_changed_lines_are_judged_as_by_temp_axioms(tmp_path: Path) -> None:
    """Against the old temp_axioms and unpermitted_axioms on 300 random exports whose lines were changed in every way they look
    at. Stricter on purpose in one place: the copy must not call an axiom unsafe, which Python does not look at."""
    rng = random.Random(5)
    seen: set[str] = set()
    for _ in range(300):
        n = len(NAMES)
        table: list[str] = []
        number: dict[tuple[str | int, ...], int] = {(): 0}
        for nm in NAMES:
            for j in range(1, len(nm) + 1):
                if nm[:j] not in number:
                    number[nm[:j]] = len(number)
                    last = nm[j - 1]
                    part = {"str": {"pre": number[nm[:j - 1]], "str": last}} if isinstance(last, str) else \
                        {"num": {"pre": number[nm[:j - 1]], "i": last}}
                    table.append(json.dumps({"in": number[nm[:j]], **part}, separators=(",", ":")))
        old: list[dict[str, dict[str, object]]] = []
        new: list[dict[str, dict[str, object]]] = []
        facts: dict[g3.Name, declcert.Facts] = {}
        keys: dict[g3.Name, str] = {}
        for i, nm in enumerate(NAMES):
            kind = "axiom" if i >= 5 else rng.choice(["thm", "thm", "thm", "def"])
            body: dict[str, object] = {"name": number[nm], "levelParams": [1, 2][:rng.randint(0, 2)], "type": 10 + i}
            old.append({kind: {**body, **({"isUnsafe": False} if kind == "axiom" else {"value": 3})}})
            b2: dict[str, object] = {**body, "isUnsafe": False}
            change = rng.choice(["ok"] * 5 + ["name", "params", "type", "kind", "unsafe"])
            if change == "name":
                b2["name"] = number[NAMES[(i + 1) % n]]
            elif change == "params":
                b2["levelParams"] = [2, 1]
            elif change == "type":
                b2["type"] = 9
            elif change == "unsafe":
                b2["isUnsafe"] = True
            changed = i < 5 and rng.random() < 0.7
            new.append(({"def" if change == "kind" else "axiom": b2}) if changed else old[-1])
            facts[nm] = declcert.Facts(kind if rng.random() < 0.95 else "def", "", "", frozenset(), frozenset())
            keys[nm] = key(i)
        hits = {key(i) for i in range(n) if rng.random() < 0.85}
        a, b = tmp_path / "a", tmp_path / "b"
        for p, lines in ((a, old), (b, new)):
            p.write_text("".join(x + "\n" for x in ["{}", *table, *(json.dumps(x, separators=(",", ":")) for x in lines)]),
                         encoding="utf-8")
        ok, findings = cast("tuple[set[g3.Name], list[str]]", ref.G3.temp_axioms(a, b, facts, keys, hits))
        nodes = [f"N {i + 1} {int(key(i) not in hits)} 0 0" for i in range(n)]
        rows = [i for i in range(n) if old[i] != new[i]]
        c = [f"C {row(old[i])} {row(new[i])} {facts[NAMES[i]].kind} {i} {name(NAMES[i])}" for i in rows]
        spelled = {v: k for k, v in number.items()}
        used = [spelled[int(str(x["axiom"]["name"]))] for x in new if "axiom" in x]
        made = {NAMES[i]: j for j, i in enumerate(rows)}
        got = ask("copy", [f"F {H} {H}", *nodes, *POLICY, *c, *(f"A {opt(made.get(u))} {name(u)}" for u in used)])
        accepted = {NAMES[i] for i, x in zip(rows, got) if x == "C ok"}
        unsafe = {NAMES[i] for i in rows if next(iter(new[i].values())).get("isUnsafe") is True}
        assert accepted == ok - unsafe
        seen |= {x for x in got if x.startswith("C ")}
        bad = {u for u, x in zip(used, got[len(rows):]) if x == "A no"}
        assert len(ref.G3.unpermitted_axioms(used, ok - unsafe)) == len(bad)
        assert (value(got, "copy") == "yes") == (not findings and not bad and not unsafe & ok)
    assert seen == {"C ok", "C not-axiom", "C content", "C not-theorem", "C not-reusable"}


def test_an_axiom_is_known_by_the_parts_of_its_name() -> None:
    """The witness of an A line is checked, and a name of one part that reads like a permitted one is not permitted."""
    base = [f"F {H} {H}", "N 3 0 0 0", *POLICY]
    c = f"C thm 7 8 - 0 axiom 7 8 0 0 thm 0 {name(['A', 'b'])}"
    for a, answer in ((f"A - {name(['Quot', 'sound'])}", "yes"), (f"A - {name(['Quot.sound'])}", "no"),
                      (f"A 0 {name(['A', 'b'])}", "yes"), (f"A 0 {name(['A.b'])}", "no"), (f"A - {name(['A', 'b'])}", "no"),
                      (f"A 1 {name(['A', 'b'])}", "no"), (f"A - {name(['sorryAx'])}", "no")):
        got = ask("copy", [*base, c, a])
        assert got == ["C ok", f"A {answer}", f"V copy {answer}"], a


# ------------------------------------------------------------------------------------------------- the two kernels

def test_the_kernels_are_judged_as_in_check_export() -> None:
    """Stricter on purpose in one place: 0 of 0 declarations is no pass."""
    def word(v: str) -> str:
        return re.sub(r"KILLED \(signal (\d+)\)", r"killed \1", v).replace("PASS", "pass").replace("FAIL", "fail")
    said = "Lean default kernel accepts the solution"
    for lc in (0, 1, -9):
        for accepts in (False, True):
            for nd in (0, 2, -15):
                for count in (None, 0, 11, 12):
                    for expected in (0, 12):
                        text = f"Checked {count} declarations with no typechecker errors" if count is not None else ""
                        want = ref.kernel_verdicts((lc, said if accepts else ""), (nd, text), expected)
                        got = ask("certify", [f"F {H} {H}", "N 3 0 0 0", *POLICY, "D 0",
                                              f"K {lc} {int(accepts)} {nd} {opt(count)} {expected} {H} {H}"])
                        assert value(got, "lean") == word(want[0])
                        strict = expected == 0 and want[1] == "PASS"
                        assert value(got, "nanoda") == ("fail" if strict else word(want[1]))
                        assert (value(got, "certify") == "yes") == (want == ("PASS", "PASS") and not strict)


# ------------------------------------------------------------------------------------------------- path B

def module_line(name_: str, line: int | None = None, revoked: bool = False) -> str:
    return f"M {opt(line)} {int(revoked)} {name_}"


def test_path_b_is_judged_as_by_check_olean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """More modules than requested may be replayed; a --fresh run is judged by its root. The requested modules are those
    that Lean itself finds stale."""
    rng = random.Random(3)
    mods = ["A", "A.B", "A.C", "D"]
    exit_code, reported = 0, list[str]()

    def fake(*_: object) -> tuple[int, str, float]:
        return exit_code, "".join(f"replaying {m}\n" for m in reported), 0.0

    def no_path(*_: object) -> str:
        return ""

    def no_build(*_: object) -> None:
        return None
    for name_, fn in (("leanchecker_olean", fake), ("lean_path", no_path), ("compile_module", no_build)):
        monkeypatch.setattr(ref.G3, name_, fn)
    seen: set[str] = set()
    for i in range(300):
        alive = {m for m in mods if rng.random() < 0.3}
        stale = [m for m in mods if m not in alive]
        fresh = rng.random() < 0.3
        exit_code = rng.choice([0, 0, 0, 1, -9])
        reported = [m for m in [*mods, "A.Other", "G3OleanRoot"] if rng.random() < 0.85]
        lines = [module_line(m, 5 + j if m in alive else rng.choice([None, 20 + j]), m not in alive)
                 for j, m in enumerate(mods)]
        got = ask("pathb", [*lines, f"B {exit_code} {int(fresh)} {len(reported)}" + "".join(f" {m}" for m in reported)])
        assert got[:4] == ["M reused" if m in alive else "M replay-new" for m in mods]
        if not stale:
            assert value(got, "pathb") == "nothing"
            continue
        rep = Report("G3")
        (tmp_path / str(i)).mkdir()
        ref.G3.check_olean("u", tmp_path, stale, None, fresh, rep, tmp_path / str(i))
        assert (value(got, "pathb") == "pass") == (not rep.findings) == (value(got, "covered") == "yes")
        seen.add(value(got, "pathb").split(" ")[0])
    assert seen == {"pass", "rejected", "killed", "missing"}


def test_which_modules_are_stale() -> None:
    """The four cases of a record, in an ordinary run, a warm release and a cold one."""
    lines = [module_line("A", 4), module_line("B", 5, True), module_line("C"), module_line("D", None, True)]
    warm = ["M reused", "M replay-new", "M replay-new", "M replay-new"]
    assert ask("pathb", lines) == ask("pathb", lines, release=True) == [*warm, "V covered no"]
    assert ask("pathb", lines, release=True, cold=True) == ["M replay-known", *warm[1:], "V covered no"]
    assert ask("pathb", lines[:1]) == ["M reused", "V covered yes"]
    assert ask("pathb", []) == ["V covered no"]


# ------------------------------------------------------------------------------------------------- the ledger

APPEND = {"F": [f"F {H} {H}"], "N": ["N 3 0 0 0", "N - 0 - 1 0", "N 8 1 0 0"], "P": POLICY,
          "C": [f"C thm 7 8 - 1 2 axiom 7 8 0 1 2 thm 0 {name(['foo'])}"],
          "A": [f"A 0 {name(['foo'])}", f"A - {name(['propext'])}"], "D": ["D 0"], "K": [f"K 0 1 0 12 12 {H} {H}"],
          "M": [module_line("A.B"), module_line("A.C", 4)], "B": ["B 0 0 2 A.B A.Z"], "G": ["G 1 0"]}


def append(**changed: list[str]) -> list[str]:
    return ask("append", [x for lines in {**APPEND, **changed}.values() for x in lines])


def test_a_good_unit_may_be_written() -> None:
    got = append()
    assert [value(got, x) for x in ("copy", "lean", "nanoda", "export", "certify", "pathb", "covered", "append")] == \
        ["yes", "pass", "pass", "yes", "yes", "pass", "yes", "yes"]
    assert [x for x in got if x[0] == "W"] == ["W 1"]           # not the reused key, and never a revoked one
    assert value(append(G=["G 0 0"]), "append") == "yes"        # without a bundle: the unit record, but no key
    assert not [x for x in append(G=["G 0 0"]) if x[0] == "W"]
    assert value(append(B=[], M=[module_line("A.C", 4)]), "append") == "yes"        # nothing was stale


@pytest.mark.parametrize("fault", [
    {"F": [f"F {H} {H2}"]},                                                          # a broken certificate file
    {"F": [f"F {H} {H}", f"F {H} {H2}"], "N": ["N 3 0 0 0", "N - 0 - 1 0", "N 8 0 1 0"]},      # one that nothing else needs
    {"N": []},                                                                      # no keys
    {"N": ["N 3 1 0 0", "N - 0 - 1 0", "N 8 1 0 0"]},                                # the changed theorem is revoked
    {"C": [f"C def 7 8 - 1 2 axiom 7 8 0 1 2 thm 0 {name(['foo'])}"]},                # a definition
    {"C": [f"C thm 7 8 - 1 2 axiom 7 8 0 1 2 def 0 {name(['foo'])}"]},                # the other reading says so
    {"C": [f"C thm 7 8 - 1 2 axiom 7 9 0 1 2 thm 0 {name(['foo'])}"]},                # another type
    {"C": [f"C thm 7 8 - 1 2 axiom 6 8 0 1 2 thm 0 {name(['foo'])}"]},                # another name
    {"C": [f"C thm 7 8 - 2 2 3 axiom 7 8 0 2 3 2 thm 0 {name(['foo'])}"]},            # the parameters in another order
    {"C": [f"C thm 7 8 - 1 2 axiom 7 8 1 1 2 thm 0 {name(['foo'])}"]},                # an unsafe axiom
    {"C": [f"C thm 7 8 1 1 2 axiom 7 8 0 1 2 thm 0 {name(['foo'])}"]},                # an unsafe theorem
    {"C": [f"C thm 7 8 - 1 2 axiom 7 8 - 1 2 thm 0 {name(['foo'])}"]},                # the new line does not say
    {"C": [f"C thm 7 8 - 1 2 thm 7 8 - 1 2 thm 0 {name(['foo'])}"]},                  # still a theorem
    {"C": [f"C thm 7 8 - 1 2 axiom 7 8 0 1 2 thm 1 {name(['foo'])}"]},                # a key that is not used again
    {"C": [f"C thm 7 8 - 1 2 axiom 7 8 0 1 2 thm - {name(['foo'])}"]},                # no key
    {"C": []},                                                                      # an axiom that no line made
    {"A": [f"A - {name(['sorryAx'])}"]},                                            # an axiom that is not permitted
    {"D": ["D 1"]},                                                                 # a finding
    {"K": [f"K 1 1 0 12 12 {H} {H}"]}, {"K": [f"K 0 0 0 12 12 {H} {H}"]},            # Lean's checker
    {"K": [f"K -9 1 0 12 12 {H} {H}"]}, {"K": [f"K 0 1 1 12 12 {H} {H}"]},
    {"K": [f"K 0 1 -9 12 12 {H} {H}"]}, {"K": [f"K 0 1 0 11 12 {H} {H}"]},           # the independent one
    {"K": [f"K 0 1 0 13 12 {H} {H}"]}, {"K": [f"K 0 1 0 - 12 {H} {H}"]},
    {"K": [f"K 0 1 0 0 0 {H} {H}"]},                                                # 0 of 0
    {"K": [f"K 0 1 0 12 12 {H} {H2}"]}, {"K": ["K 0 1 0 12 12 - -"]},                # the export changed
    {"M": [], "B": []},                                                             # no module
    {"B": []},                                                                      # a stale module and no run
    {"B": ["B 1 0 2 A.B A.Z"]}, {"B": ["B -9 0 2 A.B A.Z"]}, {"B": ["B 0 0 1 A.Z"]}, {"B": ["B 0 0 0"]},
    {"B": ["B 0 1 1 A.B"]},                                                         # --fresh without its root
    {"M": [module_line("A.C", 4)]},                                                 # a run that nothing asked for
    {"G": ["G 0 1"]},                                                               # nothing to write
], ids=lambda f: "+".join(f"{k}{'/'.join(v)[:46]}" for k, v in f.items()))
def test_each_planted_fault_keeps_a_unit_out(fault: dict[str, list[str]]) -> None:
    got = append(**fault)
    assert value(got, "append") == "no" and not [x for x in got if x[0] == "W"]
    if not set(fault) & {"N", "M", "B", "G"} or fault.get("N"):
        assert value(got, "certify") == "no"


def test_certify_asks_the_same_as_append() -> None:
    """The question certify reads its facts by itself: a finding, a verdict and a changed file count there too."""
    base = {k: v for k, v in APPEND.items() if k in "FNPCADK"}

    def certify(**changed: list[str]) -> str:
        return value(ask("certify", [x for v in {**base, **changed}.values() for x in v]), "certify")
    assert certify() == "yes"
    faults: list[dict[str, list[str]]] = [{"D": ["D 1"]}, {"K": [f"K 1 1 0 12 12 {H} {H}"]},
                                          {"K": [f"K 0 1 0 12 12 {H} {H2}"]}, {"C": []}, {"F": [f"F {H} -"]}]
    for fault in faults:
        assert certify(**fault) == "no", fault


def test_the_order_of_the_kinds_is_fixed() -> None:
    """Each kind of line moved behind the next: refused for its place, not for another reason."""
    kinds = list(APPEND)
    for i in range(1, len(kinds) - 1):                      # a key line before its file line names a file not listed yet
        moved = [*kinds[:i], kinds[i + 1], kinds[i], *kinds[i + 2:]]
        assert refused(lines_of([GOOD[0], *(x for k in moved for x in APPEND[k])])).endswith("a line out of order"), moved


def test_a_cold_release_rests_on_nothing_earlier() -> None:
    lines = [x for v in APPEND.values() for x in v]
    assert value(ask("append", lines, release=True), "append") == "yes"
    assert value(ask("append", lines, release=True, cold=True), "append") == "no"
    new = {**APPEND, "C": [], "A": [f"A - {name(['propext'])}"], "B": ["B 0 0 2 A.B A.C"]}
    full = [x for v in new.values() for x in v]
    got = ask("append", full, release=True, cold=True)
    assert value(got, "append") == "yes" and [x for x in got if x[0] in "WM"] == ["M replay-new", "M replay-known", "W 0", "W 1"]


# ------------------------------------------------------------------------------------------- what is not a batch

GOOD = [f"{HEAD} append 0 0", *(x for v in APPEND.values() for x in v)]


def lines_of(text: list[str], count: object = None) -> bytes:
    return "".join(x + "\n" for x in [*text, f"END {len(text) if count is None else count}"]).encode()


def swap(old: str, new: str) -> bytes:
    i = GOOD.index(old)
    return lines_of([*GOOD[:i], *new.split("\n"), *GOOD[i + 1:]])


def test_the_good_batch_is_one() -> None:
    assert run_bytes(lines_of(GOOD))[0] == 0


K, N1 = APPEND["K"][0], "N 3 0 0 0"
MALFORMED: dict[str, bytes | Callable[[], bytes]] = {
    "nothing": b"", "one line feed": b"\n", "only END": b"END 0\n", "no END": "".join(x + "\n" for x in GOOD).encode(),
    "cut in END": lines_of(GOOD)[:-1], "cut in the middle": lines_of(GOOD)[:len(lines_of(GOOD)) // 2],
    "count too small": lines_of(GOOD, len(GOOD) - 1), "count too large": lines_of(GOOD, len(GOOD) + 1),
    "no count": lines_of(GOOD, ""), "count with a zero before it": lines_of(GOOD, f"0{len(GOOD)}"),
    "two ENDs": lines_of(GOOD) + f"END {len(GOOD)}\n".encode(), "END twice, counted": lines_of([*GOOD, f"END {len(GOOD)}"]),
    "text after END": lines_of(GOOD) + b"N 4 0 0 0\n", "an empty line after END": lines_of(GOOD) + b"\n",
    "a space after END": lines_of(GOOD)[:-1] + b" \n", "an empty line": swap("D 0", "D 0\n"),
    "CR LF": lines_of(GOOD).replace(b"\n", b"\r\n"), "one CR": swap("D 0", "D 0\r"), "NUL": swap("D 0", "D 0\0"),
    "a tab": swap("D 0", "D\t0"), "not UTF-8": lines_of(GOOD).replace(b"A.B", b"A\xff"),
    "a byte order mark": b"\xef\xbb\xbf" + lines_of(GOOD), "UTF-16": lines_of(GOOD).decode().encode("utf-16"),
    "two spaces": swap("D 0", "D  0"), "a space before": swap("D 0", " D 0"), "a space behind": swap("D 0", "D 0 "),
    "another format": lines_of(["custodes-decide/2 append 0 0", *GOOD[1:]]),
    "an unknown question": lines_of([f"{HEAD} append? 0 0", *GOOD[1:]]), "a flag of 2": lines_of([f"{HEAD} append 0 2", *GOOD[1:]]),
    "a short first line": lines_of([f"{HEAD} append 0", *GOOD[1:]]), "a long first line": lines_of([f"{HEAD} append 0 0 0", *GOOD[1:]]),
    "an unknown line": swap("D 0", "D 0\nQ 1"), "a small letter": swap("D 0", "d 0"),
    "a line too few": lambda: lines_of([x for x in GOOD if x != "D 0"]),
    "no K": lambda: lines_of([x for x in GOOD if x != K]), "no G": lambda: lines_of([x for x in GOOD if x != "G 1 0"]),
    "D twice": swap("D 0", "D 0\nD 0"), "K twice": swap(K, f"{K}\n{K}"), "B twice": swap("B 0 0 2 A.B A.Z", "B 0 0 1 A.B\nB 0 0 1 A.B"),
    "G twice": swap("G 1 0", "G 1 0\nG 1 0"), "out of order": lines_of([GOOD[0], N1, GOOD[1], *GOOD[3:]]),
    "a line of another question": swap("D 0", f"X {H} {H}\nD 0"),
    "a sign": swap("D 0", "D +0"), "minus": swap("D 0", "D -0"), "a zero before": swap("D 0", "D 00"),
    "an underscore": swap("D 0", "D 0_0"), "hexadecimal": swap("D 0", "D 0x0"), "a fraction": swap("D 0", "D 0.0"),
    "an Arabic digit": swap("D 0", "D \u0660"), "a huge number": swap("D 0", "D " + "9" * 19), "a million digits": swap("D 0", "D " + "0" * 10**6),
    "D without a number": swap("D 0", "D"), "D with two": swap("D 0", "D 0 0"),
    "a key twice": swap(N1, f"{N1}\n{N1}"), "ledger line 0": swap(N1, "N 0 0 0 0"), "a dependency too few": swap(N1, "N 3 0 0 1"),
    "a dependency too many": swap(N1, "N 3 0 0 0 0"), "a huge count": swap(N1, "N 3 0 0 " + "9" * 18),
    "an unreadable dependency": swap(N1, "N 3 0 0 1 x"), "no such file": swap(N1, "N 3 0 1 0"), "no flag": swap(N1, "N 3 - 0 0"),
    "63 digits": swap(f"F {H} {H}", f"F {H[1:]} {H[1:]}"), "65 digits": swap(f"F {H} {H}", f"F {H}a {H}a"),
    "capital digits": swap(f"F {H} {H}", f"F {H.upper()} {H.upper()}"), "no hexadecimal digit": swap(f"F {H} {H}", f"F {'g' * 64} {'g' * 64}"),
    "one hash": swap(f"F {H} {H}", f"F {H}"), "signal 0": swap(K, K.replace("K 0", "K -0")), "two signs": swap(K, K.replace("K 0", "K --9")),
    "an unknown kind": swap(APPEND["C"][0], APPEND["C"][0].replace("axiom", "Axiom")),
    "half a byte in a name": swap(APPEND["A"][0], "A 0 1 sabc"), "no UTF-8 in a name": swap(APPEND["A"][0], "A 0 1 sff"),
    "a name without parts": swap(APPEND["A"][0], "A 0 0"), "a part of no kind": swap(APPEND["A"][0], "A 0 1 666f6f"),
    "a module twice": swap(APPEND["M"][0], f"{APPEND['M'][0]}\n{module_line('A.B', 6)}"),
    "a tab in a module name": swap(APPEND["M"][0], "M - 0 A\tB"), "a bell in a module name": swap(APPEND["M"][0], "M - 0 A\x07"),
    "a deleted letter in a module name": swap(APPEND["M"][0], "M - 0 A\x7f"),
    "a module name with a space": swap(APPEND["M"][0], "M - 0 A B"),
    "the policy has one axiom less": swap(POLICY[0], POLICY[1]),
    "the policy has one axiom more": swap(POLICY[0], f"{POLICY[0]}\nP {name(['sorryAx'])}"),
    "a unit without its record": lines_of([f"{HEAD} unit 0 0", f"F {H} {H}", N1]),
    "a unit whose key names another": lines_of([f"{HEAD} unit 0 0", f"F {H} {H}", N1, "N 4 0 0 1 0", f"U 9 0 {H} {H}"]),
}


@pytest.mark.parametrize("what", MALFORMED)
def test_what_is_not_a_batch_gets_no_answer(what: str) -> None:
    data = MALFORMED[what]
    refused(data if isinstance(data, bytes) else data())


def test_every_cut_of_a_batch_is_refused() -> None:
    data = lines_of(GOOD)
    for i in range(0, len(data), 7):
        refused(data[:i])


def test_the_program_takes_no_arguments() -> None:
    code, out = run_bytes(lines_of(GOOD), ["--help"])
    assert code == 2 and out[1:] == ["E the program takes no arguments"]


# ------------------------------------------------------------------------------------------------- the theorems

THEOREMS = {
    "Reuse": ["File.intact_iff", "allIntact_iff", "fileOk_iff", "answer_hit_iff", "plan_size", "plan_hit_iff", "hit_all_below",
              "good_iff", "answer_isHit", "keysStand_iff", "unitReusable_iff", "File.altered_iff", "UnitRecord.alive_iff",
              "UnitRecord.state_alive_iff", "UnitRecord.state_altered_iff", "cachedReusable_iff"],
    "ReleaseReuse": ["cold_iff", "withholdCold_hit", "withholdCold_size", "narrow_cold", "narrow_unit", "cachedInRun_iff", "narrow_cached"],
    "Kernels": ["reused_iff", "mayReplace_iff", "allowedIn_only", "verdict_pass_iff", "copySound_iff", "mayCertify_iff", "certified_rests_on",
                "replayVerdict_pass_iff", "pathBStands_covers", "mayAppend_iff", "mem_newKeys_iff", "mem_keysToRecord_iff"],
}


@pytest.mark.lean_kernel
def test_theorems_and_their_axioms(tmp_path: Path) -> None:
    names = [f"Custodes.Policy.{m}.{t}" for m, ts in THEOREMS.items() for t in ts] + ["Custodes.Decide.append_rests_on"]
    src = tmp_path / "Axioms.lean"
    src.write_text("import CustodesDecide\n" + "".join(f"#print axioms {n}\n" for n in names), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(src)], cwd=LEAN, capture_output=True, text=True, timeout=600, check=False)
    text = re.sub(r"\n\s+", " ", r.stdout + r.stderr)
    lines = [x for x in text.splitlines() if x.startswith("'Custodes.")]
    assert r.returncode == 0 and len(lines) == len(names), text
    for x in lines:
        axioms = x.split("axioms: [", 1)[1].rstrip("]").split(", ") if "axioms: [" in x else []
        assert set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}, x
