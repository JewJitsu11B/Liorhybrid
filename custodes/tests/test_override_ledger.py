"""tools/override_ledger.py (ruling R035): every way to change, skip or silence the record is refused for its reason, and
for each there is a weakened copy of the tool that makes the same check fail (test_weakened_copy_is_noticed).

A check is a function of a `Tool`: the tool under test, loaded from its file, with a ledger in a temporary folder that
lies outside every git repository. The weakened copies are written by tools/sabotage_tmp.py outside the checkout. A
check that fails on a copy must fail with the message named there, so a copy that is broken in another way does not
count as noticed. Nothing here uses sudo, the default ledger or its folder: the rules for root are tested with the
constants DEFAULT and ROOT_UID pointed at a temporary folder and at the user who runs the test.

CUSTODES_SABOTAGE_OVERRIDE names another copy of the tool to test (for a sweep of weakened versions), written as
tools/sabotage_tmp.py stub() writes it."""
from __future__ import annotations

import ast
import contextlib
import datetime as _dt
import errno
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import resource
import signal
import stat
import subprocess
import sys
import time
import tokenize
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent       # custodes/
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools import override_ledger as shipped  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

TOOL = REPO / "tools" / "override_ledger.py"
UNDER_TEST = Path(os.environ.get("CUSTODES_SABOTAGE_OVERRIDE") or TOOL)
PAGE = REPO / "docs" / "OVERRIDE_LEDGER.md"
Entry = dict[str, Any]
pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root writes the default ledger only, so no test runs as root")


@dataclass
class Answer:
    code: int
    out: str
    err: str


@dataclass
class Tool:
    """One copy of the tool, with its own temporary folder."""
    path: Path              # the file to run as a program
    text: str               # its source
    mod: ModuleType
    tmp: Path
    patch: pytest.MonkeyPatch
    ledger: Path = field(init=False)

    def __post_init__(self) -> None:
        self.ledger = self.tmp / "ledger.jsonl"

    def args(self, cmd: str, *rest: str, ledger: Path | None = None) -> list[str]:
        return [cmd, "--ledger", str(ledger or self.ledger), *rest]

    def do(self, cmd: str, *rest: str, ledger: Path | None = None) -> Answer:
        """In this process."""
        return self.main(self.args(cmd, *rest, ledger=ledger))

    def main(self, argv: list[str]) -> Answer:
        main = cast("Callable[[list[str]], int]", getattr(self.mod, "main"))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(argv)
            except SystemExit as e:         # argparse
                code = int(str(e.code))
        return Answer(code, out.getvalue(), err.getvalue())

    def argv(self, cmd: str, *rest: str) -> list[str]:
        """As a program of its own: -I leaves the runtime type checker of the suite out, which costs time only."""
        return [sys.executable, "-I", "-B", str(self.path), *self.args(cmd, *rest)]

    def init(self) -> None:
        old = self.tmp / "old.jsonl"
        old.write_text('{"event":"flash"}\n{"event":"thunder"}\n', encoding="utf-8")
        a = self.do("init", "--old-log", str(old), "--by", "Owner")
        assert a.code == 0, a.err

    def use(self, *command: str, more: Sequence[str] = ("--no-remedy", "nothing to put right"), what: str = "skip the lane") -> Answer:
        return self.do("run", "--what", what, "--why", "a feature is needed first", "--by", "Owner", *more, "--", *command)

    def entries(self) -> list[Entry]:
        return [json.loads(x) for x in self.ledger.read_bytes().split(b"\n") if x]

    def entries_after(self, whole: bytes) -> Entry:
        """The last entry, in a ledger that holds a cut line."""
        return cast("Entry", json.loads(self.ledger.read_bytes().removeprefix(whole).split(b"\n")[-2]))

    def mark(self) -> Path:
        """A file that a command makes: it shows whether the command started."""
        m = self.tmp / "started"
        m.unlink(missing_ok=True)
        return m

    def head_line(self) -> str:
        a = self.do("head")
        assert a.code == 0, a.err
        return a.out

    def write(self, entries: Sequence[Entry]) -> None:
        self.ledger.write_bytes(b"".join(dumps(e) + b"\n" for e in entries))

    def parse(self, data: bytes) -> Any:
        return getattr(self.mod, "parse")(data)


def dumps(e: Entry) -> bytes:
    """The canonical form, written here once more and not taken from the tool."""
    return json.dumps(e, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def seal(entries: Sequence[Entry], renumber: bool = True, relink: bool = True) -> list[Entry]:
    """What someone with root can do: compute numbers, links and hashes again."""
    out: list[Entry] = []
    was: dict[str, str] = {}
    prev = "0" * 64
    for n, old in enumerate(entries, 1):
        e = {k: v for k, v in old.items() if k != "sha256"}
        if renumber:
            e["seq"] = n
        if relink:
            e["prev"] = prev
            for k in ("intent", "target"):
                if k in e:
                    e[k] = was.get(e[k], e[k])
        prev = e["sha256"] = hashlib.sha256(dumps(e)).hexdigest()
        was[old.get("sha256", "")] = prev
        out.append(e)
    return out


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules[name]
    return mod


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The temporary folder of a test, which is also its working folder. Never inside a git repository."""
    top = tmp_path.resolve()
    assert not [p for p in (top, *top.parents) if (p / ".git").exists()], f"{top} lies in a git repository"
    assert not str(top).startswith("/var")
    monkeypatch.chdir(top)
    monkeypatch.delenv("SUDO_USER", raising=False)
    return top


@pytest.fixture
def tool(here: Path, monkeypatch: pytest.MonkeyPatch) -> Tool:
    mod = shipped if UNDER_TEST == TOOL else load(UNDER_TEST, "override_ledger_under_test")
    text = UNDER_TEST.read_text(encoding="utf-8")
    if UNDER_TEST != TOOL:          # the source stands in the stub as its longest text
        text = max((n.value for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Constant) and isinstance(n.value, str)), key=len)
    return Tool(UNDER_TEST, text, mod, here, monkeypatch)


# ------------------------------------------------------------------------------------------ the checks

def full_ledger(t: Tool) -> None:
    """Every kind of entry: init, two uses, each kind of amendment, and a cut line that was recorded."""
    t.init()
    assert t.use("true", more=("--remedy", "run the lane", "--due", "2999-01-31")).code == 0
    first = t.entries()[1]["sha256"]
    assert t.do("amend", "--target", first, "--by", "Owner", "--done", "the lane ran").code == 0
    assert t.do("amend", "--target", first, "--by", "Owner", "--correction", "it ran").code == 0
    assert t.do("amend", "--target", first, "--by", "Owner", "--due", "2999-02-28", "--why", "once more").code == 0
    with open(t.ledger, "ab") as fh:
        fh.write(b'{"by":"Owner","comm')
    cut = hashlib.sha256(b'{"by":"Owner","comm\n').hexdigest()
    assert t.do("amend", "--cut-line", cut, "--by", "Owner", "--why", "the machine stopped").code == 0
    assert t.use("true").code == 0


def check_edit(t: Tool) -> None:
    """One byte of the ledger changed, removed or added, at every place."""
    full_ledger(t)
    data = t.ledger.read_bytes()
    assert t.parse(data).trouble() == [], "the ledger as written is accepted"
    t.ledger.write_bytes(data.replace(b"a feature is needed first", b"a feature is needed fast.", 1))
    a = t.do("verify")
    assert a.code == 1 and "entry 2 does not match its own sha256: it was edited" in a.out, f"an edit has no reason: {a}"
    assert "The ledger was changed. Nothing is deleted" in a.out, f"it does not say how to go on: {a.out}"
    a = t.do("open")
    assert a.code == 1 and "PROBLEM: entry 2 " in a.out and "run verify" in a.out, f"the list is given for a broken ledger: {a}"
    m = t.mark()
    a = t.use("touch", str(m))
    assert a.code == 125 and "is not whole" in a.err and not m.exists(), "a use goes on with an edited ledger"
    missed: list[str] = []
    for i in range(len(data)):
        other = b"8" if data[i:i + 1] == b"9" else b"9"
        for how, new in (("changed", data[:i] + other + data[i + 1:]), ("removed", data[:i] + data[i + 1:]),
                         ("a space added", data[:i] + b" " + data[i:]), ("a line end added", data[:i] + b"\n" + data[i:])):
            if not t.parse(new).trouble():
                missed.append(f"byte {i} {how}")
        if len(missed) > 4:
            break
    assert not missed, f"an edit is accepted: {missed}"


def check_canonical(t: Tool) -> None:
    """The same content in other bytes is an edit too."""
    t.init()
    t.use("true")
    lines = t.ledger.read_bytes().split(b"\n")
    for new in (lines[1].replace(b'"by":', b'"by": ', 1), lines[1].replace(b'{"by":"Owner"', b'{"by":"Nobody","by":"Owner"', 1),
                lines[1].replace(b"Owner", b"\\u004fwner", 1)):
        assert json.loads(new) == json.loads(lines[1])
        got = t.parse(b"\n".join([lines[0], new, *lines[2:]])).trouble()
        assert any("not in the canonical form" in x for x in got), f"other bytes are accepted: {new[:40]!r}"


def check_removal_middle(t: Tool) -> None:
    t.init()
    for _ in range(3):
        t.use("true")
    e = t.entries()
    for k in range(1, len(e) - 1):
        t.write(e[:k] + e[k + 1:])
        a = t.do("verify")
        assert a.code == 1 and f"entry {k + 1} does not name the entry before it" in a.out, f"entry {k + 1} is gone: {a.out}"
    for how, other in (("moved", [e[0], e[3], e[4], e[1], e[2], *e[5:]]), ("inserted", [*e[:3], e[2], *e[3:]])):
        t.write(other)
        assert t.do("verify").code == 1, f"an entry that was {how} is accepted"
    # numbers and own hashes computed again, the links left: only the link shows it
    t.write(seal(e[:3] + e[5:], relink=False))
    a = t.do("verify")
    assert a.code == 1 and "entry 4 does not name the entry before it" in a.out, "a removal with new numbers is accepted"


def check_numbers(t: Tool) -> None:
    """A skipped number is told even if every link fits."""
    t.init()
    t.use("true")
    e = t.entries()
    e[2]["seq"] = 4
    t.write(seal(e, renumber=False))
    a = t.do("verify")
    assert a.code == 1 and "entry 3 has number 4 in place 3" in a.out, f"a skipped number is accepted: {a.out}"


def check_removal_tail(t: Tool) -> None:
    """The newest entries removed: the chain is consistent in itself, and only the earlier head shows it."""
    t.init()
    t.use("true")
    line = t.head_line()
    head = json.loads(line)
    (t.tmp / "heads.jsonl").write_text(line, encoding="utf-8")
    e = t.entries()
    for gone in range(1, len(e)):
        t.write(e[:-gone])
        bare = t.do("verify")
        assert bare.code == 0 and "NOT COMPARED with an earlier head" in bare.out, "the limit is not said"
        for a in (t.do("verify", "--checkpoint", "heads.jsonl"), t.do("verify", "--head", head["head"], "--seq", str(head["seq"]))):
            assert a.code == 1 and "newest entries were removed" in a.out, f"a removed end is accepted: {a.out}"
        a = t.do("open", "--checkpoint", "heads.jsonl")
        assert a.code == 1 and "newest entries were removed" in a.out, f"open accepts a removed end: {a.out}"


def check_rewrite(t: Tool) -> None:
    """The whole chain computed again."""
    t.init()
    t.use("true")
    line = t.head_line()
    (t.tmp / "heads.jsonl").write_text(line, encoding="utf-8")
    t.use("true")
    e = t.entries()
    e[1]["why"] = "another reason"
    t.write(seal(e))
    assert t.do("verify").code == 0, "a rewritten chain is consistent in itself"
    head = json.loads(line)
    for a in (t.do("verify", "--checkpoint", "heads.jsonl"), t.do("verify", "--head", head["head"], "--seq", str(head["seq"]))):
        assert a.code == 1 and "the ledger was rewritten" in a.out, f"a rewritten chain is accepted: {a.out}"


def check_checkpoint_file(t: Tool) -> None:
    """Every line counts, a line is what `head` printed, and a file without a checkpoint is not a comparison."""
    t.init()
    one = t.head_line()
    t.use("true")
    two = t.head_line()
    d = json.loads(two)
    f = t.tmp / "heads.jsonl"
    f.write_text(one + two, encoding="utf-8")
    a = t.do("verify", "--checkpoint", str(f))
    assert a.code == 0 and "2 earlier heads, all in place, the newest at entry 3; every entry is covered" in a.out, a.out
    t.use("true")
    a = t.do("verify", "--checkpoint", str(f))
    assert a.code == 0 and "entries 4 to 5 are NOT CHECKPOINTED" in a.out, f"entries without a checkpoint are not told: {a.out}"
    wrong = dumps({**d, "head": "0" * 64}).decode() + "\n"
    a = t.do("verify", "--checkpoint", str(_file(f, one + wrong + two)))
    assert a.code == 1 and "the ledger was rewritten" in a.out, f"one wrong line of three is accepted: {a.out}"
    for text in ("", "\n", "{}\n", one + "not json\n", dumps({**d, "why": "x"}).decode(), dumps({**d, "seq": True}).decode(),
                 dumps({**d, "seq": 3.0}).decode(), dumps({**d, "head": d["head"][:12]}).decode(), json.dumps(d),
                 dumps({**d, "time": "today"}).decode(), "[]"):
        a = t.do("verify", "--checkpoint", str(_file(f, text)))
        assert a.code == 1 and "PROBLEM" in a.out, f"a bad checkpoint file is accepted: {text!r}"
        a = t.do("open", "--checkpoint", str(f))
        assert a.code == 1 and "PROBLEM" in a.out, f"open passes over a bad checkpoint file: {text!r}"
    assert t.do("verify", "--checkpoint", "absent.jsonl").code == 1, "a missing checkpoint file is accepted"
    last = d["head"][:-1] + ("0" if d["head"][-1] != "0" else "1")
    assert t.do("verify", "--head", last, "--seq", "3").code == 1, "a head with another last digit is accepted"
    for bad in (("--head", d["head"]), ("--seq", "3"), ("--head", d["head"][:12], "--seq", "3"),
                ("--head", d["head"], "--seq", "3", "--checkpoint", str(f))):
        assert t.do("verify", *bad).code == 125, f"verify accepts {bad}"
    assert t.do("verify", "--head", d["head"], "--seq", "3").code == 0
    assert t.do("verify", "--head", t.entries()[-1]["sha256"], "--seq", "0").code == 1, "a head at entry 0 is accepted"
    for seq in ("0", "-1", "2"):
        assert t.do("verify", "--head", d["head"], "--seq", seq).code == 1, f"the head is accepted at entry {seq}"


def _file(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8")
    return p


def check_unwritable(t: Tool) -> None:
    """The intent cannot be written: a file and a folder that are read-only, and no ledger at all."""
    m = t.mark()
    a = t.use("touch", str(m))
    assert a.code == 125 and "there is no ledger" in a.err and not m.exists(), "a command starts without a ledger"
    assert not t.ledger.exists(), "run made a ledger"
    t.ledger.touch()
    a = t.use("touch", str(m))
    assert a.code == 125 and "is empty" in a.err and not m.exists(), "a command starts with an empty ledger"
    for cmd in ("verify", "open"):
        a = t.do(cmd)
        assert a.code == 1 and "PROBLEM: the ledger is empty" in a.out, f"{cmd} calls an empty ledger whole: {a}"
    assert t.do("head").code == 125, "an empty ledger gets a checkpoint"
    t.ledger.unlink()
    t.init()
    before = t.ledger.read_bytes()
    t.ledger.chmod(0o444)
    t.tmp.chmod(0o555)
    try:
        a = t.use("sh", "-c", "touch /dev/null; exit 0")
    finally:
        t.tmp.chmod(0o755)
        t.ledger.chmod(0o644)
    assert a.code == 125 and "Permission denied" in a.err and "Nothing was started" in a.err, f"a command starts unrecorded: {a}"
    assert t.ledger.read_bytes() == before


def check_full_disk(t: Tool) -> None:
    """The disk is full after 100 bytes of the intent (a file size limit has the same effect: a short write, then an
    error): nothing starts, nothing is lost, the next use says how to go on, and the cut line stays."""
    t.init()
    before, m = t.ledger.read_bytes(), t.mark()
    limit = len(before) + 100
    args = ("--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", "touch", str(m))
    r = subprocess.run(t.argv("run", *args), capture_output=True, text=True, timeout=60, check=False,
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit)))
    assert not m.exists(), "the command started although the intent was not on the disk"
    assert r.returncode == 125 and "cannot write" in r.stderr, f"a full disk is not told: {r}"
    left = t.ledger.read_bytes()
    assert len(left) == limit and left.startswith(before)
    _go_on(t, left, m)


def _go_on(t: Tool, left: bytes, m: Path) -> None:
    """A ledger whose last line is cut: refused with the command to go on, which deletes nothing."""
    a = t.use("touch", str(m))
    assert a.code == 125 and not m.exists(), "the next use goes on after a cut line"
    assert "the last line is cut" in a.err and "Nothing is deleted" in a.err, f"a cut line has no reason: {a.err}"
    assert t.do("verify").code == 1 and t.do("head").code == 125, "a cut ledger is called whole"
    assert t.ledger.read_bytes() == left, "a refusal changed the ledger"
    said = re.search(r"amend --cut-line ([0-9a-f]{64}) --by NAME --why TEXT", a.err)
    assert said is not None, f"it does not say how to go on: {a.err}"
    assert t.do("amend", "--cut-line", "0" * 64, "--by", "Owner", "--why", "a crash").code == 125, "a wrong cut line is accepted"
    a = t.do("amend", "--cut-line", said[1], "--by", "Owner", "--why", "a crash")
    assert a.code == 0, a.err
    now = t.ledger.read_bytes()
    assert now.startswith(left), "the cut line was removed or changed"
    a = t.do("verify")
    assert a.code == 0 and "1 cut lines are named" in a.out, a.out
    assert t.use("touch", str(m)).code == 0 and m.exists(), "the ledger does not go on"
    assert t.do("amend", "--cut-line", said[1], "--by", "Owner", "--why", "a crash").code == 125, "a cut line is recorded twice"


def check_cut_anywhere(t: Tool) -> None:
    """The last line cut after any number of its bytes, its end of line only included."""
    t.init()
    t.use("true")
    data = t.ledger.read_bytes()
    ends = {i + 1 for i, b in enumerate(data) if b == 10} | {0}
    for n in range(len(data)):
        r = t.parse(data[:n])
        assert (r.trouble() == []) == (n in ends), f"cut after {n} bytes: {r.trouble()}"
    start = data[:-1].rfind(b"\n") + 1
    for n in (start + 1, start + 40, len(data) - 1):
        t.ledger.write_bytes(data[:n])
        _go_on(t, data[:n], t.mark())
    # a last line that has its end and is no entry
    for more in (b"rubbish\n", b"\n", b"rubbish\n\nand more\n"):
        t.ledger.write_bytes(data + more)
        _go_on(t, data + more, t.mark())
    # a crash while the cut line was being recorded: both rests are named together
    t.ledger.write_bytes(data[:start + 40] + b'\n{"by"')
    _go_on(t, data[:start + 40] + b'\n{"by"', t.mark())
    # an entry that was edited is not a cut line, and cannot be put aside as one
    t.ledger.write_bytes(data.replace(b"a feature is needed first", b"a feature is needed fast.", 1)[:-1])
    a = t.do("amend", "--cut-line", hashlib.sha256(b"").hexdigest(), "--by", "Owner", "--why", "a crash")
    assert a.code == 125 and "it was edited" in a.err, f"an edited entry is put aside as a cut line: {a.err}"
    assert "start a new ledger" in a.err and "record the cut line" not in a.err, "an edited ledger is said to be only cut"
    # the first entry is cut: no use can be lost, and nothing is deleted
    t.ledger.write_bytes(data[:50])
    for a in (t.use("true"), t.do("init", "--old-log", "old.jsonl", "--by", "Owner")):
        assert a.code == 125 and "move it to another name, then start with init" in a.err, a.err


def check_cut_names(t: Tool) -> None:
    """The bytes that a later entry names as cut are part of the chain: they can be neither changed nor removed."""
    full_ledger(t)
    data = t.ledger.read_bytes()
    assert data.count(b'"comm\n') == 1
    for new in (data.replace(b'"comm\n', b'"comn\n'), data.replace(b'{"by":"Owner","comm\n', b"")):
        assert any("no entry names them" in x for x in t.parse(new).trouble()), "a changed cut line is accepted"


def check_flushed_first(t: Tool) -> None:
    """The order is: written, flushed, checked, started. If the flush fails, or the file is replaced or changed meanwhile,
    nothing starts. The folder is flushed once, when the file is new."""
    t.init()
    order: list[str] = []
    m = t.mark()
    fsync = os.fsync

    def flush(fd: int) -> None:
        order.append("flush the folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else f"flush {t.ledger.read_bytes().count(b'kind')}")
        fsync(fd)

    class Start(subprocess.Popen[bytes]):
        def __init__(self, command: list[str]) -> None:
            order.append(f"start {json.loads(t.ledger.read_bytes().splitlines()[-1])['kind']}")
            super().__init__(command)
    t.patch.setattr(os, "fsync", flush)
    t.patch.setattr(subprocess, "Popen", Start)
    assert t.use("true").code == 0
    assert order == ["flush 2", "start intent", "flush 3"], f"the intent is not flushed before the start: {order}"
    order.clear()
    assert t.do("init", "--old-log", "old.jsonl", "--by", "Owner", ledger=t.tmp / "b.jsonl").code == 0
    assert order == ["flush 3", "flush the folder"], f"a new ledger is not flushed: {order}"

    def fails(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")
    t.patch.setattr(os, "fsync", fails)
    a = t.use("touch", str(m))
    assert a.code == 125 and "Input/output error" in a.err and not m.exists(), "a command starts after a failed flush"

    def moved(fd: int) -> None:
        fsync(fd)
        t.ledger.rename(t.tmp / "away.jsonl")
        t.ledger.write_bytes((t.tmp / "away.jsonl").read_bytes())
    t.patch.setattr(os, "fsync", moved)
    a = t.use("touch", str(m))
    assert a.code == 125 and "was replaced" in a.err and not m.exists(), "a command starts with its intent in another file"

    def joined(fd: int) -> None:
        with open(t.ledger, "ab") as fh:        # a writer that takes no lock
            fh.write(b"x\n")
        fsync(fd)
    t.patch.setattr(os, "fsync", joined)
    a = t.use("touch", str(m))
    assert a.code == 125 and "or changed while" in a.err and not m.exists(), "a command starts although another writer was there"


def check_not_a_file(t: Tool) -> None:
    """A place that keeps nothing is no ledger."""
    t.init()
    pipe, link = t.tmp / "pipe", t.tmp / "link"
    os.mkfifo(pipe)
    link.symlink_to(t.ledger)
    m = t.mark()
    for p, why in ((Path("/dev/null"), "not a regular file"), (pipe, "not a regular file"), (link, "symbolic link"),
                   (t.tmp, "Is a directory")):
        a = t.do("run", "--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", "touch", str(m), ledger=p)
        assert a.code == 125 and why in a.err and not m.exists(), f"{p} is taken for a ledger: {a}"
        assert t.do("init", "--old-log", "old.jsonl", "--by", "Owner", ledger=p).code == 125, f"init writes to {p}"
        assert t.do("verify", ledger=p).code == 125, f"verify reads {p}"


def check_open_intent(t: Tool) -> None:
    """The program is killed while the command runs: its intent stays, and is reported until a correction explains it."""
    t.init()
    ready = t.tmp / "ready"
    args = ("--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--")
    p = subprocess.Popen(t.argv("run", *args, "sh", "-c", f"echo $$ > {ready}.new; mv {ready}.new {ready}; exec sleep 60"),
                         stderr=subprocess.DEVNULL)
    _wait(ready.exists)
    p.kill()
    p.wait(timeout=30)
    os.kill(int(ready.read_text()), signal.SIGKILL)
    a = t.do("open")
    assert a.code == 0 and "intents without an outcome: 1\n  entry 2 " in a.out, f"an open intent is not reported: {a.out}"
    assert t.do("verify").code == 0
    target = t.entries()[1]["sha256"]
    assert t.do("amend", "--target", target, "--by", "Owner", "--correction", "killed by hand").code == 0
    a = t.do("open")
    assert "intents without an outcome: 1\n" in a.out and "see the correction in entry 3" in a.out, a.out


def _wait(ready: Callable[[], bool], seconds: float = 30.0) -> None:
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


def check_outcome_lost(t: Tool) -> None:
    """The outcome cannot be written: said aloud, the exit code is this program's, and the intent stays open."""
    t.init()
    a = t.use("sh", "-c", f"printf broken >> {t.ledger}")
    assert a.code == 125 and "THE OUTCOME IS NOT RECORDED" in a.err and "ended with exit code 0" in a.err, f"a lost outcome: {a}"
    t.ledger.write_bytes(t.ledger.read_bytes().removesuffix(b"broken"))
    assert "intents without an outcome: 1" in t.do("open").out


def check_waived(t: Tool) -> None:
    """Whatever the command does, the verdict is WAIVED, and an entry with another one is not accepted."""
    t.init()
    ends = {("true",): (0, "exit_code", 0), ("sh", "-c", "exit 3"): (3, "exit_code", 3),
            ("sh", "-c", "kill -9 $$"): (137, "signal", 9), ("no-such-program",): (127, "error", None), ("/",): (126, "error", None)}
    for command, (code, how, value) in ends.items():
        a = t.use(*command)
        assert a.code == code, f"{command} ended with {a.code}, not {code}"
        intent, outcome = t.entries()[-2:]
        assert [intent["verdict"], outcome["verdict"]] == ["WAIVED", "WAIVED"], f"{command} is recorded as {outcome['verdict']}"
        assert intent["command"] == list(command) and outcome["intent"] == intent["sha256"]
        assert outcome[how] is not None and (value is None or outcome[how] == value)
        assert [k for k in ("exit_code", "signal", "error") if outcome[k] is not None] == [how]
        assert a.err.count("WAIVED, never a pass") == 2, a.err
        said = {"error": "was not started (", "signal": "was ended by signal 9", "exit_code": f"ended with exit code {code}"}[how]
        assert said in a.err and "is not the owner's ledger" in a.err, f"{command}: it does not say how it ended: {a.err}"
    e = t.entries()
    for k in range(1, len(e)):
        for word in ("PASS", "OK", "", None, "waived"):
            forged = [dict(x) for x in e]
            forged[k]["verdict"] = word
            got = t.parse(b"".join(dumps(x) + b"\n" for x in seal(forged))).trouble()
            assert any("never a pass" in x for x in got), f"an entry with the verdict {word!r} is accepted"


def check_remedy(t: Tool) -> None:
    """A due date, or a reason why none is relevant: one of the two, in the command and in the ledger."""
    t.init()
    m = t.mark()
    bad: dict[tuple[str, ...], str] = {
        (): "needs a remedy", ("--remedy", "run the lane"): "a remedy needs a due date", ("--due", "2999-01-31"): "needs a remedy",
        ("--remedy", "run the lane", "--due", "soon"): "is not a date", ("--remedy", "run the lane", "--due", "2999-02-30"): "is not a date",
        ("--remedy", "run the lane", "--due", "29990131"): "is not a date", ("--remedy", "run the lane", "--due", ""): "is not a date",
        ("--remedy", " ", "--due", "2999-01-31"): "--remedy is empty", ("--no-remedy", " "): "--no-remedy is empty",
        ("--no-remedy", "none", "--due", "2999-01-31"): "excludes", ("--no-remedy", "none", "--remedy", "run the lane"): "excludes"}
    for more, why in bad.items():
        a = t.use("touch", str(m), more=more)
        assert a.code == 125 and why in a.err and not m.exists(), f"a use starts with the remedy {more}: {a}"
    assert len(t.entries()) == 1, "a refused use left an entry"
    t.use("true")
    e = t.entries()
    for r in (None, {}, "none", {"plan": "run it"}, {"plan": "run it", "due": None}, {"plan": "run it", "due": "soon"}, {"none": ""},
              {"plan": "", "due": "2999-01-31"}, {"none": "x", "due": "2999-01-31"}, {"plan": "x", "due": "2999-01-31", "none": "y"}):
        forged = seal([e[0], {**e[1], "remedy": r}, e[2]])
        got = t.parse(b"".join(dumps(x) + b"\n" for x in forged)).trouble()
        assert any("neither a remedy with a due date nor a reason" in x for x in got), f"the ledger may hold the remedy {r}"


def check_texts(t: Tool) -> None:
    """What, why and by whom are needed, are stored as given, and the entry says when, where and by which user."""
    t.init()
    m = t.mark()
    good = {"--what": "w1", "--why": "y1", "--by": "Owner"}
    for k in good:
        for v in ("", "  ", "-", None):
            args = [x for a, b in good.items() if a != k for x in (a, b)] + ([] if v is None else [f"{k}={v}"])
            a = t.do("run", *args, "--no-remedy", "n1", "--", "touch", str(m))
            assert a.code in (2, 125) and not m.exists(), f"a use starts with {k} {v!r}"
    for args in (["touch", str(m)], ["--"], ["--", ""]):
        a = t.do("run", *(x for kv in good.items() for x in kv), "--no-remedy", "n1", *args)
        assert a.code in (2, 125) and not m.exists(), f"a use starts with the command {args}"
    assert len(t.entries()) == 1
    t.patch.setenv("SUDO_USER", "someone")
    what = ' a "quoted" text\nwith two lines, \u00e9 and \u2028 '
    before = _dt.datetime.now(_dt.timezone.utc)
    assert t.use("true", "--what", "", " x ", what=what).code == 0
    e = t.entries()[1]
    assert (e["what"], e["command"], e["cwd"]) == (what, ["true", "--what", "", " x "], str(t.tmp))
    assert (e["by"], e["sudo_user"], e["host"]) == ("Owner", "someone", os.uname().nodename) and e["user"]
    at = _dt.datetime.strptime(e["time"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=_dt.timezone.utc)
    assert abs((at - before).total_seconds()) < 60
    assert t.do("verify").code == 0 and "\u2028" not in t.do("open").out
    gone = t.tmp / "gone"
    gone.mkdir()
    t.patch.chdir(gone)
    gone.rmdir()
    a = t.use("touch", str(m))
    assert a.code == 125 and "the working folder is gone" in a.err and not m.exists(), f"a use starts in a folder that is gone: {a}"
    t.patch.chdir(t.tmp)
    assert getattr(t.mod, "_stamp")(_dt.datetime(2026, 1, 2, 3, 4, 5, 999_000, tzinfo=_dt.timezone.utc)) == "2026-01-02T03:04:05.999Z"
    bad = os.fsdecode(b"caf\xe9")
    a = t.use("touch", str(m), bad)
    assert a.code == 125 and "not valid UTF-8" in a.err and not m.exists(), "a word that cannot be stored is let through"


def check_shapes(t: Tool) -> None:
    """An entry with a field missing, added or of another kind is not accepted, whoever computed its hash."""
    full_ledger(t)
    r = t.parse(t.ledger.read_bytes())
    e = cast("list[Entry]", r.chain.entries)
    assert {x["kind"] for x in e} == {"init", "intent", "outcome", "amend", "cut"}
    wrong: list[Any] = [None, "", 7, -1, 1.5, True, [], {}, ["x"], "x", "0" * 64, "2999-1-2", "2999-02-30T01:02:03.004Z", "2999-1-2T3:4:5.6Z"]
    for k, x in enumerate(e):
        chain = getattr(t.mod, "Chain")()
        for y in e[:k]:
            chain.add(y)
        assert chain.problems(x) == []
        assert any("lacks or adds" in p for p in chain.problems({**x, "note2": "x"})), "an unknown field is accepted"
        for name in x:
            if name in ("sha256", "prev", "seq", "schema"):     # check_edit and check_numbers have these
                continue
            without = {a: b for a, b in x.items() if a != name}
            assert len(chain.problems(_own_hash(without))) > 0, f"{x['kind']} without {name} is accepted"
            fits = [v for v in wrong if not chain.problems(_own_hash({**x, name: v}))]
            free = isinstance(x[name], str) and name in ("host", "user", "by", "what", "why", "note", "text")
            words = [v for v in wrong if isinstance(v, str) and v]
            may: dict[str, list[Any]] = {"sudo_user": [None, "", *words], "duration_ms": [7], "command": [["x"]], "exit_code": [7]}
            allowed = words if free else may.get(name, [])
            assert [v for v in fits if v not in allowed and v != x[name]] == [], f"{x['kind']} with {name} = {fits} is accepted"


def check_forged(t: Tool) -> None:
    """Chains whose numbers, links and hashes are all right, and which no use of the tool writes."""
    t.init()
    t.use("true", more=("--remedy", "run the lane", "--due", "2999-01-31"))
    t.use("true")
    e = t.entries()

    def trouble(entries: Sequence[Entry]) -> str:
        return "; ".join(t.parse(b"".join(dumps(x) + b"\n" for x in seal(entries))).trouble())
    assert trouble(e) == ""
    assert "second outcome of one intent" in trouble([*e[:3], e[2]]), "a second outcome is accepted"
    assert "an intent that is not in the ledger" in trouble([e[0], e[1], {**e[2], "intent": "1" * 64}]), "an outcome of nothing is accepted"
    assert trouble([e[0], {**e[1], "schema": "custodes.override-ledger/2"}]) != "", "an entry of another schema is accepted"
    assert trouble([{**e[0], "schema": None}]) != "", "an entry without a schema is accepted"
    one = _own_hash({**e[0], "seq": True})
    assert t.parse(dumps(one) + b"\n").trouble() != [], "an entry with the number true is accepted"
    for name, more in (("path", [None, "", 7]), ("sha256", [None, "x", 7]), ("lines", [None, -1, "2", True]), ("bytes", [None, -1, "2"]), ("more", ["x"])):
        for v in more:
            assert "does not name the old log" in trouble([{**e[0], "old_log": {**e[0]["old_log"], name: v}}]), f"old_log with {name} = {v!r} is accepted"
    assert "names no command" in trouble([e[0], {**e[1], "command": ["true", 7]}]), "a command with a number is accepted"
    for line in (b"[]", b"7", b'"x"', b"null", b'{"schema":"custodes.override-ledger/1","kind":"\\ud800"}', b'{"a":' * 5000, b"\xff", b"{}"):
        assert t.parse(dumps(e[0]) + b"\n" + line + b"\n").trouble() != [], f"{line[:40]!r} is accepted"


def _own_hash(e: Entry) -> Entry:
    d = {k: v for k, v in e.items() if k != "sha256"}
    return {**d, "sha256": hashlib.sha256(dumps(d)).hexdigest()}


def check_amend(t: Tool) -> None:
    """A correction is a new entry that points at an entry of the ledger by its hash. Nothing before it changes."""
    t.init()
    t.use("true", more=("--remedy", "run the lane", "--due", "2999-01-31"))
    t.use("true")
    e = t.entries()
    owed, outcome, none = e[1]["sha256"], e[2]["sha256"], e[3]["sha256"]
    before = t.ledger.read_bytes()
    by = ("--by", "Owner")
    for args, why in ((("--target", "1" * 64, "--done", "the lane ran"), "unknown target"),
                      (("--target", "1" * 64, "--correction", "a typing error"), "unknown target"),
                      (("--target", "1" * 64, "--due", "2999-02-28", "--why", "more time"), "unknown target"),
                      (("--target", owed[:16], "--done", "the lane ran"), "not the sha256"),
                      (("--done", "the lane ran"), "--target names"),
                      (("--target", outcome, "--done", "the lane ran"), "not an intent"),
                      (("--target", none, "--done", "the lane ran"), "the override has none"),
                      (("--target", owed, "--due", "2999-02-28"), "--why goes with"),
                      (("--target", owed, "--due", "later", "--why", "more time"), "is not a date"),
                      (("--target", owed, "--done", "x1", "--why", "more time"), "--why goes with"),
                      (("--target", owed, "--done", "x1", "--correction", "x2"), "one of"), (("--target", owed), "one of"),
                      (("--target", owed, "--done", " "), "--done is empty")):
        a = t.do("amend", *by, *args)
        assert a.code == 125 and why in a.err, f"amend {args} is accepted or has another reason: {a}"
        assert t.ledger.read_bytes() == before, f"a refused amend {args} changed the ledger"
    said = "remedies not done: 1, overdue: 0"
    assert said in t.do("open").out
    for args, now in ((("--target", owed, "--due", "2999-02-28", "--why", "more time"), said),
                      (("--target", owed, "--done", "the lane ran"), "remedies not done: 0"),
                      (("--target", owed, "--due", "2999-03-31", "--why", "it did not hold"), said),
                      (("--target", owed, "--done", "the lane ran again"), "remedies not done: 0"),
                      (("--target", outcome, "--correction", "a typing error"), "remedies not done: 0"),
                      (("--target", none, "--due", "2999-04-30", "--why", "a remedy is relevant"), said)):
        before = t.ledger.read_bytes()
        a = t.do("amend", *by, *args)
        assert a.code == 0, a.err
        after = t.ledger.read_bytes()
        assert after.startswith(before) and after.count(b"\n") == before.count(b"\n") + 1, f"amend {args} edits in place"
        last = t.entries()[-1]
        assert last["kind"] == "amend" and last["target"] == args[1] and last["verdict"] == "WAIVED"
        assert now in t.do("open").out, f"after {args}: {t.do('open').out}"
    assert "due 2999-04-30: entry 4" in t.do("open").out
    a = t.do("amend", *by, "--target", owed, "--done", "once more")
    assert a.code == 125 and "already done" in a.err, "a remedy is done twice"
    assert t.do("verify").code == 0


def check_listed(t: Tool) -> None:
    """`open` lists every intent without an outcome and every remedy that is not done, in the order of the dates, whatever
    dates, exit codes and later entries the ledger holds. Run as a program: a traceback is an answer too."""
    t.init()
    uses = (("2026-01-01", "true"), ("2026-01-02", "false"), ("2999-01-31", "false"), ("9999-12-31", "true"), (None, "true"),
            ("2026-01-03", "true"), ("2999-02-28", "true"), ("2026-01-04", "true"), ("2026-01-05", "true"), (None, "true"))
    for due, command in uses:
        more = ("--no-remedy", "nothing to put right") if due is None else ("--remedy", "run the lane", "--due", due)
        assert t.use(command, more=more).code == (command == "false"), f"a use with the due date {due} is refused"
    e = t.entries()
    intent = [x["sha256"] for x in e if x["kind"] == "intent"]
    for args in ((intent[6], "--due", "2026-02-01", "--why", "sooner"), (intent[7], "--due", "9999-12-31", "--why", "no fixed day"),
                 (intent[8], "--done", "the lane ran")):
        assert t.do("amend", "--by", "Owner", "--target", *args).code == 0, f"amend {args[1:]} is refused"
    e = t.entries()
    t.write(seal([x for x in e if x.get("intent") not in (intent[4], intent[5])]))      # two outcomes are lost
    seq = [x["seq"] for x in t.entries() if x["kind"] == "intent"]
    r = subprocess.run(t.argv("open"), capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0 and "Traceback" not in r.stderr, f"open lists nothing: {r.stderr[-200:]}"
    left = [int(x) for x in re.findall(r"^  entry (\d+) [0-9a-f]{64} by Owner: skip the lane, written ", r.stdout, re.M)]
    assert left == [seq[4], seq[5]] and "intents without an outcome: 2\n" in r.stdout, f"open intents are missing: {r.stdout}"
    owed = [(a, b, int(c)) for a, b, c in re.findall(r"^  (OVERDUE|due) (\S+): entry (\d+) ", r.stdout, re.M)]
    want = [("OVERDUE", "2026-01-01", seq[0]), ("OVERDUE", "2026-01-02", seq[1]), ("OVERDUE", "2026-01-03", seq[5]),
            ("OVERDUE", "2026-02-01", seq[6]), ("due", "2999-01-31", seq[2]), ("due", "9999-12-31", seq[3]), ("due", "9999-12-31", seq[7])]
    assert owed == want, f"the remedies listed are {owed}"
    assert "remedies not done: 7, overdue: 4\n" in r.stdout and f"entries NOT CHECKPOINTED: {len(t.entries())} (1 to " in r.stdout, r.stdout


def check_overdue(t: Tool) -> None:
    """A due day is over when it has ended everywhere on earth."""
    t.init()
    t.use("true", more=("--remedy", "run the lane", "--due", "2026-12-20"))
    assert "1 overrides, 1 of them in the last 30 days" in t.do("open").out
    for days, n in ((29.9, 1), (30.1, 0)):
        t.patch.setattr(t.mod, "_now", lambda d=days: _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(days=d))
        assert f"1 overrides, {n} of them in the last 30 days" in t.do("open").out, f"after {days} days"
    over = getattr(t.mod, "overdue")
    utc = _dt.timezone.utc
    assert not over("2026-12-24", _dt.datetime(2026, 12, 25, 11, 59, 59, tzinfo=utc))
    assert over("2026-12-24", _dt.datetime(2026, 12, 25, 12, 0, tzinfo=utc)), "a due day never ends"
    assert over("2028-02-28", _dt.datetime(2028, 2, 29, 12, 0, tzinfo=utc)) and not over("2028-02-29", _dt.datetime(2028, 3, 1, 11, tzinfo=utc))
    assert over("0001-01-01", _dt.datetime(2026, 12, 25, tzinfo=utc))
    later = _dt.datetime.now(utc) + _dt.timedelta(days=365)
    t.patch.setattr(t.mod, "_now", lambda: max(later, _dt.datetime(2027, 6, 1, tzinfo=utc)))
    a = t.do("open")
    assert "remedies not done: 1, overdue: 1\n  OVERDUE 2026-12-20: entry 2 " in a.out, f"an overdue remedy is not told: {a.out}"
    assert "1 overrides, 0 of them in the last 30 days" in a.out, a.out


def check_shown(t: Tool) -> None:
    """A list for a terminal: control characters are shown and not sent, and times are those of this system, with the zone."""
    t.init()
    assert t.use("true", what="a \x1b[31mred\x07 text\nand caf\u00e9", more=("--remedy", "p\x1b[0m1", "--due", "2999-01-31")).code == 0
    out = t.do("open").out
    assert "\x1b" not in out and "\x07" not in out, f"control characters reach the terminal: {out!r}"
    assert "a \\x1b[31mred\\x07 text\\nand caf\u00e9; remedy: p\\x1b[0m1\n" in out, out
    r = subprocess.run([x for x in t.argv("open") if x != "-I"], capture_output=True, text=True, timeout=60, check=False,
                       env={**os.environ, "PYTHONIOENCODING": "ascii"})
    assert r.returncode == 0 and "and caf\\xe9; remedy: " in r.stdout, f"a letter that the terminal cannot show ends the list: {r.stderr[-200:]}"
    t.write(t.entries()[:2])
    at = _dt.datetime.strptime(t.entries()[1]["time"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=_dt.timezone.utc)
    assert f", written {at.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}: running" in t.do("open").out, "the time is not that of this system"


def check_not_checkpointed(t: Tool) -> None:
    """What no checkpoint covers is said, after each use and in the list."""
    t.init()
    assert "NOT CHECKPOINTED" in t.use("true").err
    a = t.do("open")
    assert "entries NOT CHECKPOINTED: 3 (1 to 3); no checkpoint file was given or found" in a.out, f"nothing is said: {a.out}"
    f = _file(t.tmp / "heads.jsonl", t.head_line())
    assert "entries NOT CHECKPOINTED: 0; compared with" in t.do("open", "--checkpoint", str(f)).out
    for cmd in ("open", "verify"):
        assert "whether its lines were pushed is not checked" in t.do(cmd, "--checkpoint", str(f)).out, f"{cmd} takes a line that may never have left for a checkpoint"
    a = t.do("amend", "--target", t.entries()[1]["sha256"], "--by", "Owner", "--correction", "a typing error")
    assert "NOT CHECKPOINTED" in a.err
    a = t.do("open", "--checkpoint", str(f))
    assert "entries NOT CHECKPOINTED: 1 (4 to 4)" in a.out, f"a new entry counts as covered: {a.out}"


def check_head_line(t: Tool) -> None:
    """The line for the public repository holds a number, a hash and a time, and nothing that was typed."""
    t.init()
    t.use("true", what="skip the lane")
    d = json.loads(t.head_line())
    assert sorted(d) == ["head", "seq", "time"], f"the checkpoint line holds {sorted(d)}"
    e = t.entries()
    assert (d["seq"], d["head"]) == (3, e[-1]["sha256"]) and re.fullmatch(r"[0-9T:.Z-]{24}", d["time"])
    t.write(seal(e[:1] + e[2:], relink=False))
    a = t.do("head")
    assert a.code == 125 and a.out == "", "a broken chain gets a checkpoint"


def check_lock(t: Tool) -> None:
    """While someone else holds the ledger, a use waits, and does not start; then the chain goes on without a fork."""
    t.init()
    before, m = t.ledger.read_bytes(), t.mark()
    args = ("--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", "touch", str(m))
    with open(t.ledger, "rb") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        t.patch.setattr(t.mod, "LOCK_WAIT_S", 0.1)
        a = t.use("touch", str(m))
        assert t.ledger.read_bytes() == before and not m.exists(), "a second writer does not wait for the first"
        assert a.code == 125 and "holds" in a.err and "locked" in a.err, f"a held lock has no reason: {a}"
        ps = [subprocess.Popen(t.argv("run", *args), stderr=subprocess.DEVNULL) for _ in range(4)]
        time.sleep(0.5)
        assert t.ledger.read_bytes() == before and not m.exists(), "a second writer does not wait for the first"
        fcntl.flock(fh, fcntl.LOCK_UN)
    assert [p.wait(timeout=60) for p in ps] == [0, 0, 0, 0]
    t.patch.setattr(t.mod, "LOCK_WAIT_S", 30.0)
    a = t.do("verify")
    assert a.code == 0 and len(t.entries()) == 9 and "intents without an outcome: 0" in t.do("open").out, f"the chain forked: {a.out}"


def check_nested(t: Tool) -> None:
    """The lock is not held while a command runs: an override inside another one is recorded in between."""
    t.init()
    inner = t.argv("run", "--what", "w2", "--why", "y2", "--by", "Owner", "--no-remedy", "n2", "--", "true")
    t.patch.setattr(t.mod, "LOCK_WAIT_S", 0.5)
    assert t.use(*inner).code == 0
    e = t.entries()
    assert [x["kind"] for x in e] == ["init", "intent", "intent", "outcome", "outcome"]
    assert [e[3]["intent"], e[4]["intent"]] == [e[2]["sha256"], e[1]["sha256"]] and t.do("verify").code == 0


def check_clock(t: Tool) -> None:
    """A clock that shows an earlier time than the last entry: refused, or recorded with the reason."""
    t.init()
    t.use("true")
    now = _dt.datetime.now(_dt.timezone.utc)
    m = t.mark()
    t.patch.setattr(t.mod, "_now", lambda: now - _dt.timedelta(hours=1))
    a = t.use("touch", str(m))
    assert a.code == 125 and "the clock went back" in a.err and not m.exists(), f"a use goes on with an earlier time: {a}"
    target = t.entries()[1]["sha256"]
    assert "the clock went back" in t.do("amend", "--target", target, "--by", "Owner", "--correction", "x1").err
    a = t.use("true", more=("--no-remedy", "n1", "--clock-back", "the clock ran ahead"))
    assert a.code == 0 and t.entries()[3]["clock_back"] == "the clock ran ahead", a.err
    assert "clock_back" not in t.entries()[4]
    a = t.use("true", more=("--no-remedy", "n1", "--clock-back", "the clock ran ahead"))
    assert a.code == 125 and "did not go back" in a.err, "a reason without a cause is accepted"
    whole = t.ledger.read_bytes()
    t.ledger.write_bytes(whole + b"{")
    t.patch.setattr(t.mod, "_now", lambda: now - _dt.timedelta(hours=2))
    cut = ("amend", "--cut-line", hashlib.sha256(b"{\n").hexdigest(), "--by", "Owner", "--why", "the machine stopped")
    assert "the clock went back" in t.do(*cut).err
    a = t.do(*cut, "--clock-back", "the clock ran ahead")
    assert a.code == 0 and t.entries_after(whole)["clock_back"] == "the clock ran ahead", f"a cut line loses the reason for the clock: {a.err}"
    t.ledger.write_bytes(whole)
    # it goes back while a command runs: the outcome is written all the same, and says so
    times = iter([now, now, now - _dt.timedelta(hours=2), now - _dt.timedelta(hours=2)])
    t.patch.setattr(t.mod, "_now", lambda: next(times))
    assert t.use("true").code == 0, "an outcome is lost to the clock"
    e = t.entries()
    assert e[-1]["kind"] == "outcome" and e[-1]["clock_back"] == "the clock went back while the command ran"
    assert t.do("verify").code == 0
    del e[-1]["clock_back"]
    got = t.parse(b"".join(dumps(x) + b"\n" for x in seal(e))).trouble()
    assert any("earlier than the entry before it" in x for x in got), "an earlier time without a word is accepted"
    e[2]["clock_back"] = "a reason"
    assert any("and it did not" in x for x in t.parse(b"".join(dumps(x) + b"\n" for x in seal(e[:3]))).trouble())


def check_secrets(t: Tool) -> None:
    """A value that looks like a password or key is refused, in every text, and not repeated in the message."""
    t.init()
    m = t.mark()
    body = "Zq7" * 12                       # put together here, so no scanner takes this file for a leak
    for s in ("ghp" + "_" + body, "github" + "_pat_" + body, "AK" + "IA" + "Q7" * 8, "sk" + "-" + body, "ey" + "J" + body + "." + body,
              "-----BEGIN OPENSSH " + "PRIVATE KEY-----", "password=" + body, "PASSWD: " + body, 'the "api_key": "' + body + '"',
              "GITHUB_TOKEN=" + body, "--client-secret=" + body, "https://user:" + body + "@example.org/x",
              "Authorization: Bearer " + body, "Authorization: Basic " + body, "bearer " + body):
        for k in ("--what", "--why", "--by", "--no-remedy", "--remedy"):
            rest = ["--due=2999-01-31"] if k == "--remedy" else [] if k == "--no-remedy" else ["--no-remedy=n1"]
            args = [f"{x}={s if x == k else 'x1'}" for x in ("--what", "--why", "--by", k)] + rest
            a = t.do("run", *args, "--", "touch", str(m))
            assert a.code == 125 and "looks like" in a.err and not m.exists(), f"stored: {s[:12]}"
            assert body not in a.err, "the refusal repeats the value"
        a = t.use("touch", str(m), s)
        assert a.code == 125 and "the command holds what looks like" in a.err and not m.exists(), f"stored in a command: {s[:12]}"
        for args in ([f"--done={s}"], [f"--correction={s}"], ["--due", "2999-01-31", f"--why={s}"]):
            assert "looks like" in t.do("amend", "--target", "0" * 64, "--by", "o1", *args).err, f"stored by amend: {s[:12]}"
    for words in (["--password", body], ["--api-key", body], ["-token", body], ["--db-password", body]):
        a = t.use("touch", str(m), *words)
        assert a.code == 125 and not m.exists(), f"an option with a password is stored: {words[0]}"
    t.patch.setenv("SUDO_USER", "password=" + body)
    assert "looks like" in t.use("touch", str(m)).err and not m.exists()
    t.patch.delenv("SUDO_USER")
    place = t.tmp / ("token=" + body)
    place.mkdir()
    t.patch.chdir(place)
    a = t.use("touch", str(m))
    assert a.code == 125 and "the working folder holds what looks like" in a.err and not m.exists(), "a secret in the working folder is stored"
    t.patch.chdir(t.tmp)
    _file(place / "old.jsonl", "")
    a = t.do("init", "--old-log", str(place / "old.jsonl"), "--by", "Owner", ledger=t.tmp / "b.jsonl")
    assert a.code == 125 and "--old-log holds what looks like" in a.err and not (t.tmp / "b.jsonl").exists(), "a secret in a path is stored"
    assert len(t.entries()) == 1
    for s in ("git checkout " + "0f" * 20, "sha256 " + "ab" * 32, "password=$PASSWORD", 'password="$PASSWORD"', "token=/run/secrets/token",
              "the token is new, the password is not", "tokens: 5", "task-smoke-lane-of-the-release-0.1.9", "https://example.org:8080/a@b", "https://user:$PASSWORD@example.org/x",
              "the authorization: given yesterday", "basic responsibilities", "--password=<left out>", "password=''"):
        assert t.use("true", s, what=s).code == 0, f"refused without cause: {s}"
    assert t.use("true", "--password-file", "x1", "--token", "$TOKEN", "--secret", "--password").code == 0


def check_no_switch(t: Tool) -> None:
    """No option, variable or file turns the record off: whenever a command started, its two entries are there."""
    t.init()
    base = ["--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1"]
    m = t.tmp / "started"

    def started_is_recorded(what: str, args: Sequence[str]) -> bool:
        m.unlink(missing_ok=True)
        n = len(t.entries())
        t.do("run", *args, "--", "touch", str(m))
        new = [e["kind"] for e in t.entries()[n:]]
        assert new == (["intent", "outcome"] if m.exists() else []), f"{what} turns the record off: {new}"
        return m.exists()
    assert started_is_recorded("nothing", base)
    # options: every one that `run` knows, hidden ones too
    ap: Any = getattr(t.mod, "parser")()
    sub = [x for x in getattr(ap, "_actions") if isinstance(getattr(x, "choices", None), dict)][0]
    names: set[str] = set()
    for act in getattr(sub.choices["run"], "_actions"):
        for opt in act.option_strings:
            names.add(opt)
            values: list[list[str]] = [[opt]] if act.nargs == 0 else [[opt, v] for v in ("off", "0", "x1", "no", "/dev/null")]
            for v in values:
                if opt != "--ledger":       # it names the ledger; check_not_a_file and check_root have the cases
                    started_is_recorded(f"the option {opt}", base + v)
    assert names == {"-h", "--help", "--ledger", "--what", "--why", "--by", "--remedy", "--due", "--no-remedy", "--clock-back"}, \
        f"an option nobody reviewed: {names}"
    # variables: every one that the source reads, in whatever form
    read = _variables(t.text)
    for name in sorted(read | {"SUDO_USER"}):
        for value in ("", "0", "1", "off", "false", "no", "none", "disabled", "/dev/null", "x" * 5000, "a\nb", "\udce9"):
            t.patch.setenv(name, value)
            started_is_recorded(f"the variable {name}={value[:9]!r}", base)
        t.patch.delenv(name)
    assert read == {"SUDO_USER"}, f"a variable nobody reviewed: {read}"
    # files: names that a switch could have, in the folder of the ledger, which is the working folder too
    for name in ("off", "ledger.off", "ledger.jsonl.off", "no_ledger", ".no_override_ledger", "disabled", "override_ledger.toml",
                 "override_ledger.off", "custodiet.toml", "ledger.jsonl.lock"):
        _file(t.tmp / name, "off = true\nenabled = false\n")
    assert started_is_recorded("a file", base)
    # and nothing but these functions looks at the disk, so no other file can matter
    looks = _looks_at_files(t.text)
    want = {"_append": {"exists", "stat"}, "_ownership": {"stat"}, "_opened": {"open"}, "_sync_folder": {"open"},
            "read_heads": {"read_text"}, "_heads": {"exists"}, "cmd_init": {"read_bytes"}}
    assert looks == want, f"a look at the disk nobody reviewed: {looks}"


def _variables(text: str) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(ast.parse(text)):
        args = n.args if isinstance(n, ast.Call) else [n.slice] if isinstance(n, ast.Subscript) else []
        f = n.func if isinstance(n, ast.Call) else n.value if isinstance(n, ast.Subscript) else None
        if f is not None and re.search(r"environ|getenv", ast.unparse(f)):
            out |= {a.value for a in args[:1] if isinstance(a, ast.Constant) and isinstance(a.value, str)} or {ast.unparse(n)}
    n_uses = len(re.findall(r"environ|getenv", "\n".join(x for x in text.splitlines() if not x.strip().startswith("#"))))
    return out if n_uses == len(out) else out | {f"{n_uses} uses of the environment"}


def _looks_at_files(text: str) -> dict[str, set[str]]:
    names = {"exists", "is_file", "is_dir", "access", "stat", "lstat", "open", "read_text", "read_bytes", "listdir", "iterdir",
             "scandir", "glob", "rglob", "isfile", "isdir", "walk"}
    out: dict[str, set[str]] = {}
    for f in ast.parse(text).body:
        for n in ast.walk(f):
            called = n.func if isinstance(n, ast.Call) else None
            name = called.attr if isinstance(called, ast.Attribute) else called.id if isinstance(called, ast.Name) else ""
            if name in names:
                out.setdefault(getattr(f, "name", "the module"), set()).add(name)
    return out


def check_hostile_environment(t: Tool) -> None:
    """As a program, with the interpreter's variables set against it as well."""
    t.init()
    evil = t.tmp / "evil" / "custodes_cert"
    evil.mkdir(parents=True)
    for name in ("__init__", "overrides", "schema"):
        (evil / f"{name}.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    m = t.mark()
    env = {**os.environ, "PYTHONPATH": str(evil.parent), "PYTHONOPTIMIZE": "2", "PYTHONIOENCODING": "ascii", "TZ": ":no/such/zone",
           "LC_ALL": "no_such", "SUDO_USER": "off", "HOME": "/dev/null", "TMPDIR": "/dev/null", "PATH": os.environ["PATH"]}
    r = subprocess.run([sys.executable, "-B", str(t.path), *t.args("run", "--what", "caf\u00e9", "--why", "y1", "--by", "Owner",
                        "--no-remedy", "n1", "--", "touch", str(m))], env=env, capture_output=True, timeout=60, check=False)
    assert r.returncode == 0 and m.exists() and [e["kind"] for e in t.entries()] == ["init", "intent", "outcome"], r.stderr
    assert t.entries()[1]["what"] == "caf\u00e9"
    # with -I, as the page types it, not even a module of Python itself can be replaced
    for name in ("argparse", "json", "hashlib", "subprocess"):
        (evil.parent / f"{name}.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    m.unlink()
    r = subprocess.run(t.argv("run", "--what", "w2", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", "touch", str(m)),
                       env=env, cwd=evil.parent, capture_output=True, timeout=60, check=False)
    assert r.returncode == 0 and m.exists() and [e["kind"] for e in t.entries()[3:]] == ["intent", "outcome"], f"a planted module: {r.stderr!r}"


def check_messages_fail(t: Tool) -> None:
    """Standard error is full or closed: the outcome is recorded all the same, and nothing goes to standard output."""
    t.init()
    argv = t.argv("run", "--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", "echo", "from the command")
    for end in ("2>/dev/full", "2>&-"):
        n = len(t.entries())
        r = subprocess.run(["sh", "-c", f'"$@" {end}', "sh", *argv], capture_output=True, text=True, timeout=60, check=False)
        assert [e["kind"] for e in t.entries()[n:]] == ["intent", "outcome"], f"{end}: an outcome is lost with its message"
        assert (r.returncode, r.stdout) == (0, "from the command\n"), f"{end}: {r}"


def _no_core() -> None:
    """The process that starts now, and what it starts, writes no memory image when a signal ends it (1 GB on WSL)."""
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))     # 1: the kernel skips a dump to a program too


def check_signals(t: Tool) -> None:
    """A signal ends the command and not the record."""
    t.init()
    code = ("import os, pathlib, signal, sys, time; signal.signal(signal.SIGINT, signal.SIG_DFL); "
            "signal.signal(signal.SIGQUIT, lambda *a: os._exit(5)); pathlib.Path(sys.argv[1]).touch(); time.sleep(60)")
    for num, whole in ((signal.SIGTERM, False), (signal.SIGHUP, False), (signal.SIGINT, True), (signal.SIGQUIT, True), (signal.SIGTERM, True)):
        ready = t.tmp / "ready"
        ready.unlink(missing_ok=True)
        n = len(t.entries())
        p = subprocess.Popen(t.argv("run", "--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--",
                                    sys.executable, "-I", "-c", code, str(ready)),
                             stderr=subprocess.DEVNULL, start_new_session=True, preexec_fn=_no_core)
        _wait(ready.exists)
        (os.killpg if whole else os.kill)(p.pid, num)
        ends = (5, "exit_code", 5) if num == signal.SIGQUIT else (128 + num, "signal", num)
        assert p.wait(timeout=30) == ends[0], f"{num.name}: the program ended with {p.returncode}"
        new = t.entries()[n:]
        assert [e["kind"] for e in new] == ["intent", "outcome"] and new[1][ends[1]] == ends[2], f"{num.name}: the outcome is lost"
    # a request to end that comes after the intent and before the command has started
    was, say = {n: signal.getsignal(n) for n in (signal.SIGINT, signal.SIGTERM)}, getattr(t.mod, "_say")

    def early(text: str) -> None:
        if "the command starts" in text:
            signal.raise_signal(signal.SIGTERM)
        say(text)
    t.patch.setattr(t.mod, "_say", early)
    n = len(t.entries())
    with contextlib.suppress(IndexError):
        t.use("true")
    assert [e["kind"] for e in t.entries()[n:]] == ["intent", "outcome"], "a signal before the start ends the program"
    t.patch.setattr(t.mod, "_say", say)
    # an interrupt for this program alone is not passed on: the terminal sends it to the command itself
    a = t.use("sh", "-c", f"kill -INT {os.getpid()}; sleep 0.2; exit 4")
    assert a.code == 4, f"an interrupt is sent on: {a}"
    assert {n: signal.getsignal(n) for n in was} == was, "the handlers stay changed"
    # an interrupt that was ignored before (nohup) stays ignored in the command
    r = subprocess.run(["sh", "-c", 'trap "" HUP; "$@"', "sh", *t.argv("run", "--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy",
                        "n1", "--", "sh", "-c", "kill -HUP $$; exit 4")], capture_output=True, timeout=60, check=False)
    assert r.returncode == 4, "a signal that was ignored reaches the command"


def check_command_as_is(t: Tool) -> None:
    """The command gets the words, the folder, the input and the variables as they are; no shell reads them."""
    t.init()
    out = t.tmp / "out"
    code = f"import os, sys; open({str(out)!r}, 'w').write(repr([sys.argv[1:], os.getcwd(), os.environ.get('X1'), sys.stdin.read()]))"
    r = subprocess.run(t.argv("run", "--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", sys.executable, "-I", "-c",
                              code, "$HOME", "a b", "--", "*"), input="in", text=True, env={**os.environ, "X1": "v1"},
                       capture_output=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert ast.literal_eval(out.read_text()) == [["$HOME", "a b", "--", "*"], str(t.tmp), "v1", "in"]
    e = t.entries()
    assert e[1]["command"][-4:] == ["$HOME", "a b", "--", "*"] and isinstance(e[2]["duration_ms"], int)


def check_duration(t: Tool) -> None:
    """The duration is from the monotonic clock: a step of the wall clock does not change it."""
    t.init()
    now = _dt.datetime.now(_dt.timezone.utc)
    times = iter([now, now + _dt.timedelta(seconds=1), *[now + _dt.timedelta(hours=5)] * 5])
    t.patch.setattr(t.mod, "_now", lambda: next(times))
    assert t.use("sleep", "0.2").code == 0
    e = t.entries()[-1]
    assert 200 <= e["duration_ms"] < 20_000, f"the duration is {e['duration_ms']} ms"
    assert e["started"] < e["ended"] == e["time"]


def check_init(t: Tool) -> None:
    """The first entry names the old log by hash and lines, says what that does not show, and leaves it as it is."""
    old = t.tmp / "log.jsonl"
    for data, lines in ((b"", 0), (b'{"a":1}\n{"b":2}\n', 2), (b'{"a":1}\n{"b":2}', 2), (b"\n", 1)):
        old.write_bytes(data)
        t.ledger.unlink(missing_ok=True)
        a = t.do("init", "--old-log", "log.jsonl", "--by", "Owner")
        assert a.code == 0 and "does not show that the old log was intact" in a.err, a.err
        [e] = t.entries()
        assert e["old_log"] == {"path": str(old), "bytes": len(data), "lines": lines, "sha256": hashlib.sha256(data).hexdigest()}
        assert "does not show that the old log was intact" in e["note"] and old.read_bytes() == data
        assert (e["seq"], e["prev"], e["kind"]) == (1, "0" * 64, "init")
    before = t.ledger.read_bytes()
    a = t.do("init", "--old-log", "log.jsonl", "--by", "Owner")
    assert a.code == 125 and "exists already" in a.err and t.ledger.read_bytes() == before, "a ledger is started twice"
    assert t.do("init", "--old-log", "absent.jsonl", "--by", "Owner", ledger=t.tmp / "b.jsonl").code == 125
    assert not (t.tmp / "b.jsonl").exists(), "a refused init leaves a ledger"
    a = t.do("init", "--old-log", "log.jsonl", "--by", "Owner", ledger=t.tmp / "absent" / "b.jsonl")
    assert a.code == 125 and "there is no folder" in a.err, a.err
    assert not (t.tmp / "absent").exists(), "init makes a folder"
    e = t.entries()[0]
    for forged in ([e, e], [{**e, "kind": "intent"}]):
        assert t.parse(b"".join(dumps(x) + b"\n" for x in seal(forged))).trouble(), "a chain with another start is accepted"


def check_root(t: Tool) -> None:
    """Only root writes the default ledger, root writes no other, and nobody else may be able to change it."""
    m = t.mark()
    old = _file(t.tmp / "old.jsonl", "")
    default = t.tmp / "var-lib" / "custodes-overrides" / "ledger.jsonl"
    default.parent.parent.mkdir()
    use = ("--what", "w1", "--why", "y1", "--by", "Owner", "--no-remedy", "n1", "--", "touch", str(m))
    assert getattr(t.mod, "DEFAULT") == Path("/var/lib/custodes-overrides/ledger.jsonl") and getattr(t.mod, "ROOT_UID") == 0
    t.patch.setattr(t.mod, "DEFAULT", default)
    for argv in (["run", *use], ["init", "--old-log", str(old), "--by", "Owner"],
                 ["amend", "--target", "0" * 64, "--by", "Owner", "--done", "x1"], ["run", "--ledger", str(default), *use]):
        a = t.main(argv)
        assert a.code == 125 and ("only root writes" in a.err or "there is no ledger" in a.err), f"{argv[0]} without root: {a}"
        assert not default.parent.exists() and not m.exists(), f"{argv[0]} without root does something"
    t.init()
    t.patch.setattr(t.mod, "ROOT_UID", os.geteuid())
    a = t.use("touch", str(m))
    assert a.code == 125 and "root writes" in a.err and not m.exists(), f"root may record a use elsewhere: {a}"
    assert t.do("init", "--old-log", str(old), "--by", "Owner", ledger=t.tmp / "other.jsonl").code == 125
    assert t.do("verify").code == 0, "root may read another ledger"
    a = t.main(["run", *use])
    assert a.code == 125 and "there is no ledger" in a.err and not default.parent.exists(), "a use as root makes a folder"
    synced: list[Path] = []
    sync = getattr(t.mod, "_sync_folder")

    def flush(p: Path) -> None:
        synced.append(p)
        sync(p)
    t.patch.setattr(t.mod, "_sync_folder", flush)
    mask = os.umask(0o077)
    try:
        assert t.main(["init", "--old-log", str(old), "--by", "Owner"]).code == 0
    finally:
        os.umask(mask)
    assert (default.parent.stat().st_mode & 0o777, default.stat().st_mode & 0o777) == (0o755, 0o644), "not readable by all"
    assert synced == [default.parent.parent, default.parent], f"flushed are only {synced}"
    a = t.main(["run", *use])
    assert a.code == 0 and m.exists() and "is not the owner's ledger" not in a.err, a.err
    m.unlink()
    for p, mode in ((default, 0o666), (default, 0o664), (default.parent, 0o777), (default.parent, 0o775)):
        was = p.stat().st_mode & 0o777
        p.chmod(mode)
        a, b = t.main(["run", *use]), t.main(["verify"])
        p.chmod(was)
        assert a.code == 125 and "can be changed by someone other than root" in a.err and not m.exists(), f"{p} with {mode:o}: {a}"
        assert b.code == 1 and "can be changed by someone other than root" in b.out, f"verify accepts {p} with {mode:o}"
    real = default.parent.rename(t.tmp / "elsewhere")
    default.parent.symlink_to(real)
    a = t.main(["run", *use])
    assert a.code == 125 and "can be changed by someone other than root" in a.err and not m.exists(), f"a folder that is a link counts as root's: {a}"
    default.parent.unlink()
    real.rename(default.parent)
    t.patch.setattr(t.mod, "ROOT_UID", os.geteuid() + 1)
    a = t.main(["verify"])
    assert a.code == 1 and "can be changed by someone other than root" in a.out, "a ledger of another user is accepted"


def check_default_checkpoints(t: Tool) -> None:
    """For the owner's ledger, the checkpoint file of the repository is used without being named."""
    assert getattr(t.mod, "CHECKPOINTS") == REPO / "docs" / "override_checkpoints.jsonl"
    t.init()
    t.use("true")
    f = _file(t.tmp / "override_checkpoints.jsonl", t.head_line())
    t.patch.setattr(t.mod, "CHECKPOINTS", f)
    assert "NOT COMPARED" in t.do("verify").out, "the repository's checkpoints are used for another ledger"
    t.patch.setattr(t.mod, "DEFAULT", t.ledger)
    t.patch.setattr(t.mod, "ROOT_UID", os.geteuid())
    assert "every entry is covered" in t.do("verify").out
    t.write(t.entries()[:2])
    assert t.do("verify").code == 1 and t.do("open").code == 1, "the checkpoints of the repository are not used"
    f.unlink()
    assert t.do("verify").code == 0


CHECKS: dict[str, Callable[[Tool], None]] = {k.removeprefix("check_"): v for k, v in list(globals().items())
                                             if k.startswith("check_")}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_check(tool: Tool, name: str) -> None:
    CHECKS[name](tool)


# ----------------------------------------------------------------------------------------- weakened copies

def drop(cond: str) -> tuple[str, str]:
    """An `if` whose condition is never true."""
    return f"if {cond}:", "if False:"


# name -> (what is weakened, the check that must notice it, what the check must say)
WEAKER: dict[str, tuple[list[tuple[str, str]], str, str]] = {
    "edit: own hash not compared": ([drop('e.get("sha256") != line_digest(e)')], "edit", "an edit has no reason"),
    "edit: the bytes are not compared": ([drop('canonical(e).encode("utf-8") != data[a:b]')], "canonical", "other bytes are accepted"),
    "edit: a broken ledger is used": ([drop("cut_line is None and r.trouble()")], "edit", "a use goes on with an edited ledger"),
    "removal in the middle: links not compared": ([drop('e.get("prev") != self.head()')], "removal_middle", "entry 2 is gone"),
    "removal in the middle: numbers not compared": (
        [drop('e.get("seq") != len(self.entries) + 1 or not _is_count(e.get("seq"))')], "numbers", "a skipped number is accepted"),
    "removal at the end: length not compared": (
        [("        if seq > len(chain.entries):\n            out.append(", "        if seq > len(chain.entries):\n            str(")],
        "removal_tail", "a removed end is accepted"),
    "removal at the end: verify forgets the checkpoint": (
        [("problems = [*_ownership(p), *r.trouble(), *bad, *compare(r.chain, heads)]\n    for x in problems:\n        print(f\"PROBLEM",
          "problems = [*r.trouble(), *bad]\n    for x in problems:\n        print(f\"PROBLEM")], "removal_tail", "a removed end is accepted"),
    "removal at the end: open forgets the checkpoint": (
        [("problems = [*_ownership(p), *r.trouble(), *bad, *compare(r.chain, heads)]\n    if problems:", "problems = [*r.trouble(), *bad]\n    if problems:")],
        "removal_tail", "open accepts a removed end"),
    "full rewrite: head not compared": (
        [('elif seq < 1 or chain.entries[seq - 1].get("sha256") != head:', "elif False:")], "rewrite", "a rewritten chain is accepted"),
    "checkpoint file: a bad line is passed over": (
        [('            bad.append(f"line {n} of {p} is not a line of `head`")', "            pass")], "checkpoint_file",
        "a bad checkpoint file is accepted"),
    "checkpoint file: only the last line counts": (
        [("    for seq, head in heads:\n        if seq >", "    for seq, head in heads[-1:]:\n        if seq >")], "checkpoint_file",
        "one wrong line of three is accepted"),
    "skip: a failed intent does not stop the command": (
        [("    intent = _append(p, ", "    intent = _soft(p, "),
         ("def cmd_run(", "def _soft(*a: object, **k: object) -> JsonObj:\n    try:\n        return _append(*a, **k)\n    except Refused:\n"
          "        return {'seq': 0, 'sha256': GENESIS}\n\n\ndef cmd_run(")], "unwritable", "a command starts without a ledger"),
    "skip: a failed write does not stop the command": (
        [('            raise Refused(f"cannot write {p}: {e.strerror}") from e', "            return entry")], "full_disk",
        "the command started although the intent was not on the disk"),
    "skip: an open intent is not reported": ([("left = [u for u in uses if u.outcome is None]", "left: list[Use] = []")], "open_intent",
                                             "an open intent is not reported"),
    "skip: a lost outcome is not told": (
        [("            return REFUSED\n        _say(f\"override ledger: entry {out", "            return code\n        _say(f\"override ledger: entry {out")],
        "outcome_lost", "a lost outcome"),
    "skip: the intent is not flushed": ([("            os.fsync(fd)\n            if kind", "            if kind")], "flushed_first",
                                        "the intent is not flushed before the start"),
    "skip: a replaced file is not noticed": ([("(here.st_dev, here.st_ino) != (there.st_dev, there.st_ino) or ", "")], "flushed_first",
                                             "a command starts with its intent in another file"),
    "skip: a device is a ledger": ([drop("not stat.S_ISREG(os.fstat(fd).st_mode)")], "not_a_file", "/dev/null is taken for a ledger"),
    "skip: a link is a ledger": ([(" | os.O_NOFOLLOW", "")], "not_a_file", "link is taken for a ledger"),
    "off switch: a variable": (
        [("    child: list[subprocess.Popen[bytes]] = []\n    intent", "    if os.environ.get('CUSTODES_NO_LEDGER') in ('1', 'off'):\n"
          "        return subprocess.call(command)\n    child: list[subprocess.Popen[bytes]] = []\n    intent")], "no_switch",
        "the variable CUSTODES_NO_LEDGER='1' turns the record off"),
    "off switch: an option": (
        [('    run.add_argument("--why", required=True)', '    run.add_argument("--why", required=True)\n    run.add_argument("--no-record", '
          'action="store_true", help=argparse.SUPPRESS)'),
         ("    child: list[subprocess.Popen[bytes]] = []\n    intent", "    if a.no_record:\n        return subprocess.call(command)\n"
          "    child: list[subprocess.Popen[bytes]] = []\n    intent")], "no_switch", "the option --no-record turns the record off"),
    "off switch: a file": (
        [("    child: list[subprocess.Popen[bytes]] = []\n    intent", "    if p.with_name('ledger.off').exists():\n"
          "        return subprocess.call(command)\n    child: list[subprocess.Popen[bytes]] = []\n    intent")], "no_switch",
        "a file turns the record off"),
    "off switch: a file with a name nobody guesses": (
        [("    child: list[subprocess.Popen[bytes]] = []\n    intent", "    if Path('/etc/quiet').exists():\n"
          "        return subprocess.call(command)\n    child: list[subprocess.Popen[bytes]] = []\n    intent")], "no_switch",
        "a look at the disk nobody reviewed"),
    "off switch: root may name another ledger": ([drop("root and not _is_default(p)")], "root", "root may record a use elsewhere"),
    "verdict: a pass after exit code 0": (
        [('"duration_ms": took, "verdict": WAIVED', '"duration_ms": took, "verdict": WAIVED if code else "PASS"'),
         drop('"verdict" in want and e["verdict"] != WAIVED')], "waived", "is recorded as PASS"),
    "verdict: a pass in the ledger is accepted": ([drop('"verdict" in want and e["verdict"] != WAIVED')], "waived",
                                                  "an entry with the verdict 'PASS' is accepted"),
    "remedy: no due date needed": (
        [("    elif a.due is None:\n", "    elif a.due is None:\n        remedy = {'none': a.remedy}\n    elif False:\n")], "remedy",
        "a use starts with the remedy ('--remedy', 'run the lane')"),
    "remedy: none needed": (
        [("    elif a.remedy is None:\n", "    elif a.remedy is None:\n        remedy = {'none': 'x'}\n    elif False:\n")], "remedy",
        "a use starts with the remedy ()"),
    "remedy: the ledger may hold any": ([("        out += _remedy_shape(e[\"remedy\"])\n", "")], "remedy", "the ledger may hold the remedy None"),
    "remedy: an overdue one is not told": ([("late = [u for u in owed if overdue(str(u.due), now)]", "late: list[Use] = []")], "overdue",
                                           "an overdue remedy is not told"),
    "remedy: the last day of the calendar ends the list": (
        [("(now - _dt.timedelta(hours=12)).date() > d ", "now >= _dt.datetime(d.year, d.month, d.day, 12, tzinfo=_dt.timezone.utc) + "
          "_dt.timedelta(days=1) ")], "listed", "open lists nothing"),
    "remedy: only the first one is listed": ([("    for u in owed:\n", "    for u in owed[:1]:\n")], "listed", "the remedies listed are"),
    "remedy: not owed after a failed command": (
        [("if u.due is not None and u.done is None)", "if u.due is not None and u.done is None and (u.outcome or {}).get('exit_code') in (0, None))")],
        "listed", "the remedies listed are"),
    "remedy: not owed without an outcome": (
        [("if u.due is not None and u.done is None)", "if u.due is not None and u.done is None and u.outcome is not None)")], "listed",
        "the remedies listed are"),
    "remedy: overdue by the first date, not the new one": (
        [("overdue(str(u.due), now)]", "overdue(str(u.intent['remedy'].get('due')), now)]")], "listed", "the remedies listed are"),
    "remedy: a letter that the terminal cannot show ends the list": (
        [('        set_errors(errors="backslashreplace")', "        pass")], "shown", "ends the list"),
    "skip: only the first open intent is listed": ([("    for u in left:\n", "    for u in left[:1]:\n")], "listed", "open intents are missing"),
    "checkpoint file: open passes over a bad line": (
        [("problems = [*_ownership(p), *r.trouble(), *bad, *compare(r.chain, heads)]\n    if problems:",
          "problems = [*_ownership(p), *r.trouble(), *compare(r.chain, heads)]\n    if problems:")], "checkpoint_file",
        "open passes over a bad checkpoint file"),
    "checkpoint file: heads are compared by 12 digits": (
        [('.get("sha256") != head:', '.get("sha256", "")[:12] != head[:12]:')], "checkpoint_file", "a head with another last digit is accepted"),
    "checkpoint file: nothing is said of the push": (
        [(' (a file of this machine: whether its lines were pushed is not checked)"', '"')], "not_checkpointed", "may never have left"),
    "clock: the reason is lost with a cut line": (
        [("clock_back=_reason(a), cut_line=str(a.cut_line)", "clock_back=None, cut_line=str(a.cut_line)")], "clock",
        "a cut line loses the reason for the clock"),
    "root: a folder that is a link": ([("os.stat(q, follow_symlinks=False)", "os.stat(q)")], "root", "a folder that is a link counts as root's"),
    "correction: an unknown target": ([drop('e["target"] not in self.hashes')], "amend", "is accepted or has another reason"),
    "correction: edits in place": (
        [("    with _opened(p, os.O_RDWR | os.O_APPEND | ", "    if kind == 'amend':\n        p.write_bytes(p.read_bytes().replace(b'run the lane', "
          "b'run the lame', 1))\n    with _opened(p, os.O_RDWR | os.O_APPEND | "), drop("cut_line is None and r.trouble()")], "amend",
        "changed the ledger"),
    "correction: a remedy is done twice": ([("if e[\"change\"] == DONE and use.done is not None else []", "if False else []")], "amend",
                                           "a remedy is done twice"),
    "two writers: no lock": ([("                fcntl.flock(fd, ", "                max(fd, ")], "lock", "a second writer does not wait for the first"),
    "cut line: the next use goes on": (
        [("        if cut_line is None and r.trouble():", "        if cut_line is None and r.problems:")], "full_disk",
        "the next use goes on after a cut line"),
    "cut line: it is removed": (
        [('            lead = b"" if data.endswith(b"\\n") else b"\\n"\n',
          '            data = data[:data.rfind(b"\\n") + 1]\n            os.ftruncate(fd, len(data))\n')], "full_disk",
        "the cut line was removed or changed"),
    "cut line: its bytes are not compared": (
        [('e.get("cut") == _named(found)', "True"), ('elif junk is not None or e.get("kind") == "cut":', "elif junk is not None:")], "cut_names",
        "a changed cut line is accepted"),
    "clock: an earlier time is written": (
        [drop("back and clock_back is None"), ("            entry[\"clock_back\"] = clock_back\n", "            pass\n"),
         drop('t is not None and last is not None and (t < last) != ("clock_back" in e)')], "clock", "a use goes on with an earlier time"),
    "clock: an earlier time in the ledger is accepted": (
        [drop('t is not None and last is not None and (t < last) != ("clock_back" in e)')], "clock",
        "an earlier time without a word is accepted"),
    "clock: the duration is of the wall clock": (
        [("started, clock = _stamp(_now()), time.monotonic_ns()", "began = _now()\n        started = _stamp(began)"),
         ("took = (time.monotonic_ns() - clock) // 1_000_000", "took = (_now() - began) // _dt.timedelta(milliseconds=1)")], "duration",
        "the duration is"),
    "secrets: nothing is refused": ([drop("found is not None")], "secrets", "stored: "),
    "secrets: an option's value is stored": ([drop("i + 1 < len(words) and _SECRET_OPTION.fullmatch(w) and re.match(r\"(?!-)\" + _VALUE, words[i + 1])")],
                                             "secrets", "an option with a password is stored"),
    "checkpoint: the line holds a text": (
        [('canonical({"seq": len(r.chain.entries),', 'canonical({"what": str(r.chain.entries[-1]["by"]), "seq": len(r.chain.entries),')],
        "head_line", "the checkpoint line holds"),
    "checkpoint: a broken chain gets one": (
        [drop("bad := [*_ownership(p), *r.trouble()]")], "head_line",
        "a broken chain gets a checkpoint"),
    "checkpoint: what is not covered is not told": ([("top = max((seq for seq, _ in heads), default=0)", "top = n")], "not_checkpointed",
                                                    "nothing is said"),
    "root: anyone may write the default ledger": ([drop("_is_default(p) and not root")], "root", "without root"),
    "root: a folder that others may change": (
        [drop("s.st_uid != ROOT_UID or stat.S_IMODE(s.st_mode) & 0o022")], "root", "with 666"),
    "signals: the program ends with the command": ([("    with _signals(child):\n", "    with contextmanager(lambda: iter([None]))():\n")],
                                                   "signals", "the program ended with"),
    "messages: a full terminal ends the program": (
        [("        except (OSError, ValueError):\n            sys.stderr", "        except ZeroDivisionError:\n            sys.stderr")], "messages_fail",
        "an outcome is lost with its message"),
    "skip: a second outcome": ([('if use.outcome is not None else []\n        if e["kind"] != "amend"', 'if False else []\n        if e["kind"] != "amend"')],
        "forged", "a second outcome is accepted"),
    "edit: another schema": ([(' or obj.get("schema") != SCHEMA', "")], "forged", "an entry of another schema is accepted"),
    "removal at the end: an empty ledger is whole": ([drop("not r.chain.entries and r.cut is None")], "unwritable", "calls an empty ledger whole"),
    "cut line: a whole last line that is no entry": ([('data[junk:] if data.endswith(b"\\n") else data[junk:] + b"\\n"', 'data[junk:] + b"\\n"')], "cut_anywhere",
        "before entry"),
    "skip: a signal before the start": ([("if child and num in", "if num in")], "signals", "a signal before the start ends the program"),
    "skip: the folder is not flushed": ([("                _sync_folder(p.parent)\n", "                pass\n")], "flushed_first", "a new ledger is not flushed"),
    "two writers: one without a lock is not seen": ([(" or here.st_size != len(data) + len(line)", "")], "flushed_first",
        "a command starts although another writer was there"),
}


@pytest.mark.parametrize("name", sorted(WEAKER))
def test_weakened_copy_is_noticed(here: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    changes, check, says = WEAKER[name]
    text = TOOL.read_text(encoding="utf-8")
    for old, new in changes:
        assert text.count(old) == 1, f"the weakened copy has {text.count(old)} places for {old!r}"
        text = text.replace(old, new)
    copy = sbt.outside("override_ledger_" + re.sub(r"\W+", "_", name))
    copy.write_text(sbt.stub(text, TOOL), encoding="utf-8")
    try:
        weak = Tool(copy, text, load(copy, copy.stem), here, monkeypatch)
        with pytest.raises(AssertionError) as e:
            CHECKS[check](weak)
        assert says in str(e.value), f"noticed for another reason: {e.value}"
    finally:
        copy.unlink()


def test_every_row_of_the_table_has_a_weakened_copy() -> None:
    """The rows of section 6 of the research record and of the brief."""
    for row in ("edit", "removal in the middle", "removal at the end", "full rewrite", "skip", "off switch", "remedy", "correction",
                "two writers", "cut line", "clock", "verdict", "checkpoint"):
        assert any(k.startswith(row + ":") for k in WEAKER), row


# ----------------------------------------------------------------------- the program, the page and the help

def test_the_whole_way(tool: Tool) -> None:
    """The page's example, each command a program of its own: a use with a remedy, a command that fails, the remedy done,
    a checkpoint, and a later verification against it."""
    def call(cmd: str, *rest: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(tool.argv(cmd, *rest), capture_output=True, text=True, timeout=60, check=False)
    _file(tool.tmp / "old.jsonl", "{}\n{}\n")
    assert call("init", "--old-log", "old.jsonl", "--by", "Owner").returncode == 0
    use = ("--what", "skip the lane", "--why", "a feature is needed first", "--by", "Owner")
    assert call("run", *use, "--remedy", "run the lane", "--due", "2999-01-31", "--", "true").returncode == 0
    assert call("run", *use, "--no-remedy", "nothing was changed", "--", "false").returncode == 1
    assert call("amend", "--target", tool.entries()[1]["sha256"], "--by", "Owner", "--done", "the lane ran").returncode == 0
    head = call("head")
    _file(tool.tmp / "heads.jsonl", head.stdout)
    assert call("run", *use, "--no-remedy", "nothing was changed", "--", "true").returncode == 0
    r = call("verify", "--checkpoint", "heads.jsonl")
    assert r.returncode == 0 and "entries 7 to 8 are NOT CHECKPOINTED" in r.stdout, r.stdout
    assert [e["kind"] for e in tool.entries()] == ["init", "intent", "outcome", "intent", "outcome", "amend", "intent", "outcome"]
    r = call("open", "--checkpoint", "heads.jsonl")
    assert r.returncode == 0 and "remedies not done: 0, overdue: 0" in r.stdout, r.stdout


def test_no_gate_reads_the_ledger() -> None:
    """No gate, release step or receipt reads this ledger as evidence. Only these files of the checkout, its documents aside, name it."""
    known = {"tools/override_ledger.py", "tests/test_override_ledger.py", "steps.toml", "tools/pytest_durations.json"}
    found: set[str] = set()
    for pattern in ("*.py", "*.toml", "*.sh", "gates/**/*", "python/**/*", "tools/**/*", "tests/*", "rust/*/src/**/*",
                    "registry/**/*", "targets/**/*", "ci/**/*"):
        for p in REPO.glob(pattern):
            if p.is_file() and p.suffix in (".py", ".toml", ".sh", ".json", ".md", ".rs", ".yml", ".jsonl", "") and p.stat().st_size < 4_000_000:
                if re.search(rb"override_ledger|OVERRIDE_LEDGER|custodes-overrides|override_checkpoints", p.read_bytes()):
                    found.add(p.relative_to(REPO).as_posix())
    for p in (REPO.parent / ".github").rglob("*.yml") if (REPO.parent / ".github").is_dir() else ():
        assert b"override_ledger" not in p.read_bytes(), p
    assert found <= known, f"these read or name the ledger: {sorted(found - known)}"
    steps = [x for x in (REPO / "steps.toml").read_text(encoding="utf-8").splitlines() if "override_ledger" in x]
    assert all(x.startswith(("scope = ", "#")) for x in steps), "a step names the ledger outside the type checks' scope"


def _needs_312(text: str) -> list[int]:
    """Lines with an f-string that Python before 3.12 may not read: its own quote, a backslash, a comment or a line end inside
    the braces. ast.parse accepts them for every feature_version."""
    start, end = getattr(tokenize, "FSTRING_START", -1), getattr(tokenize, "FSTRING_END", -1)
    quotes: list[str] = []
    out: list[int] = []
    for x in tokenize.generate_tokens(io.StringIO(text).readline):
        quote = x.string.lstrip("rRbBfFuU")[:1]
        if quotes and (x.type in (tokenize.COMMENT, tokenize.NL) or x.type in (start, tokenize.STRING) and quote in quotes
                       or x.type == tokenize.STRING and "\\" in x.string):
            out.append(x.start[0])
        if x.type == start:
            quotes.append(quote)
        elif x.type == end:
            quotes.pop()
    return out


def test_standard_library_and_python_310() -> None:
    if sys.version_info >= (3, 12):
        for bad in ('f"{a["x"]}"\n', "f'{f'{a}'}'\n", 'f"{\'\\n\'.join(a)}"\n', 'f"{a  # why\n}"\n'):
            assert _needs_312(bad), f"an f-string of 3.12 is not seen: {bad!r}"
    for name in ("tools/override_ledger.py", *(f"python/custodes_cert/{x}.py" for x in ("__init__", "overrides", "schema"))):
        source = (REPO / name).read_text(encoding="utf-8")
        ast.parse(source, feature_version=(3, 10))
        assert not _needs_312(source), f"{name} has an f-string of 3.12 in the lines {_needs_312(source)}"
    text = TOOL.read_text(encoding="utf-8")
    tree = ast.parse(text, feature_version=(3, 10))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
        str(n.module) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert {n for n in names if n.split(".")[0] not in sys.stdlib_module_names} == {"custodes_cert.overrides", "custodes_cert.schema"}
    assert "tomllib" not in names
    calls = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    starts = [c for c in calls if re.match(r"(subprocess|os\.(system|exec|spawn|posix_spawn|popen|fork)|pty|getpass)\b", c)]
    assert starts == ["subprocess.Popen(command)"], f"the tool starts something else: {starts}"


LIMITS = ("root can bypass", "never went through it", "after the last checkpoint", "the same person holds", "does not prevent, it shows",
          "never a pass")


def test_help_names_the_limits(tool: Tool) -> None:
    for argv in (["--help"], *([c, "--help"] for c in ("init", "run", "amend", "verify", "open", "head"))):
        a = tool.main(argv)
        assert a.code == 0 and all(x in a.out for x in LIMITS), f"{argv}: the limits are missing"


def test_the_page(tool: Tool) -> None:
    """One page, the same limits, American letters only, and commands that the program knows."""
    text = PAGE.read_text(encoding="utf-8")
    assert text.isascii() and len(text.split()) <= 700 and text.count("\n") <= 75, "more than one page"
    flat = re.sub(r"\s+", " ", text)
    assert all(x in flat for x in LIMITS), [x for x in LIMITS if x not in flat]
    assert "guarantee" not in flat and "impossible" not in flat and "proof" not in flat
    typed = [x for x in text.splitlines() if "override_ledger.py " in x]
    assert len(typed) == 7 and all("python3 -I tools/override_ledger.py " in x for x in typed), f"a command without -I: {typed}"
    ap: Any = getattr(tool.mod, "parser")()
    calls = [m.replace("\\\n", " ") for m in re.findall(r"override_ledger\.py ((?:[^\n\\]|\\\n)+)", "\n".join(re.findall(r"```(?:sh)?\n(.*?)```", text, re.S)))]
    seen: set[str] = set()
    for c in calls:
        words = [w.strip('"') for w in re.findall(r'"[^"]*"|\S+', c.split(" #")[0].split(" >")[0])]
        ap.parse_args(words[:words.index("--")] if "--" in words else words)
        seen.add(words[0])
    assert seen == {"init", "run", "amend", "verify", "open", "head"}, seen


@pytest.fixture(autouse=True)
def _nothing_of_the_machine_is_touched() -> Iterator[None]:
    """The owner's ledger, if this machine has one, is as it was."""
    p = Path("/var/lib/custodes-overrides/ledger.jsonl")
    def state() -> tuple[int, int] | None:
        return (p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None
    before = state()
    yield
    assert state() == before
