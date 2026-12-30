"""The compile options of the digest program (gates/g3_replay.py, DIGEST_CFLAGS; hotfix 0.1.9.1).

OleanDigest was compiled without optimization and took 48 minutes for 97,936 declarations. The options change its speed.
They must change nothing else:
  1. they are the options of Lake's release builds, and they reach the compiler;
  2. they are part of the tag of the kept binary, so a binary compiled with others is not taken for this one;
  3. the program prints the bytes it printed without them, and refuses the inputs it refused (NDEBUG removes every C
     assert, so equal output on good input would not show that);
  4. an export altered after writing is refused with the digests of the optimized program.
Agreement is evidence for the inputs compared, not a proof for all inputs. Each check has a planted fault beside it.

CUSTODES_REGRESS_OUT=<folder> writes, when every other test of this file ran and passed in the same session (none left
out, none skipped), the result that a rule of
keycompat.WRAPPER_RULES can cite for the code of 381ea76a and today's. It is not signed here and counts for nothing
until the battery key has signed it (docs/KEY_CUSTODY.md)."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Literal

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, GATES, Report, Table  # noqa: E402
from custodes_cert import keycompat as kc  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402

needs_lean = pytest.mark.skipif(shutil.which("elan") is None, reason="no elan")
CALL = '"leanc"), *DIGEST_CFLAGS, str(c)'          # the call and the tag, as digest_binary spells them
TAG = "_sha256_file(DIGEST_DRIVER), *DIGEST_CFLAGS)"
NAT = ('node "n" [] (toString v)', 'node "n" [] (toString (v + 1))')      # one line of the driver, and a fault in it
X = "def big : Nat := 12345\ntheorem big_eq : big = 12345 := rfl\ntheorem other : 1 + 1 = 2 := rfl\n"


class Outcomes:
    """What became of the tests of this session, for test_write_the_result."""

    def __init__(self) -> None:
        self.passed, self.other = set[str](), set[str]()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.outcome != "passed":
            self.other.add(report.nodeid)
        elif report.when == "call":
            self.passed.add(report.nodeid)

    def unproved(self, tests: Iterable[str]) -> list[str]:
        """Those that did not run, or did not pass in every phase."""
        return sorted(t for t in tests if t not in self.passed or t in self.other)


@pytest.fixture(scope="module", autouse=True)
def outcomes(request: pytest.FixtureRequest) -> Iterator[Outcomes]:
    o = Outcomes()
    request.config.pluginmanager.register(o)
    yield o
    request.config.pluginmanager.unregister(o)


# ------------------------------------------------------------------------------------------ 1 and 2, without Lean

class Fake:
    """A toolchain that compiles nothing: every binary it makes holds the options it was given."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp, self.links = tmp, mp, list[list[str]]()
        (tmp / "lean").write_bytes(b"lean")
        mp.setattr(g3, "tool", self.tool)
        mp.setattr(g3, "run", self.run)
        self.new_run()

    def tool(self, host: Path, name: str) -> str:
        return str(self.tmp / name)

    def run(self, cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        if Path(cmd[0]).name == "leanc":
            self.links.append(cmd[1:])
            Path(cmd[-1]).write_text(" ".join(a for a in cmd[1:] if a.startswith("-") and a != "-o"), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def new_run(self) -> None:
        self.mp.setattr(g3, "_DIGEST_BIN", dict[str, Path]())

    def binary(self, cache: bool = True) -> str:
        """What the binary of a new run was compiled with."""
        self.new_run()
        return g3.digest_binary(self.tmp, self.tmp, self.tmp / "bin" if cache else None).read_text(encoding="utf-8")


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake:
    return Fake(tmp_path, monkeypatch)


def test_options_are_those_of_lakes_release_build() -> None:
    """Nothing that gives up exactness (-Ofast, -ffast-math) or binds the binary to one processor (-march=native)."""
    assert g3.DIGEST_CFLAGS == ("-O3", "-DNDEBUG")


@pytest.mark.parametrize("cache", [True, False], ids=["kept", "not kept"])
def test_options_reach_the_compiler(cache: bool, fake: Fake) -> None:
    assert fake.binary(cache) == "-O3 -DNDEBUG"
    assert len(fake.links) == 1


def test_sabotage_options_not_passed(fake: Fake) -> None:
    mutate(fake.mp, g3, "digest_binary", CALL, '"leanc"), str(c)')
    assert fake.binary() == ""                                  # what the test above would refuse


def old_binary(fake: Fake) -> Path:
    """The binary that the released version kept, under the tag it gave: lean and the driver source only."""
    sha = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (fake.tmp / "lean", g3.DIGEST_DRIVER)]
    d = fake.tmp / "bin" / hashlib.sha256("".join(sha).encode()).hexdigest()[:32]
    d.mkdir(parents=True)
    (d / "OleanDigest").write_text("slow", encoding="utf-8")
    (d / "OleanDigest.sha256").write_text(hashlib.sha256(b"slow").hexdigest() + "\n", encoding="utf-8")
    return d / "OleanDigest"


def test_the_old_binary_is_not_taken(fake: Fake) -> None:
    old = old_binary(fake)
    assert fake.binary() == "-O3 -DNDEBUG"
    assert old.read_text(encoding="utf-8") == "slow"            # and it is left as it was


def test_tag_follows_the_options(fake: Fake) -> None:
    assert fake.binary() == fake.binary() == "-O3 -DNDEBUG"
    assert len(fake.links) == 1                                 # the second run takes the kept one
    fake.mp.setattr(g3, "DIGEST_CFLAGS", ("-O2", "-DNDEBUG"))
    assert fake.binary() == "-O2 -DNDEBUG"
    assert len(list((fake.tmp / "bin").iterdir())) == 2


def test_sabotage_options_not_in_the_tag(fake: Fake) -> None:
    mutate(fake.mp, g3, "digest_binary", TAG, "_sha256_file(DIGEST_DRIVER))")
    fake.binary()
    fake.mp.setattr(g3, "DIGEST_CFLAGS", ("-O2", "-DNDEBUG"))
    assert fake.binary() == "-O3 -DNDEBUG"                      # the binary of the other options, wrongly taken


def test_tag_follows_the_toolchain(fake: Fake) -> None:
    fake.binary()
    (fake.tmp / "lean").write_bytes(b"another lean")
    fake.binary()
    assert len(fake.links) == 2 and len(list((fake.tmp / "bin").iterdir())) == 2


def test_sabotage_toolchain_not_in_the_tag(fake: Fake) -> None:
    mutate(fake.mp, g3, "digest_binary", "(_sha256_file(Path(lean_bin)), ", "(")
    fake.binary()
    (fake.tmp / "lean").write_bytes(b"another lean")
    fake.binary()
    assert len(fake.links) == 1                                 # the binary of the other toolchain, wrongly taken


def altered(fake: Fake) -> str:
    """What a run takes after the kept binary was altered on disk."""
    fake.binary()
    (kept,) = (fake.tmp / "bin").glob("*/OleanDigest")
    kept.write_text("altered", encoding="utf-8")
    return fake.binary()


def test_an_altered_kept_binary_is_not_taken(fake: Fake) -> None:
    assert altered(fake) == "-O3 -DNDEBUG"


def test_sabotage_recorded_hash_not_checked(fake: Fake) -> None:
    mutate(fake.mp, g3, "digest_binary", "rec.read_text().strip() == _sha256_file(exe)", "True")
    assert altered(fake) == "altered"


# ------------------------------------------------------------------------------------------ 3 and 4, with Lean

class Host:
    """A project with one module X, and the digest program compiled with and without the options."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.host = tmp, tmp / "host"
        self.host.mkdir()
        shutil.copyfile(REPO / "lean" / "lean-toolchain", self.host / "lean-toolchain")
        (self.host / "lakefile.toml").write_text('name = "x"\n', encoding="utf-8")
        self.lib = tmp / "lib"
        self.lib.mkdir()
        (self.host / "X.lean").write_text(X, encoding="utf-8")
        r = subprocess.run([g3.tool(self.host, "lean"), "-o", str(self.lib / "X.olean"), "X.lean"], cwd=self.host,
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stdout + r.stderr
        # the first call writes a manifest and says so
        subprocess.run(["lake", "env", "true"], cwd=self.host, capture_output=True, timeout=300, check=True)
        self.new, self.old = self.compiled(g3.DIGEST_CFLAGS), self.compiled(())

    def compiled(self, options: tuple[str, ...], driver: Path | None = None) -> Path:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(g3, "DIGEST_CFLAGS", options)
            mp.setattr(g3, "_DIGEST_BIN", dict[str, Path]())
            if driver is not None:
                mp.setattr(g3, "DIGEST_DRIVER", driver)
            return g3.digest_binary(self.host, self.tmp)

    def says(self, exe: Path, *args: str) -> tuple[int, bytes, bytes]:
        """Exit code, output and errors of the program, asked as olean_digests asks it."""
        r = subprocess.run(["lake", "env", "sh", "-c", f'LEAN_PATH="$LEAN_PATH:{self.lib}" "$0" "$@"', str(exe), *args],
                           cwd=self.host, capture_output=True, timeout=600)
        return r.returncode, r.stdout, r.stderr

    def cross_check(self, exe: Path, alter: Table | None = None) -> Report:
        """The cross-check of G3 on the export of X, altered after writing, with the digests that `exe` prints."""
        export, roots, digests = (self.tmp / n for n in ("x.ndjson", "x.roots", "x.digest"))
        g3.export_modules(self.host, ["X"], self.lib, export, roots)
        if alter is not None:
            g3.apply_tamper("x", export, alter)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(g3, "_DIGEST_BIN", {g3.tool(self.host, "lean"): exe})
            g3.olean_digests(self.host, ["X"], self.lib, digests, self.tmp)
        rep = Report("G3")
        names: list[g3.Name] = [tuple(json.loads(s)) for s in roots.read_text(encoding="utf-8").splitlines() if s]
        g3.cross_check("x", export, digests, names, rep)
        return rep


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> Host:
    return Host(tmp_path_factory.mktemp("digest"))


GOOD = [["X"], ["Init.Prelude"], ["Init.Data.List.Basic", "Init.Core"]]


@pytest.mark.lean_kernel
@needs_lean
def test_the_options_change_the_program(host: Host) -> None:
    """Else the comparisons below would compare a program with itself."""
    assert host.new.read_bytes() != host.old.read_bytes()


@pytest.mark.lean_kernel
@needs_lean
@pytest.mark.parametrize("modules", GOOD, ids=" ".join)
def test_same_bytes(modules: list[str], host: Host) -> None:
    new, old = host.says(host.new, *modules), host.says(host.old, *modules)
    assert new == old
    assert new[0] == 0 and new[1].count(b"\tR\t") >= 3


@pytest.mark.lean_kernel
@needs_lean
def test_sabotage_one_wrong_digest_is_seen(host: Host) -> None:
    """A program that hashes one kind of expression differently, as a compiler fault could, does not compare equal."""
    text = g3.DIGEST_DRIVER.read_text(encoding="utf-8")
    assert text.count(NAT[0]) == 1
    bad = host.tmp / "Bad.lean"
    bad.write_text(text.replace(*NAT), encoding="utf-8")
    exe = host.compiled(g3.DIGEST_CFLAGS, bad)
    assert host.says(exe, "X")[1] != host.says(host.old, "X")[1]
    assert any("hash of" in f for f in host.cross_check(exe).findings)      # and G3 refuses a true export for it


def broken(kind: str) -> Callable[[Host], list[str]]:
    def args(h: Host) -> list[str]:
        if kind == "not an olean":
            (h.lib / "Junk.olean").write_bytes(b"junk" * 1000)
            return ["Junk"]
        if kind == "known list":
            (h.tmp / "known").write_text("not json\n", encoding="utf-8")
            return ["--known", str(h.tmp / "known"), "X"]
        return [] if kind == "no module" else ["No.Such.Module"]
    return args


@pytest.mark.lean_kernel
@needs_lean
@pytest.mark.parametrize("kind", ["not an olean", "known list", "no module", "missing module"])
def test_bad_input_is_still_refused(kind: str, host: Host) -> None:
    """A file cut in half is not here: both programs crash on it (signal 11, nothing printed; tried by hand)."""
    args = broken(kind)(host)
    new, old = host.says(host.new, *args), host.says(host.old, *args)
    assert new == old
    assert new[0] != 0 and new[1] == b"" and new[2] != b""


@pytest.mark.lean_kernel
@needs_lean
def test_altered_export_is_refused(host: Host) -> None:
    clean = host.cross_check(host.new)
    assert clean.findings == [] and any("export agrees with .olean" in n for n in clean.notes)
    changed = host.cross_check(host.new, {"from": "12345", "to": "12346"}).findings
    assert any("export differs from .olean" in f and "hash of" in f for f in changed), changed
    dropped = host.cross_check(host.new, {"drop": "other"}).findings
    assert any("missing from export: 1 declaration(s), e.g. other" in f for f in dropped), dropped


# ----------------------------------------------------------------------- the result for a rule of keycompat.py

Phase = tuple[Literal["setup", "call", "teardown"], Literal["passed", "failed", "skipped"]]
PASS: list[Phase] = [("setup", "passed"), ("call", "passed"), ("teardown", "passed")]


@pytest.mark.parametrize("phases, unproved", [
    (PASS, []),
    ([], ["b"]),                                                # left out by -k, by --deselect or by a path
    ([("setup", "skipped"), ("teardown", "passed")], ["b"]),
    ([("setup", "failed"), ("teardown", "passed")], ["b"]),
    ([PASS[0], ("call", "failed"), PASS[2]], ["b"]),
    ([PASS[0], ("call", "skipped"), PASS[2]], ["b"]),
    ([*PASS[:2], ("teardown", "failed")], ["b"]),
], ids=["passed", "not run", "skipped", "setup failed", "failed", "skipped inside", "teardown failed"])
def test_only_a_test_that_ran_and_passed_counts(phases: list[Phase], unproved: list[str]) -> None:
    o = Outcomes()
    for name, seen in (("a", PASS), ("b", phases)):
        for when, outcome in seen:
            o.pytest_runtest_logreport(pytest.TestReport(name, (name, 0, name), {}, outcome, None, when))
    assert o.unproved(["a", "b"]) == unproved


def test_sabotage_the_result_asked_for_alone(tmp_path: Path) -> None:
    """Nothing failed, because nothing ran: no result. Until the review of pull request 186 it was written."""
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"} | {"CUSTODES_REGRESS_OUT": str(out)}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_digest_flags.py", "-k", WRITER], cwd=REPO,
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 1 and "did not run and pass" in r.stdout and "1 failed" in r.stdout, r.stdout + r.stderr
    assert not out.exists()


WRITER = "test_write_the_result"
OLD_COMMIT = "381ea76a"            # the last code before the options; it wrote the records of 25 to 27 December 2026


@pytest.mark.skipif("CUSTODES_REGRESS_OUT" not in os.environ, reason="CUSTODES_REGRESS_OUT is not set")
def test_write_the_result(outcomes: Outcomes, request: pytest.FixtureRequest) -> None:
    """Only for the pair of codes that differ in the options and in digest_binary, and only when every other test of
    this file, collected anew so that one left out is noticed, ran and passed in this session. Has to stay last."""
    module = request.node.getparent(pytest.Module)
    assert module is not None
    others = {t.nodeid for t in module.collect()} - {request.node.nodeid}
    assert len(others) > 1
    missing = outcomes.unproved(others)
    assert not missing, f"no result: {len(missing)} of {len(others)} tests did not run and pass: {missing}"
    assert request.session.testsfailed == 0
    current = [(p.name, p.read_bytes()) for p in kc.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE)]
    commit = subprocess.run(["git", "rev-parse", OLD_COMMIT], cwd=REPO, capture_output=True, text=True,
                            check=True).stdout.strip()
    names = [p.relative_to(CUSTODES).as_posix() for p in kc.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE)]
    old = [(Path(n).name, subprocess.run(["git", "show", f"{commit}:./{n}"], cwd=REPO, capture_output=True,
                                         check=True).stdout) for n in names]
    assert [n for (n, a), (_, b) in zip(old, current, strict=True) if a != b] == ["g3_replay.py"]
    texts = [dict(files)["g3_replay.py"].decode("utf-8") for files in (old, current)]
    assert kc.keyed_names_changed(texts[0], texts[1], g3.KEY_EXEMPT) == ["DIGEST_CFLAGS", "digest_binary"]
    raw = json.dumps({"schema": kc.RESULT_SCHEMA, "test": "tests/test_digest_flags.py",
                      "old_bytes": kc.bytes_code_hash(old),
                      "old_ast": kc.ast_code_hash(old, g3.code_digest, g3.KEY_EXEMPT),
                      "new_ast": g3._code_hash(), "passed": True}, sort_keys=True).encode()
    out = Path(os.environ["CUSTODES_REGRESS_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{hashlib.sha256(raw).hexdigest()}.json").write_bytes(raw)
