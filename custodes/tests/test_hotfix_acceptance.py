"""The hotfix acceptance test (ruling R023; APOLLO preflight for v0.1.8.2, section 7): on top of a verified release, a
release run after a hotfix recomputes only what the hotfix touches.

  1. one line in a file that decides no verdict: 0 units and 0 path B records recomputed;
  2. one line of wrapper code in gates/g3_replay.py: the same. Wrapper code in KEY_EXEMPT needs nothing more. Wrapper
     code inside the keys needs a rule in keycompat.WRAPPER_RULES that cites a passing regression, and the records
     are then reported "reused (compat ...)";
  3. one line in one Lean source: exactly its unit and the units that import it. This is exact per unit, not per
     file: here every standalone file defines `main`, so each is a unit; files whose names do not clash share one.
Refused: a forged record, a record of another tree, a rule without a passing regression.

Everything that decides reuse is the real code: gate() and replay(), the keys, the signed ledger, the compatibility
layer over a real git history, in a copy of the checkout. Lean is replaced: a build that, like Lake, writes the
.olean files of the libraries it is given and of what they import, and no others; one stored export under another
theorem name per unit; and kernels that accept. What a run recomputes is what it sends to the exporter and to path B.

Three parts are strict expected failures, because main does not do them yet:
  - a rule cannot admit any record main has written: the compatibility layer looks records up under the file-bytes
    spelling of their code, which ended with PR 107, and under key schema 3, which began with step K1;
  - a rule is admitted whatever regression result it cites;
  - a module that a standalone file imports and no named library does is not built by the run. After an edit, the
    file's unit is checked against, and reused for, the .olean of the source before the edit.
Each accepts only the outcome main has today (NotDone); any other one fails. No Lean, no network."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import declledger as dl, keycompat as kc, sign  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, GATES, Report  # noqa: E402
from tests.conftest import keep_g3  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402
from tests.test_key_closure import LIB, Project  # noqa: E402
from tools.key_screen import fake_olean  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None or shutil.which("git") is None,
                                reason="no ssh-keygen or no git")
EXPORT = REPO / "gates" / "fixtures" / "declledger" / "_export" / "x.ndjson"
FILES = {"a": "import Own.A\n", "b": "import Own.B\n", "c": "import Other\n"}      # standalone files, a unit each
UNITS = {"library", "a", "b", "c"}
PATHB = {"Own", "Own.A", "Own.B", "a", "b", "c"}
PKG = ".lake/packages/pkg"
RESULTS = "tests/fixtures/g3_wrapper_results"       # where a rule's regression result is looked for, <sha256>.json
# one line of replay() that decides no verdict, but is inside the keys
WRAPPER = ("gates/g3_replay.py", 'rep.note(f"{len(jobs)} units, up to', 'rep.note(f"(hotfix) {len(jobs)} units, up to')


def keygen(p: Path) -> str:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(p)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    return p.with_suffix(".pub").read_text(encoding="utf-8").strip()


def lean_name(m: str) -> str:
    """A module as the tests name it: G3File0 is the first standalone file."""
    return sorted(FILES)[int(m[6:])] if m.startswith("G3File") else m


def build(host: Path, libs: list[str]) -> None:
    """`lake build <libs>`: the .olean file of each named library and of every module it imports, from the sources as
    they are now. Lake builds the targets it is given and their imports; any other .olean stays as it is."""
    assert libs                                                 # without a name Lake builds the default targets
    seen: set[str] = set()
    todo = list(libs)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        rel = Path(*m.split("."))
        for root in (host, host / PKG):
            src = root / rel.with_suffix(".lean")
            if src.is_file():                                   # a toolchain module has no source here
                text = src.read_text(encoding="utf-8")
                imports = re.findall(r"^import (\S+)$", text, re.M)
                (root / LIB / rel.with_suffix(".olean")).write_bytes(fake_olean(imports, text))
                todo += imports


@dataclass
class Run:
    """What one G3 run did."""
    code: int
    units: set[str] = field(default_factory=set[str])           # exported and sent to the kernels
    pathb: set[str] = field(default_factory=set[str])           # modules sent to path B
    findings: str = ""
    notes: str = ""

    @property
    def recomputed(self) -> tuple[set[str], set[str]]:
        return self.units, self.pathb


NOTHING: tuple[set[str], set[str]] = (set(), set())
EVERYTHING = (UNITS, PATHB)


class NotDone(AssertionError):
    """A run did what main does today instead of what is wanted: all that an expected failure accepts."""


def owed(r: Run, wanted: tuple[set[str], set[str]], today: tuple[set[str], set[str]]) -> None:
    if (r.code, r.findings, r.recomputed) == (0, "", today):
        raise NotDone(r)
    assert (r.code, r.recomputed) == (0, wanted), r


class World:
    """A checkout (a git repository with the keyed files and a signer), an empty ledger and one fake project."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp = tmp, mp
        self.co = tmp / "custodes"
        for src in kc.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE):
            dst = self.co / src.relative_to(CUSTODES)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        (tmp / "k").mkdir()
        self.key = tmp / "k" / "battery-test"
        for rel, text in {"keys/allowed_signers": "dc@test namespaces=\"custodes.declcert/1,custodes.receipt/1\" "
                          + keygen(self.key) + "\n", "lean/lean-toolchain": "leanprover/lean4:v4.35.0\n",
                          "docs/notes.md": "notes\n", "python/custodes_cert/gui.py": "TITLE = 'custodes'\n"}.items():
            (self.co / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.co / rel).write_text(text, encoding="utf-8")
        for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", g3.RELEASE_COLD_ENV, g3.LEDGER_ENV):
            mp.delenv(name, raising=False)
        self.git("init", "-q")
        self.commit()
        self.alex = tmp / "alex"
        self.store = self.alex / "ledger"
        for name, value in (("CUSTODES_ALEXANDRIA", self.alex), (dl.PIN_ENV, tmp / "pin" / "ledger.pin"),
                            ("CUSTODES_SIGNING_KEY", self.key), (dl.OFF_ENV, "on")):
            mp.setenv(name, str(value))
        mp.setattr(g3, "GATES", self.co / "gates")
        mp.setattr(g3, "CUSTODES", self.co)
        mp.setattr(g3, "_PIN_FILE", [])
        mp.setattr(g3, "_NANODA_THREADS", [None])
        self.project = self.new_project("one")

    def git(self, *args: str) -> None:
        subprocess.run(["git", "-C", str(self.co), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def hotfix(self, rel: str, old: str, new: str) -> None:
        """One line changed in the checkout, committed."""
        text = (self.co / rel).read_text(encoding="utf-8")
        assert text.count(old) == 1, (rel, old)
        (self.co / rel).write_text(text.replace(old, new), encoding="utf-8")
        self.commit()

    def code(self) -> tuple[str, str]:
        """The checking code of the checkout in both spellings: file bytes, syntax trees."""
        paths = kc.keyed_code_paths(self.co / "gates", self.co, g3.LEDGER_CODE)
        return kc.bytes_code_hash([(p.name, p.read_bytes()) for p in paths]), g3._code_hash()

    # ---- the project

    def new_project(self, name: str) -> Project:
        (self.tmp / name).mkdir()
        p = Project(self.tmp / name, self.mp)
        (p.host / "files").mkdir()
        for f, text in FILES.items():
            (p.host / "files" / f"{f}.lean").write_text(text, encoding="utf-8")
        (p.host / "target.toml").write_text(
            'name = "t"\n[lean]\nmode = "project"\nproject = "."\nlibs = [{name = "Own", srcDir = "."}]\n'
            '[replay]\nlibrary = true\nfiles = ["files/*.lean"]\n', encoding="utf-8")
        return p

    # ---- one release run

    def release(self, project: Project | None = None) -> Run:
        p = project or self.project
        done = Run(-1)
        with self.mp.context() as mp:
            keep_g3(g3, mp)
            self.no_lean(mp, done)
            mp.setenv("CUSTODES_COLD", "")                      # a release sets it to 1: put back afterwards
            mp.setattr(sys, "argv", ["g3_replay.py", "--release", "--target", str(p.host / "target.toml")])

            def finish(rep: Report) -> int:
                done.findings, done.notes = "\n".join(rep.findings), "\n".join(rep.notes)
                return 1 if rep.findings else 0

            mp.setattr(Report, "finish", finish)
            p.fresh()
            done.code = g3.gate()
        return done

    def verified(self) -> None:
        """The release the hotfix goes on top of: everything is checked and recorded."""
        first = self.release()
        assert (first.code, first.findings, first.recomputed) == (0, "", EVERYTHING), first

    def no_lean(self, mp: pytest.MonkeyPatch, done: Run) -> None:
        """Lean's part of a run: the build writes .olean files, the exporter copies the stored export, the kernels
        accept. Exports and path B checks are written down in `done`."""
        def run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
            del timeout
            out = ""
            if cmd[:2] == ["lake", "build"]:
                build(cwd, cmd[2:])
            elif "--run" in cmd:                                # ModuleNames.lean: every file defines `main`
                out = '[["main"]]\n' * sum(a.endswith(".olean") for a in cmd)
            return subprocess.CompletedProcess(cmd, 0, out, "")

        def export_modules(host: Path, mods: list[str], extra: Path | None, out: Path, roots: Path) -> None:
            del host, extra
            unit = "library" if "Own" in mods else lean_name(mods[0])
            done.units.add(unit)
            thm = max(n for n, f in g3.declcert_facts(EXPORT).items() if f.kind == "thm")
            text = EXPORT.read_text(encoding="utf-8")
            assert text.count(f'"str":"{thm[-1]}"') == 1
            out.write_text(text.replace(f'"str":"{thm[-1]}"', f'"str":"{thm[-1]}_{unit}"'), encoding="utf-8")
            roots.write_text(json.dumps([*thm[:-1], f"{thm[-1]}_{unit}"]) + "\n", encoding="utf-8")
            Path(f"{roots}.skipped").write_text("", encoding="utf-8")

        def olean_digests(host: Path, mods: list[str], extra: Path | None, out: Path, workdir: Path) -> None:
            del host, mods, extra, workdir
            out.write_text("", encoding="utf-8")

        def check_olean(label: str, host: Path, mods: list[str], extra: Path | None, fresh: bool, rep: Report,
                        ud: Path) -> None:
            del label, host, extra, rep, ud
            assert not fresh
            done.pathb.update(lean_name(m) for m in mods)

        def timed(cmd: list[str], cwd: Path, cap: str | None = None) -> tuple[subprocess.CompletedProcess[str], float]:
            del cwd, cap
            out = "Lean default kernel accepts the solution"
            if "--from-export" not in cmd:
                n = len(g3.scan_export(Path(json.loads(Path(cmd[-1]).read_text())["export_file_path"]))["decls"])
                out = f"Checked {n} declarations with no typechecker errors"
            return subprocess.CompletedProcess(cmd, 0, out, ""), 0.0

        def none(*a: object, **k: object) -> None:
            del a, k

        def yes(*a: object) -> bool:
            del a
            return True

        def no_tool(host: Path, name: str) -> str:
            del host
            return f"/nonexistent/{name}"

        def receipt_key(export: Path, *a: object) -> str:
            del a
            return hashlib.sha256(str(export).encode()).hexdigest()

        for name, fn in {"run": run, "export_modules": export_modules, "olean_digests": olean_digests,
                         "check_olean": check_olean, "_timed": timed, "cross_check": none, "digest_binary": none,
                         "run_preflight": none, "check_pins": yes, "tool": no_tool,
                         "unit_reuse_key": receipt_key}.items():
            mp.setattr(g3, name, fn)

    # ---- the ledger

    def unit_record(self) -> Path:
        """The record of the library unit."""
        recs = [p for p in (self.store / "units").glob("*.json")
                if json.loads(p.read_text(encoding="utf-8"))["unit"].startswith("library")]
        assert len(recs) == 1
        return recs[0]

    # ---- a rule for one hotfix of keyed wrapper code

    def wrapper_hotfix(self, result: str = "passing") -> None:
        """The hotfix of WRAPPER, with a rule for exactly its code pair. `result`: the regression result it cites."""
        old_bytes, old_ast = self.code()
        self.hotfix(*WRAPPER)
        new_ast = self.code()[1]
        assert new_ast != old_ast                               # the edited line is inside the keys
        doc = {"test": "tests/test_g3_wrapper_regression.py", "old_ast": old_ast, "new_ast": new_ast,
               "passed": result != "failing"}
        if result == "of another pair":
            doc["new_ast"] = "9" * 64
        raw = json.dumps(doc, sort_keys=True).encode()
        sha = hashlib.sha256(raw).hexdigest() if result != "none" else ""
        if result not in ("none", "absent"):
            f = self.co / RESULTS / f"{sha}.json"
            f.parent.mkdir(parents=True)
            f.write_bytes(raw)
            self.commit()
        rule = kc.WrapperRule("", old_bytes, old_ast, new_ast, "tests/test_g3_wrapper_regression.py", sha, "test")
        self.mp.setattr(kc, "WRAPPER_RULES", (rule,))

    def records_by_file_bytes(self) -> None:
        """A verified release whose records name the checking code by file bytes under today's key schema: the only
        records the compatibility layer could find. No real ledger holds one, since that spelling ended with PR 107,
        before this schema; they are made here to test rules apart from the spelling."""
        spelled = self.code()[0]

        def by_bytes() -> str:
            return spelled

        with self.mp.context() as mp:
            mp.setattr(g3, "_code_hash", by_bytes)
            self.verified()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    yield World(tmp_path, monkeypatch)


def test_without_a_change_nothing_is_owed(world: World) -> None:
    """What every case below builds on; and a cold release still checks everything."""
    world.verified()
    r = world.release()
    assert (r.code, r.findings, r.recomputed) == (0, "", NOTHING), r
    world.mp.setenv(g3.RELEASE_COLD_ENV, "1")
    assert world.release().recomputed == EVERYTHING


# ------------------------------------------------------------------------------ 1: a file that decides no verdict

NO_VERDICT = [("docs/notes.md", "notes", "notes (hotfix)"),
              ("python/custodes_cert/gui.py", "'custodes'", "'custodes (hotfix)'")]


@pytest.mark.parametrize("edit", NO_VERDICT, ids=["docs", "gui"])
def test_hotfix_of_a_file_that_decides_no_verdict(edit: tuple[str, str, str], world: World) -> None:
    world.verified()
    world.hotfix(*edit)
    r = world.release()
    assert (r.code, r.recomputed) == (0, NOTHING), r
    assert r.notes.count("REUSED BY KEY") == len(UNITS)
    assert f"{len(UNITS)} unit(s), {len(PATHB)} path B module(s)" in r.notes       # counted as evidence in the release


def test_sabotage_commit_in_the_keys(world: World) -> None:
    """Undone: a key that names the commit owes everything after any hotfix."""
    for fn, old in (("unit_key", '"code": _code_hash()'), ("pathb_keys", "_code_hash(), policy_of(host)")):
        mutate(world.mp, g3, fn, old, old.replace("_code_hash()", "_code_hash() + _git_commit(CUSTODES)"))
    world.verified()
    world.hotfix(*NO_VERDICT[0])
    assert world.release().recomputed == EVERYTHING


# -------------------------------------------------------------------------------- 2: wrapper code of g3_replay.py

EXEMPT = [("gates/g3_replay.py", 'RELEASE_NOTE = "release: ', 'RELEASE_NOTE = "release (hotfix): '),
          ("gates/g3_replay.py", 'raise GateError("target has no [replay] section")',
           'raise GateError("target without a [replay] section")')]


@pytest.mark.parametrize("edit", EXEMPT, ids=["release note", "gate"])
def test_hotfix_of_wrapper_code_outside_the_keys(edit: tuple[str, str, str], world: World) -> None:
    world.verified()
    world.hotfix(*edit)
    r = world.release()
    assert (r.code, r.recomputed) == (0, NOTHING), r


def test_sabotage_nothing_exempt(world: World) -> None:
    world.mp.setattr(g3, "KEY_EXEMPT", frozenset[str]())
    world.verified()
    world.hotfix(*EXEMPT[0])
    assert world.release().recomputed == EVERYTHING


def test_keyed_wrapper_code_without_a_rule_is_recomputed(world: World) -> None:
    world.verified()
    world.hotfix(*WRAPPER)
    r = world.release()
    assert (r.code, r.recomputed) == (0, EVERYTHING), r


@pytest.mark.xfail(strict=True, raises=NotDone, reason="needs code: keycompat.find_unit and find_pathb look a "
                   "record up only under the file-bytes spelling of its code, which no record since PR 107 has")
def test_hotfix_of_keyed_wrapper_code_with_a_rule(world: World) -> None:
    world.verified()
    assert world.release().recomputed == NOTHING                # the records are good; only the code changes below
    world.wrapper_hotfix()
    r = world.release()
    owed(r, NOTHING, today=EVERYTHING)
    assert r.notes.count("reused (compat: ") >= len(UNITS) + len(PATHB) and kc.RULE_G3_WRAPPER in r.notes


def test_rule_admits_a_record_spelled_by_file_bytes(world: World) -> None:
    """The control for the expected failures: rule, git history and ledger work together; the spelling is what the
    test above lacks. Without the rule, or with a rule for another pair, the same records are not used."""
    world.records_by_file_bytes()
    world.wrapper_hotfix()
    rule = kc.WRAPPER_RULES[0]
    r = world.release()
    assert (r.code, r.recomputed) == (0, NOTHING), r
    assert r.notes.count("reused (compat: ") >= len(UNITS) + len(PATHB) and kc.RULE_G3_WRAPPER in r.notes
    for rules in ((), (kc.WrapperRule(rule.commit, rule.old_bytes, rule.old_ast, "9" * 64, rule.test,
                                      rule.result_sha256, rule.note),)):
        shutil.copytree(world.alex, world.tmp / "saved", dirs_exist_ok=True)
        pin = (world.tmp / "pin" / "ledger.pin").read_bytes()
        world.mp.setattr(kc, "WRAPPER_RULES", rules)
        assert world.release().recomputed == EVERYTHING
        shutil.rmtree(world.alex)                               # back to the records before that run
        shutil.move(world.tmp / "saved", world.alex)
        (world.tmp / "pin" / "ledger.pin").write_bytes(pin)


# ------------------------------------------------------------------------------------------- 3: one Lean source

LEAN = {"Own/B.lean": ({"library", "b"}, {"Own", "Own.B", "b"}), "Own/A.lean": ({"library", "a"}, {"Own", "Own.A", "a"}),
        "Own.lean": ({"library"}, {"Own"}), f"{PKG}/Pkg/X.lean": ({"library", "a"}, {"Own", "Own.A", "a"}),
        f"{PKG}/Pkg/Y.lean": NOTHING, "files/a.lean": ({"a"}, {"a"})}
OUTSIDE = ({"c"}, {"c"})                                        # Other.lean: only files/c.lean imports it


def lean_hotfix(world: World, rel: str, built: str = "") -> Run:
    """`built`: a module built by hand between the edit and the run."""
    world.verified()
    with open(world.project.host / rel, "a", encoding="utf-8") as fh:
        fh.write("theorem hotfix : True := trivial\n")
    if built:
        build(world.project.host, [built])
    return world.release()


@pytest.mark.parametrize("rel", LEAN)
def test_hotfix_of_one_lean_source(rel: str, world: World) -> None:
    r = lean_hotfix(world, rel)
    assert (r.code, r.recomputed) == (0, LEAN[rel]), r
    assert world.release().recomputed == NOTHING                # and what it recomputed is evidence for the next run


@pytest.mark.xfail(strict=True, raises=NotDone, reason="needs code: replay() builds the named libraries only, "
                   "and import_closure compares a source with its .olean by their import lists")
def test_hotfix_of_a_module_no_library_imports(world: World) -> None:
    """An affected unit that main reuses. Nothing is forged: a cold run would read the same old .olean."""
    olean = world.project.host / LIB / "Other.olean"
    before = olean.read_bytes()
    r = lean_hotfix(world, "Other.lean")
    if r.recomputed == NOTHING:
        assert olean.read_bytes() == before                     # why: the run did not build it
    owed(r, OUTSIDE, today=NOTHING)


def test_hotfix_of_a_module_no_library_imports_once_built(world: World) -> None:
    """The keys are not at fault above: with the .olean of the edited source, exactly its unit is recomputed."""
    r = lean_hotfix(world, "Other.lean", built="Other")
    assert (r.code, r.recomputed) == (0, OUTSIDE), r


def test_sabotage_every_olean_in_the_keys(world: World) -> None:
    """Undone one way: unaffected units are recomputed."""
    mutate(world.mp, g3, "_content_of", "clo = import_closure(host, roots)", "clo = None")
    assert lean_hotfix(world, "Own/B.lean").recomputed == EVERYTHING


def test_sabotage_imports_not_followed(world: World) -> None:
    """Undone the other way: a unit that imports the edited module is reused, which must never happen."""
    mutate(world.mp, g3, "import_closure", "stack.extend(d for d in built if d not in seen)", "pass")
    r = lean_hotfix(world, f"{PKG}/Pkg/X.lean")
    assert (r.code, r.recomputed) == (0, NOTHING)               # the test above would fail


# -------------------------------------------------------------------------------- refused: forged and foreign records

def forged_record(world: World) -> Run:
    """A record altered after it was signed for: one more declaration than was checked."""
    world.verified()
    f = world.unit_record()
    doc = json.loads(f.read_text(encoding="utf-8"))
    doc["decls"] += 1
    f.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return world.release()


def test_forged_record_is_refused(world: World) -> None:
    r = forged_record(world)
    assert r.code == 1 and dl.R_CERT in r.findings and "library" in r.units, r


def test_sabotage_record_hash_not_compared(world: World) -> None:
    mutate(world.mp, g3, "cached_unit", "if got != want:", "if False:")
    r = forged_record(world)
    assert (r.code, r.recomputed) == (0, NOTHING)               # the test above would fail


def forged_head(world: World) -> Run:
    """The whole ledger signed again by a key outside keys/allowed_signers."""
    world.verified()
    keygen(world.tmp / "k" / "intruder")
    sign.sign(world.store / dl.HEAD, world.tmp / "k" / "intruder", dl.KIND)
    return world.release()


def test_forged_head_is_refused(world: World) -> None:
    r = forged_head(world)
    assert r.code == 1 and dl.R_SIG in r.findings and "REUSED BY KEY" not in r.notes, r


def test_sabotage_head_signature_not_checked(world: World) -> None:
    mutate(world.mp, dl, "open_ledger", "if not v.ok:", "if False:")
    r = forged_head(world)
    assert (r.code, r.recomputed) == (0, NOTHING)               # the test above would fail


def other_tree(world: World) -> Run:
    """The ledger of one project, used for a project with the same module names and another Own.B."""
    world.verified()
    p = world.new_project("two")
    p.module(p.host, "Own/B", "theorem other : True := trivial\n")
    return world.release(p)


def test_record_of_another_tree_is_refused(world: World) -> None:
    r = other_tree(world)
    assert (r.code, r.recomputed) == (0, LEAN["Own/B.lean"]), r


def test_sabotage_tree_not_in_the_keys(world: World) -> None:
    def nothing(host: Path, roots: object, emitted: object = ()) -> object:
        del host, roots, emitted
        return {}

    world.mp.setattr(g3, "_content_of", nothing)
    assert other_tree(world).recomputed == NOTHING              # the test above would fail


def misfiled_record(world: World) -> Run:
    """The other tree's key, entered in the ledger over this tree's record: signed, chained and hashed correctly."""
    world.verified()
    f = world.unit_record()
    p = world.new_project("two")
    p.module(p.host, "Own/B", "theorem other : True := trivial\n")
    build(p.host, ["Own"])                                      # as the run will find it
    p.fresh()
    ukey = g3.unit_key("library", p.host, ["Own", "Own.A", "Own.B"], {})
    assert ukey != f.stem
    shutil.copytree(world.store / "exports" / f.stem, world.store / "exports" / ukey)
    dl.append(world.store, world.co, world.co, [{"op": "unit", "key": ukey, "file": f"units/{f.name}",
                                                 "cert": dl.sha256_file(f)}], world.key)
    return world.release(p)


def test_record_filed_under_another_trees_key_is_refused(world: World) -> None:
    r = misfiled_record(world)
    assert r.code == 1 and "is malformed" in r.findings and "library" in r.units, r


def test_sabotage_key_in_the_record_not_compared(world: World) -> None:
    mutate(world.mp, g3, "cached_unit", 'rec.get("key") != ukey or ', "")
    r = misfiled_record(world)
    assert r.code == 0 and "library" not in r.units             # the test above would fail


# ------------------------------------------------------------------------ refused: a rule without a passing regression

@pytest.mark.xfail(strict=True, raises=NotDone, reason="needs code: keycompat.wrapper_rule never reads the result "
                   "a rule cites")
@pytest.mark.parametrize("result", ["none", "absent", "failing", "of another pair"])
def test_rule_without_a_passing_regression_is_refused(result: str, world: World) -> None:
    world.records_by_file_bytes()                               # the records a rule can reach (the control above)
    world.wrapper_hotfix(result)
    owed(world.release(), EVERYTHING, today=NOTHING)
