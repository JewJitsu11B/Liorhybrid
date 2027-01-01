"""The hotfix acceptance test (ruling R023; APOLLO preflight for v0.1.8.2, section 7): on top of a verified release, a
release run after a hotfix recomputes only what the hotfix touches.

  1. one line in a file that decides no verdict: 0 units and 0 path B records recomputed;
  2. one line of wrapper code in gates/g3_replay.py: the same. Wrapper code in KEY_EXEMPT needs nothing more. Wrapper
     code inside the keys needs a rule in keycompat.WRAPPER_RULES that cites a signed passing regression, and the
     records are then reported "reused (compat ...)";
  3. one line in one Lean source: exactly its unit and the units that import it. This is exact per unit, not per
     file: here every standalone file defines `main`, so each is a unit; files whose names do not clash share one.
Refused: a forged record, a record of another tree, a rule without a signed passing regression; and a standalone file
that imports a module the run does not build, since after an edit its unit would be reused for the old .olean.

Everything that decides reuse is the real code: gate() and replay(), the keys, the signed ledger, the compatibility
layer over a real git history, in a copy of the checkout. Lean is replaced: a build that, like Lake, writes the
.olean files of the libraries it is given and of what they import, and no others; one stored export under another
theorem name per unit; and kernels that accept. What a run recomputes is what it sends to the exporter and to path B.

Rules are signed with throwaway keys; no real result or key is used. No Lean, no network."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import functools
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import declledger as dl, emit, keycompat as kc, sign  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, GATES, Report, load_target  # noqa: E402
from tests.conftest import keep_g3  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402
from tests.test_key_closure import LIB, Project  # noqa: E402
from tests.test_keycompat import cited_rule, keygen  # noqa: E402
from tools.key_screen import fake_olean  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None or shutil.which("git") is None,
                                reason="no ssh-keygen or no git")
EXPORT = REPO / "gates" / "fixtures" / "declledger" / "_export" / "x.ndjson"
FILES = {"a": "import Own.A\n", "b": "import Own.B\n", "c": "import Lean.Meta\n"}  # standalone files, a unit each
UNITS = {"library", "a", "b", "c"}
PATHB = {"Own", "Own.A", "Own.B", "a", "b", "c"}
PKG = ".lake/packages/pkg"
# Digests of the keyed files are asked for about 50 times a run and took most of this file's time: the real function,
# remembered by its arguments (file name, whole text, exempt names), which are all it reads.
DIGEST = functools.cache(g3.code_digest)
# one line of replay() that decides no verdict, but is inside the keys
WRAPPER = ("gates/g3_replay.py", 'rep.note(f"{len(jobs)} units, up to', 'rep.note(f"(hotfix) {len(jobs)} units, up to')


def lean_name(m: str, host: Path) -> str:
    """A module as the tests name it: a standalone file or a certificate, which a run names by its content, is known
    by its file name."""
    for p in (host / "files").glob("*.lean"):
        if m == g3.content_module("G3File", p.read_text(encoding="utf-8")):
            return p.stem
    for p in (host / "certs").glob("*.json"):
        if m == g3.content_module("G3Cert", emit.emit(json.loads(p.read_text(encoding="utf-8")))[0]):
            return p.stem
    return m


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
        self.results = tmp / "k" / "results"                    # signs regression results
        signers = [f'dc@test namespaces="custodes.declcert/1,custodes.receipt/1" {keygen(self.key)}\n',
                   f'results@test namespaces="custodes.wrapperresult/1,custodes.receipt/1" {keygen(self.results)}\n']
        for rel, text in {"keys/allowed_signers": "".join(signers), "lean/lean-toolchain": "leanprover/lean4:v4.35.0\n",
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
        mp.setattr(g3, "code_digest", DIGEST)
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
            self.no_lean(mp, done, p.host)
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

    def no_lean(self, mp: pytest.MonkeyPatch, done: Run, project: Path) -> None:
        """Lean's part of a run: the build writes .olean files, the exporter copies the stored export, the kernels
        accept. Exports and path B checks are written down in `done`."""
        def run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
            del timeout
            out = ""
            if cmd[:2] == ["lake", "build"]:
                build(cwd, cmd[2:])
            elif "--run" in cmd:                                # ModuleNames.lean: the `def`s of a file, else `main`
                for src in (Path(a).with_suffix(".lean") for a in cmd if a.endswith(".olean")):
                    names = re.findall(r"^def (\w+)", src.read_text(encoding="utf-8"), re.M) or ["main"]
                    out += json.dumps([[n] for n in names]) + "\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")

        def export_modules(host: Path, mods: list[str], extra: Path | None, out: Path, roots: Path) -> None:
            del host, extra
            unit = "library" if "Own" in mods else lean_name(mods[0], project)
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
                        ud: Path) -> str:
            del label, host, extra, rep, ud
            assert not fresh
            done.pathb.update(lean_name(m, project) for m in mods)
            return f"B 0 0 {len(mods)} {' '.join(mods)}"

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
                         "export_binary": none,
                         "run_preflight": none, "check_pins": yes, "tool": no_tool,
                         "unit_reuse_key": receipt_key}.items():
            if name == "export_binary" and not hasattr(g3, name):
                continue                    # the gate of the earlier release compiles no exporter of its own
            mp.setattr(g3, name, fn)

    # ---- the ledger

    def unit_record(self) -> Path:
        """The record of the library unit."""
        recs = [p for p in (self.store / "units").glob("*.json")
                if json.loads(p.read_text(encoding="utf-8"))["unit"].startswith("library")]
        assert len(recs) == 1
        return recs[0]

    # ---- a rule for one hotfix of keyed wrapper code

    def wrapper_hotfix(self, kind: str = kc.RESULT_KIND, key: Path | None = None, **says: object) -> Path:
        """The hotfix of WRAPPER, with a rule for exactly its code pair. The result it cites is returned; it passes
        and is signed as it should be, unless the arguments say otherwise (cited_rule)."""
        old = self.code()
        self.hotfix(*WRAPPER)
        new_ast = self.code()[1]
        assert new_ast != old[1]                                # the edited line is inside the keys
        rule = cited_rule(self.co, key or self.results, (*old, new_ast), kind, **says)
        self.commit()
        self.mp.setattr(kc, "WRAPPER_RULES", (rule,))
        return self.co / kc.RESULTS_REL / f"{rule.result_sha256}.json"

    def records_by_file_bytes(self) -> None:
        """A verified release whose records name the checking code by file bytes under today's key schema. No real
        ledger holds one, since that spelling ended with PR 107, before this schema."""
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


def test_hotfix_of_keyed_wrapper_code_with_a_rule(world: World) -> None:
    world.verified()
    assert world.release().recomputed == NOTHING                # the records are good; only the code changes below
    before = (world.store / dl.HEAD).read_bytes()
    world.wrapper_hotfix()
    r = world.release()
    assert (r.code, r.recomputed) == (0, NOTHING), r
    assert r.notes.count("reused (compat: ") >= len(UNITS) + len(PATHB) and kc.RULE_G3_WRAPPER in r.notes
    assert (world.store / dl.HEAD).read_bytes() == before       # nothing is recorded under today's key
    world.mp.setenv(g3.RELEASE_COLD_ENV, "1")
    assert world.release().recomputed == EVERYTHING             # no rule counts in a cold release


@pytest.mark.parametrize("spelled", ["syntax trees", "file bytes"])
def test_rule_admits_exactly_its_code_pair(spelled: str, world: World) -> None:
    """Without the rule, or with a rule for another pair, the same records are not used."""
    (world.verified if spelled == "syntax trees" else world.records_by_file_bytes)()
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

LEAN = {"Own/B.lean": ({"library", "b"}, {"Own", "Own.B", "b"}),
        "Own/A.lean": ({"library", "a"}, {"Own", "Own.A", "a"}),
        "Own.lean": ({"library"}, {"Own"}), f"{PKG}/Pkg/X.lean": ({"library", "a"}, {"Own", "Own.A", "a"}),
        f"{PKG}/Pkg/Y.lean": NOTHING, "Other.lean": NOTHING, "files/a.lean": ({"a"}, {"a"})}


def lean_hotfix(world: World, rel: str) -> Run:
    world.verified()
    with open(world.project.host / rel, "a", encoding="utf-8") as fh:
        fh.write("theorem hotfix : True := trivial\n")
    return world.release()


@pytest.mark.parametrize("rel", LEAN)
def test_hotfix_of_one_lean_source(rel: str, world: World) -> None:
    r = lean_hotfix(world, rel)
    assert (r.code, r.recomputed) == (0, LEAN[rel]), r
    assert world.release().recomputed == NOTHING                # and what it recomputed is evidence for the next run


def test_a_cache_removed_by_another_unit_costs_no_record(world: World) -> None:
    """The units of a run store their records side by side, and each removes the older cache of its own. Here unit b
    stores its record exactly between a's look at the folder of b's old cache and a's reading of its label: a's record
    was lost then, and a was checked again in the next run (test_hotfix_of_one_lean_source, now and then)."""
    lg = dl.open_ledger(world.store, world.co, dl.checkpoints(world.store, world.co))
    lrun = g3.LedgerRun(lg=lg, store=world.store, keys_root=world.co, pending=[], lock=threading.Lock(),
                        fresh_keys=set())
    ud = world.tmp / "ud"
    ud.mkdir()
    for nm in dl.CACHED:
        (ud / nm).write_text(nm, encoding="utf-8")

    def store(key: str, label: str) -> dict[str, object]:
        cone = g3.UnitCone(label, {}, None, "", frozenset({"n"}), True, decls=1)
        return dict(g3.store_unit(lrun, key, label, cone, ud))

    exports = world.store / "exports"
    store("old-a", "a")
    store("old-b", "b")
    store("other", "c")
    read = Path.read_text
    beside: list[threading.Thread] = []

    def read_text(p: Path, encoding: str | None = None) -> str:
        if p == exports / "old-b" / "label.txt" and not beside:
            beside.append(threading.Thread(target=store, args=("new-b", "b")))
            beside[0].start()
            beside[0].join()
            assert not p.exists()
        return read(p, encoding=encoding)

    world.mp.setattr(Path, "read_text", read_text)
    entry = store("new-a", "a")
    assert len(beside) == 1                                     # the interleaving took place
    assert {p.name for p in exports.iterdir()} == {"new-a", "new-b", "other"}
    record = world.store / "units" / "new-a.json"
    assert entry == {"op": "unit", "key": "new-a", "file": "units/new-a.json",
                     "cert": hashlib.sha256(record.read_bytes()).hexdigest()}


def test_module_that_no_library_imports_is_refused(world: World) -> None:
    """The run would not build Other. It is refused by name, before anything is built, checked or recorded."""
    world.verified()
    (world.project.host / "files" / "c.lean").write_text("import Other\n", encoding="utf-8")
    olean, head = world.project.host / LIB / "Other.olean", world.store / dl.HEAD
    before = olean.read_bytes(), head.read_bytes()
    r = world.release()
    assert (r.code, r.recomputed) == (1, NOTHING), r
    assert r.findings.startswith(f"{g3.R_UNBUILT}: files/c.lean: Other;") and "\n" not in r.findings
    assert (olean.read_bytes(), head.read_bytes()) == before


def test_sabotage_unbuilt_import_not_refused(world: World) -> None:
    """Why it is refused: without the refusal the affected unit is reused for the .olean of the source before the
    edit. The keys are not at fault: once the module is built by hand, exactly that unit is recomputed."""
    def nothing(*a: object) -> list[str]:
        del a
        return []

    world.mp.setattr(g3, "unbuilt_imports", nothing)
    (world.project.host / "files" / "c.lean").write_text("import Other\n", encoding="utf-8")
    r = lean_hotfix(world, "Other.lean")
    assert (r.code, r.recomputed) == (0, NOTHING), r            # the test above would fail
    build(world.project.host, ["Other"])
    r = world.release()
    assert (r.code, r.recomputed) == (0, ({"c"}, {"c"})), r


UNREAD = "an import that cannot be read"
IMPORTS = {                                                     # text of files/c.lean -> what is refused in it
    "theorem t : True := trivial\n": [], "import LakeMain\n": [], "import Own\nimport Own.B\n": [],
    "import Pkg.X\n": [], "-- import Other\nimport Own.A\n": [], "/- import Other -/\nimport Own.A\n": [],
    "import Own.A\nimport Other\n": ["Other"], "import Pkg.Y\n": ["Pkg.Y"], "public import all Other\n": ["Other"],
    "/- a /- b -/ c -/ import Other\n": ["Other"], "/-/- x -/ import Other\n": ["Other"],
    "import Own.A import\n  Other\n": ["Other"], "import Other Pkg.Y\n": ["Other", "Pkg.Y"],
    "import files.a\n": ["files.a"], "import G3File0\n": ["G3File0"],                 # another standalone file
    "import Own.Alone\n": ["Own.Alone"],                       # in the library's folder, but its root imports it not
    "import Lean.Mine\n": ["Lean.Mine"], "import Init.Core\n": ["Init.Core"],          # not the toolchain's own files
    "import Absent\n": ["Absent"], "import Own.A\nimport \u00abOther\n": [UNREAD]}


def test_every_import_the_run_does_not_build_is_named(world: World) -> None:
    p = world.project
    for m in ("files/a", "Own/Alone", "Lean/Mine"):
        p.module(p.host, m, "")
    p.module(p.pkg, "Init/Core", "")                            # hides the toolchain's: first on LEAN_PATH
    c = p.host / "files" / "c.lean"
    got: dict[str, list[str]] = {}
    for text in IMPORTS:
        c.write_text(text, encoding="utf-8")
        t = load_target(p.host / "target.toml")
        got[text] = [u.removeprefix("files/c.lean: ") for u in g3.unbuilt_imports(t, t.cfg["replay"])]
    assert got == IMPORTS
    c.write_text("import Pkg.X\n", encoding="utf-8")
    t = load_target(p.host / "target.toml")
    (p.host / "Own.lean").write_text("import Own.A\nimport \u00abOwn.B\n", encoding="utf-8")    # not understood whole
    assert "files/c.lean: Pkg.X" in g3.unbuilt_imports(t, t.cfg["replay"])
    p.module(p.host, "Own", "import Own.A\nimport Own.B\n")
    p.module(p.pkg, "Own/A", "import Pkg.X\n")                 # two sources of one name: which one Lake builds is open
    assert "files/c.lean: Pkg.X" in g3.unbuilt_imports(t, t.cfg["replay"])
    assert "files/b.lean: Own.B" in g3.unbuilt_imports(t, {**t.cfg["replay"], "library": False})       # builds nothing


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
    mutate(world.mp, dl, "look_at_unit", "{decide.sha(want)} {decide.sha(now)}", "{decide.sha(want)} {decide.sha(want)}")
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
    mutate(world.mp, dl, "look_at_unit", 'rec.get("key") == key and ', "")
    r = misfiled_record(world)
    assert r.code == 0 and "library" not in r.units             # the test above would fail


# ----------------------------------------------------------------- refused: a rule without a signed passing regression

SAYS: dict[str, dict[str, object]] = {                          # signed as it should be, but it says something else
    "failing": {"passed": False}, "passed not true": {"passed": 1}, "of another pair": {"new_ast": "9" * 64},
    "of other file bytes": {"old_bytes": "9" * 64}, "of another test": {"test": "tests/test_smoke.py"}}
WHY = {"none cited": "not in the checkout", "absent": "not in the checkout", "unsigned": "signature missing",
       "signed by a stranger": "signature invalid", "signed by a key without the namespace": "signature invalid",
       "signed as something else": "signature namespace mismatch", "signed by a revoked key": "signature invalid",
       "altered": "does not hash to the citation", "altered with its citation": "signature invalid",
       "failing": "does not say that the test passed", "passed not true": "does not say that the test passed",
       "of another pair": "for another test or code pair", "of other file bytes": "for another test or code pair",
       "of another test": "for another test or code pair"}


def rule_citing(world: World, how: str) -> None:
    """The hotfix with a rule whose regression result is not good enough, for the one reason `how`."""
    key, kind = world.results, kc.RESULT_KIND
    if how == "signed by a stranger":
        key = world.tmp / "k" / "stranger"
        keygen(key)
    elif how == "signed by a key without the namespace":
        key = world.key
    elif how == "signed as something else":
        kind = "receipt"                                        # a namespace this key is allowed
    f = world.wrapper_hotfix(kind, key, **SAYS.get(how, {}))
    if how == "absent":
        f.unlink()
    elif how == "unsigned":
        sign.sig_path(f).unlink()
    elif how == "signed by a revoked key":
        shutil.copyfile(world.results.with_suffix(".pub"), world.co / "keys" / "revoked")
    elif how == "altered":
        f.write_bytes(f.read_bytes() + b" ")
    elif how == "altered with its citation":
        raw = f.read_bytes() + b" "
        g = f.with_name(hashlib.sha256(raw).hexdigest() + ".json")
        g.write_bytes(raw)
        sign.sig_path(f).rename(sign.sig_path(g))
        world.mp.setattr(kc, "WRAPPER_RULES", (replace(kc.WRAPPER_RULES[0], result_sha256=g.stem),))
    elif how == "none cited":
        world.mp.setattr(kc, "WRAPPER_RULES", (replace(kc.WRAPPER_RULES[0], result_sha256=""),))


@pytest.mark.parametrize("how", WHY)
def test_rule_without_a_signed_passing_regression_is_refused(how: str, world: World) -> None:
    world.verified()
    rule_citing(world, how)
    r = world.release()
    assert (r.code, r.recomputed) == (0, EVERYTHING), r
    said = [n for n in r.notes.splitlines() if n.startswith("key compat (")]
    assert len(said) == 1 and " refused: " in said[0] and WHY[how] in said[0], said


@pytest.mark.parametrize("how", ["unsigned", "failing", "none cited"])
def test_sabotage_result_not_checked(how: str, world: World) -> None:
    def fine(*a: object) -> None:
        del a

    world.verified()
    rule_citing(world, how)
    world.mp.setattr(kc, "result_problem", fine)
    assert world.release().recomputed == NOTHING                # the test above would fail


def test_two_rules_do_not_chain(world: World) -> None:
    """A record of code A, rules for A to B and for B to C, and today's code C: only a rule for A to C would do."""
    world.verified()
    world.wrapper_hotfix()
    first, b = kc.WRAPPER_RULES[0], world.code()
    world.hotfix(WRAPPER[0], "(hotfix) {len(jobs)} units", "(second hotfix) {len(jobs)} units")
    second = cited_rule(world.co, world.results, (*b, world.code()[1]))
    world.commit()
    world.mp.setattr(kc, "WRAPPER_RULES", (first, second))
    r = world.release()
    assert (r.code, r.recomputed) == (0, EVERYTHING), r


def test_rule_does_not_admit_an_altered_record(world: World) -> None:
    world.verified()
    f = world.unit_record()
    f.write_text(f.read_text(encoding="utf-8").replace('"decls":', '"decls":1'), encoding="utf-8")
    world.wrapper_hotfix()
    r = world.release()
    assert r.units == {"library"}, r                            # checked again; the intact records are reused
