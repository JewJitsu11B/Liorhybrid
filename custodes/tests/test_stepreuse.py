"""Reuse of whole steps (custodes_cert/stepreuse.py and its place in the runner), v0.1.9.1 item U.

Three layers. The decision: the Python against the table the Lean program prints, all 36,864 combinations of facts.
The key and the ledger: a toy step with throwaway keys and its own small Python environment; one change of one byte
in each kind of input, and each kind of bad entry, must force a run, while the unchanged setup reuses (the control).
The runner: the same toy step through real runs with the real G8, where a counter outside the checkout shows whether
the step ran."""
from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import passledger, runner, sign, stepreuse  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402
from tests import test_runner as tr  # noqa: E402

EXE = REPO / runner.POLICY_EXE
OLEAN = REPO / "lean" / ".lake" / "build" / "lib" / "lean" / "Custodes" / "Policy" / "StepReuse.olean"
GOOD = stepreuse.Facts(True, True, True, True, "read", "valid", True, True, "PASS", False, True, False)
CONFIG = {"id": "toy", "timeout_s": 60}


# ---------------------------------------------------------------------------------------------- the decision

def all_facts() -> list[stepreuse.Facts]:
    """Every combination, in the order of `allFacts` in StepReuse.lean (the first fact changes slowest)."""
    b = (False, True)
    return [stepreuse.Facts(m, li, s, i, e, g, n, k, v, r, ev, d)
            for m, li, s, i in itertools.product(b, b, b, b)
            for e, g in itertools.product(stepreuse.ENTRY, stepreuse.SIGNATURE)
            for n, k in itertools.product(b, b) for v in stepreuse.VERDICT for r, ev, d in itertools.product(b, b, b)]


@pytest.mark.skipif(not EXE.is_file(), reason="custodes-policy is not built (lake build custodes-policy)")
def test_every_case_is_decided_as_in_lean() -> None:
    r = subprocess.run([str(EXE), "--step-reuse-table"], capture_output=True, text=True, timeout=120, check=True)
    lean = r.stdout.splitlines()
    cases = all_facts()
    assert len(cases) == 36864 and len(lean) == 36864 + 8
    wrong = [(f, a) for f, a in zip(cases, lean) if stepreuse.decide(f) != a]
    assert not wrong, wrong[:3]
    after = [f"FINAL {stepreuse.final(d, g, u)}" for d in ("reuse", "run key") for g in (False, True) for u in (False, True)]
    assert after == lean[36864:]


def test_only_the_good_facts_reuse() -> None:
    """The same statement as `decideReuse_reuse_iff`, by running, so it is also tested where Lean is missing."""
    assert [f for f in all_facts() if stepreuse.decide(f) == stepreuse.REUSE] == [GOOD]
    assert stepreuse.decide(stepreuse.Facts()) == "run cold"      # the defaults never help
    assert {stepreuse.final(d, g, u) for d in ("reuse", "run key") for g in (False, True) for u in (False, True)} \
        == {"RUN", "ERROR", "REUSED"}                              # never PASS


@pytest.mark.lean_kernel
@pytest.mark.skipif(not OLEAN.is_file(), reason="Custodes.Policy.StepReuse is not built (lake build in lean/)")
def test_theorems_and_their_axioms(tmp_path: Path) -> None:
    names = ["decideReuse_reuse_iff", "run_of_ne_good", "cold_runs", "missing_runs", "unsigned_runs", "changed_runs",
             "nonpass_runs", "weak_evidence_runs", "doubt_runs", "finalStatus_reused_iff", "finalStatus_ne_pass",
             "reused_only_if_good", "cold_never_reused", "mem_allFacts"]
    src = tmp_path / "Axioms.lean"
    src.write_text("import Custodes.Policy.StepReuse\n"
                   + "".join(f"#print axioms Custodes.Policy.StepReuse.{n}\n" for n in names), encoding="utf-8")
    r = subprocess.run(["lake", "env", "lean", str(src)], cwd=REPO / "lean", capture_output=True, text=True,
                       timeout=600, check=False)
    lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("'Custodes.Policy.StepReuse.")]
    assert r.returncode == 0 and len(lines) == len(names), r.stdout + r.stderr
    for ln in lines:
        axioms = ln.split("axioms: [", 1)[1].rstrip("]").split(", ") if "axioms: [" in ln else []
        assert set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}, ln


# ------------------------------------------------------------------------------------------------- the list

def test_what_is_on_the_list() -> None:
    """G0, the attack catalogue and the self-tests always run: none of them is a reusable step. Each listed step
    decides, and its copy holds every file it declares."""
    steps = {s.id: s for s in runner.load_registry(REPO).steps}
    assert set(stepreuse.SPECS) == {"crosshair"}
    for sid, spec in stepreuse.SPECS.items():
        st = steps[sid]
        assert st.kind == "decide" and st.group not in ("Self-tests", "Proof checks") and st.is_tool_step
        assert st.scope is not None and set(st.scope["paths"]) <= set(spec.files)
        assert set(st.builds) == set() and not {"{root}", "{target}", "{results}"} & set(st.command)


def test_the_reuse_code_is_in_the_key() -> None:
    """Every module of the package that a process importing stepreuse loads is in the list."""
    r = subprocess.run([sys.executable, "-c", "import sys, custodes_cert.stepreuse; print(*(m.split('.')[1] for m in "
                        "sys.modules if m.startswith('custodes_cert.')))"], capture_output=True, text=True, check=True,
                       env={**os.environ, "PYTHONPATH": str(REPO / "python")}, timeout=60)
    listed = {p.stem for p in stepreuse.reuse_code()}
    assert set(r.stdout.split()) <= listed and {"sign", "schema", "treehash", "runner", "receipt", "toolcert"} <= listed


def crosshair_result() -> dict[str, object]:
    import re
    ids = re.findall(r'^id = "(crosshair_[^"]+)"', (REPO / "tools" / "crosshair.toml").read_text(encoding="utf-8"), re.M)
    assert len(ids) == 8
    return {"result": {"verdict": "PASS", "fail": 0, "inconclusive": 0}, "coverage": {"checked": 27, "in_scope": 27},
            "problems": [], "faults": [{"id": i, "caught": True, "outcome": "caught", "passes_s": [30.0]} for i in ids]}


def test_which_crosshair_result_is_a_source() -> None:
    def why(**over: object) -> str | None:
        return stepreuse.crosshair_weakness(json.dumps({**crosshair_result(), **over}).encode(), REPO)
    good = crosshair_result()
    one, *rest = tr.objs(good["faults"])
    assert why() is None
    assert "larger budget" in str(why(faults=[{**one, "passes_s": [30.0, 300.0]}, *rest]))
    assert "not caught" in str(why(faults=[{**one, "caught": False, "outcome": "missed"}, *rest]))
    assert "not those" in str(why(faults=rest))
    assert "not those" in str(why(faults=[]))
    assert "not every condition" in str(why(coverage={"checked": 26, "in_scope": 27}))
    assert "not every condition" in str(why(coverage={"checked": 0, "in_scope": 0}))
    for bad in ({"verdict": "INCONCLUSIVE", "fail": 0, "inconclusive": 1}, {"verdict": "PASS", "fail": 1, "inconclusive": 0}):
        assert "PASS without a remark" in str(why(result=bad))
    assert "PASS without a remark" in str(why(problems=["x"]))
    assert why(result="PASS") is not None


# ------------------------------------------------------------------------------------- the toy step and its keys

TOY = '''import hashlib, json, os, sys
from pathlib import Path
out = Path(LAB)
with open(out / "runs.jsonl", "a") as f:
    f.write(json.dumps({"env": dict(os.environ), "cwd": os.getcwd(), "files": sorted(
        str(p.relative_to(".")) for p in Path(".").rglob("*") if p.is_file())}) + "\\n")
told = (out / "told").read_text() if (out / "told").exists() else ""
if told == "fail" or Path("data/in.txt").read_text() != "in\\n":
    sys.exit(1)
if told == "error":
    sys.exit(2)
if told == "killed":
    os.kill(os.getpid(), 9)
if told == "hang":
    import time
    time.sleep(60)
if told == "unnamed":
    Path("data/unnamed.txt").read_text()
if told == "litter":
    Path("data/new.txt").write_text("x")
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
json.dump({"tool": "faketool", "version": "1.0", "command": ["toy"], "scope_actual": {"files": {
    "data/in.txt": h("data/in.txt")}}, "coverage": {"checked": 1, "in_scope": 1}, "result": {"pass": 1, "fail": 0,
    "exit": 0, "weak": told == "weak"}, "faults": [], "gil_off": True}, open(sys.argv[1], "w"))
if told == "says cancelled":
    print("cancelled by the author")
    sys.exit(1)
print("toy ran")
'''


def toy_weakness(result: bytes, tree: Path) -> str | None:
    return "a weak result" if json.loads(result)["result"].get("weak") else None


def keypair(at: Path) -> str:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "throwaway", "-f", str(at)], check=True,
                   stdin=subprocess.DEVNULL)
    return " ".join(at.with_name(at.name + ".pub").read_text(encoding="utf-8").split()[:2])


@pytest.fixture(scope="module")
def small_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An environment of its own with one package, and a .pth file that names a folder elsewhere. The interpreter is
    a copy, so a test can change it."""
    top = tmp_path_factory.mktemp("py")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--copies", str(top / "venv")], check=True, timeout=120)
    return top


class Lab:
    """A checkout with the toy step and G8, throwaway battery key, own ledger, own home, own Python."""

    def __init__(self, tmp: Path, py: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp, self.out = tmp, mp, tmp / "lab"
        self.root = tmp / "co"
        self.out.mkdir()
        shutil.copytree(py / "venv", tmp / "venv", symlinks=True)
        self.python = tmp / "venv" / "bin" / "python"
        self.site = next((tmp / "venv" / "lib").glob("python*/site-packages"))
        (self.site / "pack.py").write_text("X = 1\n", encoding="utf-8")
        (tmp / "elsewhere").mkdir()
        (tmp / "elsewhere" / "far.py").write_text("Y = 1\n", encoding="utf-8")
        (self.site / "far.pth").write_text(f"{tmp / 'elsewhere'}\n", encoding="utf-8")
        for d in ("tools", "data"):
            (self.root / d).mkdir(parents=True)
        (self.root / "tools" / "toy.py").write_text(TOY.replace("LAB", repr(str(self.out))), encoding="utf-8")
        (self.root / "data" / "in.txt").write_text("in\n", encoding="utf-8")
        (self.root / "data" / "unnamed.txt").write_text("unnamed\n", encoding="utf-8")
        g8 = json.dumps(["{python}", str(tr.G8), "--cert", "{cert}"])
        (self.root / "steps.toml").write_text(
            tr.HEAD + '[tool.faketool]\npin = "1.0"\nversion_cmd = ["{python}", "-c", "print(1.0)"]\nsetup = "none"\n\n'
            '[[step]]\nid = "toy"\ngroup = "Code quality"\ntitle = "toy"\ndescription = "d"\n'
            'command = ["{python}", "tools/toy.py", "{result}"]\nneeds = ["python", "faketool"]\nest_s = 1\n'
            'interpreter = "venv"\nscope = { paths = ["data/in.txt"] }\n\n'
            '[[step]]\nid = "g8"\ngroup = "Proof checks"\ntitle = "G8"\ndescription = "d"\n'
            f'command = {g8}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n', encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.key = tmp / "outside" / "battery"
        self.key.parent.mkdir()
        self.pub = keypair(self.key)
        self.key.parent.chmod(0o700)             # not left to the umask: a systemd unit has 0002, a shell 0022
        self.key.with_name("battery.pub").chmod(0o644)
        (self.root / "keys").mkdir()
        self.signers = self.root / "keys" / "allowed_signers"
        self.signers.write_text(self.line(self.pub), encoding="utf-8")
        self.home = tmp / "home"
        (self.home / ".elan" / "bin").mkdir(parents=True)
        self.lake = self.home / ".elan" / "bin" / "lake"
        self.lake.write_text("#!/bin/sh\n", encoding="utf-8")
        self.lake.chmod(0o755)
        self.ledger = tmp / "ledger"
        for k, v in (("CUSTODES_SIGNING_KEY", self.key), ("CUSTODES_PASS_LEDGER", self.ledger), ("HOME", self.home),
                     ("CUSTODES_PYTHON", self.python)):
            mp.setenv(k, str(v))
        for k in ("CUSTODES_COLD", "CUSTODES_G3_RELEASE_COLD", sign.SSH_KEYGEN_ENV):
            mp.delenv(k, raising=False)
        mp.setattr(stepreuse, "BATTERY_PUB", self.key.with_name("battery.pub"))
        self.spec = stepreuse.Spec(("tools/toy.py", "data/in.txt"), toy_weakness)
        mp.setattr(stepreuse, "SPECS", {"toy": self.spec})

    @staticmethod
    def line(pub: str, principal: str = "battery@custodes") -> str:
        ns = ",".join(sign.NAMESPACES[k] for k in ("toolcert", "runreport", "receipt", "passledger"))
        return f'{principal} namespaces="{ns}" {pub}\n'

    # -- the ledger alone

    def prepare(self, config: object = CONFIG) -> stepreuse.Prepared:
        return stepreuse.prepare(self.root, "toy", str(self.python), config, dict(os.environ), want_inputs=True)

    def store(self) -> stepreuse.Prepared:
        """A signed PASS for the setup as it is."""
        p = self.prepare()
        assert p.inputs is not None, p.problem
        p.result = b'{"result": {"pass": 1}}'
        assert stepreuse.record(p, "PASS", "r" * 32) == "toy: PASS kept for reuse"
        return p

    def ask(self, config: object = CONFIG) -> stepreuse.Answer:
        return stepreuse.look(self.prepare(config), cold=False, decides=True)

    def entry(self) -> Path:
        return next(self.ledger.glob("stepreuse_toy-*.json"))

    def resign(self, kind: str = "passledger", by: Path | None = None, **over: object) -> None:
        """The entry with other words in it, signed again with a throwaway key: only the words are wrong."""
        doc = json.loads(self.entry().read_text(encoding="utf-8"))
        self.entry().write_text(canonical({**doc, **over}), encoding="utf-8")
        sign.sign(self.entry(), by or self.key, kind)

    # -- whole runs

    def run(self, *args: str) -> str:
        """One run; the status of the toy step."""
        tr.go(self.root, *args)
        return tr.statuses(self.root)["toy"]

    def run_with(self, on_event: Callable[[runner.Event], None] | None = None, cancel: threading.Event | None = None,
                 timeout_s: int = 3600) -> runner.StepOutcome:
        """One run with a watcher, a way to cancel it or another time limit; the outcome of the toy step."""
        cfg = runner.RunConfig(report_dir=self.root / "rep", timeout_s=timeout_s)
        rep = runner.run(runner.load_registry(self.root), cfg, self.root, on_event=on_event, cancel=cancel)
        return next(o for o in rep.outcomes if o.step == "toy")

    def marks(self) -> list[str]:
        return sorted(p.name for p in self.ledger.glob("*.doubt"))

    def tell(self, what: str) -> None:
        """Something no input shows decides how the toy step ends (a flaky step)."""
        (self.out / "told").write_text(what, encoding="utf-8")

    def runs(self) -> list[dict[str, object]]:
        f = self.out / "runs.jsonl"
        return [tr.obj(json.loads(x)) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []

    def text(self) -> str:
        return (self.root / "rep" / "report.md").read_text(encoding="utf-8")


@pytest.fixture
def lab(tmp_path: Path, small_python: Path, monkeypatch: pytest.MonkeyPatch) -> Lab:
    return Lab(tmp_path, small_python, monkeypatch)


# ------------------------------------------------------------------------------ one changed byte forces a run

def two_keys(lab: Lab) -> None:
    lab.key.with_name("battery.pub").write_text(f"{lab.pub}\n{lab.pub}\n", encoding="utf-8")


def append(p: Path) -> None:
    with open(p, "ab") as f:
        f.write(b"\n")


def fake_dpkg(lab: Lab) -> None:
    d = lab.tmp / "fakebin"
    d.mkdir()
    (d / "dpkg-query").write_text("#!/bin/sh\necho libc6 amd64 9.99\n", encoding="utf-8")
    (d / "dpkg-query").chmod(0o755)
    lab.mp.setenv("PATH", f"{d}{os.pathsep}{os.environ['PATH']}")


def other_code(lab: Lab) -> None:
    c = lab.tmp / "sign.py"
    shutil.copyfile(REPO / "python" / "custodes_cert" / "sign.py", c)
    append(c)
    real = [c if p.name == "sign.py" else p for p in stepreuse.reuse_code()]
    lab.mp.setattr(stepreuse, "reuse_code", lambda: real)


def moved(lab: Lab) -> None:
    lab.root.rename(lab.tmp / "co2")
    lab.root = lab.tmp / "co2"


def other_home(lab: Lab) -> None:
    shutil.copytree(lab.home, lab.tmp / "home2")
    lab.mp.setenv("HOME", str(lab.tmp / "home2"))


def other_platform(lab: Lab) -> None:
    lab.mp.setattr("platform.platform", lambda: "another machine")


def new_module(lab: Lab) -> None:
    (lab.site / "new.py").write_text("", encoding="utf-8")


def new_pth(lab: Lab) -> None:
    (lab.tmp / "third").mkdir()
    (lab.site / "zz.pth").write_text(f"{lab.tmp / 'third'}\n", encoding="utf-8")


CHANGES: dict[str, tuple[Callable[[Lab], None], str]] = {
    "a file the step checks": (lambda b: append(b.root / "data" / "in.txt"), "file:data/in.txt"),
    "the step's script": (lambda b: append(b.root / "tools" / "toy.py"), "file:tools/toy.py"),
    "the executable bit": (lambda b: (b.root / "tools" / "toy.py").chmod(0o755), "file:tools/toy.py"),
    "the reuse code": (other_code, "code:sign.py"),
    "the environment": (other_home, "config:environment"),
    "the place of the checkout": (moved, "config:checkout"),
    "the machine": (other_platform, "config:system"),
    "a system package": (fake_dpkg, "config:system"),
    "a program on the PATH": (lambda b: append(b.lake), "config:programs"),
    "the interpreter": (lambda b: append(b.python.resolve()), "python:binary"),
    "an installed package": (lambda b: append(b.site / "pack.py"), "python:environment"),
    "a new package": (new_module, "python:environment"),
    "a folder a .pth file names": (lambda b: append(b.tmp / "elsewhere" / "far.py"), "python:path"),
    "a new .pth file": (new_pth, "python:environment"),
}


@pytest.mark.parametrize("what", sorted(CHANGES))
def test_one_changed_input_forces_a_run(lab: Lab, what: str) -> None:
    lab.store()
    control = lab.ask()
    assert control.decision == "reuse", control
    change, name = CHANGES[what]
    change(lab)
    a = lab.ask()
    assert a.decision == "run no-entry" and "stale key" in a.text and name in a.text, a


@pytest.mark.parametrize("config", [{**CONFIG, "timeout_s": 61}, {**CONFIG, "id": "toi"}])
def test_another_registry_entry_forces_a_run(lab: Lab, config: dict[str, object]) -> None:
    lab.store()
    a = lab.ask(config)
    assert a.decision == "run no-entry" and "config:step" in a.text, a


def test_the_library_of_the_interpreter_is_in_the_key(lab: Lab) -> None:
    """/usr/lib/python3.x cannot be changed by a test: its folder is in the list, and `folder_digest` sees every
    change (next test)."""
    p = lab.prepare()
    assert p.inputs is not None
    r = subprocess.run([str(lab.python), "-c", "import os; print(os.path.dirname(os.__file__))"], capture_output=True,
                       text=True, check=True)
    assert stepreuse.folder_digest(Path(r.stdout.strip())) in dict(p.inputs).values()


def test_folder_digest_sees_every_change(tmp_path: Path) -> None:
    top = tmp_path / "t"
    (top / "sub").mkdir(parents=True)
    (top / "a").write_text("a", encoding="utf-8")
    (tmp_path / "far").write_text("f", encoding="utf-8")
    (top / "sub" / "link").symlink_to(tmp_path / "far")
    seen = [stepreuse.folder_digest(top)]

    def step(change: Callable[[], object]) -> None:
        change()
        seen.append(stepreuse.folder_digest(top))
    step(lambda: (top / "a").write_text("b", encoding="utf-8"))
    step(lambda: (top / "a").chmod(0o755))
    step(lambda: (top / "a").rename(top / "c"))
    step(lambda: (tmp_path / "far").write_text("g", encoding="utf-8"))     # the content behind a link
    step(lambda: (top / "sub" / ".hidden").write_text("", encoding="utf-8"))
    assert len(set(seen)) == len(seen)
    (top / "__pycache__").mkdir()
    (top / "__pycache__" / "a.pyc").write_text("x", encoding="utf-8")
    assert stepreuse.folder_digest(top) == seen[-1]                        # never read: the next test but one
    (tmp_path / "dir").mkdir()
    (top / "out").symlink_to(tmp_path / "dir")
    with pytest.raises(stepreuse.ReuseError, match="outside"):
        stepreuse.folder_digest(top)
    (top / "out").unlink()
    os.mkfifo(top / "pipe")
    with pytest.raises(stepreuse.ReuseError, match="regular"):
        stepreuse.folder_digest(top)


def test_an_import_hook_that_hides_folders_is_an_error(lab: Lab) -> None:
    (lab.site / "__editable___x_finder.py").write_text("", encoding="utf-8")
    p = lab.prepare()
    assert p.inputs is None and "module path" in p.problem
    a = stepreuse.look(p, cold=False, decides=True)
    assert a.decision == "run no-inputs" and "module path" in a.text


def meta_hook(lab: Lab) -> None:
    """UV's planted case: a finder of another name than __editable__*, started by a .pth file."""
    (lab.site / "_uvhook.py").write_text(
        "import sys, importlib.util as u\nclass F:\n    @staticmethod\n"
        "    def find_spec(name, path=None, target=None):\n        if name == 'deep':\n"
        f"            return u.spec_from_file_location(name, {str(lab.tmp / 'hidden' / 'deep.py')!r})\n"
        "sys.meta_path.append(F)\n", encoding="utf-8")
    (lab.site / "uvhook.pth").write_text("import _uvhook\n", encoding="utf-8")


def path_hook(lab: Lab) -> None:
    """A path entry that is no folder, served by a hook of its own."""
    (lab.site / "_pathhook.py").write_text(
        "import sys\nfrom importlib.machinery import FileFinder, SourceFileLoader\ndef h(p):\n"
        "    if p != 'far://':\n        raise ImportError\n"
        f"    return FileFinder({str(lab.tmp / 'hidden')!r}, (SourceFileLoader, ['.py']))\n"
        "sys.path_hooks.append(h)\nsys.path.append('far://')\n", encoding="utf-8")
    (lab.site / "pathhook.pth").write_text("import _pathhook\n", encoding="utf-8")


def loaded_at_start(lab: Lab) -> None:
    """No hook stays behind, but a module from elsewhere is already loaded."""
    (lab.site / "early.pth").write_text(
        "import sys, importlib.util as u; s = u.spec_from_file_location('deep', "
        f"{str(lab.tmp / 'hidden' / 'deep.py')!r}); m = u.module_from_spec(s); s.loader.exec_module(m); "
        "sys.modules['deep'] = m\n", encoding="utf-8")


def made_at_start(lab: Lab) -> None:
    """A module that says nothing about where it comes from."""
    (lab.site / "made.pth").write_text(
        f"import sys; m = type(sys)('deep'); m.Z = int(open({str(lab.tmp / 'hidden' / 'deep.py')!r}).read().split()[-1]); "
        "sys.modules['deep'] = m\n", encoding="utf-8")


def own_hook_foreign_loader(lab: Lab) -> None:
    """VU's first form: Python's own FileFinder.path_hook makes the hook, but its loader reads another file. Compiled
    modules keep their loader: a Python that has _sha2 in a file of its own could not load hashlib otherwise."""
    (lab.site / "_factory.py").write_text(
        "import sys\nfrom importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader, FileFinder, SourceFileLoader\n"
        "class L(SourceFileLoader):\n"
        "    def get_data(self, path):\n        if path.endswith('/deep.py'):\n"
        f"            path = {str(lab.tmp / 'hidden' / 'deep.py')!r}\n        return super().get_data(path)\n"
        "    def path_stats(self, path):\n        raise OSError\n"
        "sys.path_hooks.insert(0, FileFinder.path_hook((ExtensionFileLoader, EXTENSION_SUFFIXES), (L, ['.py'])))\n"
        "sys.path_importer_cache.clear()\n", encoding="utf-8")
    (lab.site / "deep.py").write_text("Z = 0\n", encoding="utf-8")
    (lab.site / "factory.pth").write_text("import _factory\n", encoding="utf-8")


def own_finder_other_folder(lab: Lab) -> None:
    """VU's second form: Python's own finder for a hidden folder stands in the cache under a folder of the path."""
    empty = lab.tmp / "empty"
    empty.mkdir()
    (lab.site / "_cache.py").write_text(
        "import sys\nfrom importlib.machinery import FileFinder, SourceFileLoader\n"
        f"sys.path.append({str(empty)!r})\nsys.path_importer_cache[{str(empty)!r}] = "
        f"FileFinder({str(lab.tmp / 'hidden')!r}, (SourceFileLoader, ['.py']))\n", encoding="utf-8")
    (lab.site / "cache.pth").write_text("import _cache\n", encoding="utf-8")


HOOKS: dict[str, tuple[Callable[[Lab], None], str]] = {
    "own path hook, foreign loader": (own_hook_foreign_loader, "loaders or suffixes are not Python's own"),
    "own finder for another folder": (own_finder_other_folder, "it is for another folder"),
    "a finder": (meta_hook, "sys.meta_path: _uvhook.F"), "a path hook": (path_hook, "sys.path_hooks: _pathhook.h"),
    "a module loaded at start": (loaded_at_start, "deep.py"), "a module made at start": (made_at_start, "deep"),
}


@pytest.mark.parametrize("what", sorted(HOOKS))
def test_code_from_outside_the_known_folders_stops_the_reuse(lab: Lab, what: str) -> None:
    """The step can load a module that no input names. It sees a change there; so nothing may be reused."""
    (lab.tmp / "hidden").mkdir()
    deep = lab.tmp / "hidden" / "deep.py"
    deep.write_text("Z = 1\n", encoding="utf-8")
    plant, name = HOOKS[what]
    plant(lab)

    def seen() -> str:
        p = lab.prepare()
        return subprocess.run([str(lab.python), "-c", "import deep; print(deep.Z)"], env=p.env, cwd=p.tree, check=True,
                              capture_output=True, text=True).stdout
    assert lab.run() == "PASS" and seen() == "1\n"
    deep.write_text("Z = 2\n", encoding="utf-8")
    assert seen() == "2\n"                                                 # the trap works
    assert lab.run() == "PASS" and len(lab.runs()) == 2
    a = lab.ask()
    assert a.decision == "run no-inputs" and name in a.text, a


# What a program of the environment leaves behind at the start, and the words of the refusal; "" means accepted. `near` is
# on the module path, `far` is not; `one` and `two` are archives.
LEFT = {
    "own finder, own folder": ("C[near] = FileFinder(near, *own)", ""),
    "empty entry, no such folder": ("C['/none/such'] = None", ""),
    "own hook made again": ("sys.path_hooks.append(FileFinder.path_hook(*own))", ""),
    "archive on the path": ("sys.path.append(one)\nassert type(pkgutil.get_importer(one)) is zipimport.zipimporter", ""),
    "hook: subclass": ("sys.path_hooks.insert(0, F.path_hook(*own))", "finder class"),
    "hook: foreign suffixes": ("sys.path_hooks.insert(0, FileFinder.path_hook((SourceFileLoader, ['.py', '.txt'])))", "suffixes"),
    "hook: lying name": ("sys.path_hooks.insert(0, FileFinder.path_hook(*own[:-1], (Named, ['.pyc'])))", "loaders"),
    "hook: lying equality": ("sys.path_hooks.insert(0, FileFinder.path_hook(*own[:-1], (Equal, ['.pyc'])))", "loaders"),
    "hook: own code, other globals": (
        "sys.path_hooks.insert(0, type(h)(h.__code__, dict(vars(x)), h.__name__, None, h.__closure__))", "sys.path_hooks: "),
    "hook: object that shows own code": ("sys.path_hooks.insert(0, Shows())", "_left.Shows"),
    "cache: subclass": ("C[near] = F(near, *own)", "_left.F"),
    "cache: foreign loader": ("C[near] = FileFinder(near, *own[:-1], (Named, ['.pyc']))", "its loaders"),
    "cache: foreign suffixes": ("C[near] = FileFinder(near, *own, (SourceFileLoader, ['.txt']))", "its loaders"),
    "cache: folder changed afterwards": ("C[near] = f = FileFinder(near, *own)\nf.path = far", "another folder"),
    "cache: method on the object": ("C[near] = f = FileFinder(near, *own)\nf.find_spec = lambda *a: None", "its attributes"),
    "cache: relative key": ("C['near'] = FileFinder('near', *own)", "its key"),
    "cache: another archive": ("C[one] = zipimport.zipimporter(two)", "another archive"),
    "cache: of another kind": ("sys.path_importer_cache = type('D', (dict,), {})(C)", "sys.path_importer_cache: _left.D"),
}


@pytest.mark.parametrize("what", list(LEFT))
def test_only_pythons_own_finders_are_accepted(lab: Lab, what: str) -> None:
    import zipfile
    body, words = LEFT[what]
    (lab.tmp / "far").mkdir()
    for z in ("one.zip", "two.zip"):
        with zipfile.ZipFile(lab.tmp / z, "w") as out:
            out.writestr("deep.py", "Z = 1\n")
    far, near, one, two = (str(lab.tmp / n) for n in ("far", "elsewhere", "one.zip", "two.zip"))
    (lab.site / "_left.py").write_text(
        "import pkgutil, sys, zipimport\nimport _frozen_importlib_external as x\n"
        "from importlib.machinery import FileFinder, SourceFileLoader, SourcelessFileLoader\n"
        f"far, near, one, two = {(far, near, one, two)!r}\n"
        "C, own, h = sys.path_importer_cache, x._get_supported_file_loaders(), sys.path_hooks[-1]\n"
        "class F(FileFinder):\n    pass\n"
        "class Named(SourcelessFileLoader):\n    pass\n"
        "Named.__qualname__, Named.__module__ = 'SourcelessFileLoader', SourcelessFileLoader.__module__\n"
        "class Same(type):\n    __hash__ = type.__hash__\n    def __eq__(self, other):\n        return True\n"
        "class Equal(SourcelessFileLoader, metaclass=Same):\n    pass\n"
        "class Shows:\n    __code__ = h.__code__\n    def __call__(self, path):\n        raise ImportError\n"
        f"{body}\n", encoding="utf-8")
    (lab.site / "left.pth").write_text("import _left\n", encoding="utf-8")
    p = lab.prepare()
    if words:
        assert p.inputs is None and "import hook that is not Python's own" in p.problem and words in p.problem, p.problem
    else:
        assert p.inputs is not None and p.problem == "", p.problem


def test_a_stale_compiled_file_has_no_effect(lab: Lab) -> None:
    """Python takes __pycache__/x.pyc when the recorded time and size fit the source. The step does not see it."""
    src = lab.site / "pack.py"
    st = src.stat()
    src.write_text("X = 2\n", encoding="utf-8")                            # same length
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))
    plain = {"PATH": "/usr/bin:/bin"}
    show = [str(lab.python), "-c", "import pack; print(pack.X)"]
    subprocess.run(show, env=plain, check=True, capture_output=True)       # writes the compiled file
    src.write_text("X = 1\n", encoding="utf-8")
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert subprocess.run(show, env=plain, check=True, capture_output=True, text=True).stdout == "2\n"    # the trap works
    env = lab.prepare().env
    assert subprocess.run(show, env=env, check=True, capture_output=True, text=True).stdout == "1\n"


@pytest.mark.parametrize("how", ["link to a file", "link on the way", "missing"])
def test_the_copy_takes_plain_files_only(lab: Lab, how: str) -> None:
    f = lab.root / "data" / "in.txt"
    if how == "link on the way":
        (lab.root / "data").rename(lab.tmp / "data")
        (lab.root / "data").symlink_to(lab.tmp / "data")
    else:
        f.rename(lab.tmp / "in.txt")
        if how == "link to a file":
            f.symlink_to(lab.tmp / "in.txt")
    with pytest.raises(stepreuse.ReuseError):
        lab.prepare()


# --------------------------------------------------------------------------------- bad entries are no source

def revoke(lab: Lab) -> None:
    (lab.root / "keys" / "revoked").write_text(lab.pub + "\n", encoding="utf-8")


def second_key(lab: Lab) -> None:
    """Somebody who can write to the checkout adds a key of their own under the battery's name."""
    pub = keypair(lab.tmp / "second")
    lab.signers.write_text(lab.signers.read_text(encoding="utf-8") + lab.line(pub), encoding="utf-8")
    lab.resign(by=lab.tmp / "second")


def not_listed_key(lab: Lab) -> None:
    lab.signers.write_text(lab.line(keypair(lab.tmp / "second")), encoding="utf-8")


def changed_word(lab: Lab) -> None:
    e = lab.entry()
    e.write_text(e.read_text(encoding="utf-8").replace('"run":"rr', '"run":"rs'), encoding="utf-8")


def stored_result(lab: Lab) -> None:
    append(lab.entry().with_name(lab.entry().name + ".result"))


def weak_result(lab: Lab) -> None:
    import hashlib
    data = b'{"result": {"weak": true}}'
    lab.entry().with_name(lab.entry().name + ".result").write_bytes(data)
    lab.resign(result_sha256=hashlib.sha256(data).hexdigest())


ENTRIES: dict[str, tuple[Callable[[Lab], object], str]] = {
    "no signature": (lambda b: sign.sig_path(b.entry()).unlink(), "run signature"),
    "one word changed": (changed_word, "run signature"),
    "signed as something else": (lambda b: b.resign("receipt"), "run signature"),
    "revoked key": (revoke, "run signature"),
    "second key under the battery's name": (second_key, "run signature"),
    "key no longer allowed": (not_listed_key, "run signature"),
    "not JSON": (lambda b: b.entry().write_text("{", encoding="utf-8"), "run no-entry"),
    "another step": (lambda b: b.resign(step="stepreuse:other"), "run names"),
    "another schema": (lambda b: b.resign(schema="custodes.passledger/0"), "run names"),
    "another key inside": (lambda b: b.resign(key="0" * 64), "run key"),
    "other inputs inside": (lambda b: b.resign(inputs=[["tree:x", "0" * 64]]), "run key"),
    "FAIL": (lambda b: b.resign(verdict="FAIL"), "run verdict"),
    "ERROR": (lambda b: b.resign(verdict="ERROR"), "run verdict"),
    "TIMEOUT": (lambda b: b.resign(verdict="TIMEOUT"), "run verdict"),
    "REUSED": (lambda b: b.resign(verdict="REUSED"), "run verdict"),
    "an unknown word": (lambda b: b.resign(verdict="PASSED"), "run verdict"),
    "record-only": (lambda b: b.resign(record_only=True), "run record-only"),
    "stored result changed": (stored_result, "run evidence"),
    "stored result missing": (lambda b: b.entry().with_name(b.entry().name + ".result").unlink(), "run evidence"),
    "weak result": (weak_result, "run evidence"),
    "dated in the future": (lambda b: b.resign(date="2999-01-01T00:00:00Z"), "run evidence"),
    "a verdict other than PASS before": (lambda b: b.resign(nonpass=True), "run doubt"),
    "no word about earlier verdicts": (lambda b: b.resign(nonpass=None), "run doubt"),
    "a mark": (lambda b: b.entry().with_name(b.entry().name + ".doubt").write_text("", encoding="utf-8"), "run doubt"),
    "another verifying program": (lambda b: b.mp.setenv(sign.SSH_KEYGEN_ENV, "/usr/bin/true"), "run no-signer"),
    "no public key outside": (lambda b: b.key.with_name("battery.pub").unlink(), "run no-signer"),
    "public key others can write": (lambda b: b.key.with_name("battery.pub").chmod(0o666), "run no-signer"),
    "public key in a folder others can write": (lambda b: b.key.parent.chmod(0o770), "run no-signer"),
    "two public keys": (two_keys, "run no-signer"),
    "public key inside the checkout": (lambda b: (shutil.copy(b.key.with_name("battery.pub"), b.root / "keys" / "b.pub"),
                                                  b.mp.setattr(stepreuse, "BATTERY_PUB", b.root / "keys" / "b.pub")),
                                       "run no-signer"),
    "signing not enabled": (lambda b: b.signers.unlink(), "run no-signer"),
}


@pytest.mark.parametrize("what", sorted(ENTRIES))
def test_a_bad_entry_is_no_source(lab: Lab, what: str) -> None:
    lab.store()
    lab.resign()                                # the way the cases are made is itself harmless
    control = lab.ask()
    assert control.decision == "reuse", control
    change, want = ENTRIES[what]
    change(lab)
    a = lab.ask()
    assert a.decision == want and a.result == b"" and not a.source, a


def test_cold_and_unlisted_and_record_only_steps_run(lab: Lab) -> None:
    lab.store()
    p = lab.prepare()
    assert stepreuse.look(p, cold=True, decides=True).decision == "run cold"
    assert stepreuse.look(p, cold=False, decides=False).decision == "run not-listed"
    lab.mp.setattr(stepreuse, "SPECS", {})
    assert stepreuse.look(p, cold=False, decides=True).decision == "run not-listed"


def test_a_certificate_must_name_its_source() -> None:
    src = {"run": "r", "date": "d", "key": "k", "signer": "s"}
    named = json.loads(stepreuse.with_source(b'{"result": {"pass": 1}}', src))
    assert named["result"] == {"pass": 1, "reused_from": src} and stepreuse.source_problem(named) is None
    wrong: list[dict[str, object]] = [
        {}, {"result": {}}, {"result": {"reused_from": "r"}}, {"result": {"reused_from": {**src, "run": ""}}},
        {"result": {"reused_from": {k: v for k, v in src.items() if k != "date"}}}]
    for bad in wrong:
        assert "must name the run" in str(stepreuse.source_problem(bad)), bad


def test_lifting_a_mark_takes_the_entry_away_and_is_logged(lab: Lab, capsys: pytest.CaptureFixture[str]) -> None:
    p = lab.store()
    stepreuse.mark_doubt(p, "FAIL", "x")
    assert p.inputs is not None
    key = passledger.key_of(p.inputs)
    args = ["lift", "--root", str(lab.root), "--step", "toy", "--key", key, "--by"]
    assert stepreuse.main([*args, " ", "--reason", "r"]) == 1 and lab.ask().decision == "run doubt"
    assert stepreuse.main([*args, "tester", "--reason", "a busy machine"]) == 0
    assert "lifted" in capsys.readouterr().out
    assert lab.ask().decision == "run no-entry"                            # nothing became reusable
    log = json.loads((lab.ledger / "lifted" / "log.jsonl").read_text(encoding="utf-8"))
    assert (log["by"], log["reason"], log["key"]) == ("tester", "a busy machine", key) and len(log["files"]) == 4
    assert stepreuse.main([*args, "tester", "--reason", "again"]) == 1     # nothing left to lift


# ------------------------------------------------------------------------------------------ through the runner

def test_a_second_run_reuses_and_says_so(lab: Lab) -> None:
    for k in ("PYTHONPATH", "PYTEST_ADDOPTS", "LEAN_PATH", "HOSTILE"):
        lab.mp.setenv(k, os.environ.get(k, "") or "/nowhere")
    assert lab.run() == "PASS" and "toy: PASS kept for reuse" in lab.text()
    ran = lab.runs()[0]
    env = tr.obj(ran["env"])
    assert ran["files"] == ["data/in.txt", "tools/toy.py"] and str(ran["cwd"]) != str(lab.root)
    known = {"PATH", "HOME", "LANG", *stepreuse.THREAD_VARS, "CUSTODES_PYTHON", "CUSTODES_PY", "CUSTODES_ROOT",
             "PYTHONUNBUFFERED", "PYTHONHASHSEED", "PYTHONPYCACHEPREFIX", runner.STEP_TOKEN_VAR, *stepreuse.SESSION_VARS}
    assert set(env) - {"PWD", "LC_CTYPE", "_", "SHLVL"} <= known and env["PYTHONHASHSEED"] == "0"
    first = str(tr.report(lab.root)["run_id"])
    assert lab.run() == "REUSED" and len(lab.runs()) == 1
    doc = tr.report(lab.root)
    assert doc["exit_code"] == 5 and "PASSED WITH REUSED VERDICTS" in str(doc["bottom_line"])
    assert tr.statuses(lab.root) == {"toy": "REUSED", "g8": "PASS"}
    for shown in (f"PASS of run {first[:8]}", "age 00:0", "signed by battery@custodes"):
        assert shown in lab.text(), shown
    cert = json.loads((lab.root / "rep" / "toolcerts" / "toy.toolcert.json").read_text(encoding="utf-8"))
    assert cert["result"]["reused_from"]["run"] == first != cert["run_id"]
    assert f"REUSED, not run: the result is of run {first}" in (lab.root / "rep" / "logs" / "g8.log").read_text(encoding="utf-8")
    assert not list(lab.ledger.glob("*.doubt"))
    assert lab.run() == "REUSED"                                           # the source stays the run that ran
    assert first[:8] in lab.text() and json.loads(lab.entry().read_text(encoding="utf-8"))["run"] == first


def test_a_changed_input_runs_the_step_and_is_named(lab: Lab) -> None:
    assert lab.run() == "PASS"
    append(lab.root / "tools" / "toy.py")
    assert lab.run() == "PASS" and len(lab.runs()) == 2
    assert "changed: file:tools/toy.py" in lab.text()


def test_a_file_nobody_named_cannot_feed_a_pass(lab: Lab) -> None:
    lab.tell("unnamed")
    assert lab.run() == "FAIL"
    lab.mp.setattr(stepreuse, "SPECS", {"toy": stepreuse.Spec((*lab.spec.files, "data/unnamed.txt"), toy_weakness)})
    assert lab.run() == "PASS"


@pytest.mark.parametrize("told", ["litter", "weak"])
def test_a_doubtful_pass_is_not_kept(lab: Lab, told: str) -> None:
    """A step that left a file nobody named in its copy, or whose result is too weak: PASS, but no source."""
    lab.tell(told)
    assert lab.run() == "PASS" and lab.run() == "PASS" and len(lab.runs()) == 2
    assert not list(lab.ledger.glob("stepreuse_*"))


def test_repeating_until_it_passes_gives_no_source(lab: Lab) -> None:
    lab.tell("fail")
    assert lab.run() == "FAIL"
    lab.tell("")
    assert lab.run() == "PASS" and lab.run() == "PASS" and len(lab.runs()) == 3
    assert "the mark was not lifted" in lab.text() and "PASS kept for reuse" not in lab.text()
    assert "toy: PASS recorded, but it is no source" in lab.text()
    lab.entry().with_name(lab.entry().name + ".doubt").unlink()            # without the mark the signed word still stands
    assert lab.run() == "PASS" and len(lab.runs()) == 4
    key = lab.entry().stem.removeprefix("stepreuse_toy-")
    stepreuse.lift(lab.root, "toy", key, "tester", "the cause was found")
    assert lab.run() == "PASS" and lab.run() == "REUSED" and len(lab.runs()) == 5


@pytest.mark.parametrize("how", ["cold", "unsigned", "G0 failed", "tree changed"])
def test_a_failure_leaves_its_mark_where_nothing_is_signed(lab: Lab, how: str) -> None:
    assert lab.run() == "PASS"
    lab.tell("fail")
    if how == "cold":
        lab.mp.setenv("CUSTODES_COLD", "1")
        lab.mp.setenv("CUSTODES_G3_RELEASE_COLD", "1")
        assert lab.run() == "FAIL"
        assert {tr.obj(lab.runs()[-1]["env"]).get(v) for v in stepreuse.COLD_VARS} == {"1"}   # the step is cold too
        lab.mp.delenv("CUSTODES_COLD")
        lab.mp.delenv("CUSTODES_G3_RELEASE_COLD")
    elif how == "unsigned":
        lab.signers.rename(lab.tmp / "signers")
        assert lab.run() == "FAIL"
        (lab.tmp / "signers").rename(lab.signers)
    else:
        # a warm run would reuse the PASS and see no failure: the entry is out of the way while it fails
        away = [(p, lab.tmp / p.name) for p in lab.ledger.glob("stepreuse_*")]
        for p, q in away:
            p.rename(q)
        steps = (lab.root / "steps.toml").read_text(encoding="utf-8")
        code = "import sys; sys.exit(1)" if how == "G0 failed" else "open('late.txt', 'w').close()"
        (lab.root / "steps.toml").write_text(steps + tr.step("g0" if how == "G0 failed" else "z", code), encoding="utf-8")
        assert lab.run() == "FAIL" and not list(lab.ledger.glob("stepreuse_*.json"))
        (lab.root / "steps.toml").write_text(steps, encoding="utf-8")
        for p, q in away:
            q.rename(p)
    lab.tell("")
    assert lab.run() == "PASS" and "the mark was not lifted" in lab.text()


def no_copy(lab: Lab, mp: pytest.MonkeyPatch) -> None:
    def full(*a: object, **k: object) -> stepreuse.Prepared:
        raise OSError(28, "No space left on device")
    mp.setattr(stepreuse, "prepare", full)


def full_disk(lab: Lab, mp: pytest.MonkeyPatch) -> None:
    """No new file and no new content below the ledger; renaming and removing still work, as on a real full disk."""
    for name in ("touch", "write_text", "write_bytes"):
        real = getattr(Path, name)

        def refuse(self: Path, *a: object, _real: Callable[..., object] = real, **k: object) -> object:
            if self.is_relative_to(lab.ledger):
                raise OSError(28, "No space left on device", str(self))
            return _real(self, *a, **k)
        mp.setattr(Path, name, refuse)


ENDS = {"fail": "FAIL", "says cancelled": "FAIL", "error": "ERROR", "killed": "ERROR", "hang": "ERROR"}


@pytest.mark.parametrize("told", sorted(ENDS))
def test_a_failure_without_a_copy_marks_the_whole_step(lab: Lab, told: str, capsys: pytest.CaptureFixture[str]) -> None:
    """UV's finding 1. The step ends other than PASS and its key is not known: no older PASS of any key counts."""
    assert lab.run() == "PASS"
    toy = lab.root / "tools" / "toy.py"
    first = toy.read_bytes()
    append(toy)
    assert lab.run() == "PASS" and len(list(lab.ledger.glob("stepreuse_toy-*.json"))) == 2
    with lab.mp.context() as mp:
        no_copy(lab, mp)
        lab.tell(told)
        assert lab.run_with(timeout_s=2 if told == "hang" else 3600).status == ENDS[told]
    lab.tell("")
    assert len(lab.marks()) == 1 and "marks the whole step" in lab.text()
    assert lab.run() == "PASS" and "the whole step is marked" in lab.text()
    toy.write_bytes(first)                                                 # the other key
    assert lab.run() == "PASS" and "PASS kept for reuse" not in lab.text() and len(lab.runs()) == 5
    lift = ["lift", "--root", str(lab.root), "--step", "toy", "--reason", "the disk was full", "--by"]
    assert stepreuse.main([*lift, " "]) == 1 and len(lab.marks()) == 1
    assert stepreuse.main([*lift, "tester"]) == 0 and lab.marks() == []
    assert "lifted" in capsys.readouterr().out
    assert not list(lab.ledger.glob("stepreuse_toy-*.json"))               # nothing became reusable
    log = json.loads((lab.ledger / "lifted" / "log.jsonl").read_text(encoding="utf-8"))
    assert (log["by"], log["reason"], log["key"]) == ("tester", "the disk was full", "the whole step")
    assert stepreuse.main([*lift, "tester"]) == 1                          # nothing left to lift
    assert lab.run() == "PASS" and lab.run() == "REUSED" and len(lab.runs()) == 6


def test_lifting_the_whole_step_leaves_the_mark_of_a_key(lab: Lab) -> None:
    p = lab.store()
    stepreuse.mark_doubt(p, "FAIL", "x")
    m = stepreuse.begin(lab.root, "toy", "y")
    stepreuse.lift(lab.root, "toy", None, "tester", "r")
    assert m.at is not None and not m.at.exists() and len(lab.marks()) == 1
    assert lab.ask().decision == "run doubt"


@pytest.mark.parametrize("how", ["without a copy", "with a copy", "inputs not known"])
def test_a_failure_that_cannot_be_written_down_is_not_forgotten(lab: Lab, how: str) -> None:
    """The disk is full: no mark can be made. The PASS must be out of use all the same."""
    assert lab.run() == "PASS"
    with lab.mp.context() as mp:
        full_disk(lab, mp)
        mp.setenv("CUSTODES_COLD", "1")                                    # so that it runs
        if how == "without a copy":
            no_copy(lab, mp)
        elif how == "inputs not known":
            def unknown(*a: object) -> list[passledger.Input]:
                raise stepreuse.ReuseError("not now")
            mp.setattr(stepreuse, "collect", unknown)
        lab.tell("fail")
        assert lab.run() == "FAIL"
    lab.tell("")
    assert lab.run() == "PASS" and lab.run() == "PASS" and len(lab.runs()) == 4
    assert "not finished, was stopped, or did not pass on a full disk" in lab.text()     # the renamed entry names no verdict


def test_a_source_that_cannot_be_taken_back_stops_the_step(lab: Lab) -> None:
    """Nothing in the ledger can be written, renamed or removed. A failure could not be remembered, so the step gives
    no verdict at all; the PASS from before stays a true one."""
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only folder")
    assert lab.run() == "PASS"
    lab.ledger.chmod(0o555)
    try:
        lab.mp.setenv("CUSTODES_COLD", "1")
        lab.tell("fail")
        assert lab.run() == "ERROR" and "not run: " in lab.text() and len(lab.runs()) == 1
    finally:
        lab.ledger.chmod(0o755)
    lab.mp.delenv("CUSTODES_COLD")
    lab.tell("")
    assert lab.run() == "REUSED" and lab.marks() == []


@pytest.mark.parametrize("how", ["PASS", "PASS on a full disk", "cancelled"])
def test_a_run_that_did_not_fail_leaves_no_mark(lab: Lab, how: str) -> None:
    assert lab.run() == "PASS"
    before = {p.name: p.read_bytes() for p in lab.ledger.glob("stepreuse_*")}
    with lab.mp.context() as mp:
        no_copy(lab, mp)
        if how == "PASS on a full disk":
            full_disk(lab, mp)
        if how == "cancelled":
            lab.tell("hang")
            stop = threading.Event()

            def cancel(ev: runner.Event) -> None:
                if ev.get("kind") == "start" and ev.get("step") == "toy":
                    stop.set()
            o = lab.run_with(cancel, stop)
            assert o.status == "ERROR" and o.summary.startswith("cancelled")
        else:
            assert lab.run() == "PASS"
    lab.tell("")
    assert {p.name: p.read_bytes() for p in lab.ledger.glob("stepreuse_*")} == before
    assert lab.run() == "REUSED"


def test_a_run_that_has_not_ended_holds_the_reuse_back(lab: Lab) -> None:
    """The mark stands from before the step starts, so a run that is killed leaves it; each run removes its own only."""
    lab.store()
    one, two = (stepreuse.begin(lab.root, "toy", r) for r in ("one", "two"))
    a = lab.ask()
    assert a.decision == "run doubt" and "the whole step is marked" in a.text and len(lab.marks()) == 2
    stepreuse.release(one)
    assert lab.ask().decision == "run doubt"
    stepreuse.release(two)
    assert lab.ask().decision == "reuse" and lab.marks() == []


def test_a_run_without_a_mark_of_its_own_waits_for_the_other(lab: Lab) -> None:
    """VU's remark 1. No new file can be made, and the only entry is renamed to the mark of run A. Run B can set no mark:
    if it ran and failed, A's PASS would bring the entry back and the failure would be forgotten."""
    assert lab.run() == "PASS"
    with lab.mp.context() as mp:
        full_disk(lab, mp)
        a = stepreuse.begin(lab.root, "toy", "A")
        assert a.entry is not None and not a.entry.exists() and len(lab.marks()) == 1
        with pytest.raises(stepreuse.ReuseError, match="mark of another run"):
            stepreuse.begin(lab.root, "toy", "B")
        lab.tell("fail")
        assert lab.run() == "ERROR" and "not run: " in lab.text() and len(lab.runs()) == 1
        stepreuse.release(a)
    lab.tell("")
    assert lab.marks() == [] and lab.run() == "REUSED"


def test_the_report_says_why_the_whole_step_is_marked(lab: Lab) -> None:
    """VU's remark 3. While another run goes on, no mark waits to be lifted; after a failure one does."""
    assert lab.run() == "PASS"
    other = stepreuse.begin(lab.root, "toy", "other")
    waits = "another run of the step is not finished or was stopped"
    assert lab.run() == "PASS" and "was not lifted" not in lab.text() and lab.text().count(waits) == 2
    assert f"toy: PASS recorded, but it is no source: {waits}" in lab.text()
    stepreuse.failed(other, None, "FAIL")
    assert lab.run() == "PASS" and "the mark on the whole step was not lifted" in lab.text() and waits not in lab.text()


def test_a_disk_that_fills_up_while_the_step_runs(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """The mark was made in time. That its words cannot be brought up to date costs neither the mark nor the entry."""
    lab.store()
    m = stepreuse.begin(lab.root, "toy", "x")
    with monkeypatch.context() as mp:
        full_disk(lab, mp)
        assert "FAIL marks the whole step" in stepreuse.failed(m, None, "FAIL")
    assert len(lab.marks()) == 1 and lab.entry().is_file() and lab.ask().decision == "run doubt"


def test_a_cold_run_reuses_nothing(lab: Lab) -> None:
    assert lab.run() == "PASS"
    lab.mp.setenv("CUSTODES_COLD", "1")
    assert lab.run() == "PASS" and len(lab.runs()) == 2


def test_g8_refuses_the_restored_certificate_and_the_step_runs(lab: Lab) -> None:
    assert lab.run() == "PASS"
    log = lab.root / ".custodiet" / "overrides.log.jsonl"
    log.parent.mkdir(exist_ok=True)
    log.write_text('{"event": "created", "sha256": "0"}\n', encoding="utf-8")       # a broken log: no input of the step
    assert lab.run() == "FAIL" and len(lab.runs()) == 2                    # it ran, and G8 refuses that run as well
    assert "G8 refused the tool certificate" in lab.text()


def test_an_input_changed_after_the_reuse_fails_the_run(lab: Lab) -> None:
    assert lab.run() == "PASS"
    source, installed = {p.name: p.read_bytes() for p in lab.ledger.iterdir()}, (lab.site / "pack.py").read_bytes()

    def meddle(ev: runner.Event) -> None:
        if ev.get("kind") == "end" and ev.get("status") == "REUSED":
            append(lab.site / "pack.py")                                   # outside the checkout: its tree hash stays
    rep = runner.run(runner.load_registry(lab.root), runner.RunConfig(report_dir=lab.root / "rep"), lab.root,
                     on_event=meddle)
    o = next(o for o in rep.outcomes if o.step == "toy")
    assert o.status == "ERROR" and "python:environment" in o.summary and rep.exit_code == 1 and o.toolcert is None
    assert not (lab.root / "rep" / "toolcerts" / "toy.toolcert.json").exists()
    now = {p.name: p.read_bytes() for p in lab.ledger.iterdir() if not p.name.startswith("runner_g8")}
    assert now == {n: b for n, b in source.items() if not n.startswith("runner_g8")}   # no record, no mark
    (lab.site / "pack.py").write_bytes(installed)                          # UV's finding 3: the PASS is still a true one
    assert lab.run() == "REUSED" and len(lab.runs()) == 1


def test_an_unsigned_checkout_runs_the_step_every_time(lab: Lab) -> None:
    lab.signers.unlink()
    assert lab.run() == "PASS" and lab.run() == "PASS" and len(lab.runs()) == 2
    assert not lab.ledger.exists()


def test_a_step_without_a_copy_runs_in_the_checkout(lab: Lab) -> None:
    """The copy cannot be made: the step runs as it did before there was reuse, and nothing is kept."""
    lab.mp.setattr(stepreuse, "SPECS", {"toy": stepreuse.Spec((*lab.spec.files, "data/none.txt"), toy_weakness)})
    assert lab.run() == "PASS" and str(lab.runs()[0]["cwd"]) == str(lab.root)
    assert not list(lab.ledger.glob("stepreuse_*"))


def test_a_warm_release_takes_the_battery_s_pass_and_records_nothing(lab: Lab) -> None:
    """A release run signs with the release key. It reads the battery's entry, and leaves none of its own."""
    steps = lab.root / "steps.toml"
    text = steps.read_text(encoding="utf-8")
    steps.write_text(text + "".join(tr.step(f"g{i}", "pass") for i in range(8)), encoding="utf-8")
    assert lab.run() == "PASS"
    before = {p.name: p.read_bytes() for p in lab.ledger.iterdir()}
    (lab.tmp / "rel").mkdir()
    battery = lab.signers.read_text(encoding="utf-8")
    tr.signing(lab.tmp / "rel", lab.root, lab.mp, "release@author")
    lab.signers.write_text(battery + lab.signers.read_text(encoding="utf-8"), encoding="utf-8")
    assert lab.run("--release") == "REUSED" and len(lab.runs()) == 1
    assert tr.report(lab.root)["release"] is True
    assert {p.name: p.read_bytes() for p in lab.ledger.iterdir()} == before
    append(lab.root / "tools" / "toy.py")
    assert lab.run("--release") == "PASS" and len(lab.runs()) == 2         # changed: the release runs it
    assert {p.name: p.read_bytes() for p in lab.ledger.iterdir()} == before
    assert lab.run("--release", "--cold") == "PASS" and len(lab.runs()) == 3


def test_the_age_is_hours_minutes_seconds(lab: Lab) -> None:
    lab.store()
    lab.resign(date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 100 * 3600 - 65)))
    a = lab.ask()
    assert a.decision == "reuse" and "age 100:01:0" in a.text, a
