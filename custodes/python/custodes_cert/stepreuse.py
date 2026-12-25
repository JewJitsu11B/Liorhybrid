"""Reuse of a whole step whose inputs have not changed (v0.1.9.1, item U; owner: "Reuse signed receipts").

A step of SPECS is run in a copy that holds exactly the files its Spec names, with an environment made here. When a
signed ordinary run sees it PASS, the verdict goes into the pass ledger (passledger.py) as the entry
`stepreuse:<step>` under a key over everything that can change it; its result file is kept beside the entry and the
result's sha256 stands in the signed entry. A later run, a warm release included, that finds the same key takes that
verdict instead of running the step. It is shown as REUSED, never as PASS.

The key (`collect`), one ledger input per line:

    file:<path>          every file of the copy: content and executable bit. A file nobody named is absent in the
                         copy, so the step cannot read it there; a step that needs it fails until it is named
    code:<module>        this module, all of the package it imports, and runner, receipt and toolcert
    config:step          the registry entry, the command with its arguments, the tool pin, the time limit
    config:environment   every variable the step gets (`step_env`), nothing is inherited; the hash seed is fixed
    config:checkout      the absolute path of the checkout
    config:system        platform, CPU model, and name and version of every installed system package
    config:programs      the content of the programs a step may start by name, as found on the step's PATH
    python:*             the interpreter, its library, its environment and every folder on its module path. A .pth
                         file that points into another checkout therefore brings that folder into the key

Compiled Python files are not in the key: PYTHONPYCACHEPREFIX names an empty folder, so none is read.

The decision is `decide` on twelve facts, then `final` when G8 has judged the restored certificate and the inputs
were taken again at the end of the run. Both are stated and proved in lean/Custodes/Policy/StepReuse.lean and
compared with it on all 36,864 combinations of facts (tests/test_stepreuse.py). Any error on the way means: run.

The signature counts only if it verifies twice: against keys/allowed_signers like every other, and against the one
key in ~/.config/custodes/keys/battery.pub, because whoever can write to the checkout can add a line of their own to
the first file.

Any verdict other than PASS leaves a mark on its key: `<entry>.doubt`, unsigned, in every kind of run, and the field
`nonpass` in a signed entry that replaces the failed one. A marked key is no source until somebody lifts it by name:

    python -m custodes_cert.stepreuse lift --step STEP [--key KEY] --by NAME --reason TEXT

Before a listed step runs, the run marks the whole step: `stepreuse_<step>.<run>.doubt` holds for every key (`begin`).
The mark goes when the step passed, was cancelled, or left the mark on its key. It stays when the key is not known (the
step ran without a copy) or its mark could not be written, and when the run was killed; `lift` without --key lifts it.
On a full disk an older entry is renamed to the mark. If not even that works, the step does not run (`begin`).

Limits, not covered:

    - A replaced method of Python's own import classes, or another change inside its own import modules, is not seen.
      The probe compares which classes, loaders and finders are in use, not what their methods do. Nor does it look at
      `builtins.__import__`, or at `sys.pycache_prefix` moved by code that runs at the start.
    - An import hook that the step sets itself, after the start of the interpreter, is not seen. A step can also open
      any file of the account by its absolute path.
    - An emptied revocation list is not noticed: there is no record of revoked keys outside the checkout, so a revoked
      key counts again once keys/revoked is empty.
    - A run that is stopped from outside leaves the whole step marked until a named person lifts the mark. Nothing is
      reused until then.
    - Whoever can write to the ledger can put back an older signed entry and delete a mark.
    - The load of the machine when the source ran is not in the key.
    - A failure on a full disk is lost while the ledger holds neither an entry nor a mark of the step.

Standard library only."""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

from . import passledger, sign
from .schema import canonical, is_list, is_obj

PREFIX = "stepreuse:"                    # pass ledger step names; the runner's own record keeps `runner:`
BATTERY_PUB = sign.DEFAULT_KEY.with_name("battery.pub")   # never read from the checkout; HOME moves it
PROBE_TIMEOUT_S = 120
NOT_ENDED = "the step has not ended"     # what a mark says until its run knows better
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
COLD_VARS = ("CUSTODES_COLD", "CUSTODES_G3_RELEASE_COLD")
SESSION_VARS = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")   # handed on, not in the key: systemd-run needs them
PROGRAMS = ("bash", "bc", "elan", "git", "lake", "lean", "rsync", "ssh-keygen", "systemd-run")
_PUB = re.compile(r"((?:ssh|ecdsa|sk)-[A-Za-z0-9@.-]+) ([A-Za-z0-9+/]+={0,2})(?: .*)?")


class ReuseError(RuntimeError):
    """The copy, the environment or an input could not be made: the step runs and nothing is reused."""


# ------------------------------------------------------------------------- the decision (StepReuse.lean)

ENTRY = ("absent", "unreadable", "read")
SIGNATURE = ("valid", "missing", "invalid", "not-allowed")
VERDICT = ("PASS", "FAIL", "ERROR", "TIMEOUT", "REUSED", "other")
REUSE = "reuse"


@dataclass(frozen=True)
class Facts:
    """The twelve facts of `Facts` in StepReuse.lean, in the same order. The defaults are the bad values: a fact
    nobody established never helps a reuse."""
    warm: bool = False
    listed: bool = False
    signer: bool = False
    inputs: bool = False
    entry: str = "absent"
    signature: str = "missing"
    names: bool = False
    key: bool = False
    verdict: str = "other"
    record_only: bool = True
    evidence: bool = False
    doubt: bool = True


def decide(f: Facts) -> str:
    """`decideReuse`: "reuse", or "run <reason>" for the first fact that is not good."""
    checks = ((f.warm, "cold"), (f.listed, "not-listed"), (f.signer, "no-signer"), (f.inputs, "no-inputs"),
              (f.entry == "read", "no-entry"), (f.signature == "valid", "signature"), (f.names, "names"),
              (f.key, "key"), (f.verdict == "PASS", "verdict"), (not f.record_only, "record-only"),
              (f.evidence, "evidence"), (not f.doubt, "doubt"))
    return next((f"run {why}" for ok, why in checks if not ok), REUSE)


def final(decision: str, g8_accepts: bool, unchanged: bool) -> str:
    """`finalStatus`: the status of a step that did not run, or RUN when it has to."""
    if decision != REUSE or not g8_accepts:
        return "RUN"
    return "REUSED" if unchanged else "ERROR"


# ------------------------------------------------------------------------------------- the reusable steps

@dataclass(frozen=True)
class Spec:
    files: tuple[str, ...]                          # every file of the checkout the step gets, and no other
    weakness: Callable[[bytes, Path], str | None]   # (result file, copy) -> why the result is no source, or None


def crosshair_weakness(result: bytes, tree: Path) -> str | None:
    """A CrossHair PASS is a source only if every condition was searched and every planted fault of the
    configuration was caught at the first budget. A fault that needed the larger one shows that the machine was too
    busy for the search, and the real conditions get no second try."""
    doc: object = json.loads(result)
    if not is_obj(doc) or not is_obj(doc.get("result")) or not is_obj(doc.get("coverage")):
        return "the result file is not a CrossHair result"
    res, cov = doc["result"], doc["coverage"]
    if res.get("verdict") != "PASS" or res.get("fail") != 0 or res.get("inconclusive") != 0 or doc.get("problems") != []:
        return "the result does not say PASS without a remark"
    if type(cov.get("checked")) is not int or cov["checked"] < 1 or cov["checked"] != cov.get("in_scope"):
        return "not every condition was searched"
    config = (tree / "tools" / "crosshair.toml").read_text(encoding="utf-8")
    want = sorted(re.findall(r'^\[\[fault\]\]\nid = "([^"\n]+)"$', config, re.M))
    faults: object = doc.get("faults")
    if not want or len(want) != len(re.findall(r"^\s*\[\[\s*fault\s*\]\]", config, re.M)):
        return "the planted faults of tools/crosshair.toml cannot be listed"
    if not is_list(faults) or sorted(str(f.get("id")) if is_obj(f) else "" for f in faults) != want:
        return "the planted faults in the result are not those of tools/crosshair.toml"
    for f in faults:
        if not is_obj(f) or f.get("caught") is not True or f.get("outcome") != "caught":
            return "a planted fault was not caught"
        passes: object = f.get("passes_s")
        if not is_list(passes) or len(passes) != 1:
            return f"planted fault {f.get('id')} was caught only with the larger budget (a busy machine)"
    return None


# mutmut and pytest_lean are not here. mutmut counts a mutant that timed out as killed, so a busy machine can turn a
# survivor into a PASS, and its result does not say which ones timed out; pytest_lean was never run in a copy. With the
# keys they would need, neither would have been reused once in the runs measured (19 to 24 December 2026).
SPECS: dict[str, Spec] = {
    "crosshair": Spec(("python/check_kan_bounds.py", "python/check_verdicts.py", "tools/crosshair_step.py",
                       "tools/crosshair.toml"), crosshair_weakness),
}


# -------------------------------------------------------------------------------------------- the inputs

def _digest(obj: object) -> str:
    return passledger.sha256_bytes(canonical(obj).encode("utf-8", "surrogateescape"))


def folder_digest(top: Path) -> str:
    """Every file below `top`: path, executable bit, content; links by their text, and by content where they lead
    to a file. __pycache__ is left out (see the module text). A folder outside `top` behind a link, or anything
    that is no file, folder or link, is an error."""
    top = top.resolve(strict=True)
    if top.is_file():
        return passledger.sha256_file(top)
    out: list[list[str]] = []

    def fail(e: OSError) -> None:
        raise ReuseError(f"cannot read {e.filename}: {e.strerror}")

    for here, dirs, files in os.walk(top, onerror=fail):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files + [d for d in dirs if (Path(here) / d).is_symlink()]):
            p = Path(here) / name
            rel = p.relative_to(top).as_posix()
            if p.is_symlink():
                real = p.resolve()
                if real.is_dir() and not real.is_relative_to(top):
                    raise ReuseError(f"{p} leads to a folder outside {top}")
                out.append([rel, "link", str(p.readlink()), passledger.sha256_file(real) if real.is_file() else "-"])
                continue
            mode = p.stat().st_mode
            if not stat.S_ISREG(mode):
                raise ReuseError(f"{p} is not a regular file")
            out.append([rel, "file", "x" if mode & 0o111 else "-", passledger.sha256_file(p)])
    return _digest(sorted(out))


def reuse_code() -> list[Path]:
    """This module and every module of the package it imports, directly or not, with the three that shape what is
    stored and shown (runner, receipt, toolcert: these themselves, not all they import)."""
    pkg = Path(__file__).resolve().parent
    found: set[str] = set()
    todo = [Path(__file__).stem]
    while todo:
        name = todo.pop()
        if name in found or not (pkg / f"{name}.py").is_file():
            continue
        found.add(name)
        for node in ast.walk(ast.parse((pkg / f"{name}.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                mod = (node.module or "").removeprefix("custodes_cert").lstrip(".")
                if node.level or (node.module or "").split(".")[0] == "custodes_cert":
                    todo += [mod.split(".")[0]] if mod else [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                todo += [a.name.split(".")[1] for a in node.names if a.name.startswith("custodes_cert.")]
    return [pkg / f"{n}.py" for n in sorted(found | {"__init__", "runner", "receipt", "toolcert"})]


# What stands before the first import of the probe is what every program of this interpreter starts with. `foreign`: what
# is not on the list of Python's own in the three places named here, with its place; `loaded`: [module, the places it
# came from], none for one that names no place. The hooks and finders are copied and judged before the first import that is
# searched for: the three modules named first are part of every running interpreter. Accepted are
#   sys.path_hooks            zipimporter itself; the function FileFinder.path_hook makes, with FileFinder itself and
#                             exactly the loaders and suffixes of `_get_supported_file_loaders` in its closure
#   sys.path_importer_cache   None; a FileFinder for the folder that is its key, with the same loaders; a zipimporter for
#                             the archive that is its key. Attributes as Python 3.12 to 3.14 make them, no more, no fewer
# Compared is by identity and exact type: `==` on a foreign object would ask that object.
_PROBE = """import sys
early, meta, hooks = list(sys.modules.items()), list(sys.meta_path), list(sys.path_hooks)
cache, kinds = list(sys.path_importer_cache.items()), (type(sys.path_hooks), type(sys.path_importer_cache))
import _frozen_importlib as b, _frozen_importlib_external as x, zipimport
def name(o):
    q = o if hasattr(o, "__qualname__") else type(o)
    return f"{q.__module__}.{q.__qualname__}"
def same(a, want):
    if type(want) in (list, tuple):
        return type(a) is type(want) and len(a) == len(want) and all(map(same, a, want))
    return a is want or type(a) is type(want) is str and a == want
own = (b.BuiltinImporter, b.FrozenImporter, x.PathFinder)
folder, loaders = x.FileFinder.path_hook(), x._get_supported_file_loaders()
def hook_problem(o):
    if o is zipimport.zipimporter:
        return ""
    if type(o) is not type(folder) or o.__code__ is not folder.__code__ or o.__globals__ is not folder.__globals__:
        return "not Python's own"
    try:
        held = [c.cell_contents for c in o.__closure__]
    except ValueError:
        return "its closure cannot be read"
    if o.__code__.co_freevars != ("cls", "loader_details") or not same(held, [x.FileFinder, tuple(loaders)]):
        return "its finder class, loaders or suffixes are not Python's own"
    return ""
def finder_problem(key, o):
    if o is None:
        return ""
    if type(o) is not x.FileFinder and type(o) is not zipimport.zipimporter:
        return "not Python's own"
    has = vars(o)
    if type(key) is not str or key[:1] != "/" or type(has) is not dict:
        return "its key or its form is unknown"
    if type(o) is zipimport.zipimporter:
        shape = sorted(set(has) - {"_files"}) == ["archive", "prefix"] and (
            "_files" not in has or has["_files"] is zipimport._zip_directory_cache.get(key))
        return "" if shape and same([has["archive"], has["prefix"]], [key, ""]) else "it is for another archive"
    if sorted(has) != ["_loaders", "_path_cache", "_path_mtime", "_relaxed_path_cache", "path"] or not (
            type(has["_path_mtime"]) in (int, float) and type(has["_path_cache"]) is type(has["_relaxed_path_cache"]) is set):
        return "its attributes are not those Python gives it"
    if not same(has["path"], key):
        return "it is for another folder"
    return "" if same(has["_loaders"], [(s, l) for l, ss in loaders for s in ss]) else "its loaders are not Python's own"
foreign = [f"sys.meta_path: {name(o)}" for o in meta if not any(o is q for q in own)]
foreign += [f"{place}: {name(k)}" for place, k, want in (("sys.path_hooks", kinds[0], list),
            ("sys.path_importer_cache", kinds[1], dict)) if k is not want]
foreign += [f"sys.path_hooks: {name(o)}: {why}" for o in hooks if (why := hook_problem(o))]
foreign += [f"sys.path_importer_cache[{k!r}]: {name(o)}: {why}" for k, o in cache if (why := finder_problem(k, o))]
import json, os, sysconfig
loaded = []
for n, m in early:
    places = [str(p) for p in (getattr(m, "__file__", None), *(getattr(m, "__path__", None) or ())) if p]
    inside = getattr(getattr(m, "__spec__", None), "loader", None) in own[:2]
    if n != "__main__" and (places or not inside):
        loaded.append([n, [os.path.abspath(p) for p in places]])
print(json.dumps({"exe": os.path.realpath(sys.executable), "prefix": sys.prefix, "base": sys.base_prefix,
    "version": sys.version, "lib": [sysconfig.get_path("stdlib"), os.path.dirname(os.__file__)],
    "path": [p for p in sys.path if p], "foreign": foreign, "loaded": loaded}))"""


def python_inputs(python: str, env: Mapping[str, str], cwd: Path) -> list[passledger.Input]:
    """The interpreter as the step will start it: its binary, its library, its environment, and every entry of its
    module path that lies outside those. An import hook that is not Python's own, or a module loaded at the start from
    none of these folders, is an error: code the step uses could then change without changing the key."""
    r = subprocess.run([python, "-c", _PROBE], cwd=cwd, env=dict(env), capture_output=True, text=True,
                       timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise ReuseError(f"{python} does not say what it loads: {r.stderr.strip()[-200:]}")
    doc: object = json.loads(r.stdout)
    if not is_obj(doc):
        raise ReuseError(f"{python} does not say what it loads")
    roots: list[tuple[str, Path]] = []

    def add(label: str, p: Path) -> None:
        if p.exists() and not any(p.resolve().is_relative_to(q.resolve()) for _, q in roots):
            roots.append((label, p))

    if doc["prefix"] != doc["base"]:         # without an environment of its own the prefix is /usr, not one package
        add("python:environment", Path(str(doc["prefix"])))
    for i, lib in enumerate(cast("list[str]", doc["lib"])):
        add(f"python:library{i}", Path(lib))
    for i, entry in enumerate(cast("list[str]", doc["path"])):
        add(f"python:path{i}", Path(entry))
    for _, q in roots:                       # an import hook that maps names to folders hides them from the path
        hook = next(iter(q.rglob("__editable__*finder*.py")), None) if q.is_dir() else None
        if hook is not None:
            raise ReuseError(f"{hook} loads modules from folders that are not on the module path")
    for hook_name in cast("list[str]", doc["foreign"]):
        raise ReuseError(f"an import hook that is not Python's own is there at the start ({hook_name})")

    def known(place: str) -> bool:           # as it is written or where it leads: `folder_digest` covers both
        q = Path(place)
        return "__pycache__" not in q.parts and any(
            q.is_relative_to(top) or q.resolve().is_relative_to(top.resolve()) for _, top in roots)

    for module, places in cast("list[tuple[str, list[str]]]", doc["loaded"]):
        if not places or not all(known(x) for x in places):
            raise ReuseError(f"the module {module} is loaded at the start from outside the known folders "
                             f"({', '.join(places) or 'it names no file'})")
    return [passledger.file_input("python:binary", Path(str(doc["exe"]))),
            passledger.config_input("python", {k: doc[k] for k in ("exe", "prefix", "base", "version", "path")}),
            *((label, folder_digest(p)) for label, p in roots)]


def system_input() -> passledger.Input:
    r = subprocess.run(["dpkg-query", "-W", "-f", "${Package} ${Architecture} ${Version}\\n"], capture_output=True,
                       text=True, timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL)
    if r.returncode != 0 or not r.stdout.strip():
        raise ReuseError("dpkg-query does not list the installed packages")
    cpu = sorted({ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
                  if ln.startswith("model name")})
    return passledger.config_input("system", {"platform": platform.platform(), "cpu": cpu,
                                              "packages": sorted(r.stdout.splitlines())})


def programs_input(path: str) -> passledger.Input:
    found: dict[str, list[str] | None] = {}
    for name in PROGRAMS:
        w = shutil.which(name, path=path)
        found[name] = None if w is None else [w, str(Path(w).resolve()), passledger.sha256_file(Path(w))]
    return passledger.config_input("programs", found)


def step_env(python: str, home: Path, work: Path, base: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """(the step's whole environment, the part of it in the key). Nothing else of `base` reaches the step: not
    PYTHONPATH, PYTEST_ADDOPTS, LEAN_PATH or LD_PRELOAD. The two cold variables are handed on when set."""
    dirs = [str(Path(python).parent), "/usr/local/bin", "/usr/bin", "/bin",
            *(str(home / d) for d in (".elan/bin", ".cargo/bin") if (home / d).is_dir())]
    env = {"PATH": os.pathsep.join(dirs), "HOME": str(home), "LANG": "C.UTF-8", **{v: "1" for v in THREAD_VARS},
           "CUSTODES_PYTHON": python, "CUSTODES_PY": python, "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0"}
    keyed = {**env, "CUSTODES_ROOT": "<copy>", "PYTHONPYCACHEPREFIX": "<empty folder>"}
    env["CUSTODES_ROOT"] = str(work / "tree")
    env["PYTHONPYCACHEPREFIX"] = str(work / "pycache")
    env.update({v: base[v] for v in (*COLD_VARS, *SESSION_VARS) if v in base})
    return env, keyed


def _file_entry(top: Path, rel: str) -> passledger.Input:
    """One named file: a plain file at a plain path below `top`, no link on the way."""
    p = top
    for part in rel.split("/"):
        p = p / part
        if part in ("", ".", "..") or p.is_symlink():
            raise ReuseError(f"{rel} is not a plain path of the checkout")
    if not p.is_file():
        raise ReuseError(f"{rel} is not a file of the checkout")
    return f"file:{rel}", _digest(["x" if p.stat().st_mode & 0o111 else "-", passledger.sha256_file(p)])


@dataclass
class Prepared:
    """A step ready to run in its copy. `inputs` is None when they were not asked for or could not be taken
    (`problem` says why); then nothing is reused and nothing recorded."""
    step: str
    spec: Spec
    root: Path
    work: Path
    python: str
    env: dict[str, str]
    keyed_env: dict[str, str]
    config: object
    inputs: list[passledger.Input] | None = None
    problem: str = ""
    result: bytes | None = None              # the result file of the run that has just ended, as the step wrote it
    holder: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    @property
    def tree(self) -> Path:
        return self.work / "tree"

    @property
    def name(self) -> str:
        return PREFIX + self.step

    def close(self) -> None:
        if self.holder is not None:
            self.holder.cleanup()


def collect(p: Prepared, files_from: Path) -> list[passledger.Input]:
    """Every input of the step now, its named files read below `files_from` (the copy, or the checkout)."""
    code = [passledger.file_input(f"code:{c.name}", c) for c in reuse_code()]
    return [*(_file_entry(files_from, rel) for rel in p.spec.files), *code, ("config:step", _digest(p.config)),
            passledger.config_input("environment", p.keyed_env),
            passledger.config_input("checkout", str(p.root)), system_input(), programs_input(p.env["PATH"]),
            *python_inputs(p.python, p.env, p.tree)]


def prepare(root: Path, step: str, python: str, config: object, base_env: Mapping[str, str], *,
            want_inputs: bool) -> Prepared:
    """Copy the named files of `step` into a new folder outside the checkout and, when asked, take the inputs from
    that copy. Raises ReuseError or OSError when the copy cannot be made."""
    root = root.resolve()
    spec = SPECS[step]
    holder = tempfile.TemporaryDirectory(prefix="custodes-step-", ignore_cleanup_errors=True)
    work = Path(holder.name).resolve()
    if work.is_relative_to(root):
        raise ReuseError(f"the temporary folder {work} lies inside the checkout")
    env, keyed = step_env(python, Path.home(), work, base_env)
    p = Prepared(step, spec, root, work, python, env, keyed, config, holder=holder)
    (work / "pycache").mkdir()
    for rel in spec.files:
        _file_entry(root, rel)               # refuses a link or a missing file before anything is copied
        (p.tree / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, p.tree / rel, follow_symlinks=False)
    if want_inputs:
        try:
            p.inputs = collect(p, p.tree)
            passledger.key_of(p.inputs)
        except Exception as e:   # noqa: BLE001  (whatever goes wrong while hashing: the step runs)
            p.inputs, p.problem = None, f"{type(e).__name__}: {e}"
    return p


def changed(p: Prepared, files_from: Path) -> list[str]:
    """The names of the inputs that differ from those taken at the start; with the copy, also every file in it
    that nobody named."""
    if p.inputs is None:
        return ["(inputs unknown)"]
    before, now = dict(p.inputs), dict(collect(p, files_from))
    out = sorted(n for n in set(before) | set(now) if before.get(n) != now.get(n))
    if files_from == p.tree:
        out += sorted(f"new:{q.relative_to(p.tree).as_posix()}" for q in p.tree.rglob("*")
                      if not q.is_dir() and q.relative_to(p.tree).as_posix() not in p.spec.files)
    return out


# ---------------------------------------------------------------------------------- reading the ledger

@dataclass(frozen=True)
class Answer:
    decision: str                # of `decide`
    text: str                    # for the reader: where the verdict comes from, or why the step runs
    result: bytes = b""          # the stored result file, only with "reuse"
    source: dict[str, str] = field(default_factory=dict[str, str])


def signer_problem(root: Path) -> str | None:
    """Why no signature of the ledger can be trusted here, or None."""
    if not sign.enabled(root):
        return "signing is not enabled for this checkout"
    if os.environ.get(sign.SSH_KEYGEN_ENV):
        return f"{sign.SSH_KEYGEN_ENV} names another verifying program"
    try:
        real = BATTERY_PUB.resolve(strict=True)
        if real.is_relative_to(root.resolve()):
            return f"{BATTERY_PUB.name} lies inside the checkout"
        if real.stat().st_mode & 0o022 or real.parent.stat().st_mode & 0o022:
            return f"{BATTERY_PUB.name} or its folder is writable by others"
        if _PUB.fullmatch(real.read_text(encoding="utf-8").rstrip("\n")) is None:
            return f"{BATTERY_PUB.name} does not hold one public key"
    except (OSError, ValueError) as e:
        return f"{BATTERY_PUB.name}, the battery's public key outside the checkout, cannot be read ({type(e).__name__})"
    return None


def signature(entry: bytes, sig: bytes | None, root: Path, tmp: Path) -> tuple[str, str]:
    """(value of SIGNATURE, principal). Both checks read private copies, so what is judged is what is used."""
    if sig is None:
        return "missing", ""
    f = tmp / "entry.json"
    f.write_bytes(entry)
    sign.sig_path(f).write_bytes(sig)
    pinned = tmp / "pinned"
    (pinned / "keys").mkdir(parents=True)
    m = _PUB.fullmatch(BATTERY_PUB.read_text(encoding="utf-8").rstrip("\n"))
    if m is None:
        return "not-allowed", ""
    sign.allowed_signers(pinned).write_text(
        f'battery@custodes namespaces="{sign.NAMESPACES[passledger.KIND]}" {m.group(1)} {m.group(2)}\n', encoding="utf-8")
    if (root / sign.REVOKED_REL).is_file():
        shutil.copyfile(root / sign.REVOKED_REL, pinned / sign.REVOKED_REL)
    here, key = sign.verify(f, root, passledger.KIND), sign.verify(f, pinned, passledger.KIND)
    if here.ok and key.ok:
        return "valid", str(here.principal)
    return ("not-allowed" if here.ok or key.ok else "invalid"), ""


def _side(entry: Path, what: str) -> Path:
    return entry.with_name(f"{entry.name}.{what}")   # not *.json: a listing of the ledger shows entries only


def _age(date: str) -> str:
    then = _dt.datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
    s = int((_dt.datetime.now(_dt.timezone.utc) - then).total_seconds())
    if s < 0:
        raise ReuseError(f"the entry is dated in the future: {date}")
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def look(p: Prepared, *, cold: bool, decides: bool) -> Answer:
    """Establish the facts for `p` and decide. Never raises: an error leaves the bad value of the fact standing."""
    problem = ""
    facts = Facts(warm=not cold, listed=decides and SPECS.get(p.step) is p.spec)
    entry: dict[str, object] = {}
    result = b""
    who = age = key = waits = ""
    try:
        if cold:
            return Answer(decide(facts), WHY["cold"])
        problem = signer_problem(p.root) or ""
        facts = replace(facts, signer=not problem, inputs=p.inputs is not None)
        if p.inputs is not None and not problem:
            key = passledger.key_of(p.inputs)
            at = passledger.entry_path(p.root, p.name, key)
            if at.is_file():
                facts = replace(facts, entry="unreadable")
                raw, sp = at.read_bytes(), sign.sig_path(at)
                sig = sp.read_bytes() if sp.is_file() else None
                with tempfile.TemporaryDirectory(prefix="custodes-entry-") as td:
                    signed, who = signature(raw, sig, p.root, Path(td))
                doc: object = json.loads(raw)
                if not is_obj(doc):
                    raise ReuseError("the entry is not an object")
                entry = dict(doc)
                listed = [(str(n), str(d)) for n, d in cast("list[list[object]]", entry.get("inputs"))]
                v = entry.get("verdict")
                marked = step_marks(p.root, p.step)
                on_key = entry.get("nonpass") is not False or _side(at, "doubt").exists()
                waits = _standing(marked) if marked and not on_key else ""
                facts = replace(
                    facts, entry="read", signature=signed,
                    names=entry.get("schema") == passledger.SCHEMA and entry.get("step") == p.name,
                    key=entry.get("key") == key == passledger.key_of(listed),
                    verdict=v if isinstance(v, str) and v in VERDICT else "other",
                    record_only=entry.get("record_only") is not False,
                    doubt=on_key or bool(marked))
                if v == "PASS":
                    result = _side(at, "result").read_bytes()
                    weak = ("the stored result is not the signed one"
                            if passledger.sha256_bytes(result) != entry.get("result_sha256")
                            else p.spec.weakness(result, p.tree))
                    age = _age(str(entry.get("date")))
                    facts = replace(facts, evidence=weak is None)
                    problem = weak or ("these inputs once did not pass" if on_key else
                                       f"the whole step is marked: {', '.join(m.name for m in marked)}" if marked else "")
            else:
                problem = passledger.lookup(p.root, p.name, p.inputs).reason.removeprefix("verify: ")
        elif p.inputs is None:
            problem = problem or f"the inputs could not be taken: {p.problem or 'not asked for'}"
    except Exception as e:   # noqa: BLE001  (any error while reading an entry: the step runs)
        problem = f"{type(e).__name__}: {e}"
    d = decide(facts)
    if d != REUSE:
        why = waits if waits and d == "run doubt" else WHY[d.removeprefix("run ")]
        return Answer(d, f"{why}{f' ({problem})' if problem else ''}")
    src = {"run": str(entry.get("run")), "date": str(entry.get("date")), "key": key, "signer": who}
    return Answer(d, f"PASS of run {src['run'][:8]}, {src['date']}, age {age}, signed by {who}, key {key[:16]}",
                  result, src)


WHY = {"cold": "a cold run reuses nothing", "not-listed": "this step is not reused",
       "no-signer": "no signature can be trusted", "no-inputs": "not every input could be hashed",
       "no-entry": "no usable entry for these inputs", "signature": "the entry's signature does not count",
       "names": "the entry is of another step or form", "key": "the entry is of other inputs",
       "verdict": "the entry is not a PASS", "record-only": "the entry never decides",
       "evidence": "the stored result is too weak", "doubt": "the mark was not lifted"}


def with_source(result: bytes, source: Mapping[str, str]) -> bytes:
    """The stored result file with `result.reused_from`, which the tool certificate carries on."""
    doc: object = json.loads(result)
    if not is_obj(doc) or not is_obj(doc.get("result")):
        raise ReuseError("the stored result is not a result file")
    return (canonical({**doc, "result": {**doc["result"], "reused_from": dict(source)}}) + "\n").encode()


def source_problem(result: Mapping[str, object]) -> str | None:
    """Why a certificate over this result file may not be written for a REUSED step, or None: it must name its
    source run."""
    res = result.get("result")
    src: object = res.get("reused_from") if is_obj(res) else None
    if not is_obj(src) or any(not isinstance(src.get(k), str) or not src[k] for k in ("run", "date", "key", "signer")):
        return "a reused step's certificate must name the run it came from (result.reused_from)"
    return None


# ----------------------------------------------------------------------------------- writing the ledger

def _place(p: Prepared) -> Path:
    if p.inputs is None:
        raise ReuseError(p.problem or "the inputs were not taken")
    return passledger.entry_path(p.root, p.name, passledger.key_of(p.inputs))


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _put_mark(at: Path, step: str, verdict: str, run: str) -> None:
    """A mark counts by its name. So it is made empty first: a full disk often still takes an empty file."""
    at.parent.mkdir(parents=True, exist_ok=True)
    at.touch()
    try:
        at.write_text(canonical({"step": PREFIX + step, "verdict": verdict, "run": run,
                                 "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")
    except OSError:
        pass                                 # the words are for the reader only


def mark_doubt(p: Prepared, verdict: str, run: str) -> str:
    """Leave the unsigned mark on this key. It can only force runs."""
    at = _side(_place(p), "doubt")
    _put_mark(at, p.step, verdict, run)
    return f"{p.step}: {verdict} marks these inputs; nothing is reused for them until the mark is lifted ({at.name})"


def _ledger_files(root: Path, step: str) -> tuple[str, list[Path]]:
    """(the start of the step's file names, every file of the ledger). A folder that cannot be listed is an error."""
    one = passledger.entry_path(root, PREFIX + step, "0" * 64)
    names = sorted(os.listdir(one.parent)) if one.parent.is_dir() else []
    return one.name.removesuffix(f"-{'0' * 64}.json"), [one.parent / n for n in names]


def step_marks(root: Path, step: str) -> list[Path]:
    """The marks on the whole step, one per run."""
    stem, files = _ledger_files(root, step)
    return [f for f in files if f.name.startswith(f"{stem}.") and f.name.endswith(".doubt")]


def _standing(marks: Sequence[Path]) -> str:
    """Why these marks on the whole step stand, for the reader. Only one that names a verdict was left by a failure. One
    without words, or an entry that was renamed on a full disk, does not tell whether its run still goes on."""
    said: set[str] = set()
    for m in marks:
        try:
            doc: object = json.loads(m.read_bytes())
        except (OSError, ValueError):
            doc = None
        verdict = doc.get("verdict") if is_obj(doc) and "schema" not in doc else None
        said.add("another run of the step is not finished or was stopped" if verdict == NOT_ENDED else
                 "the mark on the whole step was not lifted" if isinstance(verdict, str) else
                 "another run of the step is not finished, was stopped, or did not pass on a full disk")
    return "; ".join(sorted(said))


def _entries(root: Path, step: str) -> list[Path]:
    stem, files = _ledger_files(root, step)
    return [f for f in files if re.fullmatch(re.escape(stem) + r"-[0-9a-f]{64}\.json", f.name)]


@dataclass
class StepMark:
    """The mark of one run on a whole step. Each run sets and removes its own, so two at a time do not meet."""
    root: Path
    step: str
    run: str
    at: Path | None = None                   # None: not set
    entry: Path | None = None                # the entry that was renamed to the mark


def _set(m: StepMark, verdict: str) -> None:
    """Set the mark or bring its words up to date. Raises OSError when it cannot be set and no entry can be renamed."""
    if m.entry is not None:
        return                               # its content is the entry, which `release` may have to put back
    stem, _ = _ledger_files(m.root, m.step)
    at = passledger.ledger_dir(m.root) / f"{stem}.{m.run}.doubt"
    try:
        _put_mark(at, m.step, verdict, m.run)
    except OSError:
        if not at.exists():                  # a mark that stands is enough, whatever its words
            entry = next(iter(_entries(m.root, m.step)), None)
            if entry is None:
                raise
            entry.replace(at)
            m.entry = entry
    m.at = at


def begin(root: Path, step: str, run: str) -> StepMark:
    """Before a listed step runs: mark the whole step, so that a failure counts even if nothing can be written
    afterwards, or nobody is left to write it. Raises ReuseError when this run's mark cannot be set while the ledger
    holds an entry of the step or a mark on it: a failure would then be followed by the reuse of the older PASS. The
    mark of another run may be that entry, renamed; that run gives it its name back when it passes."""
    m = StepMark(root, step, run)
    try:
        if passledger.ledger_dir(root).is_dir():         # else there is nothing to take out of use
            _set(m, NOT_ENDED)
    except passledger.LedgerError:
        pass                                 # no entry is ever read from such a place
    except OSError as e:
        try:                                 # one listing for both: another run may rename between two
            stem, files = _ledger_files(root, step)
            held = any(re.fullmatch(re.escape(stem) + r"(-[0-9a-f]{64}\.json|\..*\.doubt)", f.name) for f in files)
        except OSError:
            held = True
        if held:
            raise ReuseError(f"the pass ledger holds a verdict of {step} or the mark of another run, and cannot be "
                             f"changed ({e}); if the step failed now, a later run could still reuse that verdict") from e
    return m


def release(m: StepMark) -> None:
    """Take this run's mark on the whole step away; an entry that was renamed to it gets its name back."""
    if m.at is not None:
        if m.entry is None or m.entry.exists():
            m.at.unlink(missing_ok=True)
        else:
            m.at.replace(m.entry)
    m.at = m.entry = None


def failed(m: StepMark, p: Prepared | None, verdict: str) -> str:
    """The step ran and ended other than PASS: mark its key. When the key is not known, or its mark cannot be
    written, the mark on the whole step stays. Returns a note; raises OSError when neither mark can be set."""
    why = "it ran without a copy, so its inputs are not known"
    if p is not None:
        try:
            if p.inputs is None:             # an unsigned run does not take them before it needs them
                p.inputs = collect(p, p.tree)
            note = mark_doubt(p, verdict, m.run)
            release(m)
            return note
        except Exception as e:   # noqa: BLE001  (whatever goes wrong: the wider mark)
            why = f"its inputs could not be marked: {type(e).__name__}: {e}"
    _set(m, verdict)
    return (f"{m.step}: {verdict} marks the whole step ({why}); nothing is reused for it until the mark is lifted "
            f"({m.at.name if m.at is not None else ''})")


def _nonpass_before(at: Path) -> bool:
    """Whether this key ever had another verdict than PASS, as far as the ledger shows. What cannot be read counts."""
    if _side(at, "doubt").exists():
        return True
    if not at.is_file():
        return False
    try:
        doc: object = json.loads(at.read_bytes())
    except (OSError, ValueError):
        return True
    return not is_obj(doc) or doc.get("verdict") != "PASS" or doc.get("nonpass") is not False


def record(p: Prepared, verdict: str, run: str) -> str:
    """Sign and store the verdict; a PASS only with a result strong enough to be a source. Returns a note."""
    at = _place(p)
    fields: dict[str, object] = {"run": run, "nonpass": verdict != "PASS" or _nonpass_before(at)}
    if verdict == "PASS":
        if p.result is None:
            return f"{p.step}: not kept for reuse: the step left no result"
        weak = p.spec.weakness(p.result, p.tree)
        if weak is not None:
            return f"{p.step}: not kept for reuse: {weak}"
        _write(_side(at, "result"), p.result)
        fields["result_sha256"] = hashlib.sha256(p.result).hexdigest()
    done, why = passledger.record(p.root, p.name, p.inputs or [], verdict, fields=fields)
    if done is None:
        return f"{p.step}: {why}"
    if verdict != "PASS":
        return f"{p.step}: {verdict} recorded"
    held = "the mark on these inputs was not lifted" if fields["nonpass"] else _standing(step_marks(p.root, p.step))
    return f"{p.step}: PASS " + (f"recorded, but it is no source: {held}" if held else "kept for reuse")


def lift(root: Path, step: str, key: str | None, by: str, reason: str) -> list[str]:
    """Take a marked key out of use: its entry, result and mark go to <ledger>/lifted/ with a line saying who and
    why. Without a key: the marks on the whole step, and every entry of the step that has no doubt of its own (a key
    with one keeps it). Nothing becomes reusable by this; the next signed run has to pass and record afresh."""
    if not by.strip() or not reason.strip():
        raise ReuseError("lifting a mark needs a name and a reason")
    if key is not None:
        at = passledger.entry_path(root, PREFIX + step, key)
        found = [q for q in (at, sign.sig_path(at), _side(at, "result"), _side(at, "doubt")) if q.exists()]
        if not found:
            raise ReuseError(f"no entry and no mark of {step} under key {key}")
    else:
        marks = step_marks(root, step)
        if not marks:
            raise ReuseError(f"no mark on the whole step {step}")
        at = marks[0]
        found = [q for e in _entries(root, step) if not _nonpass_before(e)
                 for q in (e, sign.sig_path(e), _side(e, "result")) if q.exists()] + marks   # the marks go last
    now = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    away = at.parent / "lifted" / f"{at.stem}-{now}"
    away.mkdir(parents=True)
    with open(at.parent / "lifted" / "log.jsonl", "a", encoding="utf-8") as log:   # before anything is moved
        log.write(canonical({"step": step, "key": key or "the whole step", "by": by, "reason": reason, "date": now,
                             "files": [q.name for q in found]}) + "\n")
    for q in found:
        q.replace(away / q.name)
    return [q.name for q in found]


def main(argv: Sequence[str] | None = None) -> int:
    """python -m custodes_cert.stepreuse lift --step STEP [--key KEY] --by NAME --reason TEXT [--root DIR]"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.stepreuse", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    li = sub.add_parser("lift", help="lift the mark a verdict other than PASS left on a key or on a whole step")
    for name in ("--step", "--by", "--reason"):
        li.add_argument(name, required=True)
    li.add_argument("--key", help="the marked key; without it, the marks on the whole step are lifted")
    li.add_argument("--root", default=".", help="the checkout")
    a = ap.parse_args(argv)
    try:
        moved = lift(Path(a.root).resolve(), a.step, a.key, a.by, a.reason)
    except (ReuseError, passledger.LedgerError, OSError) as e:
        print(f"not lifted: {e}")
        return 1
    print("lifted, moved aside: " + ", ".join(moved))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
