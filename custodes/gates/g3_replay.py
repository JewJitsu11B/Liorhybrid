"""G3: independent replay.

Every declaration the target defines is exported, with its full dependency closure down to the
axioms, in lean4export format (driver `replay/ExportModules.lean`, which unlike `leanexport`'s default
also exports internal and private names). The export is then checked three ways:

1. Python reads the export: every root (declaration defined by the unit) must be present, and the
   axioms in the closure must be ⊆ {propext, Classical.choice, Quot.sound}.
2. `leanchecker --from-export`: Lean's own kernel replays the export into an empty environment
   (catches an environment altered after elaboration, e.g. `debug.skipKernelTC`).
3. `nanoda_bin`: an independent kernel (Rust), permitted axioms = the three above, Nat/String
   literal extensions on. It must report "no typechecker errors", and the number of declarations
   it checked must equal the number in the export.

Target section:
    [replay]
    library = true            # all modules of [lean].libs (project mode)
    certs = true              # every certificate in [certs].dirs, as emitted for the kernel runner
    files = ["a/*.lean"]      # standalone files, each compiled as its own module
    pin_file = "pins.toml"    # test hook (fixtures only): read pins from this file instead of replay/binaries.toml
    path_prepend = "bin"      # test hook (fixtures only): this folder first on PATH inside every `lake env` shell
    [replay.tamper]           # test hook (fixtures only): alter every export after it is written
    from = "…"; to = "…"      #   rewrite one Nat literal (A01)
    drop = "a.b"              #   delete one declaration (A02)
Before any of that, the binaries G3 runs (lean, leanchecker, nanoda_bin) are hashed and compared with
`replay/binaries.toml` for the host project's toolchain, and so is the `lean` that a `lake env` shell finds
first on PATH (A05: Lake puts package bin folders before the toolchain); an unpinned or mismatched binary is a
finding and no unit is replayed.
1a. Cross-check (no shared code with the exporter): `replay/OleanDigest.lean`, compiled once per run with the
   pinned toolchain, reads the unit's .olean environment and prints every root and every constant of its
   closure with a Merkle sha256 of its type and value; `digest_export` computes the same function from the
   export as the kernels read it. A declaration missing on either side, or a differing kind, type hash or
   value hash, is a finding ("export differs from .olean: ...").
4. Path B, no exporter: `leanchecker` replays the unit's modules straight from their .olean files (Lean's
   elaborator output), so an exporter bug or an export altered after writing cannot reach this kernel. In
   an ordinary run each module is replayed in default mode (its own constants; imports loaded and trusted).
   leanchecker's default mode expands a name to every module on LEAN_PATH that it prefixes and replays them
   as parallel tasks (LeanChecker.lean, checkOlean), so calling it once per module replayed an aggregate
   module's whole subtree again (`Custodes.Topology.HP2` with its 70 chunks: over 40 GB, 17 December 2026).
   One call now names the unit's top-level prefixes, parallelism is bounded by LEAN_NUM_THREADS, and the
   modules it reports replaying (`--verbose`) must include every module of the unit. A release run
   (`--release`, passed by the runner) keeps default mode and needs every imported declaration certified
   (step 5 below; decision 6 as amended, 17 December 2026). `--fresh-closure`, a manual audit never passed
   by the runner, the battery or the self-test, replays the unit's whole import closure, Mathlib included, with one `leanchecker --fresh` call
   (about 1,250 s and 5.5 GB per certificate, measured 17 December 2026). Every call
   names at least one module (a bare leanchecker replays everything on LEAN_PATH: 42.8 GB on 16 December
   2026), runs with `env -i`, an explicit LEAN_PATH and the pinned toolchain first on PATH, under a memory cap.
Steps 2 and 3 run at the same time, each in its own fresh process; the verdict is the same as running them
one after the other. Units (the library, each batch of files, each certificate) run in a pool of 3, every
exporter, digest and kernel process in its own memory-capped scope, each unit in its own folder and report;
reports are merged in unit order, so the verdict per unit is the same as in a sequential run. Every capped
process takes its cap from one 40G budget shared across units (BUDGET), so the caps running at once never
sum past 40G: one path B default-mode call at 24G beside kernels at 12G, or three --fresh calls at 13G. A checker killed by a signal (memory
cap, OOM killer, timeout) is a finding worded "killed by signal N ... not a kernel verdict", never a PASS.
Every unit gets a timing note (build and export, each kernel, the whole unit), so a slow unit can be named.
After both kernels, every unit leaves a run record (custodes.g3run/1: unit, roots, declarations, sha256 of the
export both kernels read, both kernel verdicts as found, mode, toolchain, lake-manifest revisions, nanoda
sha256, time) in $CUSTODES_ALEXANDRIA/g3_runs (default ~/.cache/custodes/alexandria/g3_runs), never inside
the checkout, for the Cert Library; failing to write it is a NOTE, never a change of verdict.
5. Declaration certificates (custodes.declcert/1, python/custodes_cert/declcert.py). While the kernels run,
   `export_deps` reads each declaration's direct dependencies from the export (constants named in its type
   and value; an inductive block's types, constructors and recursor rules together, minus the block's own
   names; a Nat or String literal counts as a reference to Nat or String). When both kernels PASS and the
   unit has no finding (cross-check, roots and axioms included), every closure declaration gets a key: sha256
   of its name, kind, type and value hash, the toolchain, the lean/leanchecker/nanoda_bin pins and the keys of
   its direct dependencies, computed in dependency order (blocks and cycles share one node), so a change to
   any dependency changes every key above it. The unit's bundle goes to
   $CUSTODES_ALEXANDRIA/decls/<closure_sha256>.jsonl (never inside the checkout), signed under
   custodes.declcert/1 when a signing key is configured, otherwise written unsigned with a NOTE. A release run,
   after all units, loads only the bundles written in THIS run (a run id in the signed header; it never
   accepts an older certificate, A30) whose signatures verify against keys/allowed_signers and whose keys
   recompute, and requires every declaration of every unit's imported cone (closure minus roots) to be
   certified under the key computed in this run: "release: imported declarations not certified: N of M, e.g.
   X", "release: declaration bundle not signed: ...". Other runs write bundles and only NOTE.
   Test hooks (fixtures only): [replay] release = true (a release run without the flag), signers_root = "dir"
   (verify against dir/keys/allowed_signers instead of the checkout's).
6. nanoda threads (v0.1.8.1 step 18): nanoda's `num_threads` comes from the memory-budget reservation of the run
   (`nanoda_threads`: one thread per 3 GB reserved, at most 12 in all, split over the units running at once).
   Same checker, same exports; the thread count is not part of any reuse key, since it does not change the verdict.
7. The pass ledger (v0.1.8.1 step 18; python/custodes_cert/passledger.py): an ordinary default-mode run on a real
   target records its verdict (PASS, FAIL or ERROR) as a signed entry keyed by the tree hash, the pinned binaries,
   the toolchain, G3's own code, the target configuration and the mode. With CUSTODES_G3_LEDGER=reuse (set by the
   advanced self-test) a PASS entry for exactly the current key is taken instead of running, shown as REUSED;
   anything else runs. Never in a release run, a --fresh-closure audit, a G0 fixture target or a cold run.
Exit codes: 0 PASS, 1 REJECT, 2 ERROR. A unit that cannot be exported or checked is a finding,
never a pass. A [replay] section that selects nothing is a REJECT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from array import array
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GATES, GateError, Report, Table,  # noqa: E402
                          Target, lib_modules, load_target, main_wrapper, run, toml_loads)

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import declcert, passledger, reuse, sign  # noqa: E402

# A Lean name as lean4export spells it: its components, strings and numbers, outermost first.
Name = tuple[str | int, ...]

_TOOLS: dict[tuple[str, str], str] = {}


def tool(host: Path, name: str) -> str:
    """Path of a toolchain binary for the project at `host` (its lean-toolchain), via elan."""
    key = (str(host), name)
    if key not in _TOOLS:
        r = run(["elan", "which", name], host, 120)
        path = r.stdout.strip()
        if r.returncode != 0 or not path or not Path(path).exists():
            raise GateError(f"{name} not found in the toolchain of {host}: {(r.stdout + r.stderr)[-300:]}")
        _TOOLS[key] = path
    return _TOOLS[key]
DRIVER = GATES / "replay" / "ExportModules.lean"
PINS = GATES / "replay" / "binaries.toml"
PINNED = ("lean", "leanchecker", "nanoda_bin")


def check_pins(host: Path, pin_file: Path, rep: Report) -> bool:
    """Hash every binary G3 runs for `host` and compare with the pins for its toolchain. False on any
    finding (the caller then replays nothing)."""
    tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
    pins: Table | None = toml_loads(pin_file.read_text(encoding="utf-8")).get(tc)
    if not isinstance(pins, dict):
        rep.fail(f"no binary pins for toolchain {tc} in {pin_file.name}; G3 runs only pinned checkers")
        return False
    ok = True
    seen: list[str] = []
    for name in PINNED:
        got = hashlib.sha256(Path(tool(host, name)).read_bytes()).hexdigest()
        want = pins.get(name)
        if want is None:
            rep.fail(f"binary not pinned: {name} (toolchain {tc}, sha256 {got})")
            ok = False
        elif got != want:
            rep.fail(f"binary hash mismatch: {name}: sha256 {got}, pinned {want}")
            ok = False
        seen.append(f"{name} {got[:12]}")
    # A05: the `lean` a `lake env` shell actually runs (Lake puts every package's .lake/build/bin before the
    # toolchain, so a project can shadow it; so can anything earlier on PATH) must be the pinned one too.
    want = pins.get("lean")
    r = run(["lake", "env", "sh", "-c", f"{_env_with(None)}command -v lean"], host, 600)
    resolved = r.stdout.strip()
    if r.returncode != 0 or not resolved or not Path(resolved).is_file():
        rep.fail(f"binary hash mismatch: lean: no lean resolves on PATH under lake env ({resolved!r})")
        ok = False
    elif want is not None:
        got = hashlib.sha256(Path(resolved).read_bytes()).hexdigest()
        if got != want:
            rep.fail(f"binary hash mismatch: lean: {resolved} (first on PATH under lake env): sha256 {got}, "
                     f"pinned {want}")
            ok = False
    if ok:
        rep.note(f"pinned binaries for {tc}: " + ", ".join(seen))
    return ok
DECL_KINDS = ("def", "thm", "axiom", "opaque", "quot", "inductive")
OLEAN_THREADS = 2           # default mode: replays at once (LEAN_NUM_THREADS); 8.6 GB measured on HP2.Cycle
OLEAN_CAP_DEFAULT = "24G"   # measured peak 15.0 GiB for the 69-module library (IC 4, 17 Dec 2026)
OLEAN_CAP_FRESH = "13G"     # --fresh-closure (manual audit only): about 5.5 GB measured per certificate closure
OLEAN_TIMEOUT = 7200
UNIT_JOBS = 3               # units (library, file batches, certificates) checked at once
KERNEL_CAP = "12G"          # leanchecker --from-export and nanoda_bin, each
EXPORT_CAP = "24G"          # the exporter and OleanDigest, each (15.6 GB peak seen on the library unit)
DIGEST_CAP = EXPORT_CAP
MEMORY_BUDGET_G = 40        # the caps of all capped processes running at once never sum to more than this
# (the runner's 40G scope cap does not hold these: each systemd-run --scope is a scope of its own)
# test hook (fixtures only, [replay] path_prepend): a folder put first on PATH inside every `lake env` shell
_PATH_PREPEND: list[str] = []
# the pin file of this run (replay/binaries.toml, or the [replay] pin_file test hook); declaration keys carry its pins
_PIN_FILE: list[Path] = []


class _Budget:
    """Memory budget shared by every capped process of a G3 run, across units: a process starts only once its
    cap fits in what is left of MEMORY_BUDGET_G, so concurrent caps can never overcommit the 40G a G3 step is
    given (each cap is at most the budget, so every process eventually starts)."""

    def __init__(self, total_g: int) -> None:
        self.free = total_g
        self.total = total_g
        self.cv = threading.Condition()

    def take(self, cap: str) -> "_Held":
        g = int(cap.rstrip("G"))
        if g > self.total:
            raise GateError(f"memory cap {cap} exceeds the G3 budget of {self.total}G")
        return _Held(self, g)


class _Held:
    def __init__(self, b: _Budget, g: int) -> None:
        self.b, self.g = b, g

    def __enter__(self) -> None:
        with self.b.cv:
            self.b.cv.wait_for(lambda: self.b.free >= self.g)
            self.b.free -= self.g

    def __exit__(self, *exc: object) -> None:
        with self.b.cv:
            self.b.free += self.g
            self.b.cv.notify_all()


BUDGET = _Budget(MEMORY_BUDGET_G)


def rc_reason(tool_name: str, rc: int, what: str, cap: str, out: str) -> str:
    """Why a checker process did not accept. A negative return code is a signal (memory cap, OOM killer or
    timeout), never a kernel verdict: it is still a finding, worded so it is not mistaken for a rejection."""
    if rc < 0:
        return (f"{tool_name} killed by signal {-rc} on {what} (memory cap MemoryMax={cap} or timeout; "
                f"not a kernel verdict)")
    return f"{tool_name} rejects {what} (rc {rc}): {out.strip()[-400:]}"


def _cap(cmd: list[str], cap: str) -> list[str]:
    """`cmd` in its own memory-capped scope, when systemd-run is available."""
    if shutil.which("systemd-run"):
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={cap}", *cmd]
    return cmd


def _cap_prefix(cap: str) -> str:
    """Shell prefix form of `_cap`."""
    return f"systemd-run --user --scope -q -p MemoryMax={cap} " if shutil.which("systemd-run") else ""


def lean_path(host: Path, extra: Path | None) -> str:
    """The LEAN_PATH Lake gives the project at `host`, plus `extra` (a folder of separately compiled modules)."""
    r = run(["lake", "env", "printenv", "LEAN_PATH"], host, 600)
    lp = r.stdout.strip()
    if r.returncode != 0 or not lp:
        raise GateError(f"cannot read LEAN_PATH of {host}: {(r.stdout + r.stderr)[-300:]}")
    return f"{lp}:{extra}" if extra else lp


def top_prefixes(modules: list[str]) -> list[str]:
    """The modules that no other module of the list prefixes (by name components): leanchecker's default mode
    replays every module a target prefixes, so these names cover the whole list, each module once."""
    ms = sorted(set(modules))
    return [m for m in ms if not any(o != m and m.startswith(o + ".") for o in ms)]


def replayed(out: str) -> set[str]:
    """Modules leanchecker --verbose reports replaying."""
    return {ln.split()[1] for ln in out.splitlines() if ln.startswith("replaying ") and len(ln.split()) >= 2}


def leanchecker_olean(host: Path, targets: list[str], lp: str, fresh: bool, cwd: Path) -> tuple[int, str, float]:
    """One leanchecker call on the .olean files of `targets`: (exit code, output, seconds)."""
    if not targets or (fresh and len(targets) != 1):
        raise GateError(f"refusing to run leanchecker on {targets!r} (default mode needs at least one module, "
                        "--fresh exactly one)")
    for module in targets:
        if not re.fullmatch(r"[A-Za-z_][\w.']*", module):
            raise GateError(f"refusing to run leanchecker without valid module names (got {module!r})")
    lc = tool(host, "leanchecker")
    env = {"PATH": f"{Path(lc).parent}:/usr/bin:/bin", "LEAN_PATH": lp, "HOME": str(Path.home()),
           "LANG": "C.UTF-8", "LEAN_NUM_THREADS": str(OLEAN_THREADS)}
    # the memory cap wraps the cleaned environment (systemd-run needs the session's bus; leanchecker gets
    # only PATH, LEAN_PATH, HOME and LANG)
    cmd = ["env", "-i", *[f"{k}={v}" for k, v in env.items()], lc, "--verbose", *(["--fresh"] if fresh else []),
           *targets]
    cap = OLEAN_CAP_FRESH if fresh else OLEAN_CAP_DEFAULT
    cmd = _cap(cmd, cap)
    with BUDGET.take(cap):
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=OLEAN_TIMEOUT)
        except subprocess.TimeoutExpired as e:
            raise GateError(f"leanchecker {' '.join(targets)}: timeout after {OLEAN_TIMEOUT}s") from e
        return r.returncode, r.stdout + r.stderr, time.monotonic() - t0


def check_olean(label: str, host: Path, modules: list[str], extra: Path | None, fresh: bool, rep: Report,
                workdir: Path) -> None:
    """Path B: replay `modules` from their .olean files; a rejection names the declaration."""
    lp = lean_path(host, extra)
    if fresh:
        # one root importing every module of the unit, compiled here; --fresh replays its whole closure once
        # beside the unit folder, not inside it: a certificate's unit folder is itself on LEAN_PATH, and
        # leanchecker names an .olean by the first LEAN_PATH entry containing it, so inside it the root would be
        # `olean_root.G3OleanRoot` ("Could not find any oleans for: G3OleanRoot")
        rd = workdir.parent / f"{workdir.name}.olean_root"
        rd.mkdir(exist_ok=True)
        compile_module(host, "".join(f"import {m}\n" for m in modules), "G3OleanRoot", rd, extra)
        targets = ["G3OleanRoot"]
        lp = f"{lp}:{rd}"
    else:
        targets = top_prefixes(modules)
    rc, out, secs = leanchecker_olean(host, targets, lp, fresh, workdir)
    done = replayed(out)
    mode = ("--fresh, whole closure" if fresh else
            f"default mode, {len(done)} module(s) replayed from {len(targets)} prefix(es), imports trusted, "
            f"LEAN_NUM_THREADS={OLEAN_THREADS}")
    if rc != 0:
        cap = OLEAN_CAP_FRESH if fresh else OLEAN_CAP_DEFAULT
        if rc < 0:
            rep.fail(f"{label}: " + rc_reason("leanchecker (olean)", rc, f"{' '.join(targets)} ({mode})", cap, out))
        else:
            rep.fail(f"{label}: leanchecker (olean) rejects {' '.join(targets)} (rc {rc}, {mode}): "
                     f"{out.strip()[-400:]}")
        return
    missing = sorted(set(modules) - done) if not fresh else ([] if "G3OleanRoot" in done else ["G3OleanRoot"])
    if missing:
        rep.fail(f"{label}: leanchecker (olean) did not replay {len(missing)} module(s) of the unit: "
                 f"{', '.join(missing[:5])}")
        return
    beyond = len(done - set(modules)) if not fresh else 0
    rep.note(f"{label}: leanchecker (olean, {mode}) accepts; {secs:.1f} s"
             + (f"; {beyond} module(s) beyond the unit share its prefixes and were replayed too" if beyond else ""))


def _env_with(extra_path: Path | None) -> str:
    """Shell prefix that appends `extra_path` to the Lake-provided LEAN_PATH (and applies the PATH test hook)."""
    hook = f'PATH="{_PATH_PREPEND[0]}:$PATH" ' if _PATH_PREPEND else ""
    return hook + (f'LEAN_PATH="$LEAN_PATH:{extra_path}" ' if extra_path else "")


def export_modules(host: Path, modules: list[str], extra_path: Path | None, out: Path,
                   roots: Path, timeout: int = 7200) -> None:
    cmd = (f'{_env_with(extra_path)}{_cap_prefix(EXPORT_CAP)}lean --run "{DRIVER}" "{roots}" '
           f'{" ".join(modules)} > "{out}"')
    with BUDGET.take(EXPORT_CAP):
        r = run(["lake", "env", "sh", "-c", cmd], host, timeout)
    if r.returncode != 0:
        tail = out.read_text(errors="replace")[-1500:] if out.exists() else ""
        raise GateError(f"export of {modules} failed (rc {r.returncode}): {(r.stderr + tail)[-1500:]}")


def scan_export(path: Path) -> dict[str, list[Name]]:
    """Names, declarations and axioms of a lean4export (format 3.x) file."""
    names: dict[int, Name] = {0: ()}
    decls: list[Name] = []
    axioms: list[Name] = []
    with open(path, encoding="utf-8") as f:
        meta: Table = json.loads(next(f))
        ver: str = meta.get("meta", {}).get("format", {}).get("version", "")
        if not ver.startswith("3."):
            raise GateError(f"unsupported export format {ver!r}")
        for line in f:
            if line.startswith('{"in"'):
                o: Table = json.loads(line)
                if "str" in o:
                    names[o["in"]] = names[o["str"]["pre"]] + (o["str"]["str"],)
                else:
                    names[o["in"]] = names[o["num"]["pre"]] + (o["num"]["i"],)
                continue
            if not line.startswith(tuple('{"%s"' % k for k in DECL_KINDS)):
                continue
            o = json.loads(line)
            (kind, body), = o.items()
            if kind == "inductive":
                for part in ("types", "ctors", "recs"):
                    decls += [names[x["name"]] for x in body[part]]
            else:
                decls.append(names[body["name"]])
                if kind == "axiom":
                    axioms.append(names[body["name"]])
    return {"decls": decls, "axioms": axioms}


def dotted(n: Name) -> str:
    return ".".join(str(c) for c in n)


# ------------------------------------------------ export versus .olean cross-check (mechanism 1, step 5.1)

DIGEST_DRIVER = GATES / "replay" / "OleanDigest.lean"
# (name, kind) -> (type digest, value digest or "-"); kinds as OleanDigest prints them
Digests = dict[Name, tuple[str, str, str]]


def _node(tag: str, kids: list[bytes], tail: str = "") -> bytes:
    """One Merkle node, exactly as `node` in replay/OleanDigest.lean: tag, child digests, own field."""
    return hashlib.sha256(tag.encode() + b"".join(kids) + tail.encode()).digest()


def digest_export(path: Path) -> Digests:
    """The Merkle digest of every declaration's type and value in a lean4export file, the same function
    OleanDigest computes from the .olean environment. mdata is transparent, letE's nondep flag ignored."""
    names: list[bytes] = [_node("N", [])]
    levels: list[bytes] = [_node("0", [])]
    exprs: list[bytes] = []
    out: Digests = {}

    def name_of(i: int, tbl: dict[int, Name]) -> Name:
        return tbl[i]

    tbl: dict[int, Name] = {0: ()}
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            o: Table = json.loads(line)
            if "in" in o:
                i: int = o["in"]
                if "str" in o:
                    s = o["str"]
                    d, tbl[i] = _node("S", [names[s["pre"]]], s["str"]), tbl[s["pre"]] + (s["str"],)
                else:
                    s = o["num"]
                    d, tbl[i] = _node("I", [names[s["pre"]]], str(s["i"])), tbl[s["pre"]] + (s["i"],)
                _put(names, i, d)
            elif "il" in o:
                if "succ" in o:
                    d = _node("1", [levels[o["succ"]]])
                elif "max" in o:
                    d = _node("2", [levels[x] for x in o["max"]])
                elif "imax" in o:
                    d = _node("3", [levels[x] for x in o["imax"]])
                else:
                    d = _node("4", [names[o["param"]]])
                _put(levels, o["il"], d)
            elif "ie" in o:
                _put(exprs, o["ie"], _expr_node(o, names, levels, exprs))
            else:
                (kind, body), = o.items()
                if kind == "inductive":
                    for part, k in (("types", "inductive"), ("ctors", "ctor"), ("recs", "rec")):
                        for x in body[part]:
                            val = "-"
                            if part == "recs":
                                val = _node("r", [_node("R", [names[r["ctor"]], exprs[r["rhs"]]], str(r["nfields"]))
                                                  for r in x["rules"]]).hex()
                            out[name_of(x["name"], tbl)] = (k, _at(exprs, x["type"]).hex(), val)
                elif kind in DECL_KINDS:
                    val = _at(exprs, body["value"]).hex() if "value" in body else "-"
                    out[name_of(body["name"], tbl)] = (kind, _at(exprs, body["type"]).hex(), val)
    return out


# name -> (its block: the names it shares a node with, itself included; its direct dependencies outside it)
DeclDeps = dict[Name, tuple[frozenset[Name], frozenset[Name]]]
_LITERAL_TYPES: dict[int, Name] = {-2: ("Nat",), -3: ("String",)}


def export_deps(path: Path) -> DeclDeps:
    """Direct dependencies of every declaration in a lean4export file (declcert, step 5): the constants named
    in its type and value (`const` and a `proj`'s structure); for an inductive block, in the types,
    constructors and recursor rules of all its members, one set for the block; a mutual `all` group of a
    definition is its block too. Names of the declaration's own block are removed. A Nat or String literal
    counts as a reference to Nat or String when the export declares them (the kernel's literal extensions
    type them through those). Beside digest_export, whose `const` node hashes a name only: the declaration
    key chains through these sets instead."""
    tbl: dict[int, Name] = {0: ()}
    off = array("q", [0])     # expression i's children are kids[off[i]:off[i + 1]]
    kids = array("q")
    ref = array("q")          # per expression: name index of the constant it names, -2/-3 a literal, -1 none
    entries: list[tuple[list[Name], list[Name], list[int]]] = []   # (declared here, block, expression roots)
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            o: Table = json.loads(line)
            if "in" in o:
                s = o["str"] if "str" in o else o["num"]
                tbl[o["in"]] = tbl[s["pre"]] + ((s["str"],) if "str" in o else (s["i"],))
            elif "il" in o:
                continue
            elif "ie" in o:
                if o["ie"] != len(ref):
                    raise GateError(f"export index {o['ie']} out of order (expected {len(ref)})")
                (k, v), = ((k, v) for k, v in o.items() if k != "ie")
                r: int = -1
                ch: tuple[int, ...] = ()
                if k == "const":
                    r = v["name"]
                elif k == "app":
                    ch = (v["fn"], v["arg"])
                elif k in ("lam", "forallE"):
                    ch = (v["type"], v["body"])
                elif k == "letE":
                    ch = (v["type"], v["value"], v["body"])
                elif k == "mdata":
                    ch = (v["expr"],)
                elif k == "proj":
                    r, ch = v["typeName"], (v["struct"],)
                elif k == "natVal":
                    r = -2
                elif k == "strVal":
                    r = -3
                elif k not in ("bvar", "sort"):
                    raise GateError(f"unknown expression node {k!r} in export")
                kids.extend(ch)
                off.append(len(kids))
                ref.append(r)
            else:
                (kind, body), = o.items()
                if kind == "inductive":
                    parts = [x for part in ("types", "ctors", "recs") for x in body[part]]
                    roots = [x["type"] for x in parts] + [rl["rhs"] for x in body["recs"] for rl in x["rules"]]
                    names = [tbl[x["name"]] for x in parts]
                    entries.append((names, names, roots))
                elif kind in DECL_KINDS:
                    me = tbl[body["name"]]
                    entries.append(([me], [me] + [tbl[x] for x in body.get("all", [])],
                                    [body["type"]] + ([body["value"]] if "value" in body else [])))
    declared = {n for here, _, _ in entries for n in here}
    out: DeclDeps = {}
    for here, block, roots in entries:
        seen: set[int] = set()
        stack = list(roots)
        found: set[Name] = set()
        while stack:
            e = stack.pop()
            if e in seen:
                continue
            seen.add(e)
            r = ref[e]
            if r >= 0:
                found.add(tbl[r])
            elif r in _LITERAL_TYPES and _LITERAL_TYPES[r] in declared:
                found.add(_LITERAL_TYPES[r])
            stack.extend(kids[off[e]:off[e + 1]])
        blk = frozenset(block)
        deps = frozenset(found - blk)
        for n in here:
            out[n] = (blk, deps)
    return out


def declcert_facts(path: Path) -> dict[Name, declcert.Facts]:
    """Kind, type and value hash (digest_export) and block and direct dependencies (export_deps) of every
    declaration of an export: the input of declcert.compute_keys."""
    digests = digest_export(path)
    deps = export_deps(path)
    missing = sorted((n for n in digests if n not in deps), key=dotted)
    if missing:
        raise GateError(f"no dependency entry for {len(missing)} declaration(s), e.g. {dotted(missing[0])}")
    return {n: declcert.Facts(k, t, v, *deps[n]) for n, (k, t, v) in digests.items()}


def _at(tbl: list[bytes], i: object) -> bytes:
    """`tbl[i]` for an index read from JSON."""
    if not isinstance(i, int):
        raise GateError(f"export index {i!r} is not an integer")
    return tbl[i]


def _put(tbl: list[bytes], i: int, d: bytes) -> None:
    if i != len(tbl):
        raise GateError(f"export index {i} out of order (expected {len(tbl)})")
    tbl.append(d)


def _expr_node(o: Table, names: list[bytes], levels: list[bytes], exprs: list[bytes]) -> bytes:
    (k, v), = ((k, v) for k, v in o.items() if k != "ie")
    if k == "bvar":
        return _node("b", [], str(v))
    if k == "sort":
        return _node("s", [levels[v]])
    if k == "const":
        return _node("c", [names[v["name"]], *[levels[u] for u in v["us"]]])
    if k == "app":
        return _node("a", [exprs[v["fn"]], exprs[v["arg"]]])
    if k in ("lam", "forallE"):   # binder name and info not hashed (the exporter shares nodes up to them)
        return _node("l" if k == "lam" else "p", [exprs[v["type"]], exprs[v["body"]]])
    if k == "letE":
        return _node("e", [exprs[v["type"]], exprs[v["value"]], exprs[v["body"]]])
    if k == "natVal":
        return _node("n", [], str(v))
    if k == "strVal":
        return _node("t", [], v)
    if k == "mdata":
        return _at(exprs, v["expr"])
    if k == "proj":
        return _node("j", [names[v["typeName"]], exprs[v["struct"]]], str(v["idx"]))
    raise GateError(f"unknown expression node {k!r} in export")


def read_olean_digests(path: Path) -> tuple[Digests, set[Name]]:
    """OleanDigest's output: digests per constant, and the set of roots."""
    out: Digests = {}
    roots: set[Name] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        nm, tag, kind, ty, val = line.split("\t")
        n: Name = tuple(json.loads(nm))
        out[n] = (kind, ty, val)
        if tag == "R":
            roots.add(n)
    return out, roots


def cross_check(label: str, export: Path, olean_digests: Path, roots: list[Name], rep: Report,
                known: Digests | None = None) -> None:
    """Compare the export (as the kernels read it) with the .olean environment, constant by constant.

    With `known` (the Library Builder: declarations the Cert Library certifies, kind and hashes from their
    bundle lines), OleanDigest did not walk below them; an export declaration outside the .olean list is then
    accepted only if it is known with equal kind, type hash and value hash. The caller must also check that
    every such declaration's recomputed key equals its Library key: that chain is what shows nothing below a
    known declaration is missing from the export."""
    want, want_roots = read_olean_digests(olean_digests)
    got = digest_export(export)
    matched = 0
    if known:
        bad = 0
        for n in [n for n in got if n not in want and n in known]:
            if got[n] != known[n]:
                bad += 1
                if bad <= 5:
                    rep.fail(f"{label}: export differs from its Library certificate: {dotted(n)}")
                continue
            want[n] = got[n]
            matched += 1
        if bad > 5:
            rep.fail(f"{label}: export differs from its Library certificates: {bad - 5} further declarations")
    if not want:
        rep.fail(f"{label}: export differs from .olean: the .olean digest list is empty")
        return
    if set(roots) != want_roots:
        rep.fail(f"{label}: export differs from .olean: roots list ({len(roots)} exported, "
                 f"{len(want_roots)} in the .olean)")
    missing = sorted((n for n in want if n not in got), key=dotted)
    if missing:
        rep.fail(f"{label}: export differs from .olean: missing from export: {len(missing)} declaration(s), "
                 f"e.g. {dotted(missing[0])}")
    extra = sorted((n for n in got if n not in want), key=dotted)
    if extra:
        rep.fail(f"{label}: export differs from .olean: not in the .olean closure: {len(extra)} declaration(s), "
                 f"e.g. {dotted(extra[0])}")
    shown = 0
    for n in sorted(want.keys() & got.keys(), key=lambda n: (n not in want_roots, dotted(n))):   # roots first
        (wk, wt, wv), (gk, gt, gv) = want[n], got[n]
        for what, a, b in (("kind", wk, gk), ("type hash", wt, gt), ("value hash", wv, gv)):
            if a != b:
                shown += 1
                if shown <= 5:
                    rep.fail(f"{label}: export differs from .olean: {what} of {dotted(n)}")
    if shown > 5:
        rep.fail(f"{label}: export differs from .olean: {shown - 5} further differences")
    if not (missing or extra or shown) and set(roots) == want_roots:
        lib = f", {matched} of them through their Library certificates" if known else ""
        rep.note(f"{label}: export agrees with .olean on {len(want)} declarations (type and value hashes){lib}")


_DIGEST_BIN: dict[str, Path] = {}


def digest_binary(host: Path, workdir: Path) -> Path:
    """Compile OleanDigest.lean once per toolchain with that toolchain's pinned lean and its leanc."""
    lean_bin = tool(host, "lean")
    if lean_bin not in _DIGEST_BIN or not _DIGEST_BIN[lean_bin].is_file():
        d = Path(tempfile.mkdtemp(prefix="olean-digest-", dir=workdir))
        c, exe, src = d / "OleanDigest.c", d / "OleanDigest", d / "OleanDigest.lean"
        shutil.copyfile(DIGEST_DRIVER, src)
        r = run([lean_bin, "-c", str(c), str(src)], d, 600)
        if r.returncode != 0:
            raise GateError(f"compile of OleanDigest.lean failed: {(r.stdout + r.stderr)[-1500:]}")
        r = run([str(Path(lean_bin).parent / "leanc"), str(c), "-o", str(exe)], d, 600)
        if r.returncode != 0 or not exe.is_file():
            raise GateError(f"link of OleanDigest failed: {(r.stdout + r.stderr)[-1500:]}")
        _DIGEST_BIN[lean_bin] = exe
    return _DIGEST_BIN[lean_bin]


def olean_digests(host: Path, modules: list[str], extra: Path | None, out: Path, workdir: Path,
                  known: Path | None = None) -> None:
    """OleanDigest over `modules`; with `known` (a names file) the closure walk stops at those declarations,
    which the caller must then match through cross_check(known=...)."""
    exe = digest_binary(host, workdir)
    kn = f'--known "{known}" ' if known is not None else ""
    cmd = f'{_env_with(extra)}{_cap_prefix(DIGEST_CAP)}"{exe}" {kn}{" ".join(modules)} > "{out}"'
    with BUDGET.take(DIGEST_CAP):
        r = run(["lake", "env", "sh", "-c", cmd], host, 7200)
    if r.returncode != 0:
        raise GateError(f"OleanDigest of {modules[:3]} failed (rc {r.returncode}): {r.stderr[-1500:]}")


def _timed(cmd: list[str], cwd: Path, cap: str | None = None) -> tuple[subprocess.CompletedProcess[str], float]:
    cap = cap or KERNEL_CAP          # read at call time: the Library Builder lowers the caps for a run
    with BUDGET.take(cap):
        t0 = time.monotonic()
        r = run(cmd, cwd, 7200)
        return r, time.monotonic() - t0


def apply_tamper(label: str, export: Path, tamper: Table) -> None:
    """Test hook (fixtures only): alter the finished export, as an attacker between writing and reading would.
    `from`/`to` rewrite one Nat literal (A01); `drop` deletes the declaration of that dotted name (A02)."""
    src = export.read_text(encoding="utf-8")
    if "from" in tamper:
        pat = f'"natVal":"{tamper["from"]}"'
        if pat not in src:
            raise GateError(f"{label}: tamper pattern {pat} not in export")
        src = src.replace(pat, f'"natVal":"{tamper["to"]}"')
    if "drop" in tamper:
        names: dict[int, Name] = {0: ()}
        kept: list[str] = []
        dropped = 0
        for line in src.splitlines(keepends=True):
            if line.startswith('{"in"'):
                o: Table = json.loads(line)
                s = o.get("str") or o["num"]
                names[o["in"]] = names[s["pre"]] + (s.get("str", s.get("i")),)
            elif line.startswith(tuple('{"%s"' % k for k in DECL_KINDS if k != "inductive")):
                (_, body), = json.loads(line).items()
                if dotted(names[body["name"]]) == tamper["drop"]:
                    dropped += 1
                    continue
            kept.append(line)
        if dropped != 1:
            raise GateError(f"{label}: tamper drop {tamper['drop']!r} matched {dropped} declarations")
        src = "".join(kept)
    export.write_text(src, encoding="utf-8")


RUN_RECORD_SCHEMA = "custodes.g3run/1"


def run_record_dir() -> Path:
    """Where G3 run records go: $CUSTODES_ALEXANDRIA/g3_runs, default ~/.cache/custodes/alexandria/g3_runs."""
    base = os.environ.get("CUSTODES_ALEXANDRIA") or str(Path.home() / ".cache" / "custodes" / "alexandria")
    return Path(base).expanduser().resolve() / "g3_runs"


def _git_commit(where: Path) -> str:
    r = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True,
                       timeout=60, check=False)
    head = r.stdout.strip() if r.returncode == 0 else "unknown"
    d = subprocess.run(["git", "-C", str(where), "status", "--porcelain"], capture_output=True, text=True,
                       timeout=120, check=False)
    return head + ("+dirty" if d.returncode == 0 and d.stdout.strip() else "")


def _manifest_commits(host: Path) -> dict[str, str]:
    """name -> rev of every package in the host's lake-manifest.json (Mathlib, Physlib, ...)."""
    try:
        man: Table = json.loads((host / "lake-manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    pkgs: list[Table] = man.get("packages", [])
    for p in pkgs:
        out[str(p["name"])] = str(p["rev"])
    return out


def write_run_record(rep: Report, *, label: str, export: Path, host: Path, roots: list[Name], decls: list[Name],
                     leanchecker: str, nanoda: str, mode: str, seconds: float) -> None:
    """The Cert Library's G3 run record (custodes.g3run/1, docs/plans/ALEXANDRIA_INVENTORY.md section 3), one
    per unit, after both kernels finished. closure_sha256 is the sha256 of the export file both kernels read.
    Kernel verdicts are recorded as found (PASS, FAIL, KILLED (signal N)). Written outside the checkout only;
    any failure to write is a NOTE and never changes G3's verdict."""
    try:
        out_dir = run_record_dir()
        if out_dir == CUSTODES.resolve() or CUSTODES.resolve() in out_dir.parents:
            rep.note(f"{label}: G3 run record not written: {out_dir} is inside the checkout")
            return
        h = hashlib.sha256()
        with open(export, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        closure = h.hexdigest()
        tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
        rec: Table = {
            "schema": RUN_RECORD_SCHEMA, "unit": label, "closure_sha256": closure,
            "commit": _git_commit(CUSTODES), "leanchecker": leanchecker, "nanoda": nanoda,
            "mode": mode, "toolchain": tc, "packages": _manifest_commits(host),
            "nanoda_sha256": hashlib.sha256(Path(tool(host, "nanoda_bin")).read_bytes()).hexdigest(),
            "roots": sorted(dotted(n) for n in roots), "decl_count": len(decls),
            "decls": sorted(dotted(n) for n in decls), "seconds": round(seconds, 1),
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:60]
        path = out_dir / f"{rec['date'].replace(':', '')}-{slug}-{closure[:16]}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)
        rep.note(f"{label}: G3 run record {path.name} (closure sha256 {closure[:16]}, leanchecker {leanchecker}, "
                 f"nanoda {nanoda})")
    except Exception as e:  # noqa: BLE001 - a record is a by-product; never a verdict
        rep.note(f"{label}: G3 run record not written: {type(e).__name__}: {e}")


@dataclass
class UnitCone:
    """A unit's imported cone as this run computed it, and the bundle this run wrote for the unit."""
    label: str
    cone: dict[Name, str]        # closure minus roots: name -> declaration key (empty if no keys)
    bundle: Path | None          # the bundle written in this run, None if none was
    why: str                     # why there is no bundle ("" when there is one)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pins(tc: str) -> dict[str, str]:
    """The binary pins of toolchain `tc` from this run's pin file (empty if none)."""
    pin_file = _PIN_FILE[0] if _PIN_FILE else PINS
    tbl: object = toml_loads(pin_file.read_text(encoding="utf-8")).get(tc)
    return {str(k): str(v) for k, v in cast(Table, tbl).items()} if isinstance(tbl, dict) else {}


def certify_unit(rep: Report, *, label: str, export: Path, host: Path, roots: list[Name],
                 facts: dict[Name, declcert.Facts] | BaseException, leanchecker: str, nanoda: str, mode: str,
                 run_id: str) -> UnitCone:
    """Write the unit's declaration bundle (custodes.declcert/1) if both kernels passed and the unit has no
    finding; sign it when a signing key is configured. Never changes the unit's verdict: a bundle that cannot
    be written or signed is a NOTE here, and a finding only in a release run (release_cone)."""
    if leanchecker != "PASS" or nanoda != "PASS" or rep.findings:
        return UnitCone(label, {}, None, "the unit did not pass both kernels and the cross-check")
    if isinstance(facts, BaseException):
        rep.note(f"{label}: declaration bundle not written: {type(facts).__name__}: {facts}")
        return UnitCone(label, {}, None, f"no declaration facts ({facts})")
    t0 = time.monotonic()
    cone: dict[Name, str] = {}
    try:
        tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
        pins = _pins(tc)
        keys = declcert.compute_keys(facts, tc, pins)
        rootset = set(roots)
        cone = {n: k for n, k in keys.items() if n not in rootset}
        header: Table = {
            "unit": label, "run": run_id, "toolchain": tc, "pins": {p: pins[p] for p in declcert.PIN_NAMES},
            "packages": _manifest_commits(host), "closure_sha256": _sha256_file(export),
            "leanchecker": leanchecker, "nanoda": nanoda, "mode": mode,
            "roots": sorted(dotted(n) for n in roots), "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        path = declcert.write_bundle(declcert.bundle_dir(CUSTODES), CUSTODES, header, facts, keys)
    except (declcert.DeclCertError, OSError, KeyError) as e:
        rep.note(f"{label}: declaration bundle not written: {e}")
        return UnitCone(label, cone, None, str(e))
    try:
        key = sign.signing_key(CUSTODES)
        sign.sign(path, key, "declcert")
        signed = f"signed with {key.name} ({sign.NAMESPACES['declcert']})"
    except sign.SignError as e:
        signed = f"unsigned: {e}"
    rep.note(f"{label}: declaration bundle {path.name}: {len(keys)} declarations ({len(cone)} imported, "
             f"{len(set(keys.values()))} key nodes), {signed}; {time.monotonic() - t0:.1f} s")
    return UnitCone(label, cone, path, "")


def merge_reports(rep: Report, reps: list[Report]) -> None:
    """Fold the per-unit reports into the gate's report: findings, notes AND reused units (a dropped reused
    list would print a reused verdict as PASS: A27)."""
    for r in reps:
        rep.findings += r.findings
        rep.notes += r.notes
        rep.reused += r.reused


def kernel_copy(export: Path, workdir: Path) -> tuple[Path, str]:
    """The private, read-only copy of the export that the key is taken over and both kernels read (A26)."""
    copy = workdir / "kernel-export.ndjson"
    if copy.exists():
        os.chmod(copy, 0o644)
    shutil.copyfile(export, copy)
    os.chmod(copy, 0o444)
    return copy, _sha256_file(copy)


def copy_unchanged(copy: Path, sha: str, label: str, rep: Report) -> bool:
    """After the kernels: the copy must still hash to what the reuse key and the verdict were taken over."""
    now = _sha256_file(copy)
    if now != sha:
        rep.fail(f"{label}: export hash changed during replay ({sha[:12]} when keyed, {now[:12]} after the kernels)")
        return False
    return True


def unit_reuse_key(export: Path, roots_file: Path, host: Path, nanoda_cfg: Table, mode: str) -> str:
    """Full sha256 over every verdict-relevant input of one unit (custodes_cert.reuse.g3_unit_inputs): the
    kernel copy of the export (after any tamper: A24), the roots, every pinned binary by content, the gate code,
    the nanoda configuration, LEAN_PATH, the toolchain and the mode (A23, A25)."""
    code = [GATES / "g3_replay.py", GATES / "common.py", CUSTODES / "python" / "custodes_cert" / "reuse.py",
            *sorted(p for p in (GATES / "replay").iterdir() if p.is_file() and p.suffix in (".lean", ".toml", ".py"))]
    return reuse.reuse_key(reuse.g3_unit_inputs(
        export=export, roots=roots_file, binaries={t: Path(tool(host, t)) for t in PINNED},
        code_root=CUSTODES, code=code,
        target_section={"mode": mode, "toolchain": (host / "lean-toolchain").read_text(encoding="utf-8").strip()},
        # num_threads is left out: the thread count does not change what nanoda checks or its verdict (step 18)
        steps_entry={"gate": "G3"}, nanoda_cfg={k: v for k, v in nanoda_cfg.items()
                                                if k not in ("export_file_path", "num_threads")},
        env={"LEAN_PATH": os.environ.get("LEAN_PATH", "")}, resolved={}))


def check_export(label: str, export: Path, roots_file: Path, rep: Report, workdir: Path,
                 tamper: Table | None, host: Path, prep_s: float = 0.0, digests: Path | None = None,
                 mode: str = "default", run_id: str = "",
                 known: Digests | None = None) -> UnitCone:
    t_unit = time.monotonic()
    if tamper:
        apply_tamper(label, export, tamper)
    export, export_sha = kernel_copy(export, workdir)    # everything below reads the private copy (A26)

    roots = [tuple(json.loads(l)) for l in roots_file.read_text().splitlines() if l.strip()]
    skipped_file = Path(str(roots_file) + ".skipped")
    if not skipped_file.exists():
        raise GateError(f"{label}: exporter wrote no skipped-roots list")
    skipped = [dotted(tuple(json.loads(l))) for l in skipped_file.read_text().splitlines() if l.strip()]
    if not roots:
        rep.fail(f"{label}: no declarations to replay")
        return UnitCone(label, {}, None, "no declarations to replay")
    info = scan_export(export)
    present = set(info["decls"])
    missing = [r for r in roots if r not in present]
    if missing:
        rep.fail(f"{label}: {len(missing)} roots missing from export, e.g. {dotted(missing[0])}")
    bad_ax = sorted({dotted(a) for a in info["axioms"]} - ALLOWED_AXIOMS)
    if bad_ax:
        rep.fail(f"{label}: non-standard axioms in the closure: {', '.join(bad_ax)}")
    if digests is None:
        raise GateError(f"{label}: no .olean digest list for the export cross-check")
    if known is None:
        cross_check(label, export, digests, roots, rep)
    else:
        cross_check(label, export, digests, roots, rep, known)

    # Lean's kernel in a fresh environment, and the independent kernel, at the same time: two separate
    # processes reading the same finished export, so neither can see or affect the other.
    nanoda_doc: Table = {
        "export_file_path": str(export), "use_stdin": False,
        "permitted_axioms": sorted(ALLOWED_AXIOMS), "unpermitted_axiom_hard_error": False,
        "nat_extension": True, "string_extension": True, "print_success_message": True}
    if _NANODA_THREADS[0] is not None:
        nanoda_doc["num_threads"] = _NANODA_THREADS[0]      # step 18: from the budget reservation, at most 12
    cfg = workdir / "nanoda.json"
    cfg.write_text(json.dumps(nanoda_doc))
    # Reuse (step 5.7): only from a signed reuse receipt for the full key; never in a cold run (release, G0).
    key = unit_reuse_key(export, roots_file, host, nanoda_doc, mode)
    lk = reuse.lookup(CUSTODES, "g3unit", key)
    if lk.status == "invalid":
        rep.fail(f"{label}: {lk.reason}")                 # A22, A25: an error, never a silent miss
    elif lk.status == "refused":
        rep.note(f"{label}: {lk.reason}")
    facts: dict[Name, declcert.Facts] | BaseException
    if lk.status == "hit":
        try:
            facts = declcert_facts(export)
        except Exception as e:  # noqa: BLE001 (reported as a NOTE by certify_unit, as below)
            facts = e
        rec = lk.record or {}
        rep.reused.append(label)
        rep.note(f"{label}: REUSED (not run): leanchecker and nanoda verdicts from {lk.reason}, recorded by run "
                 f"{rec.get('run', '?')} on {rec.get('date', '?')}; key {key[:16]}")
        write_run_record(rep, label=label, export=export, host=host, roots=roots, decls=info["decls"],
                         leanchecker="REUSED", nanoda="REUSED", mode=mode, seconds=prep_s + time.monotonic() - t_unit)
        # a reused verdict certifies nothing: no declaration bundle is written from it
        return certify_unit(rep, label=label, export=export, host=host, roots=roots, facts=facts,
                            leanchecker="REUSED", nanoda="REUSED", mode=mode, run_id=run_id)
    lc_cmd = _cap([tool(host, "leanchecker"), "--from-export", str(export)], KERNEL_CAP)
    nd_cmd = _cap([tool(host, "nanoda_bin"), str(cfg)], KERNEL_CAP)
    # the declaration facts (step 5) are read from the same file meanwhile; used only if both kernels accept
    with ThreadPoolExecutor(max_workers=3) as pool:
        lc_job, nd_job = pool.submit(_timed, lc_cmd, workdir), pool.submit(_timed, nd_cmd, workdir)
        fx_job = pool.submit(declcert_facts, export)
        (r, lc_s), (rn, nd_s) = lc_job.result(), nd_job.result()
        fx_err = fx_job.exception()
        facts = fx_err if fx_err is not None else fx_job.result()
    rep.note(f"{label}: time {prep_s:.1f} s build and export, leanchecker {lc_s:.1f} s, nanoda {nd_s:.1f} s "
             f"(kernels together), unit {prep_s + time.monotonic() - t_unit:.1f} s")
    out = r.stdout + r.stderr
    lc_verdict = "PASS"
    if r.returncode < 0:
        lc_verdict = f"KILLED (signal {-r.returncode})"
        rep.fail(f"{label}: " + rc_reason("leanchecker", r.returncode, "the export", KERNEL_CAP, out))
    elif r.returncode != 0 or "Lean default kernel accepts the solution" not in out:
        lc_verdict = "FAIL"
        rep.fail(f"{label}: leanchecker rejects (rc {r.returncode}): {out.strip()[-400:]}")

    # independent kernel
    r = rn
    out = r.stdout + r.stderr
    m = re.search(r"Checked (\d+) declarations with no typechecker errors", out)
    nd_verdict = "FAIL"
    if r.returncode < 0:
        nd_verdict = f"KILLED (signal {-r.returncode})"
        rep.fail(f"{label}: " + rc_reason("nanoda", r.returncode, "the export", KERNEL_CAP, out))
    elif r.returncode != 0 or not m:
        rep.fail(f"{label}: nanoda rejects (rc {r.returncode}): {out.strip()[-400:]}")
    elif int(m.group(1)) != len(info["decls"]):
        rep.fail(f"{label}: nanoda checked {m.group(1)} declarations, export has {len(info['decls'])}")
    else:
        nd_verdict = "PASS"
    copy_unchanged(export, export_sha, label, rep)
    if lc_verdict == "PASS" and nd_verdict == "PASS" and not rep.findings:
        stored = reuse.record(CUSTODES, "g3unit", key, {
            "unit": label, "run": run_id, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "decls": len(info["decls"]), "export_sha256": export_sha})
        if stored is not None:
            rep.note(f"{label}: reuse receipt {stored.name} signed (key {key[:16]})")
    write_run_record(rep, label=label, export=export, host=host, roots=roots, decls=info["decls"],
                     leanchecker=lc_verdict, nanoda=nd_verdict, mode=mode,
                     seconds=prep_s + time.monotonic() - t_unit)
    if nd_verdict == "PASS":
        if skipped:
            rep.note(f"{label}: {len(skipped)} unsafe/partial constants not replayed (no safe constant can "
                     f"use them): {', '.join(skipped[:6])}{' …' if len(skipped) > 6 else ''}")
        rep.note(f"{label}: {len(roots)} roots, closure {len(info['decls'])} declarations, axioms "
                 f"{sorted(dotted(a) for a in info['axioms'])}; leanchecker and nanoda accept")
    return certify_unit(rep, label=label, export=export, host=host, roots=roots, facts=facts,
                        leanchecker=lc_verdict, nanoda=nd_verdict, mode=mode, run_id=run_id)


def clash_free_batches(host: Path, fd: Path, file_mods: list[tuple[str, Path]]) -> list[list[tuple[str, Path]]]:
    """Group independently compiled files into batches whose defined names are disjoint (files that
    define the same name cannot be imported together). First fit, in file order."""
    helper = GATES / "replay" / "ModuleNames.lean"
    r = run(["lake", "env", "lean", "--run", str(helper), *[str(fd / f"{m}.olean") for m, _ in file_mods]],
            host, 1800)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or len(lines) != len(file_mods):
        raise GateError(f"reading module names failed: {(r.stdout + r.stderr)[-800:]}")
    batches: list[tuple[set[Name], list[tuple[str, Path]]]] = []
    for (mod, p), line in zip(file_mods, lines):
        names = {tuple(n) for n in json.loads(line)}
        for taken, members in batches:
            if not (taken & names):
                taken |= names
                members.append((mod, p))
                break
        else:
            batches.append((set(names), [(mod, p)]))
    return [members for _, members in batches]


def compile_module(host: Path, src_text: str, mod: str, td: Path, extra: Path | None = None) -> None:
    f = td / f"{mod}.lean"
    f.write_text(src_text, encoding="utf-8")
    cmd = ["lake", "env", "lean", f"--root={td}", str(f), "-o", str(td / f"{mod}.olean")]
    if extra is not None or _PATH_PREPEND:
        cmd = ["lake", "env", "sh", "-c", f'{_env_with(extra)}lean --root="{td}" "{f}" -o "{td / f"{mod}.olean"}"']
    r = run(cmd, host, 7200)
    if r.returncode != 0:
        raise GateError(f"compile of {mod} failed: {(r.stdout + r.stderr)[-1500:]}")


def olean_fresh(fresh_closure: bool, cfg: Table) -> bool:
    """Whether path B replays whole import closures (`leanchecker --fresh`). Only the manual-audit flag
    `--fresh-closure` or the fixture hook `olean_mode = "fresh"` turns it on; `--release` never does
    (decision 6 as amended, 17 December 2026: imported declarations are certified one at a time, on demand)."""
    return fresh_closure or cfg.get("olean_mode") == "fresh"


def release_cone(rep: Report, cones: list[UnitCone], run_id: str, signers_root: Path) -> None:
    """A release run, after all units: every declaration of every unit's imported cone (closure minus roots)
    must be certified under the key computed in this run, by a bundle written in this run (run id in its
    signed header; an older certificate never counts, A30) whose signature verifies against
    signers_root/keys/allowed_signers (custodes.declcert/1) and whose keys recompute."""
    index = declcert.Index.load([c.bundle for c in cones if c.bundle is not None], signers_root, run_id)
    for c in cones:
        if c.bundle is None and not c.cone:
            rep.fail(f"release: imported declarations not certified: {c.label}: no declaration bundle ({c.why})")
    findings, summary = declcert.release_findings([(c.label, c.cone) for c in cones], index)
    for f in findings:
        rep.fail(f)
    rep.note(f"release: {summary} (run {run_id})")


def run_preflight(target: Path, argv: list[str], release: bool, fresh: bool, rep: Report) -> None:
    """The G3 preflight (python/custodes_cert/preflight.py) before any unit: a stale build, a wrong export
    format, a cap a unit's recorded peak does not fit, a dropped unit, a fresh-closure mode or an estimate past
    the time limit refuses the run here (exit 2), in seconds. Fixture targets (gates/fixtures) are exempt: they
    are G0's planted cases, with test hooks by design. --fresh-closure is a manual audit: it is not refused
    here, but noted (the runner, the battery and the self-test refuse it in their own preflight)."""
    if (GATES / "fixtures") in target.resolve().parents:
        rep.note("preflight: skipped for a fixture target (gates/fixtures)")
        return
    from custodes_cert import preflight, runner
    step = runner.load_registry(CUSTODES).step("g3")
    timeout = step.timeout_s if step is not None and step.timeout_s else OLEAN_TIMEOUT
    s = preflight.g3_settings(CUSTODES, target, [a for a in argv if not fresh or a != "--fresh-closure"],
                              release, timeout, "release" if release else "")
    checks = preflight.g3_checks(s)
    for c in checks:
        for n in c.notes:
            rep.note(f"preflight {c.name}: {n}")
    findings = [f for c in checks for f in c.findings]
    if findings:
        raise GateError("preflight refused the G3 run before any unit: " + "; ".join(findings))
    rep.note(f"preflight: {len(checks)} G3 checks passed in {sum(c.seconds for c in checks):.1f} s")


# ------------------------------------------------------------------------- nanoda threads (step 18, item 3)
# nanoda checks declarations on `num_threads` threads (its Config field); the checker, the exports and what is
# trusted are unchanged. The count comes from the memory-budget reservation the run was granted (timed.sh
# --budget: membudget runs the job under MemoryMax equal to its reservation), one thread per NANODA_GB_PER_THREAD
# reserved, at most NANODA_MAX_THREADS (the machine's 12-thread limit) in all, split over the units that run at
# once, so the nanoda processes of concurrent units never hold more than 12 threads together.
NANODA_MAX_THREADS = 12
NANODA_GB_PER_THREAD = 3
NANODA_THREADS_ENV = "CUSTODES_NANODA_THREADS"   # 1..12, or "nanoda-default" (key omitted: the setting before
                                                 # step 18, kept only to measure against)
_NANODA_THREADS: list[int | None] = [None]


def reservation_gb() -> tuple[int, str]:
    """The memory reservation of this run, in GB: $CUSTODES_BUDGET_GB, else the tightest finite memory.max on
    this process's cgroup v2 path (the membudget scope), else G3's own budget MEMORY_BUDGET_G."""
    env = os.environ.get("CUSTODES_BUDGET_GB", "")
    if env.isdigit() and int(env) > 0:
        return int(env), "CUSTODES_BUDGET_GB"
    try:
        line = next(l for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::"))
    except (OSError, StopIteration):
        return MEMORY_BUDGET_G, f"no cgroup v2 path; G3 budget {MEMORY_BUDGET_G}G"
    best: int | None = None
    d = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    while True:
        try:
            raw = (d / "memory.max").read_text().strip()
        except OSError:
            raw = "max"
        if raw.isdigit():
            best = int(raw) if best is None else min(best, int(raw))
        if d == Path("/sys/fs/cgroup") or d == d.parent:
            break
        d = d.parent
    if best is None:
        return MEMORY_BUDGET_G, f"no memory.max on the cgroup path; G3 budget {MEMORY_BUDGET_G}G"
    return max(1, best // (1 << 30)), "cgroup memory.max (the budget reservation)"


def nanoda_threads(cfg: Table, units: int) -> tuple[int | None, str]:
    """nanoda's num_threads for each kernel process of this run (None: key omitted, nanoda's own default)."""
    env = os.environ.get(NANODA_THREADS_ENV, "")
    if env == "nanoda-default":
        return None, f"num_threads not set ({NANODA_THREADS_ENV}=nanoda-default: the setting before step 18)"
    if env:
        if not env.isdigit() or not 1 <= int(env) <= NANODA_MAX_THREADS:
            raise GateError(f"{NANODA_THREADS_ENV}={env!r}: must be 1 to {NANODA_MAX_THREADS} or nanoda-default")
        return int(env), f"num_threads {env} ({NANODA_THREADS_ENV})"
    if isinstance(cfg.get("nanoda_threads"), int):
        n = int(cfg["nanoda_threads"])
        if not 1 <= n <= NANODA_MAX_THREADS:
            raise GateError(f"[replay] nanoda_threads {n}: at most {NANODA_MAX_THREADS}")
        return n, f"num_threads {n} ([replay] nanoda_threads)"
    gb, src = reservation_gb()
    total = max(1, min(NANODA_MAX_THREADS, os.cpu_count() or 1, gb // NANODA_GB_PER_THREAD))
    at_once = max(1, min(UNIT_JOBS, units))
    n = max(1, total // at_once)
    return n, (f"num_threads {n} per nanoda process: reservation {gb}G ({src}) / {NANODA_GB_PER_THREAD}G per "
               f"thread, at most {NANODA_MAX_THREADS} in all, over {at_once} unit(s) at once")


# ------------------------------------------------------------------------- the pass ledger (step 18, items 1-2)
# G3 records its own verdict on a target in the pass ledger (python/custodes_cert/passledger.py), keyed by the tree
# hash, the pinned binaries, the toolchain, its own code, the target configuration and the mode. Only an ordinary
# default-mode run on a real target reads or writes it: never a release run, a --fresh-closure audit, a G0 fixture
# target or a cold run. A run that reused unit verdicts from receipts records nothing (its PASS was not all
# checked here), and neither does a run whose inputs changed while it ran. The ledger is read only when asked:
# CUSTODES_G3_LEDGER=reuse (the advanced self-test sets it); a reusable PASS is then shown as REUSED, never PASS.
LEDGER_ENV = "CUSTODES_G3_LEDGER"


def ledger_step(t: Target) -> str:
    return f"g3:{t.name}"


def ledger_code() -> list[Path]:
    py = CUSTODES / "python" / "custodes_cert"
    return [GATES / "g3_replay.py", GATES / "common.py",
            *sorted(p for p in (GATES / "replay").iterdir() if p.is_file() and p.suffix in (".lean", ".toml", ".py")),
            *(py / f for f in ("passledger.py", "treehash.py", "reuse.py", "declcert.py", "sign.py", "emit.py",
                               "preflight.py"))]


def ledger_inputs(t: Target) -> list[passledger.Input]:
    """Every input that can change G3's verdict on target `t` in default mode."""
    cfg: Table = t.cfg.get("replay", {})
    lean = t.lean()
    host: Path = t.root / str(lean["project"]) if lean.get("mode", "project") == "project" else CUSTODES / "lean"
    hosts: set[Path] = {host, CUSTODES / "lean"} if cfg.get("certs") else {host}
    ins: list[passledger.Input] = [passledger.tree_input("target", t.root)]
    if not CUSTODES.resolve().is_relative_to(t.root.resolve()):
        ins.append(passledger.tree_input("custodes", CUSTODES))
    seen: set[str] = set()
    for h in sorted(hosts):
        tc = (h / "lean-toolchain").read_text(encoding="utf-8").strip()
        if tc in seen:
            continue
        seen.add(tc)
        ins.append(passledger.bytes_input(f"toolchain:{tc}", tc.encode()))
        ins += [passledger.file_input(f"binary:{name}@{tc}", Path(tool(h, name))) for name in PINNED]
    ins += passledger.code_inputs(CUSTODES, ledger_code())
    ins.append(passledger.config_input("target", t.cfg))
    ins.append(passledger.config_input("mode", {"gate": "G3", "mode": "default"}))
    return ins


def ledger_applies(target: Path, release: bool, fresh: bool) -> str:
    """Empty when the ledger may be used for this run, else why not."""
    if release:
        return "release run"
    if fresh:
        return "--fresh-closure audit"
    if (GATES / "fixtures") in target.resolve().parents:
        return "G0 fixture target"
    if passledger.cold():
        return "cold run (CUSTODES_COLD=1)"
    return ""


def ledger_record(t: Target, step: str, before: list[passledger.Input], code: int, rep: Report,
                  run_id: str) -> None:
    """After the run: record PASS (0), FAIL (1) or ERROR (2) for the inputs keyed before it, if they still hold."""
    if code == 0 and rep.reused:
        print(f"NOTE  G3: pass ledger: not recorded ({len(rep.reused)} unit(s) reused from receipts, not checked here)")
        return
    try:
        after = ledger_inputs(t)
    except (passledger.LedgerError, GateError, OSError) as e:
        print(f"NOTE  G3: pass ledger: not recorded (inputs after the run: {e})")
        return
    if passledger.key_of(after) != passledger.key_of(before):
        ch = sorted(n for n in dict(before).keys() | dict(after).keys() if dict(before).get(n) != dict(after).get(n))
        print(f"NOTE  G3: pass ledger: not recorded (inputs changed during the run: {', '.join(ch[:6])})")
        return
    verdict = {0: "PASS", 1: "FAIL"}.get(code, "ERROR")
    p, why = passledger.record(CUSTODES, step, before, verdict, fields={"run": run_id, "gate": "G3"})
    print(f"NOTE  G3: pass ledger: {verdict} recorded for {step} as {p.name}" if p is not None
          else f"NOTE  G3: pass ledger: {why}")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--release", action="store_true",
                    help="a release run: path B in default mode, plus the imported declarations' certificates")
    ap.add_argument("--fresh-closure", action="store_true",
                    help="manual audit only, never passed by the runner, the battery or the self-test: path B "
                         "replays each unit's whole import closure with leanchecker --fresh")
    a = ap.parse_args()
    t = load_target(a.target)
    cfg = t.cfg.get("replay")
    if cfg is None:
        raise GateError("target has no [replay] section")
    fresh = olean_fresh(a.fresh_closure, cfg)
    release = a.release or cfg.get("release") is True       # [replay] release = true: test hook (fixtures only)
    run_id = uuid.uuid4().hex                                # binds this run's declaration bundles to this run
    rep = Report("G3")
    step = ledger_step(t)
    why_not = ledger_applies(Path(a.target), release, fresh)
    before: list[passledger.Input] | None = None
    if not why_not:
        try:
            before = ledger_inputs(t)
        except (passledger.LedgerError, OSError) as e:
            why_not = f"inputs could not be hashed ({e})"
    if os.environ.get(LEDGER_ENV) == "reuse":
        if before is None:
            rep.note(f"pass ledger: not consulted ({why_not}); G3 runs")
        else:
            ans = passledger.lookup(CUSTODES, step, before)
            if ans.reusable:
                rep.reused.append(f"{step} (pass ledger)")
                rep.note(f"pass ledger: G3 not run; verdict taken from the ledger: {ans.reason}; key {ans.key[:16]}")
                return rep.finish()
            rep.note(f"pass ledger: G3 runs ({ans.reason})")
    try:
        code = replay(a, t, cfg, fresh, release, run_id, rep)
    except Exception:
        if before is not None:
            ledger_record(t, step, before, 2, rep, run_id)
        raise
    if before is not None:
        ledger_record(t, step, before, code, rep, run_id)
    return code


def replay(a: argparse.Namespace, t: Target, cfg: Table, fresh: bool, release: bool, run_id: str,
           rep: Report) -> int:
    tamper = cfg.get("tamper")
    if release:
        os.environ["CUSTODES_COLD"] = "1"                    # a release run reuses nothing (A30)
    signers_root = (t.root / cfg["signers_root"]).resolve() if cfg.get("signers_root") else CUSTODES
    rep.note("path B (leanchecker on .olean): " + ("--fresh, whole closure (manual audit)" if fresh
                                                   else "default mode"))
    run_preflight(Path(a.target), sys.argv[1:], release, fresh, rep)
    lean = t.lean()
    host = t.root / lean["project"] if lean.get("mode", "project") == "project" else CUSTODES / "lean"
    units = 0
    pin_file = (t.root / cfg["pin_file"]) if cfg.get("pin_file") else PINS
    _PIN_FILE[:] = [pin_file]
    if cfg.get("path_prepend"):
        _PATH_PREPEND[:] = [str((t.root / cfg["path_prepend"]).resolve())]
    hosts = {host}
    if cfg.get("certs"):
        hosts.add(CUSTODES / "lean")
    if not all([check_pins(h, pin_file, rep) for h in sorted(hosts)]):
        return rep.finish()
    # Units are independent: each is exported, cross-checked and replayed by its own fresh processes in its
    # own folder, writing to its own report. Up to UNIT_JOBS run at once; their findings and notes are merged
    # in unit order afterwards, so the output does not depend on the schedule.
    jobs: list[Callable[[Report], None]] = []
    cones: dict[int, UnitCone] = {}

    def unit(label: str, uhost: Path, mods: list[str], extra: Path | None, ud: Path, prep_s: float,
             prepare: Callable[[], None] | None = None) -> Callable[[Report], None]:
        slot = len(jobs)

        def go(urep: Report) -> None:
            t0 = time.monotonic()
            if prepare is not None:
                prepare()
            exp, roots, dg = ud / "x.ndjson", ud / "x.roots", ud / "x.digest"
            export_modules(uhost, mods, extra, exp, roots)
            olean_digests(uhost, mods, extra, dg, td)
            cones[slot] = check_export(label, exp, roots, urep, ud, tamper, uhost, prep_s + time.monotonic() - t0,
                                       dg, "fresh-closure" if fresh else ("release" if release else "default"),
                                       run_id)
            exp.unlink()
            check_olean(label, uhost, mods, extra, fresh, urep, ud)
        return go

    with tempfile.TemporaryDirectory(prefix="g3-") as tds:
        td = Path(tds)
        for h in sorted(hosts):
            digest_binary(h, td)   # compiled once, before any unit starts

        if cfg.get("library"):
            if lean.get("mode", "project") != "project":
                raise GateError("replay.library needs [lean] mode = project")
            libs = [lib["name"] for lib in lean.get("libs", [])]
            t0 = time.monotonic()
            b = run(["lake", "build", *libs], host, 7200)
            if b.returncode != 0:
                raise GateError("lake build failed:\n" + (b.stdout + b.stderr)[-2000:])
            mods = sorted(lib_modules(t))
            ld = td / "library"
            ld.mkdir()
            jobs.append(unit(f"library ({len(mods)} modules)", host, mods, None, ld, time.monotonic() - t0))

        # standalone files: each compiled as its own module, then exported together (one import of
        # their common dependencies instead of one per file)
        file_mods: list[tuple[str, Path]] = []
        for pat in cfg.get("files", []):
            matches = sorted(t.root.glob(pat))
            if not matches:
                rep.fail(f"replay file pattern {pat!r} matches nothing")
            for p in matches:
                file_mods.append((f"G3File{len(file_mods)}", p))
        if file_mods:
            fd = td / "files"
            fd.mkdir()
            t0 = time.monotonic()
            for mod, p in file_mods:
                compile_module(host, p.read_text(encoding="utf-8"), mod, fd)
            compile_s = time.monotonic() - t0
            for bi, batch in enumerate(clash_free_batches(host, fd, file_mods)):
                bd = td / f"batch{bi}"
                bd.mkdir()
                rels = [str(p.relative_to(t.root)) for _, p in batch]
                label = rels[0] if len(rels) == 1 else f"{len(rels)} standalone files ({rels[0]} …)"
                jobs.append(unit(label, host, [m for m, _ in batch], fd, bd, compile_s))
                compile_s = 0.0   # the shared compile is charged to the first batch

        if cfg.get("certs"):
            sys.path.insert(0, str(CUSTODES / "python"))
            from custodes_cert import emit, heartbeats
            files = sorted(q for d in t.cfg.get("certs", {}).get("dirs", []) for q in (t.root / d).glob("*.json"))
            if not files:
                rep.fail("replay.certs: no certificates found")
            for i, p in enumerate(files):
                # the heartbeat limit the certificate's sidecar declares (decision 4); a bad declaration is refused
                # for its named reason, never replaced by Lean's default
                try:
                    declared = heartbeats.declared(p)
                except heartbeats.HeartbeatError as hb_err:
                    rep.fail(f"cert {p.name}: {hb_err}")
                    continue
                src, _ = emit.emit(json.loads(p.read_text()), max_heartbeats=declared)
                mod = f"G3Cert{i}"
                ud = td / mod
                ud.mkdir()
                limit = (f"its declared limit of {declared}" if declared is not None
                         else f"Lean's default limit of {heartbeats.DEFAULT} (no max_heartbeats declared)")

                def prep(src: str = src, mod: str = mod, ud: Path = ud, name: str = p.name, limit: str = limit) -> None:
                    try:
                        compile_module(CUSTODES / "lean", src, mod, ud)
                    except GateError as e:
                        if heartbeats.exceeded(str(e)):   # an overrun is named, never a plain compile failure
                            raise GateError(f"{heartbeats.R_EXCEEDED}: cert {name}: the check used more than "
                                            f"{limit} heartbeats: {e}") from e
                        raise
                jobs.append(unit(f"cert {p.name}", CUSTODES / "lean", [mod], ud, ud, 0.0, prep))

        reps = [Report("G3") for _ in jobs]
        _NANODA_THREADS[0], threads_why = nanoda_threads(cfg, len(jobs))
        rep.note(f"nanoda: {threads_why}")
        with ThreadPoolExecutor(max_workers=UNIT_JOBS) as pool:
            futures = [pool.submit(job, r) for job, r in zip(jobs, reps)]
            errors = [f.exception() for f in futures]
        merge_reports(rep, reps)
        for e in errors:
            if e is not None:
                raise e
        units = len(jobs)
        if len(jobs) > 1:
            rep.note(f"{len(jobs)} units, up to {UNIT_JOBS} at once")
        if release and jobs:
            release_cone(rep, [cones[i] for i in sorted(cones)], run_id, signers_root)

    if units == 0:
        rep.fail("[replay] selects nothing; nothing was replayed")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G3", gate)
