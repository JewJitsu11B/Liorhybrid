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
   closure with a Merkle sha256 of its type (with its ordered universe parameters and every other fact the export
   states of it: DECL_FACTS) and of its value; `digest_export` computes the same function from the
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
   names; a literal counts as a reference to what the kernels unfold it to: Nat, or String, String.ofList and
   Char.ofNat). When both kernels PASS and the
   unit has no finding (cross-check, roots and axioms included), every closure declaration gets a key: sha256
   of its name, kind, type and value hash (step 1; declcert.FACTS names what they cover), the toolchain, the
   lean/leanchecker/nanoda_bin pins and the keys of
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
   anything else runs. Never in a cold release, a --fresh-closure audit, a G0 fixture target or a cold run. A warm
   release (the default, A30 as amended 19 December 2026) reads it only when CUSTODES_G3_LEDGER=reuse is set and
   never records (ledger_applies, gate).
   The decisions of steps 1 to 4 and 8 (which keys, units and modules are used again, whether the changed export may go
   to the kernels, whether a certificate and the ledger entries may be written) are made by the Lean program
   `custodes-decide` (lean/CustodesDecide.lean, asked through python/custodes_cert/decide.py). This file reads and counts
   the facts and does what the answer says. No answer that can be used (the program is missing, old, ended, slow, or says
   something it cannot say) is a finding and the unit fails; there is no second way in Python.
8. The declaration ledger (custodes.declledger/1, python/custodes_cert/declledger.py; owner, 18 December 2026: a
   declaration is checked once). Opened and verified once per run (one head signature, the hash chain, the
   freshness checkpoints); a ledger that does not verify is a finding and no unit runs. Then, per unit:
   a. Unit key: sha256 over the unit's modules, the sources of emitted certificates, the sha256 of every .olean file
      on the host's LEAN_PATH, the gate code and the policy fingerprint. A unit whose key is in the ledger, whose
      record file still hashes to its entry, and whose node keys are all alive with their certificate files intact
      (`Reuse.unitReusable`, the rule of b), is not compiled, exported, digested or checked: REUSED BY KEY. A unit
      whose record holds but some node key does not count any more reuses its cached export.
   b. Otherwise the export is cross-checked as before, every node of the closure is keyed (declcert.compute_keys
      with the policy fingerprint: permitted axioms, nanoda settings, toolchain, binary pins), and the ledger plan
      (declledger.plan) marks a node reusable when its key is alive, every dependency is reusable and certified on
      an earlier line, and its certificate file still hashes to the ledger's record. Every reusable *theorem*
      (roots included) becomes an `axiom` of the same type in the copy both kernels read; definitions and
      inductives stay whole. `changed_lines` then compares that copy with the original line by line, and
      `Kernels.changeAnswer` judges each line that differs: only theorem
      lines may differ, each only into an axiom with the same name, universe parameters and type, and only for a
      theorem whose key is reusable; anything else is a finding ("uncertified theorem turned into an axiom",
      "definition turned into an axiom"). Step 1's axiom check excludes exactly those names; nanoda gets them in
      permitted_axioms with unpermitted_axiom_hard_error = true.
   c. When the unit passes (both kernels, cross-check, path B), its new node keys are appended in dependency order
      with the bundle that certifies them, plus the unit record and the path B module keys; all appends of a run
      are signed as one head at the end, with the checkpoint written (pin file; the runner copies it into the
      receipt). Without a signing key nothing is appended (NOTE).
   d. Path B runs only on modules whose path B key (the module's .olean, the .olean files of its imports within the
      library, everything else on LEAN_PATH as one hash, pins, gate code) is not in the ledger.
   e. A release run reuses the ledger like any other run (owner, 17 December 2026: "Reuse signed receipts. I'll do
      cold on v0.2"; 19 December 2026: no more redoing validated math). An entry counts in a release when
      the ledger opened and verified (signed head against keys/allowed_signers with
      revocation, hash chain, checkpoints), the entry is alive (certified and not revoked, including revocations
      from this run's audit), and, for a node, every dependency counts too: the same rules as in any run. A forged, unsigned,
      truncated or forked ledger is refused when it is opened, so nothing in it counts. The run notes
      RELEASE_NOTE and how many entries it used; the receipt records the ledger head (`declledger_head`).
      Planned tightening for v0.1.10 (preflight check P8): count only entries the owner ratified by counter-signing
      a checkpoint with the release key. A cold release (every declaration to both kernels) is an explicit opt-in:
      CUSTODES_G3_RELEASE_COLD=1, which the runner's `--release --cold` sets (v0.2; `ReleaseReuse.withholdCold`). Inside this gate a release
      still sets CUSTODES_COLD=1 for its own process (`replay`, a keyed line: moving it would re-key every unit),
      so a release's unit verdicts come from the verified ledger and key compat, never from unit reuse receipts.
   Off for --fresh-closure, a tampered export (test hook), CUSTODES_DECLLEDGER=off, and G0 fixture targets unless
   they set the test hook [replay] ledger = true.
Exit codes: 0 PASS, 1 REJECT, 2 ERROR. A unit that cannot be exported or checked is a finding,
never a pass. A [replay] section that selects nothing is a REJECT."""
from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import json
import mmap
import multiprocessing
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
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import (ALLOWED_AXIOMS, CUSTODES, GATES, GateError, Report, Table,  # noqa: E402
                          Target, lib_modules, load_target, main_wrapper, run, toml_loads)

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import decide, declcert, declledger, passledger, reuse, sign  # noqa: E402

# A Lean name as lean4export spells it: its components, strings and numbers, outermost first.
Name = tuple[str | int, ...]

_TOOLS: dict[tuple[str, str], str] = {}


class NoDecision(GateError):
    """custodes-decide gave no answer that can be used, or one that disagrees with what was seen here. In `replay` a
    finding of the unit; for every other caller of check_export and check_olean the GateError it is."""


@contextmanager
def asking(label: str) -> Generator[None]:
    try:
        yield
    except decide.DecideError as e:
        raise NoDecision(f"{label}: {e}") from e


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
OLEAN_SHARES = 4            # default mode: processes at once, one thread each, when a unit has two prefixes or more for each
OLEAN_CAP_SHARE = "10G"     # each of them; a share killed under it is replayed once more under OLEAN_CAP_DEFAULT
OLEAN_CAP_FRESH = "13G"     # --fresh-closure (manual audit only): about 5.5 GB measured per certificate closure
OLEAN_TIMEOUT = 7200
COMPILE_JOBS = 4            # standalone files compiled at once; none imports another
COMPILE_G = "8G"            # what each is counted with in the memory budget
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


def olean_shares(targets: list[str], modules: list[str], lp: str) -> list[list[str]]:
    """`targets` divided among at most OLEAN_SHARES processes, each target in exactly one. A target carries every module
    it prefixes, so its weight is the size of all their .olean files; the heaviest goes first, to the lightest share."""
    def size(m: str) -> int:
        for d in filter(None, lp.split(":")):
            p = Path(d, *m.split(".")[:-1], m.split(".")[-1] + ".olean")
            if p.is_file():
                return p.stat().st_size
        return 0
    n = min(OLEAN_SHARES, len(targets) // 2)
    if n < 2:
        return [targets]
    weight = {t: sum(size(m) for m in set(modules) if m == t or m.startswith(t + ".")) for t in targets}
    shares: list[list[str]] = [[] for _ in range(n)]
    load = [0] * n
    for t in sorted(targets, key=lambda t: (-weight[t], t)):
        i = min(range(n), key=lambda i: (load[i], len(shares[i])))
        shares[i].append(t)
        load[i] += weight[t]
    return [sorted(s) for s in shares if s]


def replay_shares(host: Path, shares: list[list[str]], lp: str, cwd: Path) -> tuple[int, str, float]:
    """One leanchecker process with one thread for each share, as many at once as the memory budget admits. The exit code
    is 0 only if every process ended with 0; a rejection is reported before a signal."""
    def one(targets: list[str]) -> tuple[int, str]:
        rc, out, _ = leanchecker_olean(host, targets, lp, False, cwd, share=True)
        if rc < 0:                                  # no verdict: once more, under the cap of a whole unit
            rc, out, _ = leanchecker_olean(host, targets, lp, False, cwd)
        return rc, out
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(shares)) as pool:
        ran = list(pool.map(one, shares))
    codes = [rc for rc, _ in ran if rc]
    rc = next((c for c in codes if c > 0), codes[0] if codes else 0)
    first = next((out for c, out in ran if c == rc), "") if rc else ""
    return rc, "\n".join([*(out for _, out in ran if out is not first), first]), time.monotonic() - t0


def leanchecker_olean(host: Path, targets: list[str], lp: str, fresh: bool, cwd: Path,
                      share: bool = False) -> tuple[int, str, float]:
    """One leanchecker call on the .olean files of `targets`: (exit code, output, seconds). With `share` it is one of
    several at once: one thread, and the smaller cap."""
    if not targets or (fresh and len(targets) != 1):
        raise GateError(f"refusing to run leanchecker on {targets!r} (default mode needs at least one module, "
                        "--fresh exactly one)")
    for module in targets:
        if not re.fullmatch(r"[A-Za-z_][\w.']*", module):
            raise GateError(f"refusing to run leanchecker without valid module names (got {module!r})")
    lc = tool(host, "leanchecker")
    env = {"PATH": f"{Path(lc).parent}:/usr/bin:/bin", "LEAN_PATH": lp, "HOME": str(Path.home()),
           "LANG": "C.UTF-8", "LEAN_NUM_THREADS": "1" if share else str(OLEAN_THREADS)}
    # the memory cap wraps the cleaned environment (systemd-run needs the session's bus; leanchecker gets
    # only PATH, LEAN_PATH, HOME and LANG)
    cmd = ["env", "-i", *[f"{k}={v}" for k, v in env.items()], lc, "--verbose", *(["--fresh"] if fresh else []),
           *targets]
    cap = OLEAN_CAP_FRESH if fresh else OLEAN_CAP_SHARE if share else OLEAN_CAP_DEFAULT
    cmd = _cap(cmd, cap)
    with BUDGET.take(cap):
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=OLEAN_TIMEOUT)
        except subprocess.TimeoutExpired as e:
            raise GateError(f"leanchecker {' '.join(targets)}: timeout after {OLEAN_TIMEOUT}s") from e
        return r.returncode, r.stdout + r.stderr, time.monotonic() - t0


def check_olean(label: str, host: Path, modules: list[str], extra: Path | None, fresh: bool, rep: Report,
                workdir: Path) -> str:
    """Path B: replay `modules` from their .olean files; a rejection names the declaration. Returns the facts of the run
    (the B line of custodes-decide), for the question whether the unit may be recorded."""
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
    shares = [targets] if fresh else olean_shares(targets, modules, lp)
    rc, out, secs = (replay_shares(host, shares, lp, workdir) if len(shares) > 1 else
                     leanchecker_olean(host, targets, lp, fresh, workdir))
    done = replayed(out)
    mode = ("--fresh, whole closure" if fresh else
            f"default mode, {len(done)} module(s) replayed from {len(targets)} prefix(es), imports trusted, "
            + (f"{len(shares)} processes with LEAN_NUM_THREADS=1" if len(shares) > 1 else f"LEAN_NUM_THREADS={OLEAN_THREADS}"))
    run_facts = f"B {rc} {decide.flag(fresh)} {decide.counted(sorted(done))}"
    with asking(label):
        a = decide.ask("pathb", [*(f"M - 0 {m}" for m in dict.fromkeys(modules)), run_facts])
    word, _, more = a.said["pathb"].partition(" ")
    if word == "killed":
        cap = OLEAN_CAP_FRESH if fresh else OLEAN_CAP_DEFAULT
        rep.fail(f"{label}: " + rc_reason("leanchecker (olean)", rc, f"{' '.join(targets)} ({mode})", cap, out))
    elif word == "missing":
        missing = more.split(" ")[1:]
        rep.fail(f"{label}: leanchecker (olean) did not replay {len(missing)} module(s) of the unit: "
                 f"{', '.join(missing[:5])}")
    elif word != "pass" or not a.yes("covered"):
        rep.fail(f"{label}: leanchecker (olean) rejects {' '.join(targets)} (rc {rc}, {mode}): "
                 f"{out.strip()[-400:]}")
    if word != "pass" or not a.yes("covered"):
        return run_facts
    beyond = len(done - set(modules)) if not fresh else 0
    rep.note(f"{label}: leanchecker (olean, {mode}) accepts; {secs:.1f} s"
             + (f"; {beyond} module(s) beyond the unit share its prefixes and were replayed too" if beyond else ""))
    return run_facts


def _env_with(extra_path: Path | None) -> str:
    """Shell prefix that appends `extra_path` to the Lake-provided LEAN_PATH (and applies the PATH test hook)."""
    hook = f'PATH="{_PATH_PREPEND[0]}:$PATH" ' if _PATH_PREPEND else ""
    return hook + (f'LEAN_PATH="$LEAN_PATH:{extra_path}" ' if extra_path else "")


def export_modules(host: Path, modules: list[str], extra_path: Path | None, out: Path,
                   roots: Path, timeout: int = 7200) -> None:
    exe = export_binary(host, out.parent)
    cmd = f'{_env_with(extra_path)}{_cap_prefix(EXPORT_CAP)}"{exe}" "{roots}" {" ".join(modules)} > "{out}"'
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
    """A name for people to read. Two names can read alike (`«A.b»` and `A.b`), so nothing is decided on this text."""
    return ".".join(str(c) for c in n)


ALLOWED_NAMES: frozenset[Name] = frozenset(tuple(a.split(".")) for a in ALLOWED_AXIOMS)


def spelled(n: Name) -> str:
    """A name for people to read, in which the parts can be told apart where a text part looks like more than one part or
    like a number."""
    return ".".join(f"«{c}»" if isinstance(c, str) and ("." in c or c.isdigit()) else str(c) for c in n)


# ------------------------------------------------ export versus .olean cross-check (mechanism 1, step 5.1)

DIGEST_DRIVER = GATES / "replay" / "OleanDigest.lean"
# How its C is compiled: the options of Lake's own release builds. Without them the program took 20 to 29 times
# as long on modules of 29,335 to 90,576 declarations and printed the same bytes (29 December 2026, one run each; the
# slow runs shared the machine with more other work, so the factor is somewhat too high; see also
# tests/test_digest_flags.py). Part of the tag of the kept binary.
DIGEST_CFLAGS = ("-O3", "-DNDEBUG")
# (name, kind) -> (type digest, value digest or "-"); kinds as OleanDigest prints them
Digests = dict[Name, tuple[str, str, str]]


def _node(tag: str, kids: list[bytes], tail: str = "") -> bytes:
    """One Merkle node, exactly as `node` in replay/OleanDigest.lean: tag, child digests, own field."""
    return hashlib.sha256(tag.encode() + b"".join(kids) + tail.encode()).digest()


# What a declaration holds beside its name, universe parameters, type and value: (lists of names, single facts), per
# kind. All of it goes into the type digest, in this order (`header` in replay/OleanDigest.lean): what it says is as
# much a part of the declaration as the type is, and a reuse key covers only what the two digests cover. The reducibility
# hint and the counts are there although the kernels compute their verdict without trusting them: they read them, and
# "everything they read" is a rule that needs no argument per field.
DECL_FACTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "axiom": ((), ("isUnsafe",)),
    "def": (("all",), ("hints", "safety")),
    "thm": (("all",), ()),
    "opaque": (("all",), ("isUnsafe",)),
    "quot": ((), ("kind",)),
    "inductive": (("all", "ctors"), ("numParams", "numIndices", "numNested", "isRec", "isReflexive", "isUnsafe")),
    "ctor": (("induct",), ("cidx", "numParams", "numFields", "isUnsafe")),
    "rec": (("all",), ("numParams", "numIndices", "numMotives", "numMinors", "k", "isUnsafe")),
}
_VALUE = {"def": "value", "thm": "value", "opaque": "value", "rec": "rules"}


def _fact(v: object) -> str:
    """One single fact as OleanDigest writes it: true or false, a decimal number, a word, or `regular 5`."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, str)):
        return str(v)
    if isinstance(v, dict) and list(cast(Table, v)) == ["regular"]:
        return f"regular {int(cast(Table, v)['regular'])}"
    raise GateError(f"unknown value {v!r} in an exported declaration")


def _header(kind: str, x: Table, names: list[bytes], exprs: list[bytes]) -> bytes:
    """The type digest of a declaration: its ordered universe parameters, its type and DECL_FACTS. A declaration with
    other fields than these is refused, so an export format that adds one cannot leave it out of every key unseen."""
    lists, facts = DECL_FACTS[kind]
    known = {"name", "levelParams", "type", *lists, *facts, *([_VALUE[kind]] if kind in _VALUE else [])}
    if set(x) != known:
        raise GateError(f"the fields of an exported {kind} are not the expected ones: {', '.join(sorted(set(x) ^ known))}")
    kids = [_node("U", [_at(names, n) for n in x["levelParams"]]), _at(exprs, x["type"])]
    kids += [_node("G", [_at(names, n) for n in (x[f] if isinstance(x[f], list) else [x[f]])]) for f in lists]
    return _node("H", kids, " ".join([kind, *(f"{f}={_fact(x[f])}" for f in facts)]))


def digest_export(path: Path) -> Digests:
    """The Merkle digests of every declaration in a lean4export file, the same function OleanDigest computes from the
    .olean environment: the type digest (the type with everything in DECL_FACTS, _header) and the value digest. mdata is
    transparent, letE's nondep flag ignored."""
    names: list[bytes] = [_node("N", [])]
    levels: list[bytes] = [_node("0", [])]
    exprs: list[bytes] = []
    out: Digests = {}

    def put(i: int, kind: str, x: Table, val: str) -> None:
        if tbl[i] in out:           # the later line would hide the earlier one from the cross-check
            raise GateError(f"{dotted(tbl[i])} is exported twice")
        out[tbl[i]] = (kind, _header(kind, x, names, exprs).hex(), val)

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
                            put(x["name"], k, x, val)
                elif kind in DECL_KINDS:
                    val = _at(exprs, body["value"]).hex() if "value" in body else "-"
                    put(body["name"], kind, body, val)
    return out


# name -> (its block: the names it shares a node with, itself included; its direct dependencies outside it)
DeclDeps = dict[Name, tuple[frozenset[Name], frozenset[Name]]]
# a string literal unfolds to String.ofList of characters made by Char.ofNat (the exporter's dumpStrDeps)
_LITERAL_DEPS: dict[int, tuple[Name, ...]] = {-2: (("Nat",),),
                                              -3: (("String",), ("String", "ofList"), ("Char", "ofNat"))}


def export_deps(path: Path) -> DeclDeps:
    """Direct dependencies of every declaration in a lean4export file (declcert, step 5): the constants named
    in its type and value (`const` and a `proj`'s structure); for an inductive block, in the types,
    constructors and recursor rules of all its members, one set for the block; a mutual `all` group of a
    definition is its block too. Names of the declaration's own block are removed. A Nat or String literal
    counts as a reference to Nat, or to String, String.ofList and Char.ofNat, when the export declares them (the
    kernel's literal extensions type and unfold them through those). Beside digest_export, whose `const` node hashes a name only: the declaration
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
            else:
                found.update(d for d in _LITERAL_DEPS.get(r, ()) if d in declared)
            stack.extend(kids[off[e]:off[e + 1]])
        blk = frozenset(block)
        deps = frozenset(found - blk)
        for n in here:
            out[n] = (blk, deps)
    return out


def declcert_facts(path: Path) -> dict[Name, declcert.Facts]:
    """Kind, type and value hash (digest_export) and block and direct dependencies (export_deps) of every
    declaration of an export: the input of declcert.compute_keys."""
    return facts_of(digest_export(path), export_deps(path))


def facts_of(digests: Digests, deps: DeclDeps) -> dict[Name, declcert.Facts]:
    missing = sorted((n for n in digests if n not in deps), key=dotted)
    if missing:
        raise GateError(f"no dependency entry for {len(missing)} declaration(s), e.g. {dotted(missing[0])}")
    return {n: declcert.Facts(k, t, v, *deps[n]) for n, (k, t, v) in digests.items()}


PARALLEL_BYTES = 64_000_000      # a smaller export is read faster than two more processes start


class Reading:
    """The three readings of one finished, read-only export: scan_export, digest_export and export_deps. They share
    nothing but the file, so a large one is read by a process each, at once; each is done one time and its answer, or
    its error, is given wherever it is asked for."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.info: Future[dict[str, list[Name]]] = Future()
        self.digests: Future[Digests] = Future()
        self.deps: Future[DeclDeps] = Future()
        self.pool: ProcessPoolExecutor | None = None
        if path.stat().st_size >= PARALLEL_BYTES:
            self.pool = ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn"))
            self.info = self.pool.submit(scan_export, path)
            self.digests = self.pool.submit(digest_export, path)
            self.deps = self.pool.submit(export_deps, path)
            self.pool.shutdown(wait=False)

    def scan(self) -> dict[str, list[Name]]:
        return self.info.result() if self.pool else scan_export(self.path)

    def digest(self) -> Digests:
        if self.pool is None and not self.digests.done():
            self.digests.set_result(digest_export(self.path))
        return self.digests.result()

    def facts(self) -> dict[Name, declcert.Facts]:
        """As declcert_facts."""
        return facts_of(self.digest(), self.deps.result() if self.pool else export_deps(self.path))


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
                known: Digests | None = None, got: Digests | None = None) -> None:
    """Compare the export (as the kernels read it) with the .olean environment, constant by constant.

    `got`: the digests of this export, if the caller has read them. With `known` (the Library Builder: declarations the Cert Library certifies, kind and hashes from their
    bundle lines), OleanDigest did not walk below them; an export declaration outside the .olean list is then
    accepted only if it is known with equal kind, type hash and value hash. The caller must also check that
    every such declaration's recomputed key equals its Library key: that chain is what shows nothing below a
    known declaration is missing from the export."""
    want, want_roots = read_olean_digests(olean_digests)
    if got is None:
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


def digest_binary(host: Path, workdir: Path, cache: Path | None = None) -> Path:
    """Compile OleanDigest.lean once per toolchain with that toolchain's pinned lean and its leanc. With `cache`
    (the ledger's bin/ folder), the binary is kept under the sha256 of the lean binary, the driver source and the
    compile options and reused while its recorded sha256 still holds: compiled once, not once per run."""
    lean_bin = tool(host, "lean")
    if cache is not None and lean_bin not in _DIGEST_BIN:
        tag = hashlib.sha256("\n".join((_sha256_file(Path(lean_bin)), _sha256_file(DIGEST_DRIVER), *DIGEST_CFLAGS)
                                       ).encode()).hexdigest()
        cd = cache / tag[:32]
        exe, rec = cd / "OleanDigest", cd / "OleanDigest.sha256"
        if exe.is_file() and rec.is_file() and rec.read_text().strip() == _sha256_file(exe):
            _DIGEST_BIN[lean_bin] = exe
            return exe
        built = digest_binary(host, workdir)
        cd.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, exe)
        rec.write_text(_sha256_file(exe) + "\n")
        _DIGEST_BIN[lean_bin] = exe
        return exe
    if lean_bin not in _DIGEST_BIN or not _DIGEST_BIN[lean_bin].is_file():
        d = Path(tempfile.mkdtemp(prefix="olean-digest-", dir=workdir))
        c, exe, src = d / "OleanDigest.c", d / "OleanDigest", d / "OleanDigest.lean"
        shutil.copyfile(DIGEST_DRIVER, src)
        r = run([lean_bin, "-c", str(c), str(src)], d, 600)
        if r.returncode != 0:
            raise GateError(f"compile of OleanDigest.lean failed: {(r.stdout + r.stderr)[-1500:]}")
        r = run([str(Path(lean_bin).parent / "leanc"), *DIGEST_CFLAGS, str(c), "-o", str(exe)], d, 600)
        if r.returncode != 0 or not exe.is_file():
            raise GateError(f"link of OleanDigest failed: {(r.stdout + r.stderr)[-1500:]}")
        _DIGEST_BIN[lean_bin] = exe
    return _DIGEST_BIN[lean_bin]


_EXPORT_BIN: dict[str, Path] = {}
_EXPORT_LOCK = threading.Lock()


def export_binary(host: Path, workdir: Path, cache: Path | None = None) -> Path:
    """Compile ExportModules.lean once per toolchain, against the toolchain's own compiled LeanExport. `lean --run`
    interpreted the driver: 220.8 s against 36.2 s for the same 1,010,127,682 bytes (7 modules, 30 December 2026). The
    export is not trusted for that: cross_check compares it with the .olean files whoever wrote it. `cache` as in
    digest_binary; the tag also holds the sha256 of the library linked in."""
    lean_bin = tool(host, "lean")
    with _EXPORT_LOCK:
        hit = _EXPORT_BIN.get(lean_bin)
        if hit is not None and hit.is_file():
            return hit
        libs = Path(lean_bin).parents[1] / "lib" / "lean"
        lib = libs / "libLeanExport.a"
        if not lib.is_file():
            raise GateError(f"the toolchain has no compiled LeanExport: {lib}")
        tag = hashlib.sha256("\n".join((_sha256_file(Path(lean_bin)), _sha256_file(DRIVER), _sha256_file(lib),
                                        "-O3", "-DNDEBUG")).encode()).hexdigest()
        kept = cache / f"export-{tag[:32]}" if cache is not None else None
        if kept is not None:
            exe, rec = kept / "ExportModules", kept / "ExportModules.sha256"
            if exe.is_file() and rec.is_file() and rec.read_text().strip() == _sha256_file(exe):
                _EXPORT_BIN[lean_bin] = exe
                return exe
        d = Path(tempfile.mkdtemp(prefix="export-modules-", dir=cache if kept is None and cache else workdir))
        shutil.copyfile(DRIVER, d / "ExportModules.lean")
        for what, cmd in (("compile", [lean_bin, "-c", "ExportModules.c", "ExportModules.lean"]),
                          ("link", [str(Path(lean_bin).parent / "leanc"), "-O3", "-DNDEBUG", "ExportModules.c",
                                    f"-L{libs}", "-lLeanExport", "-o", "ExportModules"])):
            r = run(cmd, d, 600)
            if r.returncode != 0:
                raise GateError(f"{what} of ExportModules.lean failed: {(r.stdout + r.stderr)[-1500:]}")
        exe = d / "ExportModules"
        if kept is not None:
            kept.mkdir(parents=True, exist_ok=True)
            tmp = kept / f"ExportModules.tmp{os.getpid()}"
            shutil.copy2(exe, tmp)
            os.replace(tmp, kept / "ExportModules")
            exe = kept / "ExportModules"
            (kept / "ExportModules.sha256").write_text(_sha256_file(exe) + "\n")
        _EXPORT_BIN[lean_bin] = exe
        return exe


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
    node_keys: frozenset[str] = frozenset()   # ledger mode: every node key of the closure (empty: none known)
    ledger: bool = False                       # the unit was keyed against the ledger
    batch: Table | None = None                 # the ledger entry of the bundle, if it lies in the store
    keys: tuple[str, ...] = ()                 # the node keys in the order of the N lines among `facts`
    facts: tuple[str, ...] = ()                # what custodes-decide was told of the unit up to its axioms
    kernels: str = ""                          # the K line of the unit; empty if the kernels did not run
    decls: int = 0                             # ledger mode: declarations in the closure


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
                 facts: dict[Name, declcert.Facts] | BaseException, may: bool, leanchecker: str, nanoda: str, mode: str,
                 run_id: str, keys: dict[Name, str] | None = None, policy: str | None = None,
                 closure_sha: str | None = None) -> UnitCone:
    """Write the unit's declaration bundle (custodes.declcert/1) if it `may` be written (custodes-decide: both kernels
    passed and the unit has no finding); sign it when a signing key is configured. Never changes the unit's verdict: a bundle that cannot
    be written or signed is a NOTE here, and a finding only in a release run (release_cone)."""
    if not may:
        return UnitCone(label, {}, None, "the unit did not pass both kernels and the cross-check")
    if isinstance(facts, BaseException):
        rep.note(f"{label}: declaration bundle not written: {type(facts).__name__}: {facts}")
        return UnitCone(label, {}, None, f"no declaration facts ({facts})")
    t0 = time.monotonic()
    cone: dict[Name, str] = {}
    try:
        tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
        pins = _pins(tc)
        if keys is None:
            keys = declcert.compute_keys(facts, tc, pins, policy)
        rootset = set(roots)
        cone = {n: k for n, k in keys.items() if n not in rootset}
        header: Table = {
            "unit": label, "run": run_id, "toolchain": tc, "pins": {p: pins[p] for p in declcert.PIN_NAMES},
            "packages": _manifest_commits(host), "closure_sha256": closure_sha or _sha256_file(export),
            "leanchecker": leanchecker, "nanoda": nanoda, "mode": mode,
            "roots": sorted(dotted(n) for n in roots), "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if policy is not None:
            header["policy"] = policy
        stem = (hashlib.sha256(f"{header['closure_sha256']}:{run_id}".encode()).hexdigest()
                if policy is not None else None)
        path = declcert.write_bundle(declcert.bundle_dir(CUSTODES), CUSTODES, header, facts, keys, stem)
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


@dataclass(frozen=True)
class Judged:
    """What custodes-decide says of a unit after the kernels, and the facts it was told (the K line)."""
    leanchecker: str
    nanoda: str
    certify: bool
    line: str


def judge_kernels(label: str, rep: Report, facts: Sequence[str], lean: subprocess.CompletedProcess[str],
                  nanoda: subprocess.CompletedProcess[str], expected: int, copy: Path, sha: str,
                  release: bool = False) -> Judged:
    """Read what the two kernels printed and hash the copy they read once more, ask what that amounts to, and report every
    refusal. `facts`: what was told of the unit before (Copied.facts). `expected`: the declarations in the export."""
    out, out_nd = lean.stdout + lean.stderr, nanoda.stdout + nanoda.stderr
    accepts = "Lean default kernel accepts the solution" in out
    m = re.search(r"Checked (\d+) declarations with no typechecker errors", out_nd)
    count = int(m.group(1)) if m else None
    now = _sha256_file(copy)
    line = (f"K {lean.returncode} {decide.flag(accepts)} {nanoda.returncode} {decide.opt(count)} {expected} "
            f"{decide.sha(sha)} {decide.sha(now)}")
    before = len(rep.findings)
    with asking(label):
        a = decide.ask("certify", [*facts, f"D {before}", line], release, release_cold())
    verdicts: list[str] = []
    for tool_name, what, r, text in (("leanchecker", "lean", lean, out), ("nanoda", "nanoda", nanoda, out_nd)):
        word, _, signal = a.said[what].partition(" ")
        verdicts.append({"pass": "PASS", "fail": "FAIL"}.get(word, f"KILLED (signal {signal})"))
        if word == "killed":
            rep.fail(f"{label}: " + rc_reason(tool_name, r.returncode, "the export", KERNEL_CAP, text))
        elif word == "fail" and what == "nanoda" and r.returncode == 0 and count is not None:
            rep.fail(f"{label}: nanoda checked {count} declarations, export has {expected}")
        elif word == "fail":
            rep.fail(f"{label}: {tool_name} rejects (rc {r.returncode}): {text.strip()[-400:]}")
    if not a.yes("export"):
        rep.fail(f"{label}: export hash changed during replay ({sha[:12]} when keyed, {now[:12]} after the kernels)")
    if not a.yes("certify") and not rep.findings:
        rep.fail(f"{label}: custodes-decide does not let the unit be certified, although nothing was found")
    return Judged(verdicts[0], verdicts[1], a.yes("certify"), line)


def unit_reuse_key(export: Path, roots_file: Path, host: Path, nanoda_cfg: Table, mode: str) -> str:
    """Full sha256 over every verdict-relevant input of one unit (custodes_cert.reuse.g3_unit_inputs): the
    kernel copy of the export (after any tamper: A24), the roots, every pinned binary by content, the gate code,
    the nanoda configuration, LEAN_PATH, the toolchain and the mode (A23, A25)."""
    code = [GATES / "g3_replay.py", GATES / "common.py", CUSTODES / "python" / "custodes_cert" / "reuse.py",
            CUSTODES / "python" / "custodes_cert" / "decide.py", *(CUSTODES / "lean" / f for f in decide.KEYED),
            *sorted(p for p in (GATES / "replay").iterdir() if p.is_file() and p.suffix in (".lean", ".toml", ".py"))]
    return reuse.reuse_key(reuse.g3_unit_inputs(
        export=export, roots=roots_file, binaries={t: Path(tool(host, t)) for t in PINNED},
        code_root=CUSTODES, code=code,
        target_section={"mode": mode, "toolchain": (host / "lean-toolchain").read_text(encoding="utf-8").strip()},
        # num_threads is left out: the thread count does not change what nanoda checks or its verdict (step 18)
        steps_entry={"gate": "G3"}, nanoda_cfg={k: v for k, v in nanoda_cfg.items()
                                                if k not in ("export_file_path", "num_threads")},
        env={"LEAN_PATH": os.environ.get("LEAN_PATH", "")}, resolved={}))


# ------------------------------------------------------------------ the declaration ledger (item 8 of the docstring)

# nanoda's settings that change what it accepts; part of the policy fingerprint, so of every ledger key
NANODA_POLICY: Table = {"nat_extension": True, "string_extension": True, "unpermitted_axiom_hard_error": True}
LEDGER_CODE = ("g3_replay.py", "common.py")


@dataclass
class LedgerRun:
    """The ledger as opened at the start of this run, and what this run will append at its end."""
    lg: declledger.Ledger
    store: Path
    keys_root: Path
    pending: list[Table]
    lock: threading.Lock
    fresh_keys: set[str]
    reused: int = 0                 # declarations reused by key (theorems as axioms, or whole units)
    full: int = 0                   # declarations both kernels checked in full
    axiomatized: int = 0            # theorems turned into axioms
    units_reused: int = 0
    pathb_reused: int = 0
    pathb_run: int = 0
    release: bool = False           # a release run (item 8e)
    withheld: int = 0               # cold release: node keys the plan found reusable, checked again all the same

    def add(self, entries: list[Table]) -> None:
        with self.lock:
            self.pending.extend(entries)


def _sha256_path(f: str) -> str:
    return _sha256_file(Path(f))


def policy_of(host: Path) -> str:
    tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
    pins = _pins(tc)
    return declledger.policy_fingerprint(sorted(ALLOWED_AXIOMS), NANODA_POLICY, tc,
                                         {p: pins.get(p, "") for p in PINNED})


RELEASE_NOTE = "release: verified ledger entries reused as evidence (signed head, chain, alive keys)"
RELEASE_COLD_ENV = "CUSTODES_G3_RELEASE_COLD"   # "1": a cold release, every declaration to both kernels (v0.2)
RELEASE_COLD_NOTE = f"release: cold by request ({RELEASE_COLD_ENV}=1): no ledger entry counts as checked"


def release_cold() -> bool:
    return os.environ.get(RELEASE_COLD_ENV) == "1"


def ledger_applies_to(target: Path, cfg: Table, fresh: bool, tamper: object) -> str:
    """Empty when this run keys units against the ledger, else why not."""
    if not declledger.enabled():
        return f"{declledger.OFF_ENV}=off"
    if fresh:
        return "--fresh-closure audit"
    if tamper:
        return "tampered export (test hook)"
    if (GATES / "fixtures") in target.resolve().parents and cfg.get("ledger") is not True:
        return "G0 fixture target (test hook [replay] ledger = true turns it on)"
    return ""


def open_ledger_run(rep: Report, keys_root: Path) -> LedgerRun | None:
    """Open and verify the ledger once. A ledger that does not verify is a finding (None: the caller stops)."""
    try:
        st = declledger.store_dir(CUSTODES)
        lg = declledger.open_ledger(st, keys_root, declledger.checkpoints(st, CUSTODES))
    except declledger.LedgerError as e:
        rep.fail(f"ledger: {e}")
        return None
    for n in lg.notes:
        rep.note(f"ledger: {n}")
    from custodes_cert import declseed
    t0 = time.monotonic()
    bad = declseed.audit(lg, policy_of(CUSTODES / "lean"))
    revokes: list[Table] = []
    for k, why in bad:
        if lg.revoked_reason(k) is None:
            lg.revoked[k] = (0, f"audit: {why}")      # dead for this run; the plan propagates to dependents
            revokes.append({"op": "revoke", "key": k, "reason": f"audit: {why}"})
    rep.note(f"ledger: audit recomputed every certified key from its certificate file in "
             f"{time.monotonic() - t0:.1f} s: " + (f"{len(bad)} MISMATCH(ES), revoked with their dependents "
                                                   f"(first: {bad[0][0][:16]}: {bad[0][1]})" if bad else
                                                   "all keys recompute"))
    live = sum(1 for k in lg.certs if lg.alive(k))
    rep.note(f"ledger: verified in {lg.seconds:.2f} s (head counter {lg.head.counter}, {lg.head.count} lines, "
             f"{live} live certified keys, {len(lg.units)} unit records, {len(lg.pathb)} path B records); "
             f"{st}")
    return LedgerRun(lg, st, keys_root, revokes, threading.Lock(), set())


_OLEAN_SETS: dict[str, tuple[str, dict[str, str]]] = {}
_OLEAN_LOCK = threading.Lock()


def olean_set(host: Path) -> tuple[str, dict[str, str]]:
    """sha256 of every .olean file (and its .olean.* parts) on the host's LEAN_PATH: (one hash over all of them,
    absolute path -> sha256). Computed once per host per run, after the build."""
    with _OLEAN_LOCK:
        hit = _OLEAN_SETS.get(str(host))
        if hit is not None:
            return hit
        dirs = [Path(d) for d in lean_path(host, None).split(":") if d and Path(d).is_dir()]
        files = sorted(str(p) for d in dirs for p in d.rglob("*.olean*") if p.is_file())
        with ThreadPoolExecutor(max_workers=8) as pool:
            shas: dict[str, str] = dict(zip(files, pool.map(_sha256_path, files)))
        rel = sorted((f"{i}:{Path(f).relative_to(d)}", shas[f]) for i, d in enumerate(dirs)
                     for f in files if Path(f).is_relative_to(d) and not any(
                         Path(f).is_relative_to(e) for e in dirs[:i]))
        res = (hashlib.sha256(json.dumps(rel, separators=(",", ":")).encode()).hexdigest(), shas)
        _OLEAN_SETS[str(host)] = res
        return res


# Top-level names of g3_replay.py whose code cannot change what a unit's export, cross-check or kernel verdicts are:
# release policy, notes, the pass ledger and the CLI. They are left out of the unit and path B keys, so an edit to
# them does not re-key (and re-export) every unit. Everything else in the file is in the key; comments and
# docstrings never are (the key hashes the syntax tree).
KEY_EXEMPT = frozenset({
    "RELEASE_NOTE", "RELEASE_COLD_ENV", "RELEASE_COLD_NOTE", "release_cold",
    "LEDGER_ENV", "ledger_step", "ledger_code", "ledger_inputs", "ledger_applies", "ledger_record", "gate",
    "KEY_EXEMPT", "code_digest", "_code_hash", "R_UNBUILT", "unbuilt_imports"})


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]


# Decision (v0.1.9, step K1): the Python version is not a key input. Python starts the checkers and compares their
# output; the verdict is the two kernels', whose binaries are key inputs. Naming the version would re-key every
# certificate at each interpreter update without a change in what was checked.
def _canon(node: ast.AST) -> list[object]:
    """A syntax tree as JSON data that does not depend on the Python version that parsed it (ast.dump's text does):
    [node type, [field, value], ...]. A field that is empty or None is left out, since a version that does not know
    the field has none; None is kept where it is a value (a constant, a list element). Constants carry their type.
    The literal parts of an f-string are joined, as versions split them differently."""
    out: list[object] = [type(node).__name__]
    for field, value in sorted(ast.iter_fields(node)):
        if isinstance(node, (ast.Constant, ast.MatchSingleton)) and field == "value":
            text = value.encode("utf-8", "surrogatepass").hex() if isinstance(value, str) else repr(value)
            out.append([field, type(value).__name__, text])
        elif isinstance(value, ast.AST):
            out.append([field, _canon(value)])
        elif isinstance(value, list):
            items: list[object] = [_canon(v) if isinstance(v, ast.AST) else v for v in cast(list[object], value)]
            if isinstance(node, ast.JoinedStr):
                items = _joined(cast(list[ast.expr], value))
            if items:
                out.append([field, items])
        elif value is not None:
            out.append([field, value])
    return out


def _joined(values: list[ast.expr]) -> list[object]:
    """The parts of an f-string, neighboring literal parts joined and empty ones dropped."""
    out: list[object] = []
    text = ""
    for v in [*values, None]:
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            text += v.value
            continue
        if text:
            out.append(_canon(ast.Constant(text)))
            text = ""
        if v is not None:
            out.append(_canon(v))
    return out


def code_digest(name: str, text: str, exempt: frozenset[str] = frozenset()) -> str:
    """sha256 of a Python file's syntax tree without docstrings and without the top-level names in `exempt`
    (functions, classes and assignments to them); any other file by its bytes."""
    if not name.endswith(".py"):
        return hashlib.sha256(text.encode()).hexdigest()
    tree = ast.parse(text)
    _strip_docstrings(tree)
    keep: list[ast.stmt] = []
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and st.name in exempt:
            continue
        tgts = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
        if tgts and all(isinstance(t, ast.Name) and t.id in exempt for t in tgts):
            continue
        keep.append(st)
    tree.body = keep
    return hashlib.sha256(json.dumps(_canon(tree), separators=(",", ":")).encode()).hexdigest()


# The program custodes-decide by its sources (every answer is refused unless it was built from them), except
# ReleaseReuse.lean: it can only take answers away, in a cold release, so no verdict that was recorded rests on it. An
# edit there re-keys nothing, as an edit to release_cold does not.
def _code_hash() -> str:
    paths = [GATES / n for n in LEDGER_CODE] + sorted(
        p for p in (GATES / "replay").iterdir() if p.is_file() and p.suffix in (".lean", ".toml", ".py"))
    paths += [CUSTODES / "python" / "custodes_cert" / n for n in ("declcert.py", "declledger.py", "decide.py")]
    paths += [CUSTODES / "lean" / n for n in decide.KEYED]
    parts = [f"{p.name}:{code_digest(p.name, p.read_text(encoding='utf-8'), KEY_EXEMPT if p.name == 'g3_replay.py' else frozenset())}\n"
             for p in paths]
    return hashlib.sha256("".join(parts).encode()).hexdigest()


_MODULES: dict[str, tuple[dict[str, list[tuple[str, str]]], dict[str, Path]]] = {}
_OLEANS: dict[str, dict[str, Path]] = {}        # host -> module name -> the .olean file Lean loads for it
_TOOLCHAIN: dict[str, frozenset[str]] = {}      # host -> the modules module_table found in the toolchain's own folder
CORE = ("Init", "Std", "Lean", "Lake")


def _is_toolchain(d: Path) -> bool:
    """True for <toolchain>/lib/lean, resolved: it holds Init, beside the toolchain's bin/lean, in no Lake build."""
    return (d.parts[-2:] == ("lib", "lean") and ".lake" not in d.parts[-4:] and (d / "Init.olean").is_file()
            and (d.parents[1] / "bin" / "lean").is_file())


def module_table(host: Path) -> tuple[dict[str, list[tuple[str, str]]], dict[str, Path]]:
    """Module name -> its .olean files as (suffix, sha256), and module name -> its source file where one is found
    (own project, or a package root three levels above the package's build/lib/lean). First LEAN_PATH entry wins,
    as in Lean. No path, project or package location enters the table's values: only module names and content.
    The modules of the toolchain's folder are named in _TOOLCHAIN; no source is looked up for them. _OLEANS holds
    where each module's .olean file is."""
    with _OLEAN_LOCK:
        hit = _MODULES.get(str(host))
    if hit is not None:
        return hit
    _, shas = olean_set(host)
    dirs = [Path(d) for d in lean_path(host, None).split(":") if d and Path(d).is_dir()]
    files: dict[str, list[tuple[str, str]]] = {}
    srcs: dict[str, Path] = {}
    paths: dict[str, Path] = {}
    core: set[str] = set()
    for d in dirs:
        dr = d.resolve()
        toolchain = _is_toolchain(dr)
        root = None if toolchain else host if dr == (host / ".lake" / "build" / "lib" / "lean").resolve() else (
            dr.parents[3] if len(dr.parents) > 3 else None)
        mine: dict[str, list[tuple[str, str]]] = {}
        for f, s in shas.items():
            p = Path(f)
            if not p.is_relative_to(d):          # as olean_set spells it: d itself may lie behind a symlink
                continue
            rel = p.relative_to(d).as_posix()
            stem, _, suf = rel.partition(".olean")
            m = stem.replace("/", ".")
            if m in files:
                continue
            mine.setdefault(m, []).append((".olean" + suf, s))
            if not suf:
                paths[m] = p
            if root is not None and m not in srcs and (root / f"{stem}.lean").is_file():
                srcs[m] = root / f"{stem}.lean"
        for m, v in mine.items():
            files[m] = sorted(v)
        if toolchain:
            core |= mine.keys()
    res = (files, srcs)
    with _OLEAN_LOCK:
        _TOOLCHAIN[str(host)] = frozenset(core)
        _OLEANS[str(host)] = paths
        _MODULES[str(host)] = res
    return res


@functools.cache
def olean_imports(olean: Path, sha: str) -> tuple[str, ...] | None:
    """The modules a .olean file names as its imports: what Lean loads with it, whatever its source says by now. Read
    from the file's own object data (lean.h: an 88-byte header, then objects whose pointers count from the base address
    the header holds; the first pointer is ModuleData, whose second field is an Array of Import). Every part of a
    module (.olean.server, .olean.private) holds the same list. None if anything is not as expected. `sha`: the file's
    content hash, which makes the cached answer follow the content."""
    del sha
    try:
        with open(olean, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as b:
            if b[:5] != b"olean" or b[5] != 2:
                return None

            def word(o: int) -> int:
                if o < 80 or o % 8 or o + 8 > len(b):
                    raise ValueError("a pointer leaves the file")
                return int.from_bytes(b[o:o + 8], "little")

            base = word(80)

            def obj(p: int, tag: int, fields: int | None = None) -> int:
                head = word(p - base)
                if head >> 56 != tag or (fields is not None and head >> 48 & 255 != fields):
                    raise ValueError("another object than expected")
                return p - base

            arr = obj(word(obj(word(88), 0, 5) + 8), 246)
            out: list[str] = []
            for i in range(word(arr + 8)):
                name, parts = word(obj(word(arr + 24 + 8 * i), 0, 1) + 8), list[str]()
                while name != 1:                                    # Name.anonymous
                    o = obj(name, 1, 2)                             # Name.str; a numeric part is refused
                    s = obj(word(o + 16), 249)
                    end = s + 32 + word(s + 8)                      # the size counts the closing zero byte
                    if end > len(b) or end <= s + 33 or b[end - 1] != 0 or len(parts) > 255:
                        raise ValueError("not a name")
                    parts.append(b[s + 32:end - 1].decode("utf-8"))
                    name = word(o + 8)
                out.append(".".join(reversed(parts)))
            return tuple(out)
    except (OSError, ValueError):
        return None


def import_closure(host: Path, roots: Iterable[str]) -> dict[str, list[tuple[str, str]]] | None:
    """Module name -> .olean content of every module `roots` import, transitively, across all packages (roots
    included). A toolchain module is not followed: it imports only toolchain modules, and _content_of puts all of
    those into every key. Imports are those the .olean file names, since that is what Lean loads; the source must
    be there and name the same ones (Init aside, which a source need not name). None if a module has no .olean, its
    imports or its source cannot be read, or the two differ (a source edited since the build, or another file of that
    name): the caller then falls back to every .olean on LEAN_PATH, which is sound but not incremental."""
    files, srcs = module_table(host)
    core, paths = _TOOLCHAIN.get(str(host), frozenset[str]()), _OLEANS.get(str(host), {})
    from custodes_cert import certbatch
    seen: dict[str, list[tuple[str, str]]] = {}
    stack = list(roots)
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        if m not in files:
            return None
        seen[m] = files[m]
        if m in core:
            continue
        src = srcs.get(m)
        if src is None:
            return None
        built = olean_imports(paths[m], json.dumps(files[m])) if m in paths else None
        if built is None or set(built) - {"Init"} != set(certbatch.imports_of(src)) - {"Init"}:
            return None
        stack.extend(d for d in built if d not in seen)
    return seen


def _content_of(host: Path, roots: Iterable[str], emitted: Iterable[str] = ()) -> object:
    """The .olean content a key stands for: the import closure of `roots`, and the whole toolchain library, which
    every module imports (Init, without naming it). `emitted`: modules this run compiles from a source the key
    already holds; they have no .olean yet, and the caller names their imports among the roots."""
    files, _ = module_table(host)
    skip = set(emitted) - files.keys()
    roots = [r for r in roots if r not in skip]
    clo = import_closure(host, roots)
    if clo is None:
        return {"all_oleans": {m: files[m] for m in sorted(files)}}
    core = _TOOLCHAIN.get(str(host), frozenset[str]())
    lib = [[m, files[m]] for m in sorted(files) if m in core or m.split(".")[0] in CORE]
    return {"closure": {m: clo[m] for m in sorted(clo)},
            "toolchain": hashlib.sha256(json.dumps(lib, separators=(",", ":")).encode()).hexdigest()}


def unit_key(label: str, host: Path, mods: list[str], sources: dict[str, str]) -> str:
    """The unit's input key, by content only: its modules, their emitted sources, the .olean content (by module
    name) of every module they import transitively and of the toolchain library, gate code and policy. Never the
    project, the label, LEAN_PATH or the other .olean files present: an edit to one module re-keys only the units whose import closure contains it,
    and the same unit over byte-identical .olean files has the same key in every project. `label` is not used."""
    del label
    imports: set[str] = set()
    from custodes_cert import certbatch
    for s in sources.values():
        imports.update(certbatch.imports_in(s))
    doc: Table = {"schema": "custodes.declledger-unitkey/3", "modules": sorted(mods),
                  "sources": {m: hashlib.sha256(s.encode()).hexdigest() for m, s in sorted(sources.items())},
                  "content": _content_of(host, sorted(set(mods) | imports), sources), "code": _code_hash(),
                  "policy": policy_of(host)}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pathb_keys(host: Path, mods: list[str], sources: dict[str, str]) -> dict[str, str]:
    """Path B key per module, by content only: the .olean content (by module name) of the module and of every module
    it imports transitively across all packages, the toolchain library, its emitted source if any, gate code and
    policy. leanchecker's default mode replays every module on LEAN_PATH the target prefixes, in the unit or not (a
    stale .olean too), so all of those are part of its closure. Never a path, the project or the other .olean files
    present."""
    out: dict[str, str] = {}
    code, pol = _code_hash(), policy_of(host)
    from custodes_cert import certbatch
    files, _ = module_table(host)
    for m in mods:
        roots = {m} | {x for x in (*mods, *files) if x.startswith(m + ".")}
        if m in sources:
            roots |= set(certbatch.imports_in(sources[m]))
        doc: Table = {"schema": "custodes.declledger-pathb/3", "module": m,
                      "content": _content_of(host, sorted(roots), sources),
                      "source": hashlib.sha256(sources[m].encode()).hexdigest() if m in sources else None,
                      "code": code, "policy": pol}
        out[m] = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


def cached_unit(lrun: LedgerRun, ukey: str, label: str, rep: Report,
                modules: Sequence[str] = ()) -> declledger.UnitLook | None:
    """What the ledger holds for `ukey` (None if it has no record that counts). `modules`: the facts about the unit's
    modules. A record file that does not hash to its ledger entry, or is malformed, is a finding."""
    look = declledger.look_at_unit(lrun.lg, lrun.store, ukey, modules, lrun.release, release_cold())
    if look is None or look.record is not None:
        return look
    if look.broken:
        rep.fail(f"{label}: ledger: {look.why}")
    elif lrun.lg.revoked_reason(ukey) is None:
        rep.note(f"{label}: ledger {look.why}; the unit is checked")
    return None


def store_unit(lrun: LedgerRun, ukey: str, label: str, cone: UnitCone, ud: Path) -> Table:
    """Cache the unit's original export, roots and OleanDigest output under exports/<unit key>/ (older caches of
    the same unit removed), write its record under units/, and return the ledger entry that binds the record."""
    cdir = lrun.store / "exports" / ukey
    cdir.mkdir(parents=True, exist_ok=True)
    files: Table = {}
    for nm in declledger.CACHED:
        src = ud / nm
        shutil.copyfile(src, cdir / nm)
        files[nm] = _sha256_file(cdir / nm)
    (cdir / "label.txt").write_text(label + "\n", encoding="utf-8")
    for other in (lrun.store / "exports").iterdir():
        if other == cdir:
            continue
        try:
            older = (other / "label.txt").read_text(encoding="utf-8").strip() == label
        except (FileNotFoundError, NotADirectoryError):
            continue    # no label, or a unit stored beside this one has just removed the folder: not this unit's cache
        if older:
            shutil.rmtree(other, ignore_errors=True)
    rec: Table = {"schema": declledger.UNIT_SCHEMA, "unit": label, "key": ukey,
                  "node_keys": sorted(cone.node_keys), "decls": cone.decls, "files": files}
    raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
    p = lrun.store / "units" / f"{ukey}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(raw)
    tmp.replace(p)
    return {"op": "unit", "key": ukey, "file": f"units/{ukey}.json", "cert": hashlib.sha256(raw).hexdigest()}


def rewrite_export(src: Path, dst: Path, names: set[Name]) -> int:
    """Copy the export, turning the theorem declarations named in `names` into axioms with the same name,
    universe parameters and type. Returns how many were turned."""
    tbl: dict[int, Name] = {0: ()}
    n = 0
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        fo.write(next(fi))
        for line in fi:
            if line.startswith('{"in"'):
                o: Table = json.loads(line)
                s = o["str"] if "str" in o else o["num"]
                tbl[o["in"]] = tbl[s["pre"]] + ((s["str"],) if "str" in o else (s["i"],))
            elif line.startswith('{"thm"'):
                b: Table = json.loads(line)["thm"]
                if tbl[b["name"]] in names:
                    fo.write(json.dumps({"axiom": {"name": b["name"], "levelParams": b["levelParams"],
                                                   "type": b["type"], "isUnsafe": False}},
                                        separators=(",", ":")) + "\n")
                    n += 1
                    continue
            fo.write(line)
    return n


@dataclass(frozen=True)
class Changed:
    """A line that differs between the original export and the copy: its number, what it declared and the C line."""
    at: int
    kind: str
    name: Name
    line: str


def _row(kind: str, x: object) -> str | None:
    """One declaration line as custodes-decide reads it, or None if it has not the fields of one."""
    if kind not in DECL_KINDS or not isinstance(x, dict):
        return None
    b = cast(Table, x)
    params: object = b.get("levelParams")
    numbers: list[object] = [b.get("name"), b.get("type"), *(cast(list[object], params) if isinstance(params, list) else [None])]
    unsafe: object = b.get("isUnsafe")
    if any(type(n) is not int or n < 0 for n in numbers) or not (unsafe is None or isinstance(unsafe, bool)):
        return None
    return (f"{kind} {numbers[0]} {numbers[1]} {'-' if unsafe is None else decide.flag(unsafe)} "
            f"{decide.counted(numbers[2:])}")


def changed_lines(original: Path, rewritten: Path, facts: dict[Name, declcert.Facts],
                  places: dict[Name, int]) -> tuple[list[Changed], list[str]]:
    """Every line in which the rewritten export differs from the original one, read independently of rewrite_export:
    (the pairs of declarations, with the kind and the place of the key that the separate reading `facts` gives the name;
    a finding for each pair that is not two declarations)."""
    tbl: dict[int, Name] = {0: ()}
    pairs: list[Changed] = []
    out: list[str] = []
    with open(original, encoding="utf-8") as fa, open(rewritten, encoding="utf-8") as fb:
        n = 0
        while True:
            a, b = fa.readline(), fb.readline()
            n += 1
            if not a and not b:
                break
            if a.startswith('{"in"'):
                o: Table = json.loads(a)
                s = o["str"] if "str" in o else o["num"]
                tbl[o["in"]] = tbl[s["pre"]] + ((s["str"],) if "str" in o else (s["i"],))
            if a == b:
                continue
            try:
                (ka, va), = cast(Table, json.loads(a)).items()
                (kb, vb), = cast(Table, json.loads(b)).items()
            except (ValueError, AttributeError):
                out.append(f"export rewrite changed line {n}, which is not a declaration")
                continue
            old, new = _row(ka, va), _row(kb, vb)
            if old is None or new is None:
                out.append(f"export rewrite changed line {n} into something other than an axiom")
                continue
            name = tbl.get(int(va["name"]), ("?",))
            f = facts.get(name)
            seen = "?" if f is None else f.kind if f.kind in DECL_KINDS else "inductive"     # a constructor or recursor
            pairs.append(Changed(n, ka, name, f"C {old} {new} {seen} {decide.opt(places.get(name))} {decide.name(name)}"))
    return pairs, out


POLICY_LINES = [f"P {decide.name(n)}" for n in sorted(ALLOWED_NAMES, key=dotted)]


@dataclass(frozen=True)
class Copied:
    """The export as the kernels get it: the theorems that stand in it as axioms and may, and the facts told so far."""
    axioms: set[Name]
    facts: tuple[str, ...]


def judge_copy(label: str, rep: Report, used: Iterable[Name], plan: Sequence[str] = (),
               original: Path | None = None, rewritten: Path | None = None,
               facts: dict[Name, declcert.Facts] | None = None, keys: dict[Name, str] | None = None,
               release: bool = False) -> Copied:
    """Ask whether the export the kernels are to read is the original one with nothing changed but reusable theorems into
    axioms of the same type, and rests on no other axioms (`used`: every axiom in it) than those and the three permitted
    ones; report every refusal. `plan`: the F and N lines, one N line for each of the node `keys` in their order.

    Axioms are compared part by part. nanoda cannot be asked: its permitted list holds texts, and
    `axiom «Classical.choice» : False`, a name of one part, passes under the text of the real one
    (tests/test_reuse_key_coverage.py)."""
    pairs: list[Changed] = []
    if original is not None and rewritten is not None:
        at = {k: i for i, k in enumerate(dict.fromkeys((keys or {}).values()))}
        pairs, odd = changed_lines(original, rewritten, facts or {}, {n: at[k] for n, k in (keys or {}).items()})
        for f in odd:
            rep.fail(f"{label}: {f}")
    made = {c.name: i for i, c in enumerate(pairs)}
    axioms = sorted(set(used), key=lambda n: (spelled(n), str(n)))
    lines = (*plan, *POLICY_LINES, *(c.line for c in pairs),
             *(f"A {decide.opt(made.get(n))} {decide.name(n)}" for n in axioms))
    with asking(label):
        a = decide.ask("copy", lines, release, release_cold())
    ok: set[Name] = set()
    for c, word in zip(pairs, a.words["C"], strict=True):
        if word == "ok":
            ok.add(c.name)
        elif word == "not-axiom":
            rep.fail(f"{label}: export rewrite changed line {c.at} into something other than an axiom")
        elif word == "content":
            rep.fail(f"{label}: export rewrite changed the name, universe parameters or type of {dotted(c.name)}")
        elif word == "not-theorem":
            rep.fail(f"{label}: definition turned into an axiom: {dotted(c.name)} (a {c.kind}; only certified theorems may be)")
        else:
            rep.fail(f"{label}: uncertified theorem turned into an axiom: {dotted(c.name)} (key "
                     f"{(keys or {}).get(c.name, '?')[:12]} is not reusable in the ledger)")
    bad = [spelled(n) for n, word in zip(axioms, a.words["A"], strict=True) if word == "no"]
    if bad:
        rep.fail(f"{label}: non-standard axioms in the closure: {', '.join(bad)}")
    if not a.yes("copy") and not rep.findings:
        rep.fail(f"{label}: custodes-decide does not let the export go to the kernels, although nothing was found")
    return Copied(ok, lines)


def node_deps_of(facts: dict[Name, declcert.Facts], keys: dict[Name, str]) -> dict[str, set[str]]:
    """Node key -> keys of its direct dependencies, in compute_keys's order (dependencies first)."""
    out: dict[str, set[str]] = {}
    for n, k in keys.items():
        out.setdefault(k, set()).update(keys[d] for d in facts[n].deps if keys[d] != k)
    return out


def check_export(label: str, export: Path, roots_file: Path, rep: Report, workdir: Path,
                 tamper: Table | None, host: Path, prep_s: float = 0.0, digests: Path | None = None,
                 mode: str = "default", run_id: str = "",
                 known: Digests | None = None, lrun: LedgerRun | None = None) -> UnitCone:
    t_unit = time.monotonic()
    if tamper:
        apply_tamper(label, export, tamper)
    export, export_sha = kernel_copy(export, workdir)    # everything below reads the private copy (A26)
    original_sha = export_sha

    roots = [tuple(json.loads(l)) for l in roots_file.read_text().splitlines() if l.strip()]
    skipped_file = Path(str(roots_file) + ".skipped")
    if not skipped_file.exists():
        raise GateError(f"{label}: exporter wrote no skipped-roots list")
    skipped = [dotted(tuple(json.loads(l))) for l in skipped_file.read_text().splitlines() if l.strip()]
    if not roots:
        rep.fail(f"{label}: no declarations to replay")
        return UnitCone(label, {}, None, "no declarations to replay")
    reading = Reading(export)
    info = reading.scan()
    present = set(info["decls"])
    missing = [r for r in roots if r not in present]
    if missing:
        rep.fail(f"{label}: {len(missing)} roots missing from export, e.g. {dotted(missing[0])}")
    if digests is None:
        raise GateError(f"{label}: no .olean digest list for the export cross-check")
    if known is None:
        cross_check(label, export, digests, roots, rep, got=reading.digest())
    else:
        cross_check(label, export, digests, roots, rep, known, got=reading.digest())

    # The ledger (item 8): key every node, reuse what is alive, turn reusable theorems into axioms.
    facts: dict[Name, declcert.Facts] | BaseException = GateError("declaration facts were not read")
    lkeys: dict[Name, str] | None = None
    policy: str | None = None
    release = lrun is not None and lrun.release
    if lrun is None:
        copied = judge_copy(label, rep, info["axioms"])
    else:
        t_l = time.monotonic()
        try:
            lfacts = reading.facts()
            tc = (host / "lean-toolchain").read_text(encoding="utf-8").strip()
            policy = policy_of(host)
            keys_now = declcert.compute_keys(lfacts, tc, _pins(tc), policy)
        except (GateError, declcert.DeclCertError, KeyError) as e:
            raise GateError(f"{label}: declaration keys for the ledger: {e}") from e
        facts, lkeys = lfacts, keys_now
        with asking(label):
            pl = declledger.plan(lrun.lg, node_deps_of(lfacts, keys_now), release, release_cold())
        for f in pl.findings:
            rep.fail(f"{label}: ledger: {f}")
        hits = pl.hits
        original = export
        rw: Path | None = None
        axioms_to = {n for n, fc in lfacts.items() if fc.kind == "thm" and keys_now[n] in hits}
        if axioms_to:
            rw = workdir / "kernel-export-ledger.ndjson"
            rewrite_export(export, rw, axioms_to)
            os.chmod(rw, 0o444)
            export, export_sha = rw, _sha256_file(rw)
            info = scan_export(export)
        copied = judge_copy(label, rep, info["axioms"], pl.facts, original, rw, lfacts, keys_now, release)
        reused = sum(1 for n in lfacts if keys_now[n] in hits)
        orders = sorted({w for w in pl.misses.values() if w.startswith(declledger.R_ORDER)})
        revoked = sum(1 for w in pl.misses.values() if w.startswith("revoked"))
        with lrun.lock:
            lrun.reused += reused
            lrun.full += len(lfacts) - reused
            lrun.axiomatized += len(copied.axioms)
            lrun.withheld += pl.withheld
        rep.note(f"{label}: ledger: {len(lfacts)} declarations, {reused} reused by key ({len(copied.axioms)} theorems "
                 f"checked as axioms), {len(lfacts) - reused} checked in full; {len(pl.misses)} node keys missed"
                 + (f", {revoked} revoked" if revoked else "")
                 + (f"; {orders[0]}" if orders else "") + f"; {time.monotonic() - t_l:.1f} s")
        if orders:
            rep.note(f"{label}: ledger: {len(orders)} node(s) refused for reuse: {declledger.R_ORDER}")
    temp_ok = copied.axioms

    # Lean's kernel in a fresh environment, and the independent kernel, at the same time: two separate
    # processes reading the same finished export, so neither can see or affect the other.
    nanoda_doc: Table = {
        "export_file_path": str(export), "use_stdin": False,
        "permitted_axioms": sorted(ALLOWED_AXIOMS | {dotted(n) for n in temp_ok}),
        **NANODA_POLICY, "print_success_message": True}
    if _NANODA_THREADS[0] is not None:
        nanoda_doc["num_threads"] = _NANODA_THREADS[0]      # step 18: from the budget reservation, at most 12
    cfg = workdir / "nanoda.json"
    cfg.write_text(json.dumps(nanoda_doc))
    # Reuse (step 5.7): only from a signed reuse receipt for the full key; never in a cold run (G0, a release:
    # replay() keeps a release cold at unit level, so its units count only through the verified ledger).
    # The ledger replaces it when it is on.
    key = unit_reuse_key(export, roots_file, host, nanoda_doc, mode)
    lk = reuse.Lookup("refused", "the declaration ledger keys this unit", None) if lrun is not None else \
        reuse.lookup(CUSTODES, "g3unit", key)
    if lk.status == "invalid":
        rep.fail(f"{label}: {lk.reason}")                 # A22, A25: an error, never a silent miss
    elif lk.status == "refused" and lrun is None:
        rep.note(f"{label}: {lk.reason}")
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
        return certify_unit(rep, label=label, export=export, host=host, roots=roots, facts=facts, may=False,
                            leanchecker="REUSED", nanoda="REUSED", mode=mode, run_id=run_id)
    lc_cmd = _cap([tool(host, "leanchecker"), "--from-export", str(export)], KERNEL_CAP)
    nd_cmd = _cap([tool(host, "nanoda_bin"), str(cfg)], KERNEL_CAP)
    # the declaration facts (step 5) are read from the same file meanwhile; used only if both kernels accept
    with ThreadPoolExecutor(max_workers=3) as pool:
        lc_job, nd_job = pool.submit(_timed, lc_cmd, workdir), pool.submit(_timed, nd_cmd, workdir)
        fx_job = pool.submit(reading.facts) if lrun is None else None
        (r, lc_s), (rn, nd_s) = lc_job.result(), nd_job.result()
        if fx_job is not None:
            fx_err = fx_job.exception()
            facts = fx_err if fx_err is not None else fx_job.result()
    rep.note(f"{label}: time {prep_s:.1f} s build and export, leanchecker {lc_s:.1f} s, nanoda {nd_s:.1f} s "
             f"(kernels together), unit {prep_s + time.monotonic() - t_unit:.1f} s")
    judged = judge_kernels(label, rep, copied.facts, r, rn, len(info["decls"]), export, export_sha, release)
    lc_verdict, nd_verdict = judged.leanchecker, judged.nanoda
    if judged.certify:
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
        shown = sorted(dotted(a) for a in info['axioms'] if a not in temp_ok)
        rep.note(f"{label}: {len(roots)} roots, closure {len(info['decls'])} declarations, axioms "
                 f"{shown}" + (f" (plus {len(temp_ok)} certified theorems as axioms)" if temp_ok else "")
                 + "; leanchecker and nanoda accept")
    cone = certify_unit(rep, label=label, export=export, host=host, roots=roots, facts=facts, may=judged.certify,
                        leanchecker=lc_verdict, nanoda=nd_verdict, mode=mode, run_id=run_id, keys=lkeys,
                        policy=policy, closure_sha=original_sha if lrun is not None else None)
    if lrun is None or lkeys is None or isinstance(facts, BaseException):
        return cone
    order = tuple(dict.fromkeys(lkeys.values()))
    batch: Table | None = None
    if cone.bundle is not None:
        try:
            rel = cone.bundle.relative_to(declledger.alexandria_dir()).as_posix()
            batch = {"op": "batch", "file": rel, "cert": _sha256_file(cone.bundle)}
        except ValueError:
            rep.note(f"{label}: ledger: bundle {cone.bundle} is outside the Alexandria store; nothing appended")
    # what may be appended is asked by the caller, after path B
    return replace(cone, node_keys=frozenset(order), ledger=True, decls=len(facts), batch=batch, keys=order,
                   facts=copied.facts, kernels=judged.line)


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


def content_module(prefix: str, text: str) -> str:
    """The module name of a source this run compiles: the prefix and the sha256 of the text. The name is in the unit
    and path B keys and in Lean's private names, so it must not tell where the source stands in a list of files:
    adding, removing or renaming another file leaves it as it is, and two different sources never share one."""
    return f"{prefix}_{hashlib.sha256(text.encode()).hexdigest()}"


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


def finish_ledger(rep: Report, lrun: LedgerRun, release: bool, cones: list[UnitCone]) -> None:
    """After all units: append this run's entries as one signed head (with its checkpoint), report the counts,
    and in a release run require every node key of every unit alive in the ledger as it now stands (re-opened
    and verified again after the append)."""
    t0 = time.monotonic()
    appended = ""
    lrun.fresh_keys.update(str(e["key"]) for e in lrun.pending if e.get("op") == "cert")
    if lrun.pending:
        try:
            head = declledger.append(lrun.store, CUSTODES, lrun.keys_root, lrun.pending, sign.signing_key(CUSTODES))
            appended = (f"appended {len(lrun.pending)} entries as head counter {head.counter} "
                        f"({head.count} lines), signed, checkpoint written" if head is not None
                        else "nothing new to append")
        except (sign.SignError, declledger.LedgerError, OSError) as e:
            appended = f"NOT appended ({type(e).__name__}: {e})"
            if release:
                rep.fail(f"release: ledger: this run's certificates were not appended: {e}")
    else:
        appended = "nothing to append"
    rep.note(f"ledger: certified fresh {len(lrun.fresh_keys)} node keys; reused by key {lrun.reused} declarations "
             f"({lrun.axiomatized} theorems checked as axioms, {lrun.units_reused} unit(s) reused whole); checked in "
             f"full {lrun.full} declarations; path B {lrun.pathb_run} module(s) replayed, {lrun.pathb_reused} reused "
             f"by key; {appended}; {time.monotonic() - t0:.1f} s")
    if not release:
        return
    rep.note(f"release: ledger entries used as evidence: {lrun.reused} declarations, {lrun.units_reused} unit(s), "
             f"{lrun.pathb_reused} path B module(s); {lrun.withheld} node key(s) the ledger holds reusable were "
             "checked in full by both kernels instead"
             + (f" ({RELEASE_COLD_ENV}=1)" if release_cold() else ""))
    try:
        lg = declledger.open_ledger(lrun.store, lrun.keys_root, declledger.checkpoints(lrun.store, CUSTODES))
    except declledger.LedgerError as e:
        rep.fail(f"release: ledger: {e}")
        return
    total = dead = 0
    example = ""
    for c in cones:
        if not c.node_keys:
            rep.fail(f"release: imported declarations not certified: {c.label}: no ledger keys ({c.why or 'the unit did not pass'})")
            continue
        try:
            gone, stand = declledger.node_problems(lg, sorted(c.node_keys))
        except decide.DecideError as e:
            rep.fail(f"release: {c.label}: {e}")
            continue
        total += len(c.node_keys)
        dead += len(gone)
        example = example or next((f"{k[:16]} ({c.label})" for k in gone), "")
        if not stand and not gone:
            rep.fail(f"release: imported declarations not certified: {c.label}: custodes-decide says the keys do not stand")
    if dead:
        rep.fail(f"release: imported declarations not certified: {dead} of {total} node keys not alive in the "
                 f"ledger, e.g. {example}")
    rep.note(f"release: {total - dead} of {total} node keys alive in the ledger (head counter {lg.head.counter})")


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
                               "preflight.py", "declledger.py", "decide.py")),
            *(CUSTODES / "lean" / f for f in decide.SOURCES)]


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
    """Empty when the ledger may be used for this run, else why not. A cold release never uses it; a warm release
    (the default, A30 as amended 19 December 2026) reads it only when asked (CUSTODES_G3_LEDGER=reuse), takes an
    entry only if its signature, key and inputs verify, and never records (gate())."""
    if release and release_cold():
        return f"cold release ({RELEASE_COLD_ENV}=1)"
    if release and os.environ.get(LEDGER_ENV) != "reuse":
        return f"release run (read only when asked: {LEDGER_ENV}=reuse; a release records nothing)"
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


R_UNBUILT = "standalone file imports a module that no named library imports"


def unbuilt_imports(t: Target, cfg: Table) -> list[str]:
    """Every import of a [replay] standalone file that this run does not build, as "<file>: <module>". The run builds
    the named libraries, so Lake builds each library's root module and what that imports; any other project or package
    module keeps the .olean of an earlier build, whatever its source says by now, and a unit over it would be checked
    against, or reused for, the old content. Read from the sources, which is what Lake builds from. Only modules of the
    toolchain's own folder are free. Whatever cannot be read or found counts as not built, so a doubt refuses:
    a library source that is missing, ambiguous or not understood whole adds none of its imports."""
    from custodes_cert import certbatch
    files = sorted({p for pat in cfg.get("files", []) for p in t.root.glob(pat)})
    wanted = {p: certbatch.imports_in(p.read_text(encoding="utf-8")) for p in files}
    if not any(wanted.values()):
        return []
    lean = t.lean()
    project = lean.get("mode", "project") == "project"
    host: Path = t.root / str(lean["project"]) if project else CUSTODES / "lean"
    libs: list[Table] = lean.get("libs", []) if project and cfg.get("library") else []
    own = (host / ".lake" / "build" / "lib" / "lean").resolve()
    dirs = [Path(d).resolve() for d in lean_path(host, None).split(":") if d]
    roots = [t.root / str(lib["srcDir"]) for lib in libs] + [       # a package root: three levels above its build
        host if d == own else d.parents[3] for d in dirs if len(d.parents) > 3 and not _is_toolchain(d)]
    built: set[str] = set()
    stack = [str(lib["name"]) for lib in libs]
    while stack:
        m = stack.pop()
        if m in built:
            continue
        built.add(m)
        srcs = {p.resolve() for r in roots if (p := r / (m.replace(".", "/") + ".lean")).is_file()}
        imports = certbatch.imports_of(srcs.pop()) if len(srcs) == 1 else []
        if certbatch.UNREAD not in imports:
            stack.extend(imports)

    def toolchain(m: str) -> bool:                                  # the first folder that has it, as Lean loads it
        return next((_is_toolchain(d) for d in dirs if (d / (m.replace(".", "/") + ".olean")).is_file()), False)

    return [f"{p.relative_to(t.root)}: {'an import that cannot be read' if m == certbatch.UNREAD else m}"
            for p, ms in wanted.items() for m in dict.fromkeys(ms) if m not in built and not toolchain(m)]


def gate() -> int:
    # read-time key compatibility (custodes_cert/keycompat.py): a miss under a new unit or path B key may accept an
    # old-scheme record whose inputs are provably today's; nothing is written. gate() is in KEY_EXEMPT and the
    # module is outside every key, so this wiring re-keys nothing (tools/key_screen.py)
    from custodes_cert import keycompat
    keycompat.install_g3(sys.modules[__name__])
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
    unbuilt = unbuilt_imports(t, cfg)
    if unbuilt:                 # refused before anything is looked up, built or recorded
        for u in unbuilt:
            rep.fail(f"{R_UNBUILT}: {u}; import it from a library named in [lean] libs, so that the run builds it")
        return rep.finish()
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
    record = before is not None and not release      # a release run records nothing (passledger._refusal)
    try:
        code = replay(a, t, cfg, fresh, release, run_id, rep)
    except Exception:
        if record and before is not None:
            ledger_record(t, step, before, 2, rep, run_id)
        raise
    if record and before is not None:
        ledger_record(t, step, before, code, rep, run_id)
    return code


def replay(a: argparse.Namespace, t: Target, cfg: Table, fresh: bool, release: bool, run_id: str,
           rep: Report) -> int:
    tamper = cfg.get("tamper")
    if release:
        os.environ["CUSTODES_COLD"] = "1"                    # no unit receipt in a release; the ledger counts (A30)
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
    lrun: LedgerRun | None = None
    why_no_ledger = ledger_applies_to(Path(a.target), cfg, fresh, tamper)
    if release:
        rep.note(RELEASE_COLD_NOTE if release_cold() else RELEASE_NOTE)     # item 8e
    if why_no_ledger:
        rep.note(f"ledger: not used ({why_no_ledger}); every declaration is checked in full")
    else:
        lrun = open_ledger_run(rep, signers_root)
        if lrun is None:
            return rep.finish()
        lrun.release = release

    def unit(label: str, uhost: Path, mods: list[str], extra: Path | None, ud: Path, prep_s: float,
             prepare: Callable[[], None] | None = None,
             sources: dict[str, str] | None = None) -> Callable[[Report], None]:
        slot = len(jobs)
        srcs = sources or {}

        def go(urep: Report) -> None:
            try:
                check(urep)
            except (NoDecision, decide.DecideError) as e:       # nothing decided: the unit fails, for the reason named
                urep.fail(str(e) if isinstance(e, NoDecision) else f"{label}: {e}")

        def check(urep: Report) -> None:
            t0 = time.monotonic()
            exp, roots, dg = ud / "x.ndjson", ud / "x.roots", ud / "x.digest"
            ukey = ""
            bkeys: dict[str, str] = {}
            mfacts: list[str] = []
            look: declledger.UnitLook | None = None
            prepared = False
            keep_rec = False        # release: a unit record is already in the ledger; not stored again
            if lrun is not None:
                ukey = unit_key(label, uhost, mods, srcs)
                bkeys = pathb_keys(uhost, mods, srcs)
                mfacts = [declledger.module_line(lrun.lg, bkeys[m], m) for m in mods]
                look = cached_unit(lrun, ukey, label, urep, mfacts)
                if look is not None and look.record is not None and look.whole:
                    n = int(cast(int, look.record["decls"]))
                    # F4: path B is answered with the whole unit, so a revoked (or absent) path B key sends its module
                    # to path B again even though every node key is alive
                    stale = [m for m, w in zip(mods, look.modules, strict=True) if w != "reused"]
                    with lrun.lock:
                        lrun.reused += n
                        lrun.units_reused += 1
                        lrun.pathb_reused += len(mods) - len(stale)
                        lrun.pathb_run += len(stale)
                    cones[slot] = UnitCone(label, {}, None, "", frozenset(look.nodes), True)
                    urep.note(f"{label}: REUSED BY KEY (ledger unit {ukey[:16]}): {n} declarations, every node "
                              f"key alive, its certificate file intact; not compiled, exported, digested or checked; "
                              f"{time.monotonic() - t0:.1f} s")
                    if stale:
                        urep.note(f"{label}: path B: {len(stale)} module(s) whose path B key is not alive "
                                  f"(revoked or absent) are checked again: {', '.join(stale)}")
                        if prepare is not None:
                            prepare()
                        check_olean(label, uhost, stale, extra, fresh, urep, ud)
                    return
                if look is not None and lrun.release and not look.cached:
                    # item 8e: a unit record over a node that does not count is not used in a release
                    urep.note(f"{label}: release: ledger unit {ukey[:16]} not used (an entry does not count); "
                              "exported, cross-checked and checked in full")
                    look, keep_rec = None, True
                if look is not None:
                    urep.note(f"{label}: ledger unit {ukey[:16]} holds, but {len(look.dead)} node key(s) do not count "
                              f"any more ({next(iter(look.dead.values()), 'its record names none')}): the unit is checked again"
                              + ("; its cached export is reused" if look.cached else ""))
                    if look.cached:
                        for nm in declledger.CACHED:
                            shutil.copyfile(lrun.store / "exports" / ukey / nm, ud / nm)
                    else:
                        look = None
            if not exp.exists():
                if prepare is not None:
                    prepare()
                    prepared = True
            todo = mods
            if lrun is not None:
                a = decide.ask("pathb", mfacts, lrun.release, release_cold())
                todo = [m for m, w in zip(mods, a.words["M"], strict=True) if w != "reused"]
                with lrun.lock:
                    lrun.pathb_reused += len(mods) - len(todo)
                    lrun.pathb_run += len(todo)
            if todo and prepare is not None and not prepared:
                prepare()
            # Path B reads the .olean files, the exporter and OleanDigest too, and none reads what another writes, so
            # none waits for another's result. Which of them overlap is up to the memory budget: two processes of 24G
            # do not fit, so these take turns in any order; the shares of path B and the later stages of path A do
            # overlap. Path B reports into a report of its own, added after that of path A, so the output does not
            # depend on the schedule.
            brep = Report("G3")
            with ThreadPoolExecutor(max_workers=3) as pool:
                b_job = pool.submit(check_olean, label, uhost, todo, extra, fresh, brep, ud) if todo else None
                if not exp.exists():
                    x_job = pool.submit(export_modules, uhost, mods, extra, exp, roots)
                    d_job = pool.submit(olean_digests, uhost, mods, extra, dg, td)
                    x_job.result()
                    d_job.result()
                c = cones[slot] = check_export(label, exp, roots, urep, ud, tamper, uhost,
                                               prep_s + time.monotonic() - t0, dg,
                                               "fresh-closure" if fresh else ("release" if release else "default"),
                                               run_id, lrun=lrun)
                ran = [b_job.result()] if b_job is not None else []
            merge_reports(urep, [brep])
            if not todo:
                urep.note(f"{label}: path B: all {len(mods)} module(s) reused by key (ledger)")
            if lrun is not None and c.kernels:
                a = decide.ask("append", [*c.facts, f"D {len(urep.findings)}", c.kernels, *mfacts, *ran,
                                          f"G {decide.flag(c.batch is not None)} {decide.flag(look is not None)}"],
                               lrun.release, release_cold())
                if a.yes("append"):
                    entries: list[Table] = [] if c.batch is None else [
                        c.batch, *({"op": "cert", "key": c.keys[i], "b": "last"} for i in a.write)]
                    entries += [{"op": "pathb", "key": bkeys[m], "module": m}
                                for m, w in zip(mods, a.words["M"], strict=True) if w == "replay-new"]
                    if look is None and not keep_rec:
                        try:
                            entries.append(store_unit(lrun, ukey, label, c, ud))
                        except OSError as e:
                            urep.note(f"{label}: ledger: unit record not stored ({e})")
                    lrun.add(entries)
                elif not urep.findings and not (a.yes("certify") and a.yes("covered")):
                    urep.fail(f"{label}: custodes-decide does not let the unit be recorded, although nothing was found")
            exp.unlink(missing_ok=True)
        return go

    with tempfile.TemporaryDirectory(prefix="g3-") as tds:
        td = Path(tds)
        for h in sorted(hosts):
            # compiled once, before any unit starts; with the ledger, once per toolchain and driver source
            digest_binary(h, td, lrun.store / "bin" if lrun is not None else None)
            export_binary(h, td, lrun.store / "bin" if lrun is not None else None)

        if cfg.get("library"):
            if lean.get("mode", "project") != "project":
                raise GateError("replay.library needs [lean] mode = project")
            libs = [lib["name"] for lib in lean.get("libs", [])]
            t0 = time.monotonic()
            b = run(["lake", "build", *libs], host, 7200)
            if b.returncode != 0:
                raise GateError("lake build failed:\n" + (b.stdout + b.stderr)[-2000:])
            built = len(re.findall(r"^\S*\s*\[\d+/\d+\] Built ", b.stdout, re.M))
            rep.note(f"lake build {' '.join(libs)}: {time.monotonic() - t0:.1f} s, {built} module(s) built "
                     "(Lake's trace skips unchanged modules)")
            mods = sorted(lib_modules(t))
            ld = td / "library"
            ld.mkdir()
            jobs.append(unit(f"library ({len(mods)} modules)", host, mods, None, ld, time.monotonic() - t0))

        # standalone files: each compiled as its own module, then exported together (one import of
        # their common dependencies instead of one per file)
        file_mods: dict[str, Path] = {}
        texts: dict[str, str] = {}          # read once: the name, the compiled text and the key speak of one text
        for pat in cfg.get("files", []):
            matches = sorted(t.root.glob(pat))
            if not matches:
                rep.fail(f"replay file pattern {pat!r} matches nothing")
            for p in matches:
                text = p.read_text(encoding="utf-8")
                mod = content_module("G3File", text)
                if mod in file_mods:
                    rep.note(f"{p.relative_to(t.root)}: the same source as {file_mods[mod].relative_to(t.root)}, "
                             "checked once")
                    continue
                file_mods[mod], texts[mod] = p, text
        if file_mods:
            fd = td / "files"
            fd.mkdir()
            t0 = time.monotonic()
            # in the order of their content, not of their paths: a rename leaves the batches as they are
            ordered = sorted(file_mods.items())
            def compiled(mod: str) -> None:
                with BUDGET.take(COMPILE_G):
                    compile_module(host, texts[mod], mod, fd)
            with ThreadPoolExecutor(max_workers=COMPILE_JOBS) as pool:
                list(pool.map(compiled, [m for m, _ in ordered]))
            compile_s = time.monotonic() - t0
            for bi, batch in enumerate(clash_free_batches(host, fd, ordered)):
                bd = td / f"batch{bi}"
                bd.mkdir()
                rels = [str(p.relative_to(t.root)) for _, p in batch]
                label = rels[0] if len(rels) == 1 else f"{len(rels)} standalone files ({rels[0]} …)"
                jobs.append(unit(label, host, [m for m, _ in batch], fd, bd, compile_s, None,
                                 {m: texts[m] for m, _ in batch}))
                compile_s = 0.0   # the shared compile is charged to the first batch

        if cfg.get("certs"):
            sys.path.insert(0, str(CUSTODES / "python"))
            from custodes_cert import emit, heartbeats, schema
            files = sorted(q for d in t.cfg.get("certs", {}).get("dirs", []) for q in (t.root / d).glob("*.json"))
            if not files:
                rep.fail("replay.certs: no certificates found")
            seen: dict[str, str] = {}
            for p in files:
                # the heartbeat limit the certificate's sidecar declares (decision 4); a bad declaration is refused
                # for its named reason, never replaced by Lean's default
                try:
                    declared = heartbeats.declared(p)
                except heartbeats.HeartbeatError as hb_err:
                    rep.fail(f"cert {p.name}: {hb_err}")
                    continue
                try:
                    cert: object = schema.loads(p.read_text(encoding="utf-8"))
                except ValueError as unread:      # not JSON, or a key given twice, of which json.loads keeps the last
                    rep.fail(f"cert {p.name}: {unread}")
                    continue
                src, _ = emit.emit(cert, max_heartbeats=declared)
                mod = content_module("G3Cert", src)
                if mod in seen:
                    rep.note(f"cert {p.name}: the same source as cert {seen[mod]}, checked once")
                    continue
                seen[mod] = p.name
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
                jobs.append(unit(f"cert {p.name}", CUSTODES / "lean", [mod], ud, ud, 0.0, prep, {mod: src}))

        reps = [Report("G3") for _ in jobs]
        _NANODA_THREADS[0], threads_why = nanoda_threads(cfg, len(jobs))
        rep.note(f"nanoda: {threads_why}")
        with ThreadPoolExecutor(max_workers=UNIT_JOBS) as pool:
            futures = [pool.submit(job, r) for job, r in zip(jobs, reps)]
            errors = [f.exception() for f in futures]
        merge_reports(rep, reps)
        if lrun is not None:
            # units are independent: what passed in full is appended even if another unit errored
            finish_ledger(rep, lrun, release and not any(errors), [cones[i] for i in sorted(cones)])
        for e in errors:
            if e is not None:
                raise e
        units = len(jobs)
        if len(jobs) > 1:
            rep.note(f"{len(jobs)} units, up to {UNIT_JOBS} at once")
        if release and jobs and lrun is None:
            release_cone(rep, [cones[i] for i in sorted(cones)], run_id, signers_root)

    if units == 0:
        rep.fail("[replay] selects nothing; nothing was replayed")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("G3", gate)
