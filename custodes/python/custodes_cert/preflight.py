"""Preflight: the checks that must pass before any run (docs/plans/V0.1.8.1_PLAN.md, section "Preflight").

A run that can fail on its setup must fail in seconds, before the expensive part starts. Every battery (the
runner's `preflight` step, run_first), every G3 run (gates/g3_replay.py, before any unit) and every heavy
`tools/timed.sh --preflight` job runs these checks first. Any failed check refuses the run with a named reason
(the text before the first colon of the finding, e.g. "preflight: binary hash mismatch") and exit 2, the
runner's setup-error code, before a heavy job takes memory.

General, every run:
  toolchain   `lean --version` equals the lean-toolchain pin; `lake` answers; Python 3.11 or newer
  binaries    lean, leanchecker, nanoda_bin, leanexport: sha256 equal to gates/replay/binaries.toml, both as
              elan resolves them and as a `lake env` shell finds them first on PATH (a missing pin or another
              hash is refused); the `lean`, `lake`, `leanchecker`, `nanoda_bin` first on the run's own PATH is
              the elan proxy or a pinned binary (attack A05)
  keys        when the run signs: key present, outside the checkout, mode 600, OpenSSH private key header;
              every namespace the run signs under probed by a sign-and-verify of a scratch message; a release
              run is signed by the release key (principal release@author, A4)
  tree        the tree hash is computable; no generated file (the documents doc_stats.py rewrites) is dirty;
              no other battery holds this checkout's lock (.custodiet/battery.lock); no report folder of an
              earlier run (custodiet-report/, smoke-report/) lies in the checkout, where the tree hash would count it
  disk        hold for disk (owner, 19 Dec 2026: an infrastructure problem holds the run, it never fails a
              step): every filesystem holding the checkout, the report folder or the cache folder
              (~/.cache/custodes) has free at least the run's declared need plus a reserve. The need is the sum
              of the selected steps' disk_gb (steps.toml; STEP_DISK_DEFAULT_GB for a step that declares none),
              or --disk-gb; the reserve is DISK_RESERVE_GB, overridden by $CUSTODES_DISK_RESERVE_GB. A shortfall
              refuses the run with "HOLD: insufficient disk: PATH ...", naming the free and the needed GB
  resources   free disk for the outputs (declared need x 1.5); the memory-budget scheduler can grant the
              declared budget within its pool (a job that must queue is noted, never started short)
  timeouts    every step of the run has a declared time limit (A3)
  flags       no --fresh-closure or --fresh anywhere in the run's commands; a release with --cold runs with
              CUSTODES_COLD=1 (a release run is warm by default, A30 as amended 19 December 2026)
  sidecar scope
              in the folders of python/corpus that SCOPE_SENTENCES names, every sidecar's `scope` begins with the
              sentence of its folder, character by character, and every certificate has a sidecar; a folder that is
              missing or holds no sidecar is refused. A root without python/corpus (an installed package, another
              project) has nothing to check, and only that is no refusal
  git maintenance
              note-only, never refuses: the warnings of `tools/git_maint.py check --preflight` (a stale
              registered generated file, an unpushed branch, a pushed branch with no pull request) as notes
  release pin a release run only: the key keys/allowed_signers names for release@author has the SHA256
              fingerprint pinned outside every checkout (~/.config/custodes/release.fpr, or
              $CUSTODES_RELEASE_FPR for tests); the pin exists, is one well-formed line, is writable only by
              its owner and lies outside the checkout (module release_pin)
  documents   a release run only: no document states a stale count of the self-test or names another version than
              pyproject.toml's as the current one (tools/doc_stats.py --static)
G3 specifically:
  build       `lake build --no-build` of the target's libraries succeeds (no stale .olean)
  export      the export folder is writable with room; the exporter's format version starts with 3
  memory      per unit and process kind: recorded peak (timing ledger series g3unit:<unit>:<kind>) x 1.25
              fits under that kind's cap; no record: the default cap, reported; every cap fits the G3 budget
              and the budget fits the pool; LEAN_NUM_THREADS=2 for leanchecker on .olean files
  coverage    the modules to replay are exactly the built modules (no orphan .olean, no unbuilt module), the
              one-call prefixes cover every module, every certificate directory and file pattern selects files
  mode        path B in default mode: no --fresh-closure, no olean_mode = "fresh", no fixture test hook in a
              real target; a release run passes --release (on-demand declaration certificates)
  estimate    the five-run average of G3 on this variant, with the expected finish in Arizona time (MST); a run
              whose time limit cannot cover the estimate is refused

    python -m custodes_cert.preflight [--root DIR] [--release] [--g3] [--target T] [--budget-gb N]
                                      [--disk-gb N] [--timeout-s N] [--jobs N] [--no-lock] [-- COMMAND...]

Standard library only, Python 3.10 syntax (reading TOML needs 3.11, as for the runner)."""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, cast

from . import membudget, receipt, release_pin, sign, timings, treehash

# ------------------------------------------------------------------------------------- named reasons
R_TOOLCHAIN = "preflight: toolchain mismatch"
R_TOOL_MISSING = "preflight: tool missing"
R_PYTHON = "preflight: python out of range"
R_UNPINNED = "preflight: binary not pinned"
R_HASH = "preflight: binary hash mismatch"
R_SHADOW = "preflight: binary shadowed on PATH"
R_SSH_KEYGEN = "preflight: ssh-keygen not trusted"
R_KEY_MISSING = "preflight: signing key missing"
R_KEY_MODE = "preflight: signing key mode"
R_KEY_HEADER = "preflight: signing key header"
R_NAMESPACE = "preflight: namespace probe failed"
R_RELEASE_SIGNER = "preflight: release signer is not the release key"
R_TREE_HASH = "preflight: tree hash not computable"
R_GENERATED = "preflight: generated file dirty"
R_REPORT_LEFT = "preflight: report folder of an earlier run in the tree"
R_LOCKED = "preflight: checkout locked by another battery"
R_DISK = "preflight: disk short"
R_HOLD = "HOLD: insufficient disk"   # a hold, not a failure: the machine lacks room, the run is not at fault
R_MEMORY = "preflight: memory budget cannot be granted"
R_TIMEOUT = "preflight: no declared timeout"
R_SETUP = "preflight: setup missing"
R_FLAG = "preflight: forbidden flag"
R_SCOPE_SENTENCE = "preflight: sidecar without its scope sentence"
R_DOCS = "preflight: a document is out of date"
R_NOT_COLD = "preflight: cold release not cold"   # --release --cold without CUSTODES_COLD=1 (A30 as amended)
R_PIN_MISSING = "preflight: " + release_pin.R_MISSING
R_PIN_MALFORMED = "preflight: " + release_pin.R_MALFORMED
R_PIN_WRITABLE = "preflight: " + release_pin.R_WRITABLE
R_PIN_INSIDE = "preflight: " + release_pin.R_INSIDE
R_PIN_DIFFERS = "preflight: " + release_pin.R_DIFFERS
G_STALE = "preflight G3: stale build"
G_EXPORT_DIR = "preflight G3: export directory not writable"
G_FORMAT = "preflight G3: export format"
G_UNIT_MEMORY = "preflight G3: unit memory over cap"
G_KERNEL = "preflight G3: kernel settings"
G_COVERAGE = "preflight G3: unit coverage"
G_MODE = "preflight G3: mode"
G_ESTIMATE = "preflight G3: estimate exceeds budget"

# G3's check_pins, plus leanexport (pinned by hash here, v0.1.8.1 step 8; G3 itself runs no leanexport binary)
PINNED = ("lean", "leanchecker", "nanoda_bin", "leanexport")
PATH_TOOLS = ("lean", "lake", "leanchecker", "nanoda_bin")   # if found on the run's PATH, must be trusted
REQUIRED_ON_PATH = ("lean", "lake")                         # steps call these by name (G3 resolves the kernels)
ELAN_DIR = Path.home() / ".elan" / "bin"
FORBIDDEN_FLAGS = ("--fresh-closure", "--fresh")
RELEASE_PRINCIPAL = "release@author"
KEY_HEAD = "-----BEGIN OPENSSH PRIVATE KEY-----"
KEY_TAIL = "-----END OPENSSH PRIVATE KEY-----"
RUN_KINDS = ("toolcert", "runreport", "receipt")    # namespaces every signed run signs under
G3_KINDS = ("declcert",)                            # and G3's declaration bundles
LEDGER_KINDS = ("passledger",)                      # and the pass ledger, when G3 will record its verdict there


def signing_kinds(g3: bool, release: bool, env: Mapping[str, str]) -> tuple[str, ...]:
    """The namespaces a run signs under, each probed by check_keys: every signed run's, G3's declaration bundles
    when G3 runs, and the pass ledger (custodes.passledger/1) when G3 will record to it: a G3 run that is neither a
    release run (a release records nothing, warm or cold: gates/g3_replay.py, gate) nor cold."""
    ledger = g3 and not release and env.get("CUSTODES_COLD") != "1"
    return RUN_KINDS + (G3_KINDS if g3 else ()) + (LEDGER_KINDS if ledger else ())
LOCK_REL = Path(".custodiet") / "battery.lock"
DISK_MARGIN = 1.5
DOCS_TIMEOUT_S = 60             # tools/doc_stats.py --static takes under a second
REPORT_NEED_GB = 1.0            # declared, not measured: report, logs and tool certificates of one run
EXPORT_NEED_GB = 8.0            # declared, not measured: G3's export folder for the largest unit
DISK_RESERVE_GB = 50.0          # free space kept on every filesystem a run writes to, beyond its declared need
DISK_RESERVE_ENV = "CUSTODES_DISK_RESERVE_GB"
STEP_DISK_DEFAULT_GB = 0.5      # a step that declares no disk_gb in steps.toml writes little
CACHE_DIR = Path.home() / ".cache" / "custodes"
MEM_MARGIN = membudget.MARGIN   # 1.25
OLEAN_THREADS_REQUIRED = 2      # the rc -9 fix of IC 4
MAX_THREADS = 12
MIN_PYTHON = (3, 11)
# v0.1.9 step 13a: the sentence with which `scope` begins in every sidecar of a folder of python/corpus. The folder decides, not the
# key `family`, so a sidecar cannot leave the check by another family. A row whose folder is missing is refused: a new row
# comes with its folder.
_RELABELINGS = ("This is about the stated table of relabelings only: it does not say what the sign means, that any community reads it "
                "so, or why.")
SCOPE_SENTENCES: dict[str, str] = {
    "readings": _RELABELINGS,
    "histories": _RELABELINGS,
    "signaling": "This is about the stated game only: it does not say what a message means, that any speaker plays it so, or why.",
    "heldout": "This is about the stated numbers only: a textbook or constructed instance, no result of any paper and no statement about people.",
    "evolution": "This is about the stated payoffs only: a textbook or constructed game, no statement about animals, people or traffic.",
    "exposure": "This is about the stated numbers and the stated rule only: it does not say that the technique works or that it does not work.",
    "imaging_budget": "This is about the stated numbers only: a constructed chain of three stages, no statement about any program, device or image.",
}
# A3 (step 8 of v0.1.8.1): every step declares its own timeout_s in steps.toml; the run's limit is no substitute.
REQUIRE_OWN_TIMEOUT = True
ARIZONA = _dt.timezone(_dt.timedelta(hours=-7), "MST")
FIXTURE_HOOKS = ("pin_file", "path_prepend", "tamper", "release", "signers_root", "olean_mode")
# the exporter library G3's driver (gates/replay/ExportModules.lean) calls, asked to export nothing: it prints
# only its metadata line, with the format version every export it writes carries
EXPORT_PROBE = ("import LeanExport.Basic\nopen Lean\n"
                "def main : IO Unit := do\n"
                "  initSearchPath (← findSysroot)\n"
                "  let env ← importModules #[{ module := `Init.Prelude }] {}\n"
                "  LeanExport.dumpEnv env (some [])\n")
PROBE_TIMEOUT_S = 120
GIT_MAINT_REL = Path("tools") / "git_maint.py"   # the checkout's git maintenance tool (not part of the package)
GIT_MAINT_TIMEOUT_S = 60


# ------------------------------------------------------------------------------------------ results

@dataclass
class Check:
    """One check: its name, its findings (each starts with a named reason) and its notes."""
    name: str
    findings: list[str] = field(default_factory=list[str])
    notes: list[str] = field(default_factory=list[str])
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.findings

    def fail(self, reason: str, detail: str) -> None:
        self.findings.append(f"{reason}: {detail}")

    def note(self, text: str) -> None:
        self.notes.append(text)


@dataclass
class Result:
    checks: list[Check] = field(default_factory=list[Check])

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def findings(self) -> list[str]:
        return [f for c in self.checks for f in c.findings]

    @property
    def holds(self) -> list[str]:
        """The findings that hold the run for want of disk (R_HOLD), printed first by every entry point."""
        return [f for f in self.findings if f.startswith(R_HOLD)]

    def first_reason(self) -> str:
        f = self.findings
        return f[0] if f else ""

    def lines(self) -> list[str]:
        out: list[str] = []
        for c in self.checks:
            out.append(f"{'PASS' if c.ok else 'FAIL'}  preflight {c.name} ({c.seconds:.2f} s)")
            out += [f"  NOTE {n}" for n in c.notes]
            out += [f"  FAIL {f}" for f in c.findings]
        n_ok = sum(c.ok for c in self.checks)
        out.append(f"PREFLIGHT {'PASS' if self.ok else 'REFUSED'} {n_ok}/{len(self.checks)} checks"
                   + ("" if self.ok else f"; first: {self.first_reason()}"))
        return out

    def summary(self) -> str:
        return self.lines()[-1]

    def as_json(self) -> dict[str, object]:
        return {"ok": self.ok, "checks": [{"name": c.name, "ok": c.ok, "findings": c.findings, "notes": c.notes,
                                           "seconds": round(c.seconds, 3)} for c in self.checks]}


def timed(name: str, fn: Callable[[Check], None]) -> Check:
    """Run one check function; an unexpected exception is a finding of that check, never a pass."""
    c = Check(name)
    t0 = time.monotonic()
    try:
        fn(c)
    except Exception as e:  # noqa: BLE001 - a check that cannot decide refuses
        c.fail(f"preflight: {name} could not run", f"{type(e).__name__}: {e}")
    c.seconds = time.monotonic() - t0
    return c


# ------------------------------------------------------------------------------------------ helpers

def _run(argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout: int = PROBE_TIMEOUT_S
         ) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(argv), cwd=cwd, env=dict(env), capture_output=True, text=True, errors="replace",
                          timeout=timeout, check=False, stdin=subprocess.DEVNULL)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tail(text: str, n: int = 3) -> str:
    return " | ".join(text.strip().splitlines()[-n:])[-400:]


def _toml(path: Path) -> dict[str, object]:
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(path.read_text(encoding="utf-8"))
    raise RuntimeError(f"reading {path.name} needs Python 3.11 or newer")


def run_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment checks run in: the given one (default os.environ) with elan's folder appended to PATH,
    as the runner gives its steps."""
    env = dict(os.environ if base is None else base)
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    if str(ELAN_DIR) not in parts and ELAN_DIR.is_dir():
        parts.append(str(ELAN_DIR))
    env["PATH"] = os.pathsep.join(parts)
    return env


def toolchain_pin(lean_dir: Path) -> str:
    return (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()


def arizona(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, ARIZONA).strftime("%Y-%m-%d %H:%M MST")


# --------------------------------------------------------------------------------- general: toolchain

def check_toolchain(c: Check, lean_dir: Path, env: Mapping[str, str],
                    py: tuple[int, int] = (sys.version_info[0], sys.version_info[1])) -> None:
    pin = toolchain_pin(lean_dir)
    want = pin.rsplit(":", 1)[-1].lstrip("v")
    try:
        r = _run(["lean", "--version"], lean_dir, env)
    except FileNotFoundError:
        c.fail(R_TOOL_MISSING, "lean is not on PATH")
        return
    if r.returncode != 0:
        c.fail(R_TOOLCHAIN, f"`lean --version` exited {r.returncode}: {_tail(r.stdout + r.stderr)}")
    elif f"version {want}," not in r.stdout:
        c.fail(R_TOOLCHAIN, f"`lean --version` says {r.stdout.strip()[:120]!r}; the pin is {pin}")
    else:
        c.note(f"lean {want} as pinned ({pin})")
    try:
        lk = _run(["lake", "--version"], lean_dir, env)
        if lk.returncode != 0:
            c.fail(R_TOOL_MISSING, f"`lake --version` exited {lk.returncode}: {_tail(lk.stdout + lk.stderr)}")
    except FileNotFoundError:
        c.fail(R_TOOL_MISSING, "lake is not on PATH")
    if py < MIN_PYTHON:
        c.fail(R_PYTHON, f"Python {py[0]}.{py[1]}; the runner needs {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer")


# ---------------------------------------------------------------------------------- general: binaries

def check_binaries(c: Check, lean_dir: Path, pin_file: Path, env: Mapping[str, str]) -> None:
    tc = toolchain_pin(lean_dir)
    raw = _toml(pin_file).get(tc)
    if not isinstance(raw, dict):
        c.fail(R_UNPINNED, f"no binary pins for toolchain {tc} in {pin_file.name}")
        return
    pins = {str(k): str(v) for k, v in cast("dict[object, object]", raw).items()}
    for name in PINNED:
        r = _run(["elan", "which", name], lean_dir, env)
        path = Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None
        if path is None or not path.is_file():
            c.fail(R_TOOL_MISSING, f"{name}: elan finds none for {tc} ({_tail(r.stdout + r.stderr)})")
            continue
        got = _sha256(path)
        if name not in pins:
            c.fail(R_UNPINNED, f"{name} (toolchain {tc}, sha256 {got})")
        elif got != pins[name]:
            c.fail(R_HASH, f"{name}: {path}: sha256 {got}, pinned {pins[name]}")
    # what a `lake env` shell runs first (Lake puts package bin folders before the toolchain: A05)
    script = "; ".join(f"command -v {n} || echo MISSING:{n}" for n in PINNED)
    r = _run(["lake", "env", "sh", "-c", script], lean_dir, env)
    found = r.stdout.split()
    if r.returncode != 0 or len(found) != len(PINNED):
        c.fail(R_SHADOW, f"cannot resolve {', '.join(PINNED)} under lake env: {_tail(r.stdout + r.stderr)}")
    else:
        for name, p in zip(PINNED, found):
            if p.startswith("MISSING:") or not Path(p).is_file():
                c.fail(R_SHADOW, f"{name}: none on PATH under lake env")
            elif name in pins and _sha256(Path(p)) != pins[name]:
                c.fail(R_SHADOW, f"{name}: {p} is first on PATH under lake env and is not the pinned binary")
    # what the run's own PATH finds first: the elan proxy (which resolves the pinned toolchain), the pinned
    # toolchain's own folder, or (for a pinned name) a file with the pinned hash
    tc_bin = _elan_bin_dir(lean_dir, env)
    trusted: set[Path] = {ELAN_DIR.resolve()}
    if tc_bin:
        trusted.add(Path(tc_bin).resolve())
    for name in PATH_TOOLS:
        w = shutil.which(name, path=env.get("PATH", ""))
        if w is None:
            if name in REQUIRED_ON_PATH:
                c.fail(R_TOOL_MISSING, f"{name} is not on PATH")
            continue
        if Path(w).parent.resolve() in trusted:
            continue
        if name in pins and _sha256(Path(w).resolve()) == pins[name]:
            continue
        c.fail(R_SHADOW, f"{name}: {w} is first on PATH; it is neither the elan proxy, the pinned toolchain's "
                         "binary nor a file with the pinned hash")
    if c.ok:
        c.note(f"pinned binaries for {tc}: " + ", ".join(f"{n} {pins[n][:12]}" for n in PINNED))


def _elan_bin_dir(lean_dir: Path, env: Mapping[str, str]) -> str | None:
    """The toolchain's bin folder (where `lake` itself lives; lake has no pin of its own)."""
    r = _run(["elan", "which", "lean"], lean_dir, env)
    return str(Path(r.stdout.strip()).parent) if r.returncode == 0 and r.stdout.strip() else None


# ------------------------------------------------------------------------------- general: ssh-keygen

def check_ssh_keygen(c: Check, env: Mapping[str, str], exe: Path | None = None) -> None:
    """The ssh-keygen that decides every signature verdict (pinning audit item 5): sign.ssh_keygen_path()'s
    binary (or `exe`) must be root-owned and not group or world writable, and the first ssh-keygen on the run's
    PATH (what helper scripts call by name) must be that same file."""
    if exe is None:
        given = env.get(sign.SSH_KEYGEN_ENV)
        exe = Path(given) if given else sign.default_ssh_keygen()
    why = sign.ssh_keygen_problem(exe)
    if why is not None:
        c.fail(R_SSH_KEYGEN, why)
        return
    real = exe.resolve()
    w = shutil.which("ssh-keygen", path=env.get("PATH", ""))
    if w is not None and Path(w).resolve() != real:
        c.fail(R_SHADOW, f"ssh-keygen: {w} is first on PATH; it is not the trusted {real}")
        return
    c.note(f"ssh-keygen {real} sha256 {_sha256(real)[:12]}")


# -------------------------------------------------------------------------------------- general: keys

def key_path(env: Mapping[str, str]) -> Path:
    k = env.get("CUSTODES_SIGNING_KEY")
    return (Path(k).expanduser() if k else sign.DEFAULT_KEY).resolve()


def check_keys(c: Check, root: Path, key: Path, kinds: Sequence[str], release: bool) -> None:
    if not key.is_file():
        c.fail(R_KEY_MISSING, f"{key} (set CUSTODES_SIGNING_KEY or create {sign.DEFAULT_KEY})")
        return
    if key.is_relative_to(root.resolve()):
        c.fail(R_KEY_MISSING, f"{key} lies inside the checkout {root}; private keys never enter a checkout")
        return
    mode = key.stat().st_mode & 0o777
    if mode & 0o077:
        c.fail(R_KEY_MODE, f"{key} has mode {mode:o}; a private key must be 600")
    lines = [x.strip() for x in key.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    if not lines or lines[0] != KEY_HEAD or lines[-1] != KEY_TAIL:
        c.fail(R_KEY_HEADER, f"{key} is not an OpenSSH private key (header {lines[0][:40] if lines else ''!r})")
        return
    principal = receipt.principal_of(key, root)
    with tempfile.TemporaryDirectory(prefix="custodes-preflight-") as td:
        for kind in kinds:
            msg = Path(td) / f"probe-{kind}.txt"
            msg.write_text(f"custodes preflight probe {kind} {time.time()}\n", encoding="utf-8")
            try:
                sign.sign(msg, key, kind)
            except sign.SignError as e:
                c.fail(R_NAMESPACE, f"{sign.NAMESPACES[kind]}: cannot sign: {e}")
                continue
            v = sign.verify(msg, root, kind)
            if not v.ok:
                c.fail(R_NAMESPACE, f"{sign.NAMESPACES[kind]}: {v.reason}")
    if release and principal != RELEASE_PRINCIPAL:
        c.fail(R_RELEASE_SIGNER, f"the key {key.name} is principal {principal!r}, not {RELEASE_PRINCIPAL}")
    if c.ok:
        c.note(f"key {key.name} (principal {principal}) signs and verifies under "
               + ", ".join(sign.NAMESPACES[k] for k in kinds))


def check_docs(c: Check, root: Path) -> None:
    """A release says what it is: no document states a stale count of the self-test or names an older version as the
    current one (tools/doc_stats.py --static, under a second). The step `docstats` finds a stale count after the
    self-test, an hour into the run; the version was found by nobody (v0.1.8.3 stood as the current one in 0.1.9)."""
    tool = root / "tools" / "doc_stats.py"
    if not tool.is_file():
        c.fail(R_DOCS, f"no {tool}: the counts and the version in the documents cannot be checked")
        return
    r = subprocess.run([sys.executable, "-B", str(tool), "--static"], cwd=root, capture_output=True, text=True,
                       timeout=DOCS_TIMEOUT_S, stdin=subprocess.DEVNULL, check=False)
    lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
    if r.returncode != 0:
        said = [x for x in lines if x.startswith("STALE ")] or lines[-3:] or ["it said nothing"]
        c.fail(R_DOCS, f"doc_stats.py --static exits {r.returncode}: " + "; ".join(x[:300] for x in said[:8]))
        return
    c.note(lines[-1][:200] if lines else "documents current")


def check_release_pin(c: Check, root: Path, env: Mapping[str, str]) -> None:
    """A release run: the release line of keys/allowed_signers is trusted only if its key's fingerprint equals
    the pin outside the checkout (release_pin.problem, the same function the runner calls)."""
    pin = release_pin.problem(root, env)
    if pin is None:
        c.note(f"release key matches the pinned fingerprint ({release_pin.pin_path(env)})")
        return
    why, detail = pin
    if why == release_pin.R_MISSING:
        c.fail(R_PIN_MISSING, detail)
    elif why == release_pin.R_MALFORMED:
        c.fail(R_PIN_MALFORMED, detail)
    elif why == release_pin.R_WRITABLE:
        c.fail(R_PIN_WRITABLE, detail)
    elif why == release_pin.R_INSIDE:
        c.fail(R_PIN_INSIDE, detail)
    else:
        c.fail(R_PIN_DIFFERS, detail)


# -------------------------------------------------------------------------------------- general: tree

def lock_path(root: Path) -> Path:
    return root / LOCK_REL


@contextlib.contextmanager
def battery_lock(root: Path) -> Generator[IO[str], None, None]:
    """Hold this checkout's battery lock (exclusive, non-blocking); raises BlockingIOError if another holds it."""
    p = lock_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    fh = p.open("a", encoding="utf-8")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise
    try:
        yield fh
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def generated_files(root: Path) -> list[str]:
    """The documents a run itself rewrites (tools/doc_stats.toml entries; their PDFs)."""
    p = root / "tools" / "doc_stats.toml"
    if not p.is_file():
        return []
    entries = _toml(p).get("entry", [])
    files = sorted({str(cast("dict[str, object]", e).get("file")) for e in cast("list[object]", entries)
                    if isinstance(e, dict)})
    return files + [f[:-3] + ".pdf" for f in files if f.endswith(".md") and (root / (f[:-3] + ".pdf")).is_file()]


def check_tree(c: Check, root: Path, exclude: tuple[str, ...], lock_held: bool,
               generated: Sequence[str] | None = None) -> None:
    try:
        h = treehash.tree_hash(root, exclude)
        c.note(f"tree hash {h[:12]}")
        for d in receipt.left_reports(root, exclude):
            c.fail(R_REPORT_LEFT, f"{d}/ is not this run's report folder, so the tree hash counts it and would match no "
                                  f"clean checkout; move it out of {root} or delete it")
    except (treehash.TreeHashError, OSError) as e:
        c.fail(R_TREE_HASH, str(e))
    gen = list(generated) if generated is not None else generated_files(root)
    if gen:
        r = _run(["git", "status", "--porcelain", "--", *gen], root, os.environ)
        dirty = [ln[3:] for ln in r.stdout.splitlines() if ln.strip()]
        if r.returncode != 0:
            c.fail(R_GENERATED, f"git status failed: {_tail(r.stderr)}")
        elif dirty:
            c.fail(R_GENERATED, f"{', '.join(dirty[:5])} changed and not committed; a run rewrites these")
    if lock_held:
        c.note(f"battery lock {LOCK_REL.as_posix()} held by this run")
        return
    try:
        with battery_lock(root):
            pass
    except BlockingIOError:
        c.fail(R_LOCKED, f"{lock_path(root)} is held; another battery writes in this checkout")


# --------------------------------------------------------------------------------- general: resources

def check_disk(c: Check, needs: Sequence[tuple[Path, float, str]]) -> None:
    """needs: (folder, declared need in GB, what); each folder needs need x DISK_MARGIN free."""
    for folder, gb, what in needs:
        d = folder
        while not d.exists() and d != d.parent:
            d = d.parent
        free = shutil.disk_usage(d).free / 1e9
        if free < gb * DISK_MARGIN:
            c.fail(R_DISK, f"{what}: {free:.1f} GB free at {d}, need {gb:g} GB x {DISK_MARGIN}")
        else:
            c.note(f"{what}: {free:.0f} GB free at {d} (need {gb * DISK_MARGIN:g})")


def disk_reserve_gb(env: Mapping[str, str]) -> float:
    """The reserve: $CUSTODES_DISK_RESERVE_GB when set (a non-negative number), else DISK_RESERVE_GB."""
    raw = env.get(DISK_RESERVE_ENV, "").strip()
    if not raw:
        return DISK_RESERVE_GB
    v = float(raw)   # a malformed value raises: timed() makes it a finding, never a silent default
    if not v >= 0:
        raise ValueError(f"{DISK_RESERVE_ENV}={raw!r} is not a non-negative number of GB")
    return v


def disk_need_gb(steps: Sequence[StepPlan]) -> float:
    """The run's declared need: the selected steps' disk_gb, STEP_DISK_DEFAULT_GB for a step without one."""
    return sum(STEP_DISK_DEFAULT_GB if s.disk_gb is None else s.disk_gb for s in steps)


def _existing(p: Path) -> Path:
    d = p
    while not d.exists() and d != d.parent:
        d = d.parent
    return d


def check_disk_hold(c: Check, paths: Sequence[tuple[Path, str]], need_gb: float, reserve_gb: float) -> None:
    """Each filesystem holding one of `paths` (folder, what) has free at least need_gb + reserve_gb; a shortfall is
    a hold (R_HOLD), named by the path, its free GB and the GB needed. One finding per filesystem."""
    for name, gb in (("declared need", need_gb), ("reserve", reserve_gb)):
        if not (math.isfinite(gb) and gb >= 0):   # a negative need lowers the bar, and nan compares as "enough"
            c.fail(R_HOLD, f"the {name} of {gb} GB is no amount of room: give a non-negative number of GB")
            return
    want = need_gb + reserve_gb
    seen: set[int] = set()
    for folder, what in paths:
        d = _existing(folder)
        dev = d.stat().st_dev
        if dev in seen:
            continue
        seen.add(dev)
        free = shutil.disk_usage(d).free / 1e9
        if free < want:
            c.fail(R_HOLD, f"{d} ({what}): {free:.1f} GB free, {want:.1f} GB needed (declared {need_gb:g} GB + "
                           f"reserve {reserve_gb:g} GB); free space or move the run to a larger disk, then rerun")
        else:
            c.note(f"{what}: {free:.0f} GB free at {d} (needed {want:g} GB: declared {need_gb:g} + reserve "
                   f"{reserve_gb:g})")


def check_memory(c: Check, budget_gb: int | None) -> None:
    if budget_gb is None:
        c.note("no memory budget declared for this run")
        return
    pool = membudget.pool_gb()
    if budget_gb < 1 or budget_gb > pool:
        c.fail(R_MEMORY, f"declared budget {budget_gb} GB is outside the pool (1 to {pool} GB); it could never "
                         "be granted and would never start")
        return
    with membudget._state() as st:   # pyright: ignore[reportPrivateUsage]  # read under the scheduler's lock
        used = sum(e.gb for e in st["granted"])
        waiting = len(st["waiting"])
    if budget_gb > pool - used:
        c.note(f"{budget_gb} GB fits the {pool} GB pool but {used} GB is reserved now ({waiting} waiting): the "
               "job will wait in the queue, never start short")
    else:
        c.note(f"{budget_gb} GB grantable now ({used} of {pool} GB reserved)")


def check_resources(c: Check, report_dir: Path, budget_gb: int | None) -> None:
    check_disk(c, [(report_dir, REPORT_NEED_GB, "report folder")])
    check_memory(c, budget_gb)


# ------------------------------------------------------------------------------- general: timeouts, flags

@dataclass(frozen=True)
class StepPlan:
    """What preflight needs of one step of the run."""
    id: str
    argv: tuple[str, ...]
    timeout_s: int | None
    disk_gb: float | None = None   # declared in steps.toml; None: STEP_DISK_DEFAULT_GB


# What a step needs that tools/setup_env.sh makes inside the checkout (gitignored, so a fresh worktree has none).
# Without it the step could only stop with a setup error in its first second, after the run had started
# (v0.1.8.1 battery: selftest_advanced, "physcheck/.lake/build missing").
SETUP_NEEDS: dict[str, tuple[str, ...]] = {"selftest_advanced": ("lean/.lake/build", "physcheck/.lake/build")}


def check_setup(c: Check, root: Path, steps: Sequence[StepPlan],
                needs: Mapping[str, tuple[str, ...]] | None = None) -> None:
    table = SETUP_NEEDS if needs is None else needs
    seen = 0
    for s in steps:
        for rel in table.get(s.id, ()):
            seen += 1
            if not (root / rel).is_dir():
                c.fail(R_SETUP, f"{s.id} needs {rel}, which is missing in {root}; run bash tools/setup_env.sh "
                                "(or copy it from a built checkout of the same sources)")
    if seen and c.ok:
        c.note(f"{seen} per-checkout build folder(s) present for the selected steps")


def check_timeouts(c: Check, steps: Sequence[StepPlan], run_timeout_s: int | None,
                   require_own: bool = REQUIRE_OWN_TIMEOUT) -> None:
    lacking = [s.id for s in steps if s.timeout_s is None]
    if require_own and lacking:
        c.fail(R_TIMEOUT, f"{len(lacking)} step(s) declare no timeout_s: {', '.join(lacking[:8])}")
    elif lacking and (run_timeout_s is None or run_timeout_s <= 0):
        c.fail(R_TIMEOUT, f"{', '.join(lacking[:8])} have no timeout_s and the run has no positive limit")
    elif lacking:
        c.note(f"{len(lacking)} step(s) rely on the run's limit of {run_timeout_s} s: {', '.join(lacking[:8])}")
    bad = [s.id for s in steps if s.timeout_s is not None and s.timeout_s <= 0]
    if bad:
        c.fail(R_TIMEOUT, f"non-positive timeout_s on {', '.join(bad)}")


def forbidden_in(argv: Sequence[str]) -> list[str]:
    return [a for a in argv if a in FORBIDDEN_FLAGS or any(a.startswith(f + "=") for f in FORBIDDEN_FLAGS)]


def check_flags(c: Check, steps: Sequence[StepPlan], extra_argv: Sequence[str], release: bool,
                env: Mapping[str, str], cold: bool = False) -> None:
    """No manual-audit flag in any command; a cold release (--release --cold) runs with CUSTODES_COLD=1. A warm
    release (the default) is not required to be cold: it reuses through the verified paths only (A30 as amended)."""
    for s in steps:
        bad = forbidden_in(s.argv)
        if bad:
            c.fail(R_FLAG, f"step {s.id} passes {', '.join(bad)} (manual audit only, never in a run)")
    bad = forbidden_in(extra_argv)
    if bad:
        c.fail(R_FLAG, f"the command passes {', '.join(bad)} (manual audit only, never in a run)")
    if release and cold and env.get("CUSTODES_COLD") != "1":
        c.fail(R_NOT_COLD, "a release with --cold must run with CUSTODES_COLD=1 (no verdict reused)")


# --------------------------------------------------------------------------------- general: the scope sentence

def _scope_problem(sidecar: Path, sentence: str) -> str:
    """What is wrong with the first sentence of this sidecar's `scope`; "" when nothing is."""
    try:
        side = _toml(sidecar)
    except (OSError, ValueError) as e:      # not there, not UTF-8 or no TOML
        return f"cannot be read ({type(e).__name__}: {e})"
    if "scope" not in side:
        return "has no `scope`"
    scope = side["scope"]
    if not isinstance(scope, str):
        return f"has a `scope` that is no text ({scope!r})"
    if scope.startswith(sentence):
        return ""
    n = len(os.path.commonprefix([scope, sentence]))
    there = f"{scope[n]!r} (U+{ord(scope[n]):04X})" if n < len(scope) else "the end"
    return f"has a `scope` that does not begin with {sentence!r}: character {n + 1} is {there} in place of {sentence[n]!r}"


def check_sidecar_scope(c: Check, corpus: Path, sentences: Mapping[str, str] = SCOPE_SENTENCES) -> None:
    """Every sidecar of the folders named in `sentences` begins its `scope` with the sentence of the folder, character by
    character, and every certificate there has a sidecar. A folder that does not exist or holds no sidecar is refused, so a
    renamed folder does not switch the check off. A folder or a file that is a link is read where it leads; a linked folder
    inside one of them is refused, since the sidecars behind it would not be read. Where there is no corpus at all (an
    installed package, a project outside this checkout) there is nothing to check: the one place where something missing is
    no refusal."""
    if not os.path.lexists(corpus):
        c.note(f"no {corpus}: not a checkout of the corpus, no sidecar to check")
        return
    sidecars = 0
    for folder, sentence in sentences.items():
        d = corpus / folder
        found = sorted(d.rglob("*.meta.toml")) if d.is_dir() else []
        if not found:
            c.fail(R_SCOPE_SENTENCE, f"the folder {folder} of the corpus " + ("holds no sidecar" if d.is_dir() else "does not exist"))
        bad = [(p, problem) for p in found if (problem := _scope_problem(p, sentence))]
        bad += [(p, "is a certificate without a sidecar") for p in sorted(d.rglob("*.json"))
                if not p.with_name(p.stem + ".meta.toml").is_file()]
        bad += [(p, "is a link to a folder; its sidecars are not read") for p in sorted(d.rglob("*")) if p.is_symlink() and p.is_dir()]
        for p, problem in bad:
            c.fail(R_SCOPE_SENTENCE, f"{p.relative_to(corpus)} {problem}")
        sidecars += len(found)
    c.note(f"{sidecars} sidecars in {len(sentences)} folders read for their scope sentence")


# ------------------------------------------------------------------------------- general: git maintenance

def check_git_maint(c: Check, root: Path, env: Mapping[str, str], timeout: int = GIT_MAINT_TIMEOUT_S,
                    python: str | None = None) -> None:
    """Note-only: `tools/git_maint.py check --preflight` of the checkout (generated-stale, unpushed, no-pr). Each
    warning line it prints becomes a note; nothing it reports, and nothing that goes wrong running it, is ever a
    finding, so this check never refuses a run. The mandatory checks (tree, generated files dirty) stay where
    they are; this one only adds the maintenance warnings beside them."""
    script = root / GIT_MAINT_REL
    if not script.is_file():
        c.note(f"git_maint: not checked ({GIT_MAINT_REL.as_posix()} is absent in this checkout)")
        return
    e = dict(env)
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        r = _run([python or sys.executable, str(script), "check", "--preflight", "--repo", str(root)], root, e,
                 timeout=timeout)
    except subprocess.TimeoutExpired:
        c.note(f"git_maint: not checked (no answer within {timeout} s)")
        return
    except Exception as ex:  # noqa: BLE001 - note-only: a check that cannot run is a note, never a refusal
        c.note(f"git_maint: not checked ({type(ex).__name__}: {ex})")
        return
    lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    if r.returncode != 0:
        c.note(f"git_maint: check --preflight exited {r.returncode}: {_tail(r.stdout + r.stderr)}")
        return
    for x in lines:
        c.note(x)
    if not lines:
        c.note("git_maint: no generated-stale, unpushed or no-pr finding")


# ---------------------------------------------------------------------------------------------- G3

@dataclass(frozen=True)
class G3Settings:
    """What the G3 checks read: the host project, the units G3 will replay and its resource settings."""
    host: Path                         # the Lean project G3 builds and exports from
    libs: tuple[str, ...]              # its libraries (lake build --no-build of these)
    modules: tuple[str, ...]           # the library unit's modules, from the target's sources
    certs: tuple[Path, ...]            # certificate files (one unit each)
    cert_dirs_empty: tuple[str, ...]   # certificate directories / file patterns that select nothing
    units: tuple[str, ...]             # unit labels
    caps_g: Mapping[str, int]          # process kind -> cap in GB (olean, export, digest, kernel)
    budget_g: int                      # MEMORY_BUDGET_G
    olean_threads: int                 # LEAN_NUM_THREADS for leanchecker on .olean files
    unit_jobs: int
    replay_cfg: Mapping[str, object]   # the target's [replay] table
    fixture_target: bool               # the target lies under gates/fixtures (test hooks allowed)
    argv: tuple[str, ...]              # the G3 command line
    release: bool
    timeout_s: int                     # the G3 step's time limit
    variant: str                       # timing-ledger variant of this run's G3 step
    export_dir: Path


def unit_series(unit: str, kind: str) -> str:
    return f"g3unit:{unit}:{kind}"


def top_prefixes(modules: Sequence[str]) -> list[str]:
    ms = sorted(set(modules))
    return [m for m in ms if not any(o != m and m.startswith(o + ".") for o in ms)]


def check_g3_build(c: Check, s: G3Settings, env: Mapping[str, str]) -> None:
    r = _run(["lake", "build", "--no-build", *s.libs], s.host, env, timeout=600)
    if r.returncode != 0:
        # the remedy is named: a worktree whose lean/.lake was copied from an older one lacks the .olean files
        # of modules added since (wave 3: Custodes.Optimization.IIS, Custodes.Inference.MarginalBounds)
        c.fail(G_STALE, f"`lake build --no-build {' '.join(s.libs)}` exited {r.returncode} in {s.host}: "
                        f"{_tail(r.stdout + r.stderr)}; build first: `lake build {' '.join(s.libs)}` in {s.host} "
                        f"(the runner's build hook does this for a run; tools/setup_env.sh does it for a new checkout)")
    else:
        c.note(f"{', '.join(s.libs)} up to date ({_tail(r.stdout, 1)})")


def check_g3_export(c: Check, s: G3Settings, env: Mapping[str, str], probe_src: str = EXPORT_PROBE) -> None:
    try:
        s.export_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=s.export_dir, prefix="g3-preflight-") as fh:
            fh.write(b"x")
    except OSError as e:
        c.fail(G_EXPORT_DIR, f"{s.export_dir}: {e}")
        return
    check_disk(c, [(s.export_dir, EXPORT_NEED_GB, "G3 export folder")])
    for i, f in enumerate(list(c.findings)):
        if f.startswith(R_DISK):
            c.findings[i] = f"{G_EXPORT_DIR}: no room: {f}"
    with tempfile.TemporaryDirectory(prefix="g3-format-") as td:
        p = Path(td) / "ExportFormatProbe.lean"
        p.write_text(probe_src, encoding="utf-8")
        r = _run(["lake", "env", "lean", "--run", str(p)], s.host, env)
    line = next((x for x in r.stdout.splitlines() if x.startswith("{")), "")
    try:
        meta = cast("dict[str, object]", json.loads(line)).get("meta", {})
        fmt = cast("dict[str, dict[str, object]]", meta)["format"]["version"]
        exporter = cast("dict[str, dict[str, object]]", meta).get("exporter", {})
    except (ValueError, KeyError, TypeError, AttributeError):
        c.fail(G_FORMAT, f"the exporter's metadata could not be read (rc {r.returncode}): "
                         f"{_tail(r.stdout + r.stderr)}")
        return
    if not str(fmt).startswith("3."):
        c.fail(G_FORMAT, f"format version {fmt!r}; G3 reads format 3.x only")
    else:
        c.note(f"exporter {exporter.get('name')} {exporter.get('version')}, format {fmt}")


def check_g3_memory(c: Check, s: G3Settings, ledger: Path | None = None) -> None:
    pool = membudget.pool_gb()
    if s.budget_g > pool:
        c.fail(G_UNIT_MEMORY, f"G3 budget {s.budget_g} GB exceeds the pool of {pool} GB")
    for kind, cap in s.caps_g.items():
        if cap > s.budget_g:
            c.fail(G_UNIT_MEMORY, f"{kind} cap {cap} GB exceeds the G3 budget of {s.budget_g} GB")
    rows = [r for r in timings.load(ledger) if r.get("kind") == "run" and r.get("rc") in timings.COMPLETED
            and r.get("peak_kb")]
    unrecorded: list[str] = []
    for unit in s.units:
        for kind, cap in s.caps_g.items():
            peaks = [int(cast(int, r["peak_kb"])) for r in rows if r.get("id") == unit_series(unit, kind)]
            peaks = peaks[-timings.WINDOW:]
            if not peaks:
                unrecorded.append(f"{unit}/{kind}")
                continue
            need = max(peaks) * MEM_MARGIN / (1024 * 1024)
            if need > cap:
                c.fail(G_UNIT_MEMORY, f"{unit}: {kind} peak {max(peaks) / 1048576:.1f} GB x {MEM_MARGIN} = "
                                      f"{need:.1f} GB does not fit its cap of {cap} GB")
    if unrecorded:
        c.note(f"no recorded peak for {len(unrecorded)} unit/process pair(s); default caps "
               f"({', '.join(f'{k} {v}G' for k, v in s.caps_g.items())}) apply: {', '.join(unrecorded[:6])}"
               + (" ..." if len(unrecorded) > 6 else ""))
    if s.olean_threads != OLEAN_THREADS_REQUIRED:
        c.fail(G_KERNEL, f"leanchecker on .olean runs with LEAN_NUM_THREADS={s.olean_threads}; it must be "
                         f"{OLEAN_THREADS_REQUIRED} (the rc -9 fix of IC 4)")
    if not 1 <= s.unit_jobs <= MAX_THREADS:
        c.fail(G_KERNEL, f"{s.unit_jobs} units at once; at most {MAX_THREADS}")
    nt = s.replay_cfg.get("nanoda_threads")
    if isinstance(nt, int) and not 1 <= nt <= MAX_THREADS:
        c.fail(G_KERNEL, f"nanoda num_threads {nt}; at most {MAX_THREADS}")


def built_modules(host: Path, libs: Sequence[str]) -> set[str]:
    base = host / ".lake" / "build" / "lib" / "lean"
    out: set[str] = set()
    for lib in libs:
        if (base / f"{lib}.olean").is_file():
            out.add(lib)
        sub = base / lib
        if sub.is_dir():
            out |= {".".join(p.relative_to(base).with_suffix("").parts) for p in sub.rglob("*.olean")}
    return out


def check_g3_coverage(c: Check, s: G3Settings) -> None:
    want = set(s.modules)
    have = built_modules(s.host, s.libs)
    unbuilt = sorted(want - have)
    orphan = sorted(have - want)
    if unbuilt:
        c.fail(G_COVERAGE, f"{len(unbuilt)} module(s) have no .olean: {', '.join(unbuilt[:5])}")
    if orphan:
        c.fail(G_COVERAGE, f"{len(orphan)} orphan .olean file(s) with no source: {', '.join(orphan[:5])}")
    pre = top_prefixes(list(want))
    lost = [m for m in want if not any(m == p or m.startswith(p + ".") for p in pre)]
    if lost:
        c.fail(G_COVERAGE, f"the one-call prefixes do not cover {', '.join(sorted(lost)[:5])}")
    for what in s.cert_dirs_empty:
        c.fail(G_COVERAGE, f"{what} selects nothing; a unit would be silently dropped")
    if c.ok:
        c.note(f"{len(s.units)} unit(s): library of {len(want)} module(s) in {len(pre)} prefix call(s), "
               f"{len(s.certs)} certificate(s)")


def check_g3_mode(c: Check, s: G3Settings) -> None:
    bad = forbidden_in(s.argv)
    if bad:
        c.fail(G_MODE, f"G3 is called with {', '.join(bad)}; runs use path B in default mode")
    if s.replay_cfg.get("olean_mode") == "fresh":
        c.fail(G_MODE, "[replay] olean_mode = \"fresh\" replays whole closures; runs use default mode")
    if not s.fixture_target:
        hooks = [h for h in FIXTURE_HOOKS if h in s.replay_cfg]
        if hooks:
            c.fail(G_MODE, f"test hook(s) {', '.join(hooks)} in a real target's [replay]")
    if s.release and "--release" not in s.argv:
        c.fail(G_MODE, "a release run's G3 lacks --release (imported declarations certified on demand)")
    if c.ok:
        c.note("path B, default mode" + (", release: on-demand declaration certificates" if s.release else ""))


def g3_estimate(variant: str, ledger: Path | None = None) -> tuple[float | None, int, str]:
    """(average seconds, runs, series) from the runner's own series, else the timed.sh series."""
    for id_, var in (("step:g3", variant), ("g3", "release" if "release" in variant else "default")):
        avg, n = timings.estimate(id_, var, ledger)
        if avg is not None:
            return avg, n, f"{id_} [{var or '-'}]"
    return None, 0, ""


def check_g3_estimate(c: Check, s: G3Settings, ledger: Path | None = None, now: float | None = None) -> None:
    avg, n, series = g3_estimate(s.variant, ledger)
    t = time.time() if now is None else now
    if avg is None:
        c.note(f"no completed G3 run on record for variant {s.variant or '-'}; no estimate")
        return
    c.note(f"estimate {avg:.0f} s ({n}-run average of {series}); expected finish {arizona(t + avg)}")
    if avg > s.timeout_s:
        c.fail(G_ESTIMATE, f"the estimate of {avg:.0f} s exceeds the G3 time limit of {s.timeout_s} s")


def g3_checks(s: G3Settings, env: Mapping[str, str] | None = None, ledger: Path | None = None) -> list[Check]:
    e = run_env(env)
    return [timed("g3-build", lambda c: check_g3_build(c, s, e)),
            timed("g3-export", lambda c: check_g3_export(c, s, e)),
            timed("g3-memory", lambda c: check_g3_memory(c, s, ledger)),
            timed("g3-coverage", lambda c: check_g3_coverage(c, s)),
            timed("g3-mode", lambda c: check_g3_mode(c, s)),
            timed("g3-estimate", lambda c: check_g3_estimate(c, s, ledger))]


def g3_settings(root: Path, target: Path, argv: Sequence[str], release: bool, timeout_s: int,
                variant: str) -> G3Settings:
    """Settings of a G3 run on `target`, read from gates/g3_replay.py and gates/common.py of the checkout."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from gates import common, g3_replay   # the checkout's own gate code (not part of the shipped package)
    t = common.load_target(target)
    cfg = cast("dict[str, object]", t.cfg.get("replay", {}))
    lean = t.lean()
    host = t.root / str(lean["project"]) if lean.get("mode", "project") == "project" else root / "lean"
    libs = tuple(str(cast("dict[str, object]", lb)["name"]) for lb in cast("list[object]", lean.get("libs", [])))
    modules = tuple(sorted(common.lib_modules(t))) if cfg.get("library") else ()
    certs: list[Path] = []
    empty: list[str] = []
    if cfg.get("certs"):
        dirs = cast("list[str]", cast("dict[str, object]", t.cfg.get("certs", {})).get("dirs", []))
        for d in dirs:
            got = sorted((t.root / d).glob("*.json"))
            if not got:
                empty.append(f"[certs] directory {d}")
            certs += got
        if not dirs:
            empty.append("[replay] certs = true with no [certs] dirs")
    for pat in cast("list[str]", cfg.get("files", [])):
        if not sorted(t.root.glob(pat)):
            empty.append(f"[replay] file pattern {pat!r}")
    units = (("library",) if modules else ()) + tuple(f"cert {p.name}" for p in certs) + \
        (("files",) if cfg.get("files") else ())
    caps = {k: int(str(v).rstrip("G")) for k, v in (("olean", g3_replay.OLEAN_CAP_DEFAULT),
                                                    ("export", g3_replay.EXPORT_CAP),
                                                    ("digest", g3_replay.DIGEST_CAP),
                                                    ("kernel", g3_replay.KERNEL_CAP))}
    return G3Settings(host=host, libs=libs, modules=modules, certs=tuple(certs), cert_dirs_empty=tuple(empty),
                      units=units, caps_g=caps, budget_g=g3_replay.MEMORY_BUDGET_G,
                      olean_threads=g3_replay.OLEAN_THREADS, unit_jobs=g3_replay.UNIT_JOBS, replay_cfg=cfg,
                      fixture_target=(root / "gates" / "fixtures") in target.resolve().parents,
                      argv=tuple(argv), release=release, timeout_s=timeout_s, variant=variant,
                      export_dir=Path(tempfile.gettempdir()))


# ------------------------------------------------------------------------------------------ entry points

@dataclass
class RunPlan:
    """What the general checks need to know about the run they guard."""
    root: Path
    steps: Sequence[StepPlan] = ()
    extra_argv: Sequence[str] = ()
    release: bool = False
    cold: bool = False                 # --release --cold: the explicit cold release (v0.2, A30 as amended)
    signs: bool = False
    kinds: Sequence[str] = RUN_KINDS
    run_timeout_s: int | None = None
    report_dir: Path | None = None
    budget_gb: int | None = None
    lock_held: bool = False
    env: Mapping[str, str] | None = None
    require_own_timeout: bool = REQUIRE_OWN_TIMEOUT
    disk_gb: float | None = None       # the declared disk need; None: the sum over the steps (disk_need_gb)
    cache_dir: Path = CACHE_DIR


def disk_paths(p: RunPlan, report_dir: Path) -> list[tuple[Path, str]]:
    return [(p.root, "checkout"), (report_dir, "report folder"), (p.cache_dir, "cache folder")]


def general_checks(p: RunPlan) -> list[Check]:
    env = run_env(p.env)
    lean_dir = p.root / "lean"
    pin_file = p.root / "gates" / "replay" / "binaries.toml"
    report_dir = p.report_dir or p.root / "custodiet-report"
    need = disk_need_gb(p.steps) if p.disk_gb is None else p.disk_gb
    out = [timed("disk", lambda c: check_disk_hold(c, disk_paths(p, report_dir), need, disk_reserve_gb(env))),
           timed("toolchain", lambda c: check_toolchain(c, lean_dir, env)),
           timed("binaries", lambda c: check_binaries(c, lean_dir, pin_file, env))]
    if p.signs or p.release:
        out.append(timed("ssh-keygen", lambda c: check_ssh_keygen(c, env)))
        out.append(timed("keys", lambda c: check_keys(c, p.root, key_path(env), p.kinds, p.release)))
    out += [timed("tree", lambda c: check_tree(c, p.root, receipt.exclusions(p.root, report_dir), p.lock_held)),
            timed("setup", lambda c: check_setup(c, p.root, p.steps)),
            timed("sidecar scope", lambda c: check_sidecar_scope(c, p.root / "python" / "corpus")),
            timed("resources", lambda c: check_resources(c, report_dir, p.budget_gb)),
            timed("timeouts", lambda c: check_timeouts(c, p.steps, p.run_timeout_s, p.require_own_timeout)),
            timed("flags", lambda c: check_flags(c, p.steps, p.extra_argv, p.release, env, p.cold))]
    out.append(timed("git maintenance", lambda c: check_git_maint(c, p.root, env)))
    if p.release:
        out.append(timed("release pin", lambda c: check_release_pin(c, p.root, env)))
        out.append(timed("documents", lambda c: check_docs(c, p.root)))
    return out


def run_variant(release: bool, jobs: int) -> str:
    """The timing-ledger variant the runner records a step under (runner._record_timings)."""
    return ",".join((["release"] if release else []) + ([f"jobs={jobs}"] if jobs > 1 else []))


def gb_arg(text: str) -> float:
    """A command line amount of GB: a finite number, zero or more."""
    try:
        v = float(text)
    except ValueError:
        v = math.nan
    if not (math.isfinite(v) and v >= 0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a non-negative number of GB")
    return v


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.preflight",
                                 description="Checks that must pass before any run; exit 0 pass, 2 refused.")
    ap.add_argument("--root", default=None, help="the checkout (default: $CUSTODES_ROOT, else found from here)")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--cold", action="store_true", help="with --release: a cold release (v0.2), CUSTODES_COLD=1")
    ap.add_argument("--signs", action="store_true", help="the run signs: check the key and probe its namespaces")
    ap.add_argument("--g3", action="store_true", help="also the G3 checks")
    ap.add_argument("--target", default="targets/custodes.toml")
    ap.add_argument("--budget-gb", type=int, default=None)
    ap.add_argument("--disk-gb", type=gb_arg, default=None,
                    help="the job's declared disk need in GB (default: the sum of every step's disk_gb)")
    ap.add_argument("--timeout-s", type=int, default=None, help="the run's (or the job's) time limit")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", default=None, help="also write the result as JSON here")
    ap.add_argument("--no-lock", action="store_true", help="skip the battery-lock probe (a timed.sh job)")
    args = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in args:                       # -- COMMAND...: the command the job will run (flags checked)
        i = args.index("--")
        args, extra = args[:i], args[i + 1:]
    a = ap.parse_args(args)
    from . import runner
    try:
        root = runner.find_root(Path(a.root) if a.root else None)
    except runner.RunnerError as e:
        print(f"preflight: {e}", file=sys.stderr)
        return 2
    env = dict(os.environ)
    if a.release and a.cold:
        env["CUSTODES_COLD"] = "1"               # what the runner's environment sets for --release --cold
        env["CUSTODES_G3_RELEASE_COLD"] = "1"    # a warm release (the default) sets neither (A30 as amended)
    try:   # check 6 reads the same field the runner enforces: timeout_s of every step in steps.toml
        steps = [StepPlan(s.id, tuple(s.command), s.timeout_s, s.disk_gb) for s in runner.load_registry(root).steps]
    except runner.RunnerError as e:
        print(f"preflight: steps.toml: {e}", file=sys.stderr)
        return 2
    res = Result()
    res.checks = general_checks(RunPlan(root=root, steps=steps, extra_argv=extra, release=a.release,
                                        cold=a.release and a.cold, signs=a.signs,
                                        kinds=signing_kinds(a.g3, a.release, env), run_timeout_s=a.timeout_s,
                                        budget_gb=a.budget_gb, lock_held=a.no_lock, env=env, disk_gb=a.disk_gb))
    if a.g3:
        tgt = Path(a.target) if Path(a.target).is_absolute() else root / a.target
        g3argv = ["gates/g3_replay.py", "--target", str(tgt)] + (["--release"] if a.release else [])
        s = g3_settings(root, tgt, g3argv, a.release, a.timeout_s or 10800, run_variant(a.release, a.jobs))
        res.checks += g3_checks(s, env)
    for h in res.holds:
        print(h, file=sys.stderr)
    print("\n".join(res.lines()))
    if a.json:
        Path(a.json).write_text(json.dumps(res.as_json(), indent=1) + "\n", encoding="utf-8")
    return 0 if res.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
