#!/usr/bin/env python3
"""The papers' self-test, full or sampled: its input key, the full-run record, the sample and the trend log.

Owner, 18 December 2026: "Self-test doesn't need to run every time. We already have checked it. Unless the test
changes, no need to rerun, just sample and log and use trending."

    python tools/selftest_sample.py key   [--root DIR]   # the input key and every input it is taken over
    python tools/selftest_sample.py plan  [--root DIR]   # full or sampled now, and the sample if sampled
    python tools/selftest_sample.py trend [--root DIR]   # the trend section of the current key, from the log

Input key. A sha256 over the self-test itself, not over the code it tests (owner, 18 and 19 December 2026:
"Unless the test changes, no need to rerun"; "I'm tired of you redoing validated math"): its own code and this
module; its claim and fault manifest and the paper (docs/explainer); the re-check scripts it runs and their data
(python/, without the custodes_cert package they exercise); the targets it names (targets/*.toml); the planted G2
`partial` case (tools/fixtures/g2_fail_partial); the Cadabra confirmation (cadabra/), the hashed lock of its sympy
and mpmath and the script that installs them (tools/independent/cadabra/); the Python lock file; each target's lean-toolchain and lake-manifest.json; every claim and planted fault id a full run runs
(R5: the gate faults are derived from gates/, so a new item changes the key); the key scheme (KEY_SCHEME); and the
environment: the interpreter version, the Cadabra2 package version and python3.12, the content of every Lean binary
the targets' toolchains resolve to (lean, lake, leanexport, nanoda_bin), and every distribution the lock file pins
by installed CONTENT, verified against its RECORD (R4: a version number alone does not identify code). Not inputs:
the code under test (python/custodes_cert, gates/, run_gates.py, the targets' Lean sources), the signer list (the
full-run record's signature is verified against it on every read), distributions the lock file does not pin, build
output, caches and the self-test's own reports. A
change to the code under test is caught by the sampled runs and their trend (a held-to-failed flip under an
unchanged key is a DEFECT SIGNAL), and by the battery's own gates, not by a full rerun.

Full or sampled. Full when no full run is recorded under the current key, or with --full. Sampled otherwise: a
real run of a sample of the claims and planted faults, with its own verdict, never REUSED and never SKIP. A full
run that ran every item (no --only, --skip-gates or --skip-kernel, and nothing skipped) is recorded in the pass
ledger (python/custodes_cert/passledger.py) as entry `selftest_advanced:full-run` under the input key, signed
with the battery key like every ledger entry and marked record-only, so the ledger never offers it for reuse:
it is read only here, to choose the mode. A release run writes no ledger entry (cold, A30), so only a
non-release run records a full run; a release reads the record like any run and takes the same rule.

Sample. Stratified by layer: claims (with the gate runs on the real targets as their own sub-stratum, one
target per run), and the script, code, kernel, paper and gate faults. Every layer is in every sampled run. Item
order in each stratum is fixed by the key (`sample_seed`, domain custodes.selftest.sample-seed/1, the one place
the public beacon seed plugs in later); a run counter (the sampled runs already logged under the key) advances a
window through that order, so every item runs within `runs_to_cover` sampled runs. No random generator is used.

Trend. Every run, full or sampled, appends one record to an append-only JSON Lines log outside the checkout
($CUSTODES_SELFTEST_TREND, else ~/.cache/custodes/selftest/trend.jsonl): key, mode, every item run with its
outcome and duration, and the run's time. The report's trend section lists the items whose outcome changed
against their last run first (a held-to-failed or caught-to-missed change under an unchanged key is a DEFECT
SIGNAL, listed one by one, never averaged), then the coverage of the current key, then every item's history and
the runs since it was last exercised.
"""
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
import sysconfig
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import passledger, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

if sys.version_info >= (3, 11):
    from tomllib import loads as toml_loads
else:
    def toml_loads(s: str, /) -> dict[str, Any]:
        raise RuntimeError(f"tools/selftest_sample.py needs Python 3.11+ (tomllib) for {len(s)} bytes of TOML")

Input = passledger.Input

# ------------------------------------------------------------------------------------------------ input key

# Files, relative to the checkout. A missing one is hashed as absent, so adding it changes the key too.
INPUT_FILES: tuple[str, ...] = (
    "tools/selftest_advanced.py",      # the self-test
    "tools/selftest_sample.py",        # its mode, sample and trend (this module)
    "tools/requirements-lock.txt",     # the Python environment pin
    "tools/independent/cadabra/requirements-py312.txt",   # Cadabra2's sympy and mpmath (hashed lock)
    "tools/independent/cadabra/build_env.sh",             # what installs them, called by cadabra/run.sh
)
# Folders, relative to the checkout: every file below them (build output and caches excepted, see SKIP_DIRS),
# less the subfolders INPUT_TREE_SKIP names (code under test, not the test).
INPUT_TREES: tuple[str, ...] = (
    "docs/explainer",                  # the paper, claims.toml (claims and faults), the figure data scripts read
    "python",                          # the re-check scripts and their data (custodes_cert excepted)
    "targets",                         # the targets the self-test names
    "cadabra",                         # the Cadabra confirmation (run.sh and the script it runs)
    "tools/fixtures/g2_fail_partial",  # the planted G2 `partial` case
)
INPUT_TREE_SKIP: dict[str, frozenset[str]] = {"python": frozenset({"custodes_cert"})}
# Per target Lean project: only the toolchain pins, never the sources (they are under test).
PROJECT_PINS: tuple[str, ...] = ("lean-toolchain", "lake-manifest.json")
LEAN_BINARIES: tuple[str, ...] = ("lean", "lake", "leanexport", "nanoda_bin")
# Build output, caches, virtual environments, the self-test's own outputs: never inputs (selftest_advanced's
# HEAVY_DIRS and snapshot rules, plus the .py312 sympy folder of older checkouts, which nothing reads any more).
SKIP_DIRS = frozenset({".lake", ".work", "target", ".venv", "__pycache__", ".hypothesis", ".git", ".py312",
                       ".pytest_cache", ".mypy_cache"})


def _skip_file(name: str) -> bool:
    return name.startswith("custodiet-selftest") or "_sabotage_tmp" in name


def tree_digest(folder: Path, skip: frozenset[str] = frozenset()) -> str:
    """sha256 over the canonical JSON of {relative path: sha256 of content} for every file below `folder`
    (SKIP_DIRS and the top-level subfolders in `skip` excepted; a symlink is hashed by its target path). An absent
    folder hashes as such."""
    if not folder.is_dir():
        return hashlib.sha256(b"absent folder").hexdigest()
    entries: dict[str, str] = {}
    for dp, dns, fns in os.walk(folder):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("custodiet-selftest")
                        and not (Path(dp) == folder and d in skip))
        for f in fns:
            if _skip_file(f):
                continue
            p = Path(dp) / f
            rel = p.relative_to(folder).as_posix()
            if p.is_symlink():
                entries[rel] = "symlink:" + os.readlink(p)
            else:
                entries[rel] = passledger.sha256_file(p)
    return hashlib.sha256(canonical(entries).encode()).hexdigest()


def file_digest(path: Path) -> str:
    return passledger.sha256_file(path) if path.is_file() else hashlib.sha256(b"absent file").hexdigest()


def target_projects(root: Path) -> dict[str, Path]:
    """Each target's Lean project folder, as targets/*.toml declares it (`root`, then `lean.project`)."""
    out: dict[str, Path] = {}
    for tf in sorted((root / "targets").glob("*.toml")):
        t = toml_loads(tf.read_text(encoding="utf-8"))
        lean_cfg: dict[str, Any] = t.get("lean") or {}
        proj: str | None = lean_cfg.get("project")
        if proj:
            out[tf.stem] = (tf.parent / str(t.get("root", ".")) / proj).resolve()
    return out


def _run(argv: list[str], cwd: Path | None = None) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, f"unavailable: {type(e).__name__}"
    return r.returncode, r.stdout.strip()


def _probe(argv: list[str], cwd: Path | None = None) -> str:
    rc, out = _run(argv, cwd)
    return f"exit {rc}: {out}"


KEY_SCHEME = "custodes.selftest-key/3"   # how the key's inputs are spelled; changes when an input is added or redefined


def locked_names(root: Path) -> list[str]:
    """The distributions tools/requirements-lock.txt pins: the environment the self-test imports and runs."""
    p = root / "tools" / "requirements-lock.txt"
    if not p.is_file():
        return []
    names = {ln.split("==", 1)[0].strip().lower().replace("_", "-") for ln in p.read_text(encoding="utf-8").splitlines()
             if "==" in ln and not ln.lstrip().startswith("#")}
    return sorted(n for n in names if n)


def package_contents(names: Iterable[str]) -> dict[str, str]:
    """R4 (KEY_SOUNDNESS_AUDIT): each named installed distribution by CONTENT, not by version (two installs can both
    report 1.4.2 with different code). Every file its RECORD lists with a sha256 is hashed and compared with RECORD;
    the digest is the sha256 of RECORD plus every file that does not match it (path and actual hash), so an edited,
    missing or replaced file changes the key. A distribution that is not installed is "absent"; one without a
    RECORD is "no RECORD" (fail closed: the key still differs from an install that has one)."""
    import base64
    import csv
    from importlib.metadata import PackageNotFoundError, distribution
    out: dict[str, str] = {}
    for n in names:
        try:
            d = distribution(n)
        except PackageNotFoundError:
            out[n] = "absent"
            continue
        rec = d.read_text("RECORD")
        if rec is None:
            out[n] = "no RECORD"
            continue
        bad: list[str] = []
        for row in csv.reader(rec.splitlines()):
            if len(row) < 2 or not row[1].startswith("sha256="):
                continue
            try:
                got = base64.urlsafe_b64encode(hashlib.sha256(Path(str(d.locate_file(row[0]))).read_bytes()).digest()
                                               ).rstrip(b"=").decode()
            except OSError:
                got = "missing"
            if got != row[1][len("sha256="):]:
                bad.append(f"{row[0]}={got}")
        out[n] = hashlib.sha256((rec + "\n" + "\n".join(sorted(bad))).encode()).hexdigest()
    return out


def fault_item_ids(root: Path) -> object:
    """R5 (KEY_SOUNDNESS_AUDIT): every claim and planted fault id a full run runs, sorted. The gate faults are
    derived from gates/ (selftest_advanced.gate_sabotages), so a new G1 token adds an item and changes the key: a
    recorded full run then still means every current item ran. Unreadable: a named marker (fail closed)."""
    try:
        sys.path.insert(0, str(ROOT))
        from tools import selftest_advanced as sa
        man = toml_loads((root / "docs" / "explainer" / "claims.toml").read_text(encoding="utf-8"))
        u = sa.item_universe(root, man)
    except (OSError, KeyError, ValueError, TypeError, ImportError) as e:
        return f"unavailable: {type(e).__name__}"
    return sorted({str(i) for s in STRATA for i in u.get(s, [])})


def environment(root: Path) -> dict[str, object]:
    """What the verdict reads from the machine rather than the checkout (see the module docstring)."""
    from importlib.metadata import distributions
    dists = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata["Name"]})
    lean: dict[str, str] = {}
    elan = shutil.which("elan") or str(Path.home() / ".elan" / "bin" / "elan")
    for name, proj in target_projects(root).items():
        for b in LEAN_BINARIES:
            rc, out = _run([elan, "which", b], cwd=proj if proj.is_dir() else None)
            path = Path(out.splitlines()[-1]) if rc == 0 and out else None
            lean[f"{name}:{b}"] = (passledger.sha256_file(path) if path is not None and path.is_file()
                                   else f"not resolved (exit {rc})")
    return {
        "python": {"version": sys.version, "gil_disabled": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
                   "distributions": dists},
        "cadabra": {"cadabra2": _probe(["dpkg-query", "-W", "-f=${Version}", "cadabra2"]),
                    "on_path": shutil.which("cadabra2") is not None,
                    "python3.12": _probe(["python3.12", "--version"])},
        "lean_binaries": lean,
        "python_packages": package_contents(locked_names(root)),     # R4: by content, not version
    }


def key_inputs(root: Path, env: Mapping[str, object] | None = None) -> list[Input]:
    """Every input of the self-test's verdict, by name and sha256. `env` stands in for `environment(root)`."""
    root = root.resolve()
    inputs: list[Input] = [(f"file:{f}", file_digest(root / f)) for f in INPUT_FILES]
    inputs += [(f"tree:{d}", tree_digest(root / d, INPUT_TREE_SKIP.get(d, frozenset()))) for d in INPUT_TREES]
    for name, proj in target_projects(root).items():
        inputs += [(f"project:{name}:{f}", file_digest(proj / f)) for f in PROJECT_PINS]
    e = dict(environment(root) if env is None else env)
    py = e.get("python")
    if isinstance(py, Mapping):         # the interpreter, not the installed distributions (the lock file pins those)
        pym = cast(Mapping[str, object], py)
        e["python"] = {k: v for k, v in pym.items() if k != "distributions"}
    inputs += [passledger.config_input(f"env.{k}", v) for k, v in sorted(e.items())]
    inputs.append(passledger.config_input("fault_items", fault_item_ids(root)))      # R5
    inputs.append(passledger.config_input("key_scheme", KEY_SCHEME))
    return inputs


def key_of(inputs: Sequence[Input]) -> str:
    return passledger.key_of(inputs)


# ------------------------------------------------------------------------------------------ full-run record

FULL_STEP = "selftest_advanced:full-run"
FULL_VERDICTS = ("PASS", "FAIL")   # a run that finished every item; a setup error or a skip is not a full run


def record_full_run(root: Path, inputs: Sequence[Input], verdict: str, fields: Mapping[str, object]
                    ) -> tuple[Path | None, str]:
    """Record a full run under the key of `inputs` in the pass ledger (signed, record-only: never reused)."""
    if verdict not in FULL_VERDICTS:
        return None, f"not recorded: verdict {verdict} is not a finished full run"
    return passledger.record(root, FULL_STEP, inputs, verdict, record_only=True,
                             fields={**fields, "complete": True, "key_scheme": KEY_SCHEME})


def full_run_recorded(root: Path, inputs: Sequence[Input]) -> tuple[bool, str]:
    """Whether a full run is recorded under exactly the key of `inputs`: a signed ledger entry whose signature
    verifies, whose recorded inputs hash to its key, and which says it ran every item. Anything else: no."""
    try:
        key = key_of(inputs)
        p = passledger.entry_path(root, FULL_STEP, key)
    except passledger.LedgerError as e:
        return False, f"no usable full-run record ({e})"
    if not p.is_file():
        # read-time compatibility (custodes_cert/keycompat.py): a full-run record under another key counts only if
        # it verifies and every input of this key is in it with the same sha256; nothing is written
        from custodes_cert import keycompat
        hit, why = keycompat.selftest_compat(root, inputs, FULL_STEP, FULL_VERDICTS)
        if hit is not None:
            return True, why
        return False, f"no full run recorded under key {key[:16]}; key compat: {why}"
    if not sign.enabled(root):
        return False, "signing not enabled (no keys/allowed_signers): a full-run record cannot be verified"
    v = sign.verify(p, root, passledger.KIND)
    if not v.ok:
        return False, f"full-run record {p.name}: {v.reason}"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        entry = cast(dict[str, object], doc)
        rec = [(str(n), str(d)) for n, d in cast(list[list[object]], entry["inputs"])]
        rec_key = key_of(rec)
    except (OSError, ValueError, TypeError, KeyError, passledger.LedgerError) as e:
        return False, f"full-run record {p.name} unreadable ({type(e).__name__})"
    if entry.get("schema") != passledger.SCHEMA or entry.get("step") != FULL_STEP:
        return False, f"full-run record {p.name}: not a {FULL_STEP} entry"
    if entry.get("key") != key or rec_key != key:
        return False, f"full-run record {p.name}: its inputs do not hash to the current key"
    if entry.get("verdict") not in FULL_VERDICTS or entry.get("complete") is not True:
        return False, f"full-run record {p.name}: not a finished full run"
    return True, (f"full run recorded under key {key[:16]} ({entry.get('verdict')}, {entry.get('date', '?')}, "
                  f"signed by {v.principal})")


@dataclass(frozen=True)
class Mode:
    mode: str        # "full" or "sampled"
    reason: str
    key: str
    counter: int     # sampled runs already logged under the key: where the rotation stands
    forced: bool     # --full or --sample


def choose_mode(root: Path, inputs: Sequence[Input], log: Sequence[Mapping[str, object]], *,
                full: bool = False, sample: bool = False) -> Mode:
    key = key_of(inputs)
    counter = sum(1 for r in log if r.get("key") == key and r.get("mode") == "sampled")
    if full:
        return Mode("full", "--full", key, counter, True)
    if sample:
        return Mode("sampled", "--sample (forced: measurement or test; no full-run record consulted)", key,
                    counter, True)
    ok, why = full_run_recorded(root, inputs)
    return Mode("sampled" if ok else "full", why, key, counter, False)


# ------------------------------------------------------------------------------------------------ the sample

LAYERS: tuple[str, ...] = ("claims", "script", "code", "kernel", "paper", "gate")
TARGETS = "targets"      # the claims layer's gate runs on the real targets: their own sub-stratum
STRATA: tuple[str, ...] = ("claims", TARGETS, "script", "code", "kernel", "paper", "gate")
STRATUM_LAYER = {s: ("claims" if s == TARGETS else s) for s in STRATA}
# Items per sampled run. Sized from the per-item times of the last full run (v0.1.8.2, 5,012 s) so a sampled
# run takes about 10 minutes when G3's verdict for the target comes from the pass ledger: see SAMPLE_COST.
SIZES: dict[str, int] = {"claims": 7, TARGETS: 1, "script": 3, "code": 2, "kernel": 2, "paper": 1, "gate": 5}
SEED_DOMAIN = "custodes.selftest.sample-seed/1"


def sample_seed(key: str, beacon: bytes | None = None) -> bytes:
    """The seed that orders every stratum. Until the beacon driver merges it is the key alone, so the order is
    fixed by the key and nobody chooses it. The beacon plugs in here and nowhere else: pass the beacon value
    drawn once per key (keep it fixed for the key, or the coverage bound of `runs_to_cover` no longer holds)."""
    h = hashlib.sha256(SEED_DOMAIN.encode() + b"\0" + key.encode())
    if beacon is not None:
        h.update(b"\0beacon\0" + beacon)
    return h.digest()


def order(seed: bytes, stratum: str, items: Iterable[str]) -> list[str]:
    """The stratum's items in the order the seed fixes (ties, which sha256 does not give, broken by id)."""
    return sorted(set(items), key=lambda i: (hashlib.sha256(seed + b"\0" + stratum.encode() + b"\0"
                                                             + i.encode()).hexdigest(), i))


def window(ordered: Sequence[str], k: int, counter: int) -> list[str]:
    """Positions counter*k .. counter*k+k-1 of the order, wrapping: consecutive runs tile the order."""
    n = len(ordered)
    if n == 0:
        return []
    k = min(k, n)
    return [ordered[(counter * k + t) % n] for t in range(k)]


def check_universe(universe: Mapping[str, Sequence[str]], sizes: Mapping[str, int] = SIZES) -> list[str]:
    """Every stratum present, non-empty and with a positive size; no item in two strata."""
    problems = [f"stratum {s} has no items" for s in STRATA if not universe.get(s)]
    problems += [f"stratum {s} has sample size {sizes.get(s, 0)}" for s in STRATA if sizes.get(s, 0) < 1]
    seen: dict[str, str] = {}
    for s in STRATA:
        for i in universe.get(s, ()):
            if i in seen and seen[i] != s:
                problems.append(f"item {i} is in strata {seen[i]} and {s}")
            seen[i] = s
    return problems


def sample(universe: Mapping[str, Sequence[str]], seed: bytes, counter: int,
           sizes: Mapping[str, int] = SIZES) -> dict[str, list[str]]:
    """The items of sampled run number `counter` (0-based) under `seed`, by stratum."""
    problems = check_universe(universe, sizes)
    if problems:
        raise ValueError("cannot sample: " + "; ".join(problems))
    return {s: window(order(seed, s, universe[s]), sizes[s], counter) for s in STRATA}


def runs_to_cover(universe: Mapping[str, Sequence[str]], sizes: Mapping[str, int] = SIZES) -> int:
    """Consecutive sampled runs under one key after which every item has run at least once."""
    return max(math.ceil(len(set(universe[s])) / min(sizes[s], len(set(universe[s])))) for s in STRATA)


# The basis of SIZES: per-item seconds of the v0.1.8.2 full run (results JSON of 18 December 2026; the timing
# ledger holds only the step's total). Gate runs on a target assume G3 is taken from the pass ledger (the key
# is unchanged since the full run recorded G3's PASS); a cold G3 adds its own time (custodes 2,869 s, physcheck
# 276 s, liorhybrid 3,892 s).
SAMPLE_COST = {
    "fixed": "about 60 s: preflight, two checkout snapshots, the key, the re-check scripts a sample needs",
    "claims": "count and total claims: under 6 s each (their scripts); version claims: a few seconds as a group",
    TARGETS: "run_gates on one target without G3: custodes about 430 s, physcheck 172 s, liorhybrid about "
             "810 s (G0 259 s, G2 452 s, G6 87 s)",
    "script": "0.1 to 3.6 s each", "code": "0.3 to 2.2 s each",
    "kernel": "2.9 to 37.5 s each; kernel_hp2_chunk 127.9 s alone",
    "paper": "0 s for the two text faults; paper_tag_renamed 87 s (G4 on an overlay)",
    "gate": "0.1 to 35.8 s each, 4 at a time",
}


# ------------------------------------------------------------------------------------------------ trend log

TREND_SCHEMA = "custodes.selftest-trend/1"
GOOD = frozenset({"held", "caught"})


def trend_path(root: Path) -> Path:
    """$CUSTODES_SELFTEST_TREND, else ~/.cache/custodes/selftest/trend.jsonl; never inside the checkout."""
    env = os.environ.get("CUSTODES_SELFTEST_TREND")
    p = (Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "selftest" / "trend.jsonl")
    p = p.resolve()
    if p.is_relative_to(root.resolve()):
        raise ValueError(f"the self-test trend log {p} lies inside the checkout {root}")
    return p


@contextlib.contextmanager
def _locked(path: Path) -> Generator[TextIO, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield fh
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def read_trend(path: Path) -> list[dict[str, object]]:
    """Every well-formed record of the log, oldest first (an unreadable line is skipped, never repaired)."""
    if not path.is_file():
        return []
    out: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict) and cast(dict[str, object], doc).get("schema") == TREND_SCHEMA:
            out.append(cast(dict[str, object], doc))
    return out


def append_trend(path: Path, record: Mapping[str, object]) -> None:
    """Append one record (append-only: the log is never rewritten)."""
    line = json.dumps({**record, "schema": TREND_SCHEMA}, sort_keys=True, separators=(",", ":")) + "\n"
    with _locked(path) as fh:
        fh.seek(0, os.SEEK_END)
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Item:
    id: str
    layer: str
    outcome: str     # held, failed, not checkable (claims); caught, missed (faults)
    secs: float


def run_record(key: str, mode: Mode, items: Sequence[Item], secs: float, verdict: str, code: int,
               sampled: Mapping[str, object] | None = None) -> dict[str, object]:
    return {"key": key, "mode": mode.mode, "forced": mode.forced, "counter": mode.counter if mode.mode == "sampled"
            else None, "time": now(), "secs": round(secs, 1), "verdict": verdict, "exit": code,
            "sampled": dict(sampled) if sampled else None,
            "items": [{"id": i.id, "layer": i.layer, "outcome": i.outcome, "secs": round(i.secs, 2)} for i in items]}


def _items(r: Mapping[str, object]) -> list[dict[str, object]]:
    raw = r.get("items")
    if not isinstance(raw, list):
        return []
    return [cast(dict[str, object], x) for x in cast(list[object], raw) if isinstance(x, dict)]


@dataclass(frozen=True)
class Flip:
    id: str
    layer: str
    before: str
    now: str
    same_key: bool
    when_before: str

    @property
    def defect(self) -> bool:
        """Held to failed (or caught to missed) under an unchanged key: a defect signal."""
        return self.same_key and self.before in GOOD and self.now not in GOOD


def flips(log: Sequence[Mapping[str, object]]) -> list[Flip]:
    """Every item of the newest run whose outcome differs from its outcome in the last earlier run that ran it.
    Each is listed on its own; defect signals first. Nothing is averaged."""
    if not log:
        return []
    newest = log[-1]
    out: list[Flip] = []
    for it in _items(newest):
        iid = str(it.get("id"))
        for prev in reversed(log[:-1]):
            hit = next((x for x in _items(prev) if x.get("id") == iid), None)
            if hit is None:
                continue
            if hit.get("outcome") != it.get("outcome"):
                out.append(Flip(iid, str(it.get("layer")), str(hit.get("outcome")), str(it.get("outcome")),
                                prev.get("key") == newest.get("key"), str(prev.get("time"))))
            break
    return sorted(out, key=lambda f: (not f.defect, f.layer, f.id))


def coverage(log: Sequence[Mapping[str, object]], key: str, universe: Iterable[str]) -> tuple[int, int, int]:
    """(items run at least once under `key` in any run, items run under it by sampled runs, all items)."""
    every = set(universe)
    seen: set[str] = set()
    seen_sampled: set[str] = set()
    for r in log:
        if r.get("key") != key:
            continue
        ids = {str(x.get("id")) for x in _items(r)} & every
        seen |= ids
        if r.get("mode") == "sampled":
            seen_sampled |= ids
    return len(seen), len(seen_sampled), len(every)


HISTORY = 12   # outcomes shown per item, newest last


def trend_section(log: Sequence[Mapping[str, object]], key: str, universe: Mapping[str, str]) -> str:
    """The report's trend section: flips first, then the key's coverage, then every item's history.
    `universe` maps every item id of the current manifest to its layer."""
    L: list[str] = []
    under = [r for r in log if r.get("key") == key]
    L.append(f"## Trend\n\nKey `{key[:16]}`: {len(under)} run(s) logged under it "
             f"({sum(r.get('mode') == 'full' for r in under)} full, {sum(r.get('mode') == 'sampled' for r in under)}"
             f" sampled), {len(log)} in the log.\n")
    fl = flips(log)
    L.append("### Changed against the last run\n")
    if fl:
        L.append("| signal | item | layer | before | now | key |\n|---|---|---|---|---|---|")
        for f in fl:
            sig = "DEFECT SIGNAL" if f.defect else ("changed" if f.same_key else "changed with the key")
            L.append(f"| {sig} | {f.id} | {f.layer} | {f.before} ({f.when_before}) | {f.now} | "
                     f"{'same' if f.same_key else 'changed'} |")
    else:
        L.append("No item of this run changed its outcome against its last run.")
    seen, seen_sampled, total = coverage(log, key, universe)
    L.append(f"\n### Coverage of the current key\n\n{seen} of {total} items exercised at least once under this key "
             f"(full and sampled runs); {seen_sampled} of {total} by sampled runs.\n")
    L.append("### Per item\n\n| item | layer | outcomes (oldest to newest, last "
             f"{HISTORY}) | runs since last exercised |\n|---|---|---|---|")
    for iid, layer in sorted(universe.items(), key=lambda kv: (LAYERS.index(kv[1]) if kv[1] in LAYERS else 99,
                                                               kv[0])):
        hist: list[str] = []
        last = -1
        for n, r in enumerate(log):
            hit = next((x for x in _items(r) if x.get("id") == iid), None)
            if hit is not None:
                o = str(hit.get("outcome"))
                hist.append(o if o in GOOD else o.upper())
                last = n
        since = "never" if last < 0 else str(len(log) - 1 - last)
        L.append(f"| {iid} | {layer} | {' '.join(hist[-HISTORY:]) or '-'} | {since} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python tools/selftest_sample.py", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("cmd", choices=("key", "plan", "trend"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--sample", action="store_true", help="plan: the sample a forced sampled run would take")
    a = ap.parse_args(argv)
    root: Path = a.root.resolve()
    inputs = key_inputs(root)
    if a.cmd == "key":
        print(f"key {key_of(inputs)}")
        for n, d in sorted(inputs):
            print(f"  {d}  {n}")
        return 0
    log = read_trend(trend_path(root))
    mode = choose_mode(root, inputs, log, sample=a.sample)
    if a.cmd == "plan":
        print(f"mode: {mode.mode} ({mode.reason}); key {mode.key}; sampled runs logged under this key: "
              f"{mode.counter}")
        if mode.mode == "sampled":
            sys.path.insert(0, str(ROOT))
            from tools import selftest_advanced as sa
            man = toml_loads((root / "docs" / "explainer" / "claims.toml").read_text(encoding="utf-8"))
            universe = sa.item_universe(root, man)
            print(f"every item within {runs_to_cover(universe)} sampled runs; this run's sample:")
            for s, items in sample(universe, sample_seed(mode.key), mode.counter).items():
                print(f"  {s} ({len(items)} of {len(universe[s])}): {', '.join(items)}")
        return 0
    univ: dict[str, str] = {}
    for r in log:
        for x in _items(r):
            univ[str(x.get("id"))] = str(x.get("layer"))
    print(trend_section(log, mode.key, univ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
