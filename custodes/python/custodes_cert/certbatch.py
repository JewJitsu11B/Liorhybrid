"""Local, unattended certification of imported modules (Mathlib and its dependencies) into the Cert Library.

Every check here is G3's own machinery (gates/g3_replay.py), run on this machine with no model in the loop:
binary pins, the export of a batch of modules with its whole closure, both kernels on that export
(leanchecker --from-export and nanoda), the cross-check of every closure declaration against the .olean
environment, a declaration bundle (custodes.declcert/1) when all of that passes, and then path B
(leanchecker on the .olean files) on the batch; a batch that fails path B has its bundle moved to
`quarantine/` so it can never be loaded.

    python -m custodes_cert.certbatch run [--batch N] [--jobs J] [--max-batches K] [--max-minutes M] [--allow-unsigned]
    python -m custodes_cert.certbatch status
    python -m custodes_cert.certbatch plan [--limit N]

Order of work: first the package modules in the import closure of the Custodes library, dependencies before
the modules that use them; then every other module of the Lake packages (Mathlib, Batteries, Aesop, ...), in
name order. Lean core (Init, Lean, Std) and Physlib (its own Lake project, physcheck/) are not covered here.

State: `<store>/certbatch/state.json` records each module once done (bundle, closure sha256, signed or not,
date), keyed to the package revisions of lake-manifest.json; a revision change starts over. A module done
unsigned is done again once a signing key exists, so an unsigned result is never promoted by signing it
afterwards. Without a signing key `run` refuses unless --allow-unsigned (measurement only: unsigned bundles
never count for a release). Log: `<store>/certbatch/log.jsonl`, one line per batch (modules, declarations,
verdict, seconds, findings). The first failing batch stops the run; nothing is diagnosed or retried.

Exit codes: 0 every batch of this run passed (or nothing left to do), 1 a batch failed, 2 refused or error."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import cast

from . import api, declcert, sign
from .declcert import Name

STATE_SCHEMA = "custodes.certbatch/1"
CORE_PREFIXES = ("Init", "Lean", "Std", "Lake")
_IMPORT = re.compile(r"^\s*(?:public\s+|meta\s+|private\s+)*import\s+(?:all\s+)?([\w.'«»]+(?:\s+[\w.'«»]+)*)",
                     re.M)
_HEADER = frozenset(("module", "prelude", "public", "meta", "private", "import"))
_TOKEN = re.compile(r"(?:«[^»\n]*»|(?!/-|--)[^\s«»])+")
_SKIP = re.compile(r"\s+|--[^\n]*")
_BLOCK = re.compile(r"/-|-/")
_MODULE = re.compile(r"(?:«[^»\n]*»|[\w'!?]+)(?:\.(?:«[^»\n]*»|[\w'!?]+))*")
_GLUED = re.compile("|".join(sorted(_HEADER)))      # at the start of a word that goes on: Lean splits it there
UNREAD = "/"        # in imports_in's result: an import that could not be read. No module has this name (a "/" of a
                    # path is a "." in a module name), so whoever looks it up finds nothing and must widen

Json = dict[str, object]


# ------------------------------------------------------------------ modules and their order

def lean_dir() -> Path:
    return api.root() / "lean"


def package_sources(lean: Path) -> dict[str, Path]:
    """Module name -> source file for every built module of every Lake package of the project."""
    out: dict[str, Path] = {}
    pk = lean / ".lake" / "packages"
    for pkg in sorted(pk.iterdir()) if pk.is_dir() else []:
        for p in pkg.rglob("*.lean"):
            rel = p.relative_to(pkg)
            if rel.parts[0] in (".lake", "test", "tests", "scripts", "docs") or p.name == "lakefile.lean":
                continue
            mod = ".".join(rel.with_suffix("").parts)
            built = pkg / ".lake" / "build" / "lib" / "lean" / rel.with_suffix(".olean")
            if "." in mod and built.is_file():   # dotless: a package aggregator (Mathlib.lean imports all of it);
                out.setdefault(mod, p)          # no .olean: not part of a built library, nothing to certify
    return out


def imports_of(src: Path) -> list[str]:
    """The modules a source file of a built library imports: its header only (word_imports). Without the second opinion
    of imports_in: a key compares this list with the one the module's .olean records and widens on any difference, and
    an import quoted in a comment (Mathlib/Tactic/Linter/Header.lean) would otherwise widen every key."""
    return word_imports(src.read_text(encoding="utf-8", errors="replace"))


def header_tokens(text: str) -> Iterator[tuple[int, str]]:
    """The words of Lean source text with the number of the line each stands on, comments left out as Lean leaves
    them out: block comments nest, `--` inside a block comment and `/-` inside a line comment mean nothing. Lean
    steps over the character after an opening `/-` unless that is `-` or `!` (`whitespace`, Lean/Parser/Basic.lean),
    so `/-/- x -/` is one closed comment. Text that cannot be split is yielded as UNREAD, the last word. Lazy: a
    caller that stops at the end of the header does not read the rest of the file."""
    i, line, n = 0, 0, len(text)
    while i < n:
        start = i
        if text.startswith("/-", i):
            depth, i = 1, i + 2 if text[i + 2:i + 3] in ("", "-", "!") else i + 3
            while depth:
                m = _BLOCK.search(text, i)
                if m is None:
                    yield line, UNREAD          # never closed: Lean refuses the file
                    return
                depth += 1 if m.group() == "/-" else -1
                i = m.end()
        else:
            m = _SKIP.match(text, i) or _TOKEN.match(text, i)
            if m is None:
                yield line, UNREAD              # a stray name quote: Lean refuses the file
                return
            i = m.end()
            if m.re is _TOKEN:
                yield line, m.group()
        line += text.count("\n", start, i)


def line_imports(text: str) -> list[str]:
    """The imports of source text by the reader used up to v0.1.8: comments cut out by pattern (they do not nest),
    then line by line. It misses forms that imports_in reads; it is kept as a second, separate opinion."""
    text = re.sub(r"/-.*?-/", " ", text, flags=re.S)        # block and doc comments
    text = re.sub(r"--[^\n]*", "", text)                    # line comments
    mods: list[str] = []
    for t in filter(None, map(str.strip, text.splitlines())):
        if t in ("module", "prelude"):
            continue
        m = _IMPORT.match(t)
        if not m:
            break
        mods += [w.replace("«", "").replace("»", "") for w in m.group(1).split() if w != "all" and w not in _HEADER]
    return mods


def imports_in(text: str) -> list[str]:
    """The imports of a source that has no .olean to record them: word_imports, checked against line_imports: an import that only the older reader sees is one the newer may have
    misread, so UNREAD is added. A key can then never leave out an import that the keys up to v0.1.8 held."""
    mods = word_imports(text)
    return mods if UNREAD in mods or set(line_imports(text)) <= set(mods) else [*mods, UNREAD]


def word_imports(text: str) -> list[str]:
    """imports_of, on source text. Read by word, not by line: `import` and its module may stand on two lines, and
    several header words on one. A reuse key follows these names, so a doubtful name is kept, never dropped.
    Lean needs no space after a module name (`import A.B@[simp] theorem ...`) nor before it (`importA.B`, `import
    allA.B`): the name such a word begins with is kept, and UNREAD is added whenever an import is not understood
    whole (some of these only `lean --deps-json` accepts, not the compiler). Cases: tests/test_key_closure.py."""
    mods: list[str] = []
    want, on = False, -1        # an `import` still waiting for its module; the line of the module read last
    for line, word in header_tokens(text):
        if word in _HEADER:
            if want:
                mods.append(UNREAD)
            want, on = word == "import", -1
        elif want and word == "all":
            pass
        else:
            if word == UNREAD:
                want = True
                break
            m = _MODULE.match(word) if want or line == on else None
            if m is not None:
                mods.append(m.group().replace("«", "").replace("»", ""))
            glued = word.startswith("all") if want else _GLUED.match(word) is not None
            if m is None or m.end() < len(word) or glued:
                want = want or glued
                break
            want, on = False, line
    if want:                    # an import whose module was not read, or not to its end
        mods.append(UNREAD)
    return mods


def own_imports(lean: Path) -> list[str]:
    """Modules the Custodes library imports from outside itself."""
    out: set[str] = set()
    for p in [lean / "Custodes.lean", *sorted((lean / "Custodes").rglob("*.lean"))]:
        if p.is_file():
            out |= {m for m in imports_of(p) if not m.startswith("Custodes")}
    return sorted(out)


def work_order(lean: Path) -> list[str]:
    """Package modules: the closure of the library's imports in dependency order, then the rest by name."""
    srcs = package_sources(lean)
    seen: set[str] = set()
    order: list[str] = []
    for start in own_imports(lean):
        stack: list[tuple[str, bool]] = [(start, False)]
        while stack:
            m, expanded = stack.pop()
            if m.startswith(CORE_PREFIXES) or m not in srcs:
                continue
            if expanded:
                if m not in seen:
                    seen.add(m)
                    order.append(m)
                continue
            if m in seen:
                continue
            stack.append((m, True))
            for d in reversed(imports_of(srcs[m])):
                if d not in seen:
                    stack.append((d, False))
    rest = sorted(m for m in srcs if m not in seen and not m.startswith(CORE_PREFIXES))
    return order + rest


# ------------------------------------------------------------------ state

def work_dir() -> Path:
    d = api.store_dir() / "certbatch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def packages(lean: Path) -> dict[str, str]:
    man = cast(Json, json.loads((lean / "lake-manifest.json").read_text(encoding="utf-8")))
    pk = cast(list[Json], man.get("packages", []))
    return {str(p["name"]): str(p.get("rev", "path")) for p in pk}


def load_state(lean: Path) -> Json:
    p = work_dir() / "state.json"
    want: Json = {"schema": STATE_SCHEMA, "packages": packages(lean),
            "toolchain": (lean / "lean-toolchain").read_text(encoding="utf-8").strip(), "modules": {}}
    if p.is_file():
        s = cast(Json, json.loads(p.read_text(encoding="utf-8")))
        if all(s.get(k) == want[k] for k in ("schema", "packages", "toolchain")):
            return s
    return want


def save_state(s: Json) -> None:
    p = work_dir() / "state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def log_line(rec: Json) -> None:
    with open(work_dir() / "log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


def signing_available() -> bool:
    try:
        sign.signing_key(api.root())
        return True
    except sign.SignError:
        return False


def pending(order: list[str], state: Json, signed_now: bool) -> list[str]:
    done = cast(dict[str, Json], state["modules"])
    return [m for m in order if m not in done or (signed_now and not done[m].get("signed"))]


# ------------------------------------------------------------------ one batch, through G3

def _g3() -> ModuleType:
    """gates/g3_replay.py of the checkout being certified against (imported from that checkout)."""
    if str(api.root()) not in sys.path:
        sys.path.insert(0, str(api.root()))
    from gates import g3_replay
    return g3_replay


def digest_bin_dir() -> Path:
    d = work_dir() / "bin"            # the compiled OleanDigest outlives one batch
    d.mkdir(exist_ok=True)
    return d


@dataclass
class Known:
    """Declarations the Cert Library already certifies (bundles that hold): kind and hashes, and every key
    a holding bundle gave them. A declaration can carry several keys: a mutual group is keyed as one node of
    the members present in that closure (e.g. 1, 2 or 3 members of a Lean.Meta opaque group), so different
    closures give different keys to the same declaration. Each such key was certified by its own bundle, so
    a recomputed key equal to any of them still shows the same certified structure."""
    digests: dict[Name, tuple[str, str, str]] = field(default_factory=dict[Name, tuple[str, str, str]])
    keys: dict[Name, set[str]] = field(default_factory=dict[Name, set[str]])

    def add_bundle(self, path: Path) -> None:
        with open(path, encoding="utf-8") as fh:
            next(fh)                                    # header
            for line in fh:
                if not line.strip():
                    continue
                r = cast(Json, json.loads(line))
                n: Name = tuple(cast(list[str | int], r["name"]))
                self.digests[n] = (str(r["kind"]), str(r["type_hash"]), str(r["value_hash"]))
                self.keys.setdefault(n, set()).add(str(r["key"]))


def load_known(require_signature: bool) -> Known:
    """Every bundle of the store that holds (signature when required, keys recompute)."""
    ix = declcert.Index.load_store(api.root(), api.root(), require_signature=require_signature)
    kn = Known()
    for p in ix.bundles:
        kn.add_bundle(p)
    return kn


LIB_MARK = "Library certificate"       # findings that a retry without the Library can clear
KILL_MARK = "killed by signal"         # a process hit a lowered cap: retried at the full caps


def certify_batch(mods: list[str], run_id: str, known: Known | None = None) -> Json:
    """Export, check with both kernels, cross-check, write the bundle, then path B. Returns the log record.

    With `known`, OleanDigest skips the declarations the Library certifies; each of them must match its
    Library line (cross_check) and its recomputed key must equal its Library key (checked here), so the
    chain shows nothing below it changed or is missing. Binary pins are checked once per run (cmd_run)."""
    g3 = _g3()
    from gates.common import GateError, Report
    host = lean_dir()
    rep = Report("CERTBATCH")
    t0 = time.monotonic()
    cone = None
    skipped = 0
    label = f"certbatch {mods[0]}" + (f" (+{len(mods) - 1})" if len(mods) > 1 else "")
    rec: Json = {"run": run_id, "modules": mods, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "caps": g3.EXPORT_CAP}
    try:
        with tempfile.TemporaryDirectory(prefix="certbatch-") as tds:
            td = Path(tds)
            ud = td / "unit"
            ud.mkdir()
            exp, roots, dg = ud / "x.ndjson", ud / "x.roots", ud / "x.digest"
            g3.export_modules(host, mods, None, exp, roots)
            here: dict[Name, tuple[str, str, str]] | None = None
            kfile: Path | None = None
            if known is not None and known.digests:
                here = {n: known.digests[n] for n in g3.scan_export(exp)["decls"] if n in known.digests}
                kfile = ud / "known.names"
                kfile.write_text("".join(json.dumps(list(n)) + "\n" for n in here), encoding="utf-8")
                skipped = len(here)
            g3.olean_digests(host, mods, None, dg, td, kfile)
            cone = g3.check_export(label, exp, roots, rep, ud, None, host, time.monotonic() - t0, dg,
                                   "certbatch", run_id, here)
            exp.unlink()
            if here and known is not None and cone.bundle is not None:
                diff = [n for n in here if n in cone.cone and cone.cone[n] not in known.keys.get(n, set())]
                for n in diff[:5]:
                    rep.fail(f"{label}: key differs from its {LIB_MARK}: {'.'.join(map(str, n))}")
            if cone.bundle is not None and not rep.findings:
                g3.check_olean(label, host, mods, None, False, rep, ud)
    except GateError as e:
        rep.fail(f"{label}: {e}")
    bundle = cone.bundle if cone is not None else None
    if rep.findings and bundle is not None:
        q = bundle.parent.parent / "quarantine"
        q.mkdir(parents=True, exist_ok=True)
        for f in (bundle, Path(str(bundle) + ".sig")):
            if f.exists():
                shutil.move(str(f), str(q / f.name))
        bundle = None
    signed = bundle is not None and Path(str(bundle) + ".sig").is_file()
    decls = sum(1 for _ in open(bundle, encoding="utf-8")) - 1 if bundle is not None else 0
    import resource     # not at the top: Windows has no such module, and certstore and the hooks import this file there
    rec |= {"verdict": "PASS" if not rep.findings and bundle is not None else "FAIL",
            "findings": rep.findings[:20], "bundle": str(bundle) if bundle else None, "signed": signed,
            "declarations": decls, "library_matched": skipped, "seconds": round(time.monotonic() - t0, 1),
            "max_child_rss_gb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2),
            "notes": [n for n in rep.notes if "time " in n or "bundle" in n or "accepts" in n or "agrees" in n][:12]}
    if rec["verdict"] != "PASS" and not rep.findings:
        cast(list[str], rec["findings"]).append(f"{label}: no bundle written ({cone.why if cone else 'error'})")
    return rec


# ------------------------------------------------------------------ memory caps from measured peaks

CAP_FLOOR_G = 6
CAP_FIRST_G = 8                 # before any peak is logged (largest measured on a batch so far: 2.8 GB)


def measured_cap(lines: list[Json], default_g: int) -> int:
    """Twice the largest child-process peak of the last 50 passing batches, at least CAP_FLOOR_G, at most
    the gate's own cap. A batch killed at a lowered cap is rerun at the full caps (cmd_run)."""
    peaks = [float(cast(float, x["max_child_rss_gb"])) for x in lines
             if x.get("verdict") == "PASS" and isinstance(x.get("max_child_rss_gb"), (int, float))][-50:]
    if not peaks:
        return min(CAP_FIRST_G, default_g)
    return max(CAP_FLOOR_G, min(default_g, math.ceil(2 * max(peaks))))


def set_caps(g3: object, g: int | None) -> dict[str, str]:
    """Lower (or with None restore) G3's per-process caps for this run; returns the previous values."""
    old = {n: cast(str, getattr(g3, n)) for n in CAP_NAMES}
    for n in CAP_NAMES:
        full = DEFAULT_CAPS.get(n, old[n])
        # a share of path B never gets more than the whole unit its retry runs under
        low = g if g is None or n != "OLEAN_CAP_SHARE" else min(g, int(full.rstrip("G")))
        setattr(g3, n, full if low is None else f"{low}G")
    return old


DEFAULT_CAPS: dict[str, str] = {}
CAP_NAMES = ("KERNEL_CAP", "EXPORT_CAP", "DIGEST_CAP", "OLEAN_CAP_DEFAULT", "OLEAN_CAP_SHARE")


# ------------------------------------------------------------------ commands

def read_log() -> list[Json]:
    lp = work_dir() / "log.jsonl"
    if not lp.is_file():
        return []
    return [cast(Json, json.loads(x)) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]


def cmd_run(a: argparse.Namespace) -> int:
    lean = lean_dir()
    signed_now = signing_available()
    if not signed_now and not a.allow_unsigned:
        print("certbatch: refused: no signing key (set CUSTODES_SIGNING_KEY or create the default key); "
              "--allow-unsigned runs for measurement only, and its bundles never count for a release")
        return 2
    lock = work_dir() / "run.lock"
    import fcntl
    fh = open(lock, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("certbatch: another run holds the lock; nothing to do")
        return 0
    state = load_state(lean)
    todo = pending(work_order(lean), state, signed_now)
    run_id = "certbatch-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    t_end = time.monotonic() + a.max_minutes * 60
    batches = [todo[i:i + a.batch] for i in range(0, min(len(todo), a.batch * a.max_batches), a.batch)]
    if not batches:
        print("certbatch: nothing left to certify")
        return 0
    g3 = _g3()
    prep = g3.Report("CERTBATCH")
    if not g3.check_pins(lean, g3.PINS, prep):          # once per run: the binaries every batch runs
        print("certbatch: binary pins do not hold: " + "; ".join(prep.findings))
        return 2
    # both compiled once, before the threads share them, and into a folder that outlives every batch
    g3.digest_binary(lean, digest_bin_dir())
    g3.export_binary(lean, digest_bin_dir())
    if not DEFAULT_CAPS:
        DEFAULT_CAPS.update({n: cast(str, getattr(g3, n)) for n in CAP_NAMES})
    default_g = int(DEFAULT_CAPS["EXPORT_CAP"].rstrip("G"))
    cap = a.cap if a.cap else measured_cap(read_log(), default_g)
    set_caps(g3, cap)
    known = load_known(require_signature=signed_now) if a.library else None
    print(f"certbatch: {len(batches)} batch(es) of up to {a.batch}, {a.jobs} at once, caps {cap}G per process; "
          f"Library: {len(known.digests) if known else 0} certified declarations to match against", flush=True)
    mu = threading.Lock()
    stop = threading.Event()
    done_n = 0
    failed = threading.Event()
    retry: list[list[str]] = []

    def finish(mods: list[str], rec: Json) -> None:
        nonlocal done_n
        log_line(rec)
        print(f"certbatch: {rec['verdict']} {len(mods)} module(s) from {mods[0]}: "
              f"{rec.get('declarations', 0)} declarations ({rec.get('library_matched', 0)} matched to the "
              f"Library), {rec.get('seconds')} s, caps {rec.get('caps')}, signed {rec.get('signed')}", flush=True)
        if rec["verdict"] != "PASS":
            for f in cast(list[str], rec.get("findings", []))[:5]:
                print(f"  {f}", flush=True)
            failed.set()
            stop.set()                  # the first failure stops new batches; running ones finish
            return
        mstate = cast(dict[str, Json], state["modules"])
        for m in mods:
            mstate[m] = {"bundle": rec["bundle"], "signed": rec["signed"], "date": rec["date"], "run": run_id}
        save_state(state)
        if known is not None and rec.get("bundle"):
            known.add_bundle(Path(cast(str, rec["bundle"])))
        done_n += len(mods)

    def one(mods: list[str]) -> None:
        if stop.is_set() or time.monotonic() > t_end:
            return
        rec = certify_batch(mods, run_id, known)
        fs = " ".join(cast(list[str], rec.get("findings", [])))
        if rec["verdict"] != "PASS" and LIB_MARK in fs:
            with mu:
                log_line(rec | {"retried": "without the Library"})
            rec = certify_batch(mods, run_id, None)
            fs = " ".join(cast(list[str], rec.get("findings", [])))
        if rec["verdict"] != "PASS" and KILL_MARK in fs:
            with mu:
                log_line(rec | {"retried": "at the full caps"})
                retry.append(mods)
            return
        with mu:
            finish(mods, rec)

    # Batches run side by side; every capped process still waits on G3's shared memory budget, so the number
    # of jobs is bounded by memory, not by this flag.
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        list(pool.map(one, batches))
    if retry and not failed.is_set():
        set_caps(g3, None)
        for mods in retry:
            if failed.is_set():
                break
            finish(mods, certify_batch(mods, run_id, known))
    if failed.is_set():
        return 1
    left = len(pending(work_order(lean), state, signed_now))
    print(f"certbatch: {done_n} module(s) certified in this run; {left} left")
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    lean = lean_dir()
    state = load_state(lean)
    order = work_order(lean)
    mods = cast(dict[str, Json], state["modules"])
    signed = sum(1 for v in mods.values() if v.get("signed"))
    print(f"modules in the work order: {len(order)}; done: {len(mods)} ({signed} signed, "
          f"{len(mods) - signed} unsigned); signing key available: {signing_available()}")
    lp = work_dir() / "log.jsonl"
    if lp.is_file():
        alls = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        lines = [x for x in alls if not x.get("retried")]       # a retried attempt is not a verdict
        ok = [x for x in lines if x.get("verdict") == "PASS"]
        print(f"retries: {len(alls) - len(lines)} (key variants not yet in the Library, or a lowered cap)")
        print(f"batches logged: {len(lines)} ({len(ok)} PASS); declarations certified: "
              f"{sum(int(x.get('declarations', 0)) for x in ok)}; time: {sum(float(x.get('seconds', 0)) for x in lines):.0f} s")
        if lines and lines[-1].get("verdict") != "PASS":
            print(f"last batch FAILED: {lines[-1].get('modules')}: {lines[-1].get('findings')}")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    lean = lean_dir()
    todo = pending(work_order(lean), load_state(lean), signing_available())
    print(f"{len(todo)} module(s) pending; next {min(a.limit, len(todo))}:")
    for m in todo[:a.limit]:
        print(f"  {m}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.certbatch", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--batch", type=int, default=int(os.environ.get("CERTBATCH_SIZE", "8")))
    r.add_argument("--max-batches", type=int, default=100000)   # a run is bounded by --max-minutes
    r.add_argument("--max-minutes", type=float, default=50.0)
    r.add_argument("--jobs", type=int, default=int(os.environ.get("CERTBATCH_JOBS", "4")))
    r.add_argument("--allow-unsigned", action="store_true")
    r.add_argument("--cap", type=int, default=0, help="per-process cap in GB (default: from measured peaks)")
    r.add_argument("--no-library", dest="library", action="store_false",
                   help="check every closure in full, without matching against the Library")
    sub.add_parser("status")
    p = sub.add_parser("plan")
    p.add_argument("--limit", type=int, default=20)
    a = ap.parse_args(argv)
    try:
        return {"run": cmd_run, "status": cmd_status, "plan": cmd_plan}[a.cmd](a)
    except (OSError, RuntimeError, ValueError) as e:
        print(f"certbatch: error: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
