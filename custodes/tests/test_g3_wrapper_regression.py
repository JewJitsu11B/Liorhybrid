"""Targeted regression of the G3 wrapper changes since the battery that wrote the 18 December 2026 ledger records
(ae804d5, before PRs 102 and 107) against today's gates/g3_replay.py.

Owner, 19 December 2026: reuse the 18 December G3 unit and path B records "subject to a targeted regression check of
the changed wrapper functions"; do not rerun the mathematical corpus. The changed top-level names are LedgerRun,
check_export, replay, finish_ledger (verdict paths) and the key and release helpers (KEY_EXEMPT, code_digest,
_strip_docstrings, release_*). tests/fixtures/g3_replay_ae804d5.py is the battery's file, byte for byte (its git
blob id is checked below).

check_export, behavioral: old and new run on the same stored export, roots and ledger, with the two kernels, the
.olean cross-check and binary lookups replaced by stubs (those are unchanged code; the stubs record exactly what each
kernel was given). Findings, the unit cone, the ledger counters, and every byte handed to each kernel must be
identical, also for three sabotages each version must reject identically: an altered declaration, a dropped
declaration and a kernel that rejects. A release run of the new code may only narrow reuse.
The old file decides with the Python of its day (tests/reference_decide.py), today's asks custodes-decide.
Inputs: the committed fixture export with a throwaway ledger (always), and the stored 18 December exports with the
real ledger opened read-only (where present: CUSTODES_REGRESS_STORE, default ~/.cache/custodes/alexandria/ledger;
CUSTODES_REGRESS_ALL=1 for every export, else those up to 110 MB). Nothing is written to the store (snapshot).

replay and finish_ledger, structural: both run Lean and the whole gate, so they are compared by syntax tree with a
non-release run substituted (release, lrun.release and keep_rec False, constants folded, notes dropped). Two parts of
them ask custodes-decide since v0.1.9.1 and are compared by what they do, in tests/test_decide_side_by_side.py: the unit
function `go` and the last look of finish_ledger. Here the parts of 31fe6529 stand in their place, the last commit
before. The only difference left must be the path B entries filter `not lrun.lg.pathb_alive(bkeys[m])` over `todo`, which is the
identity when not in a release: todo is already exactly the modules whose key is not alive, and the ledger is not
modified before the run's end.

CUSTODES_REGRESS_OUT=<file> writes the result summary and its sha256 (cited by keycompat's wrapper rule)."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3new  # noqa: E402
from gates.common import GateError, Report  # noqa: E402
from custodes_cert import decide, declcert, declledger as dl, reuse, sign  # noqa: E402
from tests import reference_decide as ref  # noqa: E402

OLD_FILE = REPO / "tests" / "fixtures" / "g3_replay_ae804d5.py"
OLD_BLOB = "543f0d10d58948f3939dc09cfe34fffc49388402"      # git rev-parse ae804d5:custodes/gates/g3_replay.py
FIXTURE = REPO / "gates" / "fixtures" / "declledger" / "_export" / "x.ndjson"
HOST = REPO / "lean"
STORE = Path(os.environ.get("CUSTODES_REGRESS_STORE")
             or Path.home() / ".cache" / "custodes" / "alexandria" / "ledger")
SMALL = 110 * 1024 * 1024
LC_OK = "Lean default kernel accepts the solution"

needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")


def load_old() -> ModuleType:
    spec = importlib.util.spec_from_file_location("g3_replay_ae804d5", OLD_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g3_replay_ae804d5"] = mod
    spec.loader.exec_module(mod)
    # v0.1.9.1 (custodes.declfacts/2) changed on purpose what a declaration's hashes and dependencies cover, so every key
    # differs from ae804d5's; tests/test_reuse_key_coverage.py checks that. Given today's two functions, everything else
    # check_export does is still compared with ae804d5.
    mod.__dict__.update(digest_export=g3new.digest_export, export_deps=g3new.export_deps, declledger=ref.DL)
    return mod


G3OLD = load_old()


def test_old_file_is_the_battery_version() -> None:
    raw = OLD_FILE.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == OLD_BLOB


# ---------------------------------------------------------------------------------------- check_export, behavioral

@dataclass
class Kernels:
    """Stub kernels: accept unless told to reject, or the export carries a line marked bad."""
    reject: str = ""              # "leanchecker" or "nanoda"
    bad_line: str = ""

    def __post_init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    def __call__(self, mod: ModuleType) -> Callable[..., tuple[subprocess.CompletedProcess[str], float]]:
        def timed(cmd: list[str], cwd: Path, cap: str | None = None) -> tuple[subprocess.CompletedProcess[str], float]:
            if "--from-export" in cmd:
                exp = Path(cmd[cmd.index("--from-export") + 1])
                bad = self.reject == "leanchecker" or (self.bad_line and self.bad_line in exp.read_text())
                self.calls.append(("leanchecker", sha(exp), ()))
                return subprocess.CompletedProcess(cmd, 1 if bad else 0, "error" if bad else LC_OK, ""), 0.0
            cfg = cast(dict[str, Any], json.loads(Path(cmd[-1]).read_text()))
            exp = Path(cfg["export_file_path"])
            n = len(cast(dict[str, list[object]], mod.scan_export(exp))["decls"])
            bad = self.reject == "nanoda" or (self.bad_line and self.bad_line in exp.read_text())
            self.calls.append(("nanoda", sha(exp), tuple(cfg["permitted_axioms"])))
            out = "typechecker error" if bad else f"Checked {n} declarations with no typechecker errors"
            return subprocess.CompletedProcess(cmd, 1 if bad else 0, out, ""), 0.0
        return timed


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _none(*a: object, **k: object) -> None:
    return None


def _no_tool(host: Path, name: str) -> str:
    return f"/nonexistent/{name}"


def _zero_key(*a: object, **k: object) -> str:
    return "0" * 64


@dataclass
class Unit:
    label: str
    export: Path
    roots: Path


def entries_of(mod: ModuleType, cone: Any, rep: Report) -> list[dict[str, object]]:
    """The entries of the declarations that this unit would append if path B passes."""
    if mod is G3OLD:
        return list(cone.entries)
    if not cone.kernels or cone.batch is None:
        return []
    a = decide.ask("append", [*cone.facts, f"D {len(rep.findings)}", cone.kernels, "M - 0 X", "B 0 0 1 X", "G 1 0"])
    return [cone.batch, *({"op": "cert", "key": cone.keys[i], "b": "last"} for i in a.write)] if a.yes("append") else []


def outcome(mod: ModuleType, u: Unit, lg: dl.Ledger | None, tmp: Path, mp: pytest.MonkeyPatch,
            kernels: Kernels, release: bool = False) -> dict[str, object]:
    """One check_export of `u` by `mod`, everything that decides or records a verdict."""
    mp.setattr(mod, "_timed", kernels(mod))
    mp.setattr(mod, "cross_check", _none)
    mp.setattr(mod, "tool", _no_tool)
    mp.setattr(mod, "unit_reuse_key", _zero_key)
    work = tmp / f"w-{mod.__name__}-{release}"
    work.mkdir(parents=True)
    alex = tmp / f"alex-{mod.__name__}-{release}"
    mp.setenv("CUSTODES_ALEXANDRIA", str(alex))
    rep = Report("G3")
    lrun = None
    if lg is not None:
        lrun = mod.LedgerRun(lg=ref.ledger(lg) if mod is G3OLD else lg, store=STORE, keys_root=REPO, pending=[], lock=threading.Lock(),
                             fresh_keys=set())
        if release:
            lrun.release = True
    try:
        cone = mod.check_export(u.label, u.export, u.roots, rep, work, None, HOST, digests=tmp / "digests",
                                lrun=lrun)
    except GateError as e:
        return {"error": str(e).replace(str(tmp), "<tmp>")}
    # the declaration bundle's header carries the wall-clock date, so its file hash (the batch entry's cert)
    # differs between any two runs: compare the bundle less that field, and the entries less that hash
    bundle = ""
    if cone.bundle is not None:
        h = hashlib.sha256()
        for ln in cone.bundle.read_text(encoding="utf-8").splitlines():
            o = json.loads(ln)
            if isinstance(o, dict):
                cast(dict[str, object], o).pop("date", None)
                for v in cast(dict[str, object], o).values():
                    if isinstance(v, dict):
                        cast(dict[str, object], v).pop("date", None)
            h.update(json.dumps(o, sort_keys=True).encode())
        bundle = h.hexdigest()
    entries = [{**e, "cert": "<bundle>"} if e.get("op") == "batch" else e for e in entries_of(mod, cone, rep)]
    res: dict[str, object] = {
        "findings": list(rep.findings),
        "cone": sorted((".".join(map(str, n)), k) for n, k in cone.cone.items()),
        "why": cone.why, "bundle": bundle, "node_keys": sorted(cone.node_keys),
        "ledger": cone.ledger, "entries": sorted(json.dumps(e, sort_keys=True) for e in entries),
        "kernels": [list(c) for c in kernels.calls],
    }
    if lrun is not None:
        res["counters"] = [lrun.reused, lrun.full, lrun.axiomatized]
    return res


@pytest.fixture(autouse=True)
def _no_signing(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_key(*a: object) -> Path:
        raise sign.SignError("regression test: nothing is signed")
    monkeypatch.setattr(sign, "signing_key", no_key)
    monkeypatch.setattr(reuse, "record", _none)


def compare(u: Unit, lg: dl.Ledger | None, tmp: Path, mp: pytest.MonkeyPatch,
            make: Callable[[], Kernels] = Kernels) -> dict[str, object]:
    old = outcome(G3OLD, u, lg, tmp, mp, make())
    new = outcome(g3new, u, lg, tmp, mp, make())
    assert new == old, f"{u.label}: old and new check_export differ"
    if lg is not None:
        rel = outcome(g3new, u, lg, tmp / "rel", mp, make(), release=True)
        if "error" in old:
            assert rel == old
        else:
            assert rel["findings"] == old["findings"], f"{u.label}: a release run changes the verdict"
            assert cast(list[int], rel["counters"])[0] <= cast(list[int], old["counters"])[0]
    return old


def thm_line(lines: list[str]) -> int:
    return max(i for i, ln in enumerate(lines) if ln.startswith('{"thm"'))


def sabotages(u: Unit, lg: dl.Ledger | None, tmp: Path, mp: pytest.MonkeyPatch) -> None:
    """Each version must reject each sabotage, identically."""
    lines = u.export.read_text(encoding="utf-8").splitlines(keepends=True)
    i = thm_line(lines)
    t = cast(dict[str, Any], json.loads(lines[i]))
    # an altered declaration: the theorem's proof replaced by its statement (ill-typed: the kernel rejects it)
    t["thm"]["value"] = t["thm"]["type"]
    alt = json.dumps(t, separators=(",", ":")) + "\n"
    d = tmp / "s-alter"
    d.mkdir()
    (d / "x.ndjson").write_text("".join(lines[:i] + [alt] + lines[i + 1:]), encoding="utf-8")
    shutil.copyfile(u.roots, d / "x.roots")
    shutil.copyfile(str(u.roots) + ".skipped", d / "x.roots.skipped")
    r = compare(Unit(u.label, d / "x.ndjson", d / "x.roots"), lg, d, mp, lambda: Kernels(bad_line=alt))
    assert r.get("error") or r["findings"], "altered declaration accepted"
    # a dropped declaration: the theorem line removed (a root goes missing)
    d = tmp / "s-drop"
    d.mkdir()
    (d / "x.ndjson").write_text("".join(lines[:i] + lines[i + 1:]), encoding="utf-8")
    shutil.copyfile(u.roots, d / "x.roots")
    shutil.copyfile(str(u.roots) + ".skipped", d / "x.roots.skipped")
    r = compare(Unit(u.label, d / "x.ndjson", d / "x.roots"), lg, d, mp)
    assert r.get("error") or r["findings"], "dropped declaration accepted"
    # a bad kernel verdict, each kernel
    for k in ("leanchecker", "nanoda"):
        r = compare(u, lg, tmp / f"s-{k}", mp, partial(Kernels, reject=k))
        assert r.get("error") or r["findings"], f"{k} rejection ignored"


# ---- the committed fixture, with a throwaway ledger

def fixture_unit(tmp: Path) -> Unit:
    facts = g3new.declcert_facts(FIXTURE)
    root = next(n for n, f in facts.items() if f.kind == "thm")
    d = tmp / "fx"
    d.mkdir()
    shutil.copyfile(FIXTURE, d / "x.ndjson")
    (d / "x.roots").write_text(json.dumps(list(root)) + "\n", encoding="utf-8")
    (d / "x.roots.skipped").write_text("", encoding="utf-8")
    return Unit("fixture", d / "x.ndjson", d / "x.roots")


def throwaway_ledger(tmp: Path, mp: pytest.MonkeyPatch, certify: bool) -> dl.Ledger:
    kd = tmp / "k"
    kd.mkdir()
    key = kd / "regress"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(key)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)
    root = tmp / "co"
    (root / "keys").mkdir(parents=True)
    pub = key.with_suffix(".pub").read_text(encoding="utf-8").strip()
    (root / "keys" / "allowed_signers").write_text(f'r@test namespaces="custodes.declcert/1" {pub}\n',
                                                   encoding="utf-8")
    alex = tmp / "ledger-alex"
    store = alex / "ledger"
    mp.setenv("CUSTODES_ALEXANDRIA", str(alex))
    mp.setenv(dl.PIN_ENV, str(tmp / "pin" / "ledger.pin"))
    facts = g3new.declcert_facts(FIXTURE)
    tc = (HOST / "lean-toolchain").read_text(encoding="utf-8").strip()
    keys = declcert.compute_keys(facts, tc, g3new._pins(tc), g3new.policy_of(HOST))
    nd = g3new.node_deps_of(facts, keys)
    p = alex / "decls" / "b1.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("regression certificate file\n", encoding="utf-8")
    ents: list[dl.Json] = [{"op": "batch", "file": "decls/b1.jsonl", "cert": dl.sha256_file(p)}]
    if certify:
        for k in nd:
            ents.append({"op": "cert", "key": k, "b": "last"})
    dl.append(store, root, root, ents, key)
    return dl.open_ledger(store, root, dl.checkpoints(store, root))


def test_fixture_without_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    u = fixture_unit(tmp_path)
    r = compare(u, None, tmp_path, monkeypatch)
    assert r["findings"] == [] and len(cast(list[object], r["kernels"])) == 2
    sabotages(u, None, tmp_path, monkeypatch)


@needs_ssh
@pytest.mark.parametrize("certify", [True, False], ids=["all-certified", "none-certified"])
def test_fixture_with_ledger(certify: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lg = throwaway_ledger(tmp_path, monkeypatch, certify)
    u = fixture_unit(tmp_path)
    r = compare(u, lg, tmp_path, monkeypatch)
    assert r["findings"] == []
    assert (cast(list[int], r["counters"])[0] > 0) is certify       # the reuse path is exercised
    sabotages(u, lg, tmp_path, monkeypatch)


# ---- the stored 18 December exports, the real ledger opened read-only

def stored_units() -> list[Unit]:
    ex = STORE / "exports"
    if not ex.is_dir():
        return []
    units: list[Unit] = []
    for d in sorted(ex.iterdir()):
        x = d / "x.ndjson"
        if not (x.is_file() and (d / "x.roots").is_file()):
            continue
        if os.environ.get("CUSTODES_REGRESS_ALL") != "1" and x.stat().st_size > SMALL:
            continue
        label = (d / "label.txt").read_text(encoding="utf-8").strip() if (d / "label.txt").is_file() else d.name
        units.append(Unit(f"{d.name[:16]} {label}", x, d / "x.roots"))
    return units


def store_snapshot() -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(STORE.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def real_ledger() -> Iterator[dl.Ledger]:
    if not stored_units():
        pytest.skip(f"no stored exports under {STORE}")
    before = store_snapshot()
    yield dl.open_ledger(STORE, REPO, dl.checkpoints(STORE, REPO))
    assert store_snapshot() == before, "the store was modified"


RESULTS: dict[str, str] = {}


@pytest.mark.parametrize("u", stored_units(), ids=lambda u: u.label[:40])
def test_stored_export(u: Unit, real_ledger: dl.Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = compare(u, real_ledger, tmp_path, monkeypatch)
    assert "error" not in r and r["findings"] == [], r
    RESULTS[u.label] = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
    out = os.environ.get("CUSTODES_REGRESS_OUT")
    if out:
        Path(out).write_text(json.dumps({"units": dict(sorted(RESULTS.items())), "sha256": hashlib.sha256(
            json.dumps(dict(sorted(RESULTS.items()))).encode()).hexdigest()}, indent=1) + "\n", encoding="utf-8")


def test_stored_sabotages(real_ledger: dl.Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    u = min(stored_units(), key=lambda u: u.export.stat().st_size)
    sabotages(u, real_ledger, tmp_path, monkeypatch)


# ---------------------------------------------------------------------------------------- replay, structural

FALSE_NAMES = frozenset({"release", "keep_rec"})


class NonRelease(ast.NodeTransformer):
    """Substitute a non-release run, fold the constants that leaves, drop notes and release bookkeeping."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in FALSE_NAMES:
            return ast.copy_location(ast.Constant(False), node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr == "release" and isinstance(node.ctx, ast.Load):
            return ast.copy_location(ast.Constant(False), node)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        vals = node.values
        if isinstance(node.op, ast.And):
            if any(isinstance(v, ast.Constant) and v.value is False for v in vals):
                return ast.Constant(False)
            vals = [v for v in vals if not (isinstance(v, ast.Constant) and v.value is True)]
        else:
            if any(isinstance(v, ast.Constant) and v.value is True for v in vals):
                return ast.Constant(True)
            vals = [v for v in vals if not (isinstance(v, ast.Constant) and v.value is False)]
        if not vals:
            return ast.Constant(isinstance(node.op, ast.And))
        return vals[0] if len(vals) == 1 else ast.BoolOp(node.op, vals)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant):
            return ast.Constant(not node.operand.value)
        return node

    def stmts(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in body:
            r: object = self.visit(st)
            got = cast(list[object], r) if isinstance(r, list) else [r] if r is not None else []
            out += [cast(ast.stmt, x) for x in got]
        return out or [ast.Pass()]

    def visit_If(self, node: ast.If) -> Any:
        node.test = cast(ast.expr, self.visit(node.test))
        if isinstance(node.test, ast.Constant):
            return self.stmts(node.body if node.test.value else node.orelse) if (
                node.body if node.test.value else node.orelse) else None
        node.body = self.stmts(node.body)
        node.orelse = self.stmts(node.orelse) if node.orelse else []
        return node

    def visit_Expr(self, node: ast.Expr) -> Any:
        c = node.value
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "note":
            return None                                   # notes never decide a verdict
        return self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> Any:
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if names and all(n in FALSE_NAMES for n in names):
            return None
        if all(isinstance(t, ast.Attribute) and t.attr == "release" for t in node.targets):
            return None                                   # lrun.release = release: False, the field's default
        return self.generic_visit(node)


IDENTITY_FILTER = "not lrun.lg.pathb_alive(bkeys[m])"


class F4Strip(ast.NodeTransformer):
    """Phase 0 item 0.1 (F4) changed the whole-unit reuse branch on purpose: path B liveness is evaluated before
    the whole-unit return, so a revoked path B key is checked again (tests/test_declledger_release.py,
    test_revoked_pathb_key_is_checked_again_under_whole_unit_reuse). Strip exactly that addition, so everything
    else of the non-release path is still compared with ae804d5."""

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        if [ast.unparse(t) for t in node.targets] in (["bk"], ["stale"]):
            return None
        return self.generic_visit(node)

    def visit_If(self, node: ast.If) -> ast.AST | None:
        if ast.unparse(node.test) == "stale":
            return None
        return self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST | None:
        src = ast.unparse(node)
        if src == "lrun.pathb_run += len(stale)":
            return None
        if src == "lrun.pathb_reused += len(mods) - len(stale)":
            return ast.parse("lrun.pathb_reused += len(mods)").body[0]
        return self.generic_visit(node)


# Step K2 (v0.1.9) changed on purpose how replay names what it compiles: by content, no longer by position in the list,
# and one source is compiled once (tests/test_key_position.py). Each pair is a piece of today's text and what stood
# there; put back, everything else of the non-release path is still compared with ae804d5.
K2_NAMES = [
    ("        file_mods: dict[str, Path] = {}\n"
     "        texts: dict[str, str] = {}          # read once: the name, the compiled text and the key speak of one text\n",
     "        file_mods: list[tuple[str, Path]] = []\n"),
    ("""                text = p.read_text(encoding="utf-8")
                mod = content_module("G3File", text)
                if mod in file_mods:
                    rep.note(f"{p.relative_to(t.root)}: the same source as {file_mods[mod].relative_to(t.root)}, "
                             "checked once")
                    continue
                file_mods[mod], texts[mod] = p, text
""", """                file_mods.append((f"G3File{len(file_mods)}", p))
"""),
    # v0.1.10: standalone files are compiled several at once, each counted in the memory budget; none imports another, and
    # pool.map raises the error of the first in the same order
    ("""            ordered = sorted(file_mods.items())
            def compiled(mod: str) -> None:
                with BUDGET.take(COMPILE_G):
                    compile_module(host, texts[mod], mod, fd)
            with ThreadPoolExecutor(max_workers=COMPILE_JOBS) as pool:
                list(pool.map(compiled, [m for m, _ in ordered]))
""", """            for mod, p in file_mods:
                compile_module(host, p.read_text(encoding="utf-8"), mod, fd)
"""),
    ("clash_free_batches(host, fd, ordered)", "clash_free_batches(host, fd, file_mods)"),
    ("{m: texts[m] for m, _ in batch}", '{m: p.read_text(encoding="utf-8") for m, p in batch}'),
    ("            seen: dict[str, str] = {}\n            for p in files:\n", "            for i, p in enumerate(files):\n"),
    # v0.1.9.1: a certificate with a key given twice is refused (tests/test_key_position.py)
    ("            from custodes_cert import emit, heartbeats, schema\n", "            from custodes_cert import emit, heartbeats\n"),
    ("""                try:
                    cert: object = schema.loads(p.read_text(encoding="utf-8"))
                except ValueError as unread:      # not JSON, or a key given twice, of which json.loads keeps the last
                    rep.fail(f"cert {p.name}: {unread}")
                    continue
                src, _ = emit.emit(cert, max_heartbeats=declared)
""", """                src, _ = emit.emit(json.loads(p.read_text()), max_heartbeats=declared)
"""),
    # v0.1.9.1: a unit reused whole and the last look of a release ask for the certificate files too (Ledger.reuse_problem)
    ("dead = {k: why for k in sorted(nodes) if (why := lrun.lg.reuse_problem(k)) is not None}",
     "dead = [k for k in nodes if not lrun.lg.alive(k)]"),
    ("if lg.reuse_problem(k) is not None:", "if not lg.alive(k):"),
    ("""                mod = content_module("G3Cert", src)
                if mod in seen:
                    rep.note(f"cert {p.name}: the same source as cert {seen[mod]}, checked once")
                    continue
                seen[mod] = p.name
""", """                mod = f"G3Cert{i}"
"""),
    # v0.1.10: the exporter is compiled once before any unit starts, as OleanDigest is (tests/test_g3_parallel.py)
    ("            export_binary(h, td, lrun.store / \"bin\" if lrun is not None else None)\n", "")]


# v0.1.9.1: the parts that ask custodes-decide, from their first line to the text after them
ASKING = [("        def go(urep: Report) -> None:\n", "        return go\n"),
          ("        if not c.node_keys:\n            rep.fail(f\"release: imported", "    rep.note(f\"release: {total - dead} of")]


def before_decide(src: str) -> str:
    """Today's text with the two parts of 31fe6529 in the place of those that ask."""
    was = (REPO / "tests" / "fixtures" / "g3_replay_31fe6529.py").read_text(encoding="utf-8")

    def part(text: str, first: str, after: str) -> str:
        assert text.count(first) == 1, first
        i = text.index(first)
        return text[i:text.index(after, i)]
    for first, after in ASKING:
        src = src.replace(part(src, first, after), part(was, first, after))
    return src


def before_k2(src: str) -> str:
    src = before_decide(src)
    for now, was in K2_NAMES:
        assert src.count(now) == 1, f"step K2's text changed again: {now[:60]!r}"
        src = src.replace(now, was)
    return src


def normalized(src: str, name: str) -> str:
    tree = ast.parse(src)
    g3new._strip_docstrings(tree)
    fn = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    fn = cast(ast.FunctionDef, F4Strip().visit(NonRelease().visit(fn)))
    for node in ast.walk(fn):
        if isinstance(node, ast.comprehension) and isinstance(node.iter, ast.Name) and node.iter.id == "todo":
            node.ifs = [c for c in node.ifs if ast.unparse(c) != IDENTITY_FILTER]
    return ast.dump(ast.fix_missing_locations(fn), annotate_fields=False)


def todo_is_not_alive(src: str) -> bool:
    """In the normalized replay of 31fe6529, todo is either every module (no ledger: no path B entries are made) or exactly
    the modules whose path B key is not alive (with a ledger, the only branch that makes entries)."""
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "replay")
    fn = NonRelease().visit(fn)
    found = sorted(ast.unparse(node.value) for node in ast.walk(fn) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "todo" for t in node.targets))
    return sorted(found) == sorted(["mods", f"[m for m in mods if {IDENTITY_FILTER}]"])


@pytest.mark.parametrize("name", ["replay", "finish_ledger"])
def test_non_release_path_unchanged(name: str) -> None:
    old = OLD_FILE.read_text(encoding="utf-8")
    new = before_k2((REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8"))
    assert normalized(new, name) == normalized(old, name)


def test_entries_filter_is_identity_outside_a_release() -> None:
    """The filter is taken out of 31fe6529 before the comparison. Today one word of custodes-decide says both, whether a
    module is replayed and whether its record is new (tests/test_decide_side_by_side.py)."""
    assert todo_is_not_alive((REPO / "tests" / "fixtures" / "g3_replay_31fe6529.py").read_text(encoding="utf-8"))


def test_ledger_run_fields_only_added() -> None:
    import dataclasses
    old = {f.name: f.default for f in dataclasses.fields(G3OLD.LedgerRun)}
    new = {f.name: f.default for f in dataclasses.fields(g3new.LedgerRun)}
    assert {k: new[k] for k in old} == old
    assert {k: new[k] for k in set(new) - set(old)} == {"release": False, "withheld": 0}


def test_sabotage_a_non_release_change_trips_the_structural_check() -> None:
    new = before_k2((REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8"))
    anchor = 'rep.fail("[replay] selects nothing; nothing was replayed")'
    assert new.count(anchor) == 1
    bad = new.replace(anchor, "pass")
    old = OLD_FILE.read_text(encoding="utf-8")
    assert normalized(bad, "replay") != normalized(old, "replay")
