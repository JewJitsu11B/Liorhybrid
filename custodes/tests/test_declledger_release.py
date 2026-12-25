"""A release run reuses the verified declaration ledger (owner, 17 December 2026: "Reuse signed receipts. I'll do
cold on v0.2"; 19 December 2026: no more redoing validated math; gates/g3_replay.py, item 8e of the docstring).

An entry counts in a release when the ledger verified on opening (signed head, chain, checkpoints) and the entry is
alive; a node counts only over dependencies that count. Refused: an unknown key, a revoked key and its dependents, a
ledger whose head is unsigned, signed by a key outside allowed_signers, or whose lines were altered (open_ledger
raises, nothing counts). CUSTODES_G3_RELEASE_COLD=1 makes a release cold. The unit and path B keys hash the checking
code by syntax tree, less the release policy and CLI, so an edit there does not re-key (and re-export) every unit.

Fast tests use synthetic ledgers with throwaway keys (no Lean). The end-to-end test runs G3 on a copy of
gates/fixtures/g3/pass_decide, as tests/test_declledger.py does, and is marked lean_kernel."""
from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ELAN_BIN, Report  # noqa: E402
from custodes_cert import decide, declcert, declledger as dl  # noqa: E402
from tests.conftest import keep_g3  # noqa: E402
from tests.test_declseed import mutate  # noqa: E402

needs_lean = pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean toolchain (elan)")
needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")
TC = "leanprover/lean4:v4.35.0"
PINS = {"lean": "1" * 64, "leanchecker": "2" * 64, "nanoda_bin": "3" * 64}
F = declcert.Facts


class World:
    """A checkout stand-in (keys/allowed_signers), an Alexandria store with a ledger folder and a private pin."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        kd = tmp / "k"
        kd.mkdir(parents=True)
        self.key = kd / "battery-test"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(self.key)], check=True,
                       capture_output=True, stdin=subprocess.DEVNULL)
        pub = self.key.with_suffix(".pub").read_text(encoding="utf-8").strip()
        self.root = tmp / "co"
        (self.root / "keys").mkdir(parents=True)
        (self.root / "keys" / "allowed_signers").write_text(
            f'dc@test namespaces="custodes.declcert/1" {pub}\n', encoding="utf-8")
        self.alex = tmp / "alex"
        self.store = self.alex / "ledger"
        monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(self.alex))
        monkeypatch.setenv(dl.PIN_ENV, str(tmp / "pin" / "ledger.pin"))

    def certify(self, keys: list[str]) -> None:
        p = self.alex / "decls" / "b1.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("certificate file\n", encoding="utf-8")
        batch: dl.Json = {"op": "batch", "file": "decls/b1.jsonl", "cert": dl.sha256_file(p)}
        entries: list[dl.Json] = [batch]
        for k in keys:
            entries.append({"op": "cert", "key": k, "b": "last"})
        dl.append(self.store, self.root, self.root, entries, self.key)

    def open(self) -> dl.Ledger:
        return dl.open_ledger(self.store, self.root, dl.checkpoints(self.store, self.root))


def closure() -> dict[declcert.Name, declcert.Facts]:
    return {
        ("f",): F("def", "a1", "b1", frozenset({("f",)}), frozenset()),
        ("g",): F("thm", "a2", "b2", frozenset({("g",)}), frozenset({("f",)})),
        ("h",): F("thm", "a3", "b3", frozenset({("h",)}), frozenset()),
    }


def populated(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dl.Ledger, dict[str, set[str]], set[str]]:
    """A ledger holding every node of closure(), and the plan's hits: everything is reusable outside a release."""
    w = World(tmp, monkeypatch)
    keys = declcert.compute_keys(closure(), TC, PINS, "p")
    nd = g3.node_deps_of(closure(), keys)
    w.certify(list(nd))
    lg = w.open()
    p = dl.plan(lg, nd)
    assert p.hits == set(nd) and not p.misses and not p.findings
    return lg, nd, p.hits


def release_hits(lg: dl.Ledger, nd: dict[str, set[str]]) -> set[str]:
    """The keys a release uses again, asked as check_export asks."""
    return dl.plan(lg, nd, True, g3.release_cold()).hits


def cold_release() -> bool:
    return True


def assert_release_reuses_verified(lg: dl.Ledger, nd: dict[str, set[str]], hits: set[str]) -> None:
    """The guarded property: a release counts every alive entry of the verified ledger, and nothing else."""
    assert release_hits(lg, nd) == hits == set(nd)
    assert release_hits(lg, {**nd, "0" * 64: set()}) == hits


@needs_ssh
def test_release_reuses_every_verified_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    lg, nd, hits = populated(tmp_path, monkeypatch)
    assert len(hits) == 3
    assert_release_reuses_verified(lg, nd, hits)


@needs_ssh
def test_sabotage_a_release_that_counts_nothing_fails_the_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage: the old option (c) (nothing counts) must fail the guard: it redoes validated work."""
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    lg, nd, hits = populated(tmp_path, monkeypatch)
    monkeypatch.setattr(g3, "release_cold", cold_release)
    with pytest.raises(AssertionError):
        assert_release_reuses_verified(lg, nd, hits)


def revoked_case(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dl.Ledger, dict[str, set[str]], str]:
    """f revoked after certification; g depends on f."""
    w = World(tmp, monkeypatch)
    keys = declcert.compute_keys(closure(), TC, PINS, "p")
    nd = g3.node_deps_of(closure(), keys)
    w.certify(list(nd))
    f = keys[("f",)]
    dl.append(w.store, w.root, w.root, [{"op": "revoke", "key": f, "reason": "test"}], w.key)
    lg = w.open()
    return lg, nd, f


def assert_revoked_refused(lg: dl.Ledger, nd: dict[str, set[str]], f: str) -> None:
    g = next(k for k, d in nd.items() if f in d and k != f)
    assert release_hits(lg, {f: set()}) == set()
    kept = release_hits(lg, nd)
    assert f not in kept and g not in kept                   # a node over a revoked dependency is re-checked
    assert len(kept) == 1                                    # h, independent, still counts


@needs_ssh
def test_revoked_entry_and_its_dependents_are_rechecked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    assert_revoked_refused(*revoked_case(tmp_path, monkeypatch))


@needs_ssh
def test_sabotage_ignoring_revocation_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    case = revoked_case(tmp_path, monkeypatch)
    mutate(monkeypatch, dl, "key_lines", "decide.flag(k in lg.revoked)", '"0"')      # the fact is not read
    with pytest.raises(AssertionError):
        assert_revoked_refused(*case)


@needs_ssh
def test_altered_ledger_is_refused_on_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    keys = declcert.compute_keys(closure(), TC, PINS, "p")
    w.certify(list(g3.node_deps_of(closure(), keys)))
    lp = w.store / "ledger.jsonl"
    raw = lp.read_bytes().split(b"\n")
    raw[1] = raw[1][:-2] + (b"0" if raw[1][-2:-1] != b"0" else b"1") + raw[1][-1:]   # one byte altered
    lp.write_bytes(b"\n".join(raw))
    with pytest.raises(dl.LedgerError):
        w.open()


@needs_ssh
def test_unsigned_or_foreign_head_is_refused_on_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    keys = declcert.compute_keys(closure(), TC, PINS, "p")
    w.certify(list(g3.node_deps_of(closure(), keys)))
    sig = w.store / "head.json.sig"
    saved = sig.read_bytes()
    sig.unlink()                                             # unsigned head
    with pytest.raises(dl.LedgerError):
        w.open()
    sig.write_bytes(saved)
    (w.root / "keys" / "allowed_signers").write_text(        # the signer is no longer allowed
        'dc@test namespaces="custodes.declcert/1" ssh-ed25519 '
        'AAAAC3NzaC1lZDI1NTE5AAAAIKqU8w4Yp5vZb8f7M0Pp4a1G0n0FQk7Gv6m3V7p5o4Rz\n', encoding="utf-8")
    with pytest.raises(dl.LedgerError):
        w.open()


@needs_ssh
def test_cold_release_by_request_counts_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lg, nd, hits = populated(tmp_path, monkeypatch)
    monkeypatch.setenv(g3.RELEASE_COLD_ENV, "1")
    p = dl.plan(lg, nd, True, g3.release_cold())
    assert p.hits == set() and p.withheld == len(hits)


@needs_ssh
def test_partial_coverage_fails_closed_through_dependencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A covered node over an uncovered dependency is not counted either."""
    lg, nd, _ = populated(tmp_path, monkeypatch)
    keys = declcert.compute_keys(closure(), TC, PINS, "p")
    f, g, h = keys[("f",)], keys[("g",)], keys[("h",)]
    del lg.certs[f]                                           # f, the dependency of g, is not covered
    assert release_hits(lg, nd) == {h}
    assert f in nd[g]


def test_gate_wires_the_release_everywhere_the_ledger_is_evidence() -> None:
    """Wherever a ledger entry stands in for kernel work, custodes-decide is told whether the run is a release and
    whether that is a cold one: node reuse (theorems as axioms), the copy and the kernels that rest on it, whole-unit
    reuse with the cached export, path B, and what may be recorded. This pins the wiring so a refactor cannot drop one
    silently."""
    src = (REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8")
    ce = src[src.index("def check_export("):src.index("def clash_free_batches(")]
    assert "release = lrun is not None and lrun.release" in ce
    assert "keys_now), release, release_cold())" in ce and "rw, lfacts, keys_now, release)" in ce
    assert "export, export_sha, release)" in ce
    for fn, end in (("def judge_copy(", "def node_deps_of("), ("def judge_kernels(", "def unit_reuse_key(")):
        assert src[src.index(fn):src.index(end)].count("release, release_cold())") == 1
    assert "look_at_unit(lrun.lg, lrun.store, ukey, modules, lrun.release, release_cold())" in src
    rp = src[src.index("def replay("):]
    assert "rep.note(RELEASE_COLD_NOTE if release_cold() else RELEASE_NOTE)" in rp and "lrun.release = release" in rp
    assert 'decide.ask("pathb", mfacts, lrun.release, release_cold())' in rp
    assert 'decide.ask("append", ' in rp and "lrun.release, release_cold())\n                if a.yes(" in rp


# ----------------------------------------------------------------------- unit and path B keys: checking code only

G3_SRC = REPO / "gates" / "g3_replay.py"


def key_moves(edit: tuple[str, str]) -> bool:
    src = G3_SRC.read_text(encoding="utf-8")
    assert src.count(edit[0]) == 1, edit[0]
    a = g3.code_digest("g3_replay.py", src, g3.KEY_EXEMPT)
    return g3.code_digest("g3_replay.py", src.replace(*edit), g3.KEY_EXEMPT) != a


RELEASE_EDIT = ('    return os.environ.get(RELEASE_COLD_ENV) == "1"\n', '    return bool(os.environ.get(RELEASE_COLD_ENV) == "1")\n')
NOTE_EDIT = ('RELEASE_NOTE = "release: verified', 'RELEASE_NOTE = "release (edited): verified')
CHECK_EDIT = ("def scan_export(path: Path) -> dict[str, list[Name]]:\n",
              "def scan_export(path: Path) -> dict[str, list[Name]]:\n    _unused = 0\n")


def code_key_problems(exempt: frozenset[str]) -> list[str]:
    src = G3_SRC.read_text(encoding="utf-8")
    base = g3.code_digest("g3_replay.py", src, exempt)
    out: list[str] = []
    for name, edit in (("release policy", RELEASE_EDIT), ("release note", NOTE_EDIT)):
        if g3.code_digest("g3_replay.py", src.replace(*edit), exempt) != base:
            out.append(f"an edit to the {name} re-keyed every unit")
    comment = src.replace("def scan_export(", "# a comment\ndef scan_export(", 1)
    if g3.code_digest("g3_replay.py", comment, exempt) != base:
        out.append("a comment re-keyed every unit")
    if g3.code_digest("g3_replay.py", src.replace(*CHECK_EDIT), exempt) == base:
        out.append("an edit to the export scan left the unit key unchanged")
    return out


def test_unit_key_covers_checking_code_only() -> None:
    assert code_key_problems(g3.KEY_EXEMPT) == []
    assert key_moves(CHECK_EDIT) and not key_moves(RELEASE_EDIT)


def test_sabotage_whole_file_key_is_caught() -> None:
    """Sabotage: no exemptions (the old whole-file key) re-keys on every release-policy edit."""
    assert any("release policy" in p for p in code_key_problems(frozenset()))


def test_sabotage_exempting_checking_code_is_caught() -> None:
    assert any("export scan" in p for p in code_key_problems(g3.KEY_EXEMPT | {"scan_export"}))


# ------------------------------------------------------------------------------------------- G3 end to end

def run_g3(case: Path, monkeypatch: pytest.MonkeyPatch, spy: list[str]) -> tuple[int, Report]:
    def no_preflight(*a: object, **k: object) -> None:
        return None

    keep_g3(g3, monkeypatch)
    monkeypatch.setattr(g3, "run_preflight", no_preflight)
    monkeypatch.setattr(sys, "argv", ["g3_replay.py", "--target", str(case / "target.toml")])
    g3._OLEAN_SETS.clear()  # pyright: ignore[reportPrivateUsage]
    orig = g3._timed  # pyright: ignore[reportPrivateUsage]

    def timed(cmd: list[str], cwd: Path, cap: str | None = None) -> object:
        spy.append(" ".join(cmd))
        return orig(cmd, cwd, cap)

    monkeypatch.setattr(g3, "_timed", timed)
    orig_export = g3.export_modules

    def export(*a: object, **k: object) -> None:
        spy.append("export")
        orig_export(*a, **k)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(g3, "export_modules", export)
    reports: list[Report] = []
    orig_finish = Report.finish

    def keep(self: Report) -> int:
        reports.append(self)
        return orig_finish(self)

    monkeypatch.setattr(Report, "finish", keep)
    return g3.gate(), reports[-1]


def assert_release_reused(spy: list[str], rep: Report) -> None:
    assert spy == [], spy                                    # nothing exported, nothing sent to a kernel
    assert g3.RELEASE_NOTE in rep.notes, rep.notes
    assert any("REUSED BY KEY" in n for n in rep.notes), rep.notes


def assert_release_checked_everything(spy: list[str], rep: Report) -> None:
    assert "export" in spy and any("--from-export" in s for s in spy), spy
    assert g3.RELEASE_COLD_NOTE in rep.notes, rep.notes
    assert any(n.startswith("release: ledger entries used as evidence: 0 declarations, 0 unit(s), 0 path B")
               for n in rep.notes), rep.notes
    assert not any("REUSED BY KEY" in n for n in rep.notes)


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
def test_g3_release_reuses_the_verified_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.key))
    monkeypatch.setenv(dl.OFF_ENV, "on")
    monkeypatch.setenv("CUSTODES_COLD", "")                  # restored after the test: a release run sets it to 1
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    case = tmp_path / "case"
    shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)
    tgt = case / "target.toml"
    with open(tgt, "a", encoding="utf-8") as fh:
        fh.write(f'signers_root = "{w.root}"\n')
    spy: list[str] = []
    code, rep = run_g3(case, monkeypatch, spy)               # (a) cold, not a release: fills the ledger
    assert code == 0, rep.findings
    assert w.open().head.counter == 1
    plain = tgt.read_text(encoding="utf-8")
    tgt.write_text(plain + "release = true\n", encoding="utf-8")   # [replay] test hook: a release run
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)               # (b) release on the populated ledger: reused
    assert code == 0, rep.findings
    assert_release_reused(spy, rep)
    monkeypatch.setenv(g3.RELEASE_COLD_ENV, "1")             # (c) cold by request: everything to the kernels
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    assert_release_checked_everything(spy, rep)
    monkeypatch.delenv(g3.RELEASE_COLD_ENV)

    # (d) sabotage: the old option (c) (nothing in the ledger counts in a release) redoes the work, which the guard catches
    ask = decide.ask

    def nothing_counts(question: str, facts: Sequence[str], release: bool = False, cold: bool = False) -> decide.Answer:
        return ask(question, facts, release, release or cold)

    monkeypatch.setattr(decide, "ask", nothing_counts)
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    with pytest.raises(AssertionError):
        assert_release_reused(spy, rep)


# ---------------------------------------------------- F4: path B revocation under whole-unit reuse (Phase 0 item 0.1)

def pathb_rechecked(case: Path, w: World, monkeypatch: pytest.MonkeyPatch) -> tuple[list[list[str]], Report, str]:
    """Fill the ledger, revoke one path B key while the unit record stays alive, run G3 again. Returns the module
    lists sent to path B on the second run, its report and the revoked module."""
    spy: list[str] = []
    code, rep = run_g3(case, monkeypatch, spy)               # (a) cold: unit record, node keys, path B keys
    assert code == 0, rep.findings
    lg = w.open()
    assert lg.units and lg.pathb, (lg.units, lg.pathb)
    bkey = next(iter(lg.pathb))
    mod = lg.pathb[bkey][1]                                  # the module the path B record names
    dl.append(w.store, w.root, w.root, [{"op": "revoke", "key": bkey, "reason": "F4 test"}], w.key)
    lg = w.open()
    ukey = next(iter(lg.units))
    look = dl.look_at_unit(lg, w.store, ukey)
    assert look is not None and look.whole                   # the unit record is still alive
    assert not dl.pathb_counts(lg, bkey, mod)
    calls: list[list[str]] = []
    orig = g3.check_olean

    def check(label: str, host: Path, modules: list[str], *a: object) -> str:
        calls.append(list(modules))
        return orig(label, host, modules, *a)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(g3, "check_olean", check)
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)               # (b) the unit record holds, one path B key is dead
    assert code == 0, rep.findings
    return calls, rep, mod


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
def test_revoked_pathb_key_is_checked_again_under_whole_unit_reuse(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """F4 (audit): the whole-unit reuse branch returned before the per-module path B question, so a revoked path B
    key was counted reused. Revoking it must send its module to path B again, though every node key is alive."""
    w = World(tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.key))
    monkeypatch.setenv(dl.OFF_ENV, "on")
    monkeypatch.delenv(g3.RELEASE_COLD_ENV, raising=False)
    case = tmp_path / "case"
    shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)
    with open(case / "target.toml", "a", encoding="utf-8") as fh:
        fh.write(f'signers_root = "{w.root}"\n')
    calls, rep, mod = pathb_rechecked(case, w, monkeypatch)
    assert any(mod in c for c in calls), (calls, rep.notes)          # the revoked module is checked again
    assert not any("path B: all" in n and "reused by key" in n for n in rep.notes), rep.notes
