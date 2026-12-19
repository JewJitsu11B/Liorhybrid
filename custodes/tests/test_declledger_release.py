"""A release run fails closed on the declaration ledger (owner, 18 December 2026, option (c); gates/g3_replay.py,
item 8e of the docstring). The ledger is signed with the battery key, which is delegated operational authority; a
release counts an entry only under release-key coverage (`release_covered`), and no release-key checkpoint exists
yet, so a release reuses nothing and sends its whole cone to both kernels. Development, battery and self-test runs
keep reusing.

Fast tests use synthetic ledgers with throwaway keys (no Lean). The end-to-end test runs G3 on a copy of
gates/fixtures/g3/pass_decide, as tests/test_declledger.py does, and is marked lean_kernel."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ELAN_BIN, Report  # noqa: E402
from custodes_cert import declcert, declledger as dl  # noqa: E402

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


def assert_release_reuses_nothing(lg: dl.Ledger, nd: dict[str, set[str]], hits: set[str]) -> None:
    """The guarded property: a release counts no ledger entry, node, unit or path B, as checked."""
    assert g3.release_hits(lg, nd, hits) == set()
    assert not any(g3.release_covered(lg, k) for k in [*nd, "0" * 64])


@needs_ssh
def test_release_reuses_no_entry_of_a_populated_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lg, nd, hits = populated(tmp_path, monkeypatch)
    assert len(hits) == 3                                    # a non-release run reuses all three (the plan as is)
    assert_release_reuses_nothing(lg, nd, hits)


@needs_ssh
def test_sabotage_release_covered_true_fails_the_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage: release_covered returning True (coverage without any release-key checkpoint) must fail the guard."""
    lg, nd, hits = populated(tmp_path, monkeypatch)

    def covered(lg: dl.Ledger, key: str) -> bool:
        return True

    monkeypatch.setattr(g3, "release_covered", covered)
    assert g3.release_hits(lg, nd, hits) == hits
    with pytest.raises(AssertionError):
        assert_release_reuses_nothing(lg, nd, hits)


@needs_ssh
def test_partial_coverage_fails_closed_through_dependencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """For v0.1.10: a covered node over an uncovered dependency is not counted either (safeguard 6)."""
    lg, nd, hits = populated(tmp_path, monkeypatch)
    keys = declcert.compute_keys(closure(), TC, PINS, "p")
    f, g, h = keys[("f",)], keys[("g",)], keys[("h",)]

    def covered(lg: dl.Ledger, key: str) -> bool:
        return key in {g, h}                                  # f, the dependency of g, is not covered

    monkeypatch.setattr(g3, "release_covered", covered)
    assert g3.release_hits(lg, nd, hits) == {h}
    assert f in nd[g]


def test_gate_wires_release_coverage_everywhere_the_ledger_is_evidence() -> None:
    """The four places a ledger entry stands in for kernel work each consult release_covered in a release run: node
    reuse (theorems as axioms), whole-unit reuse, the cached export, and path B. The end-to-end test below checks the
    behavior; this pins the wiring so a refactor cannot drop one silently."""
    src = (REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8")
    ce = src[src.index("def check_export("):src.index("def clash_free_batches(")]
    assert "if lrun.release:\n            # item 8e" in ce and "hits = release_hits(lrun.lg, nd, pl.hits)" in ce
    rp = src[src.index("def replay("):]
    assert "if release:\n        rep.note(RELEASE_NOTE)" in rp and "lrun.release = release" in rp
    assert "if rec is not None and lrun.release and not all(\n                        release_covered(" in rp
    assert "or (lrun.release and not release_covered(lrun.lg, bkeys[m]))]" in rp
    assert g3.RELEASE_NOTE == "release: ledger not used as evidence: no release-key checkpoint (option c)"


# ------------------------------------------------------------------------------------------- G3 end to end

def run_g3(case: Path, monkeypatch: pytest.MonkeyPatch, spy: list[str]) -> tuple[int, Report]:
    def no_preflight(*a: object, **k: object) -> None:
        return None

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


def assert_release_checked_everything(spy: list[str], rep: Report) -> None:
    assert "export" in spy and any("--from-export" in s for s in spy), spy
    assert g3.RELEASE_NOTE in rep.notes, rep.notes
    assert any(n.startswith("release: ledger entries used as evidence: 0 declarations, 0 unit(s), 0 path B")
               for n in rep.notes), rep.notes
    assert not any("REUSED BY KEY" in n for n in rep.notes)


@pytest.mark.lean_kernel
@needs_lean
@needs_ssh
def test_g3_release_sends_the_cone_to_the_kernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(w.key))
    monkeypatch.setenv(dl.OFF_ENV, "on")
    monkeypatch.setenv("CUSTODES_COLD", "")                  # restored after the test: a release run sets it to 1
    case = tmp_path / "case"
    shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)
    tgt = case / "target.toml"
    with open(tgt, "a", encoding="utf-8") as fh:
        fh.write(f'signers_root = "{w.root}"\n')
    spy: list[str] = []
    code, rep = run_g3(case, monkeypatch, spy)               # (a) cold, not a release: fills the ledger
    assert code == 0, rep.findings
    head = w.open().head.counter
    assert head == 1
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)               # (b) unchanged, not a release: still reuses
    assert code == 0, rep.findings
    assert spy == [], spy
    assert any("REUSED BY KEY" in n for n in rep.notes) and g3.RELEASE_NOTE not in rep.notes
    plain = tgt.read_text(encoding="utf-8")
    tgt.write_text(plain + "release = true\n", encoding="utf-8")   # [replay] test hook: a release run
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)               # (c) release on the populated ledger
    assert code == 0, rep.findings
    assert_release_checked_everything(spy, rep)
    assert any(n.startswith("release: ") and "node keys alive in the ledger" in n for n in rep.notes), rep.notes
    assert w.open().head.counter == head                     # every key was alive already: nothing appended

    # (d) sabotage: release_covered returning True lets the release reuse the ledger, which the guard catches
    def covered(lg: dl.Ledger, key: str) -> bool:
        return True

    monkeypatch.setattr(g3, "release_covered", covered)
    spy.clear()
    code, rep = run_g3(case, monkeypatch, spy)
    assert code == 0, rep.findings
    with pytest.raises(AssertionError):
        assert_release_checked_everything(spy, rep)
