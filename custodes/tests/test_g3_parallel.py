"""The stages of the replay gate that run at once: the compiled exporter, the three readings of the export, the audit of
the stored certificates, and path B beside path A. Each test names the fault it would let through.

CAN FAIL: every property here has a sabotage that turns it off, and the test then sees the wrong answer."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "python")]

from custodes_cert import declseed  # noqa: E402
from gates import g3_replay as g3  # noqa: E402
from gates.common import GateError, Report  # noqa: E402
from tests.test_declseed import POL, mutate, tampered_store  # noqa: E402

X = "def big : Nat := 12345\ntheorem big_eq : big = 12345 := rfl\ntheorem other : 1 + 1 = 2 := rfl\n"


# ------------------------------------------------------------------------------------------ the compiled exporter

class Fake:
    """A toolchain that compiles nothing: every binary holds the options it was linked with."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp, self.links = tmp, mp, 0
        (tmp / "bin").mkdir()
        (tmp / "lib" / "lean").mkdir(parents=True)
        (tmp / "bin" / "lean").write_bytes(b"lean")
        self.lib = tmp / "lib" / "lean" / "libLeanExport.a"
        self.lib.write_bytes(b"library")
        mp.setattr(g3, "tool", self.tool)
        mp.setattr(g3, "run", self.run)

    def tool(self, host: Path, name: str) -> str:
        return str(self.tmp / "bin" / name)

    def run(self, cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        if Path(cmd[0]).name == "leanc":
            self.links += 1
            (cwd / cmd[-1]).write_text(" ".join(cmd[1:]), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def binary(self) -> str:
        """What a new run takes."""
        self.mp.setattr(g3, "_EXPORT_BIN", dict[str, Path]())
        return g3.export_binary(self.tmp, self.tmp, self.tmp / "kept").read_text(encoding="utf-8")


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake:
    return Fake(tmp_path, monkeypatch)


def test_exporter_is_optimized_and_kept(fake: Fake) -> None:
    assert "-O3 -DNDEBUG" in fake.binary() and "-lLeanExport" in fake.binary()
    assert fake.links == 1


def altered(fake: Fake) -> str:
    fake.binary()
    (kept,) = (fake.tmp / "kept").glob("export-*/ExportModules")
    kept.write_text("altered", encoding="utf-8")
    return fake.binary()


def test_an_altered_exporter_is_not_taken(fake: Fake) -> None:
    assert altered(fake) != "altered"


def test_sabotage_recorded_hash_not_checked(fake: Fake) -> None:
    mutate(fake.mp, g3, "export_binary", "rec.read_text().strip() == _sha256_file(exe)", "True")
    assert altered(fake) == "altered"


@pytest.mark.parametrize("name", ["bin/lean", "lib/lean/libLeanExport.a"])
def test_tag_follows_what_is_compiled_in(name: str, fake: Fake) -> None:
    fake.binary()
    (fake.tmp / name).write_bytes(b"another")
    fake.binary()
    assert fake.links == 2


def test_sabotage_library_not_in_the_tag(fake: Fake) -> None:
    mutate(fake.mp, g3, "export_binary", "_sha256_file(DRIVER), _sha256_file(lib),", "_sha256_file(DRIVER),")
    fake.binary()
    fake.lib.write_bytes(b"another")
    fake.binary()
    assert fake.links == 1                                      # the exporter of the other library, wrongly taken


def test_a_toolchain_without_the_library_is_an_error(fake: Fake) -> None:
    fake.lib.unlink()
    with pytest.raises(GateError, match="no compiled LeanExport"):
        fake.binary()


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """A project with one module: its export by the compiled exporter, its roots and the digests of its .olean files."""
    tmp = tmp_path_factory.mktemp("x")
    host, lib = tmp / "host", tmp / "lib"
    host.mkdir()
    lib.mkdir()
    shutil.copyfile(REPO / "lean" / "lean-toolchain", host / "lean-toolchain")
    (host / "lakefile.toml").write_text('name = "x"\n', encoding="utf-8")
    (host / "X.lean").write_text(X, encoding="utf-8")
    subprocess.run([g3.tool(host, "lean"), "-o", str(lib / "X.olean"), "X.lean"], cwd=host, timeout=300, check=True)
    subprocess.run(["lake", "env", "true"], cwd=host, capture_output=True, timeout=300, check=True)
    out, roots, digests = tmp / "x.ndjson", tmp / "x.roots", tmp / "x.digest"
    g3.export_modules(host, ["X"], lib, out, roots)
    g3.olean_digests(host, ["X"], lib, digests, tmp)
    old = subprocess.run(["lake", "env", "sh", "-c", f'LEAN_PATH="$LEAN_PATH:{lib}" lean --run "{g3.DRIVER}" '
                          f'"{tmp / "old.roots"}" X'], cwd=host, capture_output=True, timeout=600, check=True)
    assert old.stdout == out.read_bytes(), "the compiled exporter writes other bytes than the interpreted one"
    assert (tmp / "old.roots").read_bytes() == roots.read_bytes()
    return out, roots, digests


# ------------------------------------------------------------------------------------------ the three readings

@pytest.mark.lean_kernel
@pytest.mark.parametrize("limit", [0, 1 << 60], ids=["processes", "one by one"])
def test_readings_are_the_functions(limit: int, exported: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g3, "PARALLEL_BYTES", limit)
    r = g3.Reading(exported[0])
    assert (r.pool is not None) == (limit == 0)
    assert r.scan() == g3.scan_export(exported[0])
    assert r.digest() == g3.digest_export(exported[0])
    assert r.facts() == g3.declcert_facts(exported[0])


def checked(export: Path, roots: Path, digests: Path, mp: pytest.MonkeyPatch) -> list[str]:
    mp.setattr(g3, "PARALLEL_BYTES", 0)
    rep = Report("G3")
    names: list[g3.Name] = [tuple(json.loads(s)) for s in roots.read_text(encoding="utf-8").splitlines() if s]
    g3.cross_check("x", export, digests, names, rep, got=g3.Reading(export).digest())
    return rep.findings


def with_another_number(src: Path, dst: Path) -> Path:
    text = src.read_text(encoding="utf-8")
    assert text.count("12345") >= 1
    dst.write_text(text.replace("12345", "12346"), encoding="utf-8")
    return dst


@pytest.mark.lean_kernel
def test_an_altered_export_is_refused(exported: tuple[Path, Path, Path], tmp_path: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    out, roots, digests = exported
    assert checked(out, roots, digests, monkeypatch) == []
    assert checked(with_another_number(out, tmp_path / "bad"), roots, digests, monkeypatch)


@pytest.mark.lean_kernel
def test_sabotage_digests_of_another_export(exported: tuple[Path, Path, Path], tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """If the reading were not of the file under check, the altered export would pass: what `got` must never be."""
    out, roots, digests = exported
    bad, rep = with_another_number(out, tmp_path / "bad"), Report("G3")
    names: list[g3.Name] = [tuple(json.loads(s)) for s in roots.read_text(encoding="utf-8").splitlines() if s]
    g3.cross_check("x", bad, digests, names, rep, got=g3.Reading(out).digest())
    assert rep.findings == []


def test_an_unreadable_export_raises_in_the_caller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g3, "PARALLEL_BYTES", 0)
    (tmp_path / "x").write_text('{"meta": {}}\n{"broken', encoding="utf-8")
    r = g3.Reading(tmp_path / "x")
    for f in (r.scan, r.digest, r.facts):
        with pytest.raises(Exception):  # noqa: B017 (each reading has its own error; none may be silent)
            f()


# ------------------------------------------------------------------------------------------ the audit in processes

def test_audit_in_processes_finds_the_same(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(declseed, "PARALLEL_BYTES", 0)
    bad, forged = tampered_store(tmp_path, monkeypatch)
    assert [k for k, _ in bad] == [forged]


def test_sabotage_answers_of_the_processes_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(declseed, "PARALLEL_BYTES", 0)
    mutate(monkeypatch, declseed, "audit", "(got[s] if isinstance(s, int) else s)", "([] if isinstance(s, int) else s)")
    assert tampered_store(tmp_path, monkeypatch)[0] == []


def policies_sent(tmp_path: Path, mp: pytest.MonkeyPatch) -> list[str]:
    """The policy in every task that the audit hands to its processes."""
    sent: list[str] = []

    class Pool(ThreadPoolExecutor):
        def __init__(self, n: int, mp_context: object = None) -> None:
            super().__init__(n)

        def submit(self, fn: Any, /, *args: Any, **kw: Any) -> Any:
            sent.append(args[0][4])
            return super().submit(fn, *args, **kw)

    mp.setattr(declseed, "PARALLEL_BYTES", 0)
    mp.setattr(declseed, "ProcessPoolExecutor", Pool)
    tampered_store(tmp_path, mp)
    return sent


def test_policy_of_the_audit_is_the_one_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = policies_sent(tmp_path, monkeypatch)
    assert sent and set(sent) == {POL}


def test_sabotage_another_policy_handed_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, declseed, "audit", "want, keys, policy))", 'want, keys, "other"))')
    with pytest.raises(AssertionError, match="does not recompute"):      # the audit refuses the keys of a sound store
        policies_sent(tmp_path, monkeypatch)


# ------------------------------------------------------------------------------------------ the memory budget

def most_in_use(caps: list[str]) -> int:
    """All processes of `caps` ask the budget at once; the largest sum of caps held at any moment."""
    b, lock, now, most = g3._Budget(g3.MEMORY_BUDGET_G), threading.Lock(), [0], [0]  # pyright: ignore[reportPrivateUsage]

    def one(cap: str) -> None:
        g = int(cap.rstrip("G"))
        with b.take(cap):
            with lock:
                now[0] += g
                most[0] = max(most[0], now[0])
            time.sleep(0.02)
            with lock:
                now[0] -= g

    with ThreadPoolExecutor(len(caps)) as pool:
        list(pool.map(one, caps))
    assert now[0] == 0
    return most[0]


def unit_caps() -> list[str]:
    return [g3.EXPORT_CAP, g3.DIGEST_CAP, g3.OLEAN_CAP_DEFAULT, *[g3.OLEAN_CAP_SHARE] * g3.OLEAN_SHARES]


def test_the_stages_of_a_unit_stay_within_the_budget() -> None:
    assert most_in_use(unit_caps() * 2) <= g3.MEMORY_BUDGET_G


def test_sabotage_a_budget_that_admits_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    def enter(self: Any) -> None:
        with self.b.cv:
            self.b.free -= self.g
    monkeypatch.setattr(g3._Held, "__enter__", enter)  # pyright: ignore[reportPrivateUsage]
    assert most_in_use(unit_caps() * 2) > g3.MEMORY_BUDGET_G


def shares_overlap() -> bool:
    """Whether all shares of one unit are inside the budget at the same moment."""
    b, meet = g3._Budget(g3.MEMORY_BUDGET_G), threading.Barrier(g3.OLEAN_SHARES, timeout=3)  # pyright: ignore[reportPrivateUsage]

    def one(_: int) -> bool:
        with b.take(g3.OLEAN_CAP_SHARE):
            try:
                meet.wait()
            except threading.BrokenBarrierError:
                return False
            return True

    with ThreadPoolExecutor(g3.OLEAN_SHARES) as pool:
        return all(pool.map(one, range(g3.OLEAN_SHARES)))


def test_the_shares_of_path_b_run_at_once() -> None:
    assert shares_overlap()


def test_sabotage_shares_too_large_for_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(g3, "OLEAN_CAP_SHARE", "11G")
    assert not shares_overlap()
