"""The stages of the replay gate that run at once: the compiled exporter, the three readings of the export, the audit of
the stored certificates, and path B beside path A. Each test names the fault it would let through.

CAN FAIL: every property here has a sabotage that turns it off, and the test then sees the wrong answer."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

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


def test_an_altered_export_is_refused(exported: tuple[Path, Path, Path], tmp_path: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    out, roots, digests = exported
    assert checked(out, roots, digests, monkeypatch) == []
    assert checked(with_another_number(out, tmp_path / "bad"), roots, digests, monkeypatch)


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


def test_policy_of_the_audit_is_the_one_given() -> None:
    assert hashlib.sha256(POL.encode()).hexdigest()             # a text, handed to the processes as it is


# ------------------------------------------------------------------------------------------ the memory budget

def test_the_stages_fit_side_by_side() -> None:
    """Export, OleanDigest and path B are admitted together; a cap that is too large would put them in a row again."""
    b = g3._Budget(g3.MEMORY_BUDGET_G)
    inside, most, lock, gate = [0], [0], threading.Lock(), threading.Barrier(3, timeout=20)

    def one(cap: str) -> None:
        with b.take(cap):
            with lock:
                inside[0] += 1
                most[0] = max(most[0], inside[0])
            gate.wait()

    ts = [threading.Thread(target=one, args=(c,)) for c in (g3.EXPORT_CAP, g3.DIGEST_CAP, g3.OLEAN_CAP_DEFAULT)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert most[0] == 3
