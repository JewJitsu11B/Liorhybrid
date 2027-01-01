"""Operation Library Builder (python/custodes_cert/certbatch.py): work order, state, refusal without a key.

The checks themselves are G3's (tests/test_declcert.py, tests/test_g3_*); these tests pin the driver around
them: dependency order, aggregator files skipped, unsigned work redone once a key exists, state reset when a
package revision changes, a run refused without a signing key, and the first failing batch stopping the run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import pytest

from custodes_cert import api, certbatch as cb
from tests.test_declseed import mutate


def _tree(tmp: Path) -> Path:
    lean = tmp / "lean"
    (lean / "Custodes").mkdir(parents=True)
    (lean / "Custodes.lean").write_text("import Custodes.A\n")
    (lean / "Custodes" / "A.lean").write_text("import Mathlib.Top\nimport Custodes.B\n\ntheorem x : True := trivial\n")
    pk = lean / ".lake" / "packages" / "mathlib"
    (pk / "Mathlib").mkdir(parents=True)
    (pk / "Mathlib.lean").write_text("import Mathlib.Top\n")          # aggregator: skipped
    (pk / "Mathlib" / "Top.lean").write_text("/-\nCopyright (c) 2026.\n-/\nmodule\n\nimport Mathlib.Mid\npublic import Init.Core\n\ndef t := 1\nimport Mathlib.Other\n")
    (pk / "Mathlib" / "Mid.lean").write_text("import Mathlib.Low\n-- import Mathlib.Other\ndef m := 1\n")
    (pk / "Mathlib" / "Low.lean").write_text("def l := 1\n")
    (pk / "Mathlib" / "Other.lean").write_text("def o := 1\n")
    (pk / "Mathlib" / "Unbuilt.lean").write_text("def u := 1\n")            # no .olean: skipped
    for m in ("Top", "Mid", "Low", "Other"):
        o = pk / ".lake" / "build" / "lib" / "lean" / "Mathlib" / f"{m}.olean"
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes(b"")
    (lean / "lake-manifest.json").write_text(json.dumps({"packages": [{"name": "mathlib", "rev": "aaa"}]}))
    (lean / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n")
    return lean


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    lean = _tree(tmp_path)
    monkeypatch.setattr(cb, "DEFAULT_CAPS", {})          # cmd_run fills it, and set_caps changes _FakeG3:
    for n in cb.CAP_NAMES:                               # both restored per test
        monkeypatch.setattr(_FakeG3, n, {"KERNEL_CAP": "12G", "OLEAN_CAP_SHARE": "10G"}.get(n, "24G"))
    monkeypatch.setattr(cb, "lean_dir", lambda: lean)
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp_path / "store"))
    monkeypatch.setattr(api, "root", lambda: tmp_path / "checkout")
    return lean


def test_imports_header_only_and_modifiers(env: Path) -> None:
    src = env / ".lake" / "packages" / "mathlib" / "Mathlib"
    assert cb.imports_of(src / "Top.lean") == ["Mathlib.Mid", "Init.Core"]
    assert cb.imports_of(src / "Mid.lean") == ["Mathlib.Low"]      # a commented import is not an import


def test_work_order_dependencies_first_then_rest_no_aggregator(env: Path) -> None:
    order = cb.work_order(env)
    assert order == ["Mathlib.Low", "Mathlib.Mid", "Mathlib.Top", "Mathlib.Other"]
    assert "Mathlib" not in order and "Mathlib.Unbuilt" not in order
    assert not any(m.startswith("Init") for m in order)


def test_unsigned_done_is_redone_once_a_key_exists(env: Path) -> None:
    st = cb.load_state(env)
    st["modules"] = {"Mathlib.Low": {"signed": False}, "Mathlib.Mid": {"signed": True}}
    order = cb.work_order(env)
    assert cb.pending(order, st, signed_now=False) == ["Mathlib.Top", "Mathlib.Other"]
    assert cb.pending(order, st, signed_now=True) == ["Mathlib.Low", "Mathlib.Top", "Mathlib.Other"]


def test_state_resets_when_a_package_revision_changes(env: Path) -> None:
    st = cb.load_state(env)
    st["modules"] = {"Mathlib.Low": {"signed": True}}
    cb.save_state(st)
    assert cb.load_state(env)["modules"] == {"Mathlib.Low": {"signed": True}}
    (env / "lake-manifest.json").write_text(json.dumps({"packages": [{"name": "mathlib", "rev": "bbb"}]}))
    assert cb.load_state(env)["modules"] == {}


def _args(**kw: object) -> argparse.Namespace:
    d: dict[str, object] = {"batch": 1, "jobs": 1, "max_batches": 10, "max_minutes": 5.0, "allow_unsigned": False,
                            "cap": 0, "library": False}
    d.update(kw)
    return argparse.Namespace(**d)


def test_run_refused_without_signing_key(env: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cb, "signing_available", lambda: False)
    called: list[list[str]] = []

    def fake(mods: list[str], run_id: str, known: object = None) -> dict[str, object]:
        called.append(mods)
        return {}
    monkeypatch.setattr(cb, "certify_batch", fake)
    assert cb.cmd_run(_args()) == 2
    assert "refused: no signing key" in capsys.readouterr().out and not called


def test_first_failure_stops_and_records_only_passes(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "signing_available", lambda: True)

    monkeypatch.setattr(cb, "_g3", lambda: _FakeG3)
    seen: list[list[str]] = []

    def fake(mods: list[str], run_id: str, known: object = None) -> dict[str, object]:
        seen.append(mods)
        ok = mods != ["Mathlib.Mid"]
        return {"verdict": "PASS" if ok else "FAIL", "bundle": "b" if ok else None, "signed": ok,
                "date": "d", "findings": [] if ok else ["nanoda rejects"], "declarations": 1, "seconds": 0.1}
    monkeypatch.setattr(cb, "certify_batch", fake)
    assert cb.cmd_run(_args()) == 1
    assert seen == [["Mathlib.Low"], ["Mathlib.Mid"]]               # nothing after the failure
    done = cb.load_state(env)["modules"]
    assert isinstance(done, dict) and sorted(cast(dict[str, object], done)) == ["Mathlib.Low"]
    log = [json.loads(x) for x in (cb.work_dir() / "log.jsonl").read_text().splitlines()]
    assert [x["verdict"] for x in log] == ["PASS", "FAIL"]


class _FakeG3:
    """Stands in for gates/g3_replay.py in cmd_run tests: pins hold, caps are plain attributes."""
    PINS = Path("pins")
    KERNEL_CAP = "12G"
    EXPORT_CAP = "24G"
    DIGEST_CAP = "24G"
    OLEAN_CAP_DEFAULT = "24G"
    OLEAN_CAP_SHARE = "10G"

    class Report:
        def __init__(self, gate: str) -> None:
            self.findings: list[str] = []

    @staticmethod
    def check_pins(host: Path, pins: Path, rep: object) -> bool:
        return True

    @staticmethod
    def digest_binary(host: Path, d: Path) -> Path:
        return d

    @staticmethod
    def export_binary(host: Path, d: Path) -> Path:
        return d


def order_of_the_exporter(env: Path, mp: pytest.MonkeyPatch) -> list[str]:
    """What cmd_run does first: compile the exporter into the lasting folder, or start a batch."""
    seen: list[str] = []

    class G3(_FakeG3):
        @staticmethod
        def export_binary(host: Path, d: Path) -> Path:
            seen.append("exporter in the lasting folder" if d == cb.digest_bin_dir() else f"exporter in {d}")
            return d

    def fake(mods: list[str], run_id: str, known: object = None) -> dict[str, object]:
        seen.append("batch")
        return {"verdict": "PASS", "bundle": "b", "signed": True, "date": "d", "findings": []}
    mp.setattr(cb, "signing_available", lambda: True)
    mp.setattr(cb, "_g3", lambda: G3)
    mp.setattr(cb, "certify_batch", fake)
    assert cb.cmd_run(_args(max_batches=1)) == 0
    return seen


def test_the_exporter_is_compiled_before_the_batches_share_it(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compiled by the first batch, it would lie in that batch's folder and vanish under the others."""
    assert order_of_the_exporter(env, monkeypatch) == ["exporter in the lasting folder", "batch"]


def test_sabotage_the_exporter_left_to_the_first_batch(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, cb, "cmd_run", "g3.export_binary(lean, digest_bin_dir())", "pass")
    assert order_of_the_exporter(env, monkeypatch) == ["batch"]


@pytest.mark.parametrize(("cap", "share"), [(6, "6G"), (9, "9G"), (24, "10G"), (None, "10G")])
def test_a_share_never_gets_more_than_its_retry(cap: int | None, share: str, env: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "DEFAULT_CAPS", {n: getattr(_FakeG3, n) for n in cb.CAP_NAMES})
    cb.set_caps(_FakeG3, cap)
    assert _FakeG3.OLEAN_CAP_SHARE == share
    assert int(share[:-1]) <= int(_FakeG3.OLEAN_CAP_DEFAULT[:-1])


def test_measured_cap_twice_the_peak_floor_and_ceiling() -> None:
    assert cb.measured_cap([], 24) == cb.CAP_FIRST_G
    lines: list[dict[str, object]] = [{"verdict": "PASS", "max_child_rss_gb": 2.8},
                                      {"verdict": "FAIL", "max_child_rss_gb": 30.0}]   # failures do not count
    assert cb.measured_cap(lines, 24) == cb.CAP_FLOOR_G
    assert cb.measured_cap(lines + [{"verdict": "PASS", "max_child_rss_gb": 5.1}], 24) == 11
    assert cb.measured_cap([{"verdict": "PASS", "max_child_rss_gb": 15.6}], 24) == 24


def test_killed_at_lowered_cap_is_rerun_at_full_caps(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch whose process was killed at a lowered cap is not a FAIL: it is rerun at the gate's own caps,
    and only that verdict is recorded."""
    monkeypatch.setattr(cb, "signing_available", lambda: True)
    g3 = _FakeG3
    monkeypatch.setattr(cb, "_g3", lambda: g3)
    calls: list[tuple[str, str]] = []

    def fake(mods: list[str], run_id: str, known: object = None) -> dict[str, object]:
        calls.append((mods[0], g3.EXPORT_CAP))
        if g3.EXPORT_CAP != "24G":
            return {"verdict": "FAIL", "findings": [f"nanoda {cb.KILL_MARK} 9 on the export"], "bundle": None}
        return {"verdict": "PASS", "bundle": "b", "signed": True, "date": "d", "findings": []}
    monkeypatch.setattr(cb, "certify_batch", fake)
    assert cb.cmd_run(_args(max_batches=1)) == 0
    assert calls == [("Mathlib.Low", "8G"), ("Mathlib.Low", "24G")]
    done = cb.load_state(env)["modules"]
    assert isinstance(done, dict) and sorted(cast(dict[str, object], done)) == ["Mathlib.Low"]


def test_known_keeps_every_key_a_declaration_was_certified_under(tmp_path: Path) -> None:
    """Two holding bundles that grouped a mutual set differently give one declaration two keys; both count."""
    def bundle(name: str, key: str) -> Path:
        p = tmp_path / f"{name}.jsonl"
        row = {"name": ["X", "aux"], "kind": "opaque", "type_hash": "t", "value_hash": "v", "deps": [], "key": key}
        p.write_text(json.dumps({"schema": "custodes.declcert/1"}) + "\n" + json.dumps(row) + "\n")
        return p
    kn = cb.Known()
    kn.add_bundle(bundle("a", "k1"))
    kn.add_bundle(bundle("b", "k2"))
    assert kn.keys[("X", "aux")] == {"k1", "k2"}
    assert kn.digests[("X", "aux")] == ("opaque", "t", "v")
