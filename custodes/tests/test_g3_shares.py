"""Path B in several processes: the division of a unit, and the one verdict made of theirs. leanchecker is a fake; the
test of a whole check_olean asks the Lean program custodes-decide and is listed in ci_needs.toml.

CAN FAIL: every draw plants one fault in one process, and the test then demands a finding."""
# FAULTS-PLAN: 200
from __future__ import annotations

import random
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from gates import g3_replay as g3  # noqa: E402
from gates.common import Report  # noqa: E402

KINDS = ("rejects", "killed twice", "leaves a module out", "killed once")


def some_modules(rng: random.Random) -> list[str]:
    tops = [f"T.M{i}" for i in range(rng.randint(4, 40))]
    return tops + [f"{t}.C{j}" for t in tops for j in range(rng.choice([0, 0, 1, 3]))]


def test_every_target_is_in_exactly_one_share(tmp_path: Path) -> None:
    rng = random.Random(7432)
    for i in range(200):
        mods = some_modules(rng)
        targets = g3.top_prefixes(mods)
        shares = g3.olean_shares(targets, mods, str(tmp_path))
        assert sorted(t for s in shares for t in s) == targets, i
        assert 1 <= len(shares) <= g3.OLEAN_SHARES and all(shares)


def test_heavy_files_are_kept_apart(tmp_path: Path) -> None:
    mods = [f"T.M{i}" for i in range(12)]
    (tmp_path / "T").mkdir()
    for i, m in enumerate(mods):
        (tmp_path / "T" / (m.split(".")[1] + ".olean")).write_bytes(b"x" * (1000 if i < 4 else 1))
    shares = g3.olean_shares(mods, mods, f"/nowhere:{tmp_path}")
    assert sorted(sum(m in mods[:4] for m in s) for s in shares) == [1, 1, 1, 1]


def run(monkeypatch: pytest.MonkeyPatch, tmp: Path, mods: list[str], fault: str, at: str) -> tuple[Report, list[bool]]:
    lock, calls = threading.Lock(), list[bool]()

    def fake(host: Path, targets: list[str], lp: str, fresh: bool, cwd: Path, share: bool = False) -> tuple[int, str, float]:
        del host, lp, fresh, cwd
        with lock:
            calls.append(share)
        mine = [m for m in mods if any(m == t or m.startswith(t + ".") for t in targets)]
        code = 0
        if at in mine:
            code = {"rejects": 1, "killed twice": -9, "killed once": -9 if share else 0}.get(fault, 0)
            if fault == "leaves a module out":
                mine.remove(at)
        return code, "".join(f"replaying {m}\n" for m in mine) + (f"leanchecker found a problem in {at}" if code > 0 else ""), 0.0

    def no_path(host: Path, extra: Path | None) -> str:
        del host, extra
        return ""
    monkeypatch.setattr(g3, "leanchecker_olean", fake)
    monkeypatch.setattr(g3, "lean_path", no_path)
    rep = Report("G3")
    g3.check_olean("u", tmp, mods, None, False, rep, tmp)
    return rep, calls


def test_a_fault_in_one_process_is_a_finding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rng, seen = random.Random(150), dict.fromkeys(KINDS, 0)
    for i in range(200):
        mods, fault = some_modules(rng), rng.choice(KINDS)
        at = rng.choice(mods)
        clean, calls = run(monkeypatch, tmp_path, mods, "", "")
        assert not clean.findings and len(calls) > 1 and all(calls), i
        rep, calls = run(monkeypatch, tmp_path, mods, fault, at)
        seen[fault] += 1
        if fault == "killed once":                   # the second try under the larger cap gives the verdict
            assert not rep.findings and calls.count(False) == 1, (i, fault, at)
            continue
        assert len(rep.findings) == 1, (i, fault, at)
        said = {"rejects": f"found a problem in {at}", "killed twice": "not a kernel verdict", "leaves a module out": at}
        assert said[fault] in rep.findings[0], (i, fault, at)
    assert min(seen.values()) >= 20
