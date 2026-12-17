"""Decision 6 as amended (17 December 2026): a release run never replays whole import closures with
`leanchecker --fresh`; imported declarations are certified one at a time, on demand, and until that exists a
release run refuses with the imported cone reported as not certified. `--fresh-closure` is a manual audit,
never passed by the runner, the battery or the self-test.

The step 5 release run that did replay closures (16 to 17 December 2026) took 17,929 s for 12 units, about
4 hours of it in --fresh replays of Mathlib, once per certificate."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import Report  # noqa: E402
from custodes_cert import runner  # noqa: E402


def test_release_alone_never_replays_closures() -> None:
    assert g3.olean_fresh(False, {}) is False
    assert g3.olean_fresh(False, {"olean_mode": "default"}) is False


def test_fresh_only_by_manual_flag_or_fixture_hook() -> None:
    assert g3.olean_fresh(True, {}) is True
    assert g3.olean_fresh(False, {"olean_mode": "fresh"}) is True


def test_release_refuses_an_uncertified_cone() -> None:
    rep = Report("G3")
    g3.release_cone(rep)
    assert len(rep.findings) == 1 and "imported declarations not certified" in rep.findings[0]
    assert rep.finish() == 1


def test_gate_wires_release_to_the_cone_not_to_fresh() -> None:
    """The gate's own source: fresh comes only from olean_fresh(a.fresh_closure, ...), and --release calls
    release_cone. Sabotage (fresh = a.release or ...) fails this test."""
    src = (REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8")
    body = src[src.index("def gate() -> int:"):]
    assert "fresh = olean_fresh(a.fresh_closure, cfg)" in body
    assert "a.release or" not in body
    assert "if a.release:\n        release_cone(rep)" in body


def test_runner_battery_and_selftest_never_pass_fresh_closure() -> None:
    for rel in ("steps.toml", "python/custodes_cert/runner.py", "tools/selftest_advanced.py",
                "gates/gates.toml"):
        p = REPO / rel
        if p.exists():
            assert "--fresh-closure" not in p.read_text(encoding="utf-8"), rel
    for p in (REPO / "tools").glob("*.sh"):
        assert "--fresh-closure" not in p.read_text(encoding="utf-8"), p.name


def test_runner_exit_code_for_reused_is_five() -> None:
    def oc(status: str) -> runner.StepOutcome:
        o = runner.StepOutcome.__new__(runner.StepOutcome)
        object.__setattr__(o, "status", status)
        object.__setattr__(o, "step", "g3")
        return o
    assert runner._exit_code([oc("PASS"), oc("REUSED")]) == 5  # pyright: ignore[reportPrivateUsage]
    assert runner._exit_code([oc("PASS")]) == 0  # pyright: ignore[reportPrivateUsage]
    assert runner._exit_code([oc("SKIP"), oc("REUSED")]) == 3  # pyright: ignore[reportPrivateUsage]
    assert runner._exit_code([oc("FAIL"), oc("REUSED")]) == 1  # pyright: ignore[reportPrivateUsage]
