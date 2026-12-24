"""Estimates and timeouts follow A3 (v0.1.8.2, optimization F7): a step's timeout_s is at least twice its est_s,
and a timeout derived from a ledger maximum is exactly A3 of it (twice the maximum, rounded up to a minute, at
least 300 s). On 18 Dec 2026 pytest_scripts hit its 960 s timeout, and on 19 Dec it ran at 78 percent of its
1,020 s: estimates that lag the measured times leave timeouts too close to them."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner  # noqa: E402

LEDGER = re.compile(r"^timeout_s = (\d+)\s+# A3: ledger max ([\d.]+) s", re.M)


def a3(x: float) -> int:
    return max(300, math.ceil(2 * x / 60) * 60)


def problems(root: Path) -> list[str]:
    reg = runner.load_registry(root)
    out = [f"{s.id}: timeout_s {s.timeout_s} < 2 x est_s {s.est_s}" for s in reg.steps
           if s.timeout_s is not None and s.timeout_s < 2 * s.est_s]
    text = (root / "steps.toml").read_text(encoding="utf-8")
    out += [f"timeout_s {t} is not A3 of ledger max {x} ({a3(float(x))})" for t, x in LEDGER.findall(text)
            if int(t) != a3(float(x))]
    return out


def test_shipped_estimates_and_timeouts_follow_a3() -> None:
    assert problems(REPO) == []


def test_the_limits_of_the_two_long_steps_are_read() -> None:
    """A comment in other words than LEDGER reads takes its limit out of the check without a word (24 Dec 2026)."""
    text = (REPO / "steps.toml").read_text(encoding="utf-8")
    for step in ("selftest", "pytest_lean"):
        block = re.search(rf'^id = "{step}"\n(?:(?!\[\[).*\n)*', text, re.M)
        assert block is not None and LEDGER.search(block.group(0)), step


def test_sabotage_a_timeout_too_close_to_its_estimate(tmp_path: Path) -> None:
    root = tmp_path / "co"
    root.mkdir()
    text = (REPO / "steps.toml").read_text(encoding="utf-8")
    old = re.search(r'^id = "g6"\n(?:.*\n)*?est_s = .*$', text, re.M)
    assert old is not None
    bad = text.replace(old.group(0), re.sub(r"^est_s = .*$", "est_s = 800", old.group(0), flags=re.M), 1)
    (root / "steps.toml").write_text(bad, encoding="utf-8")
    assert any(p.startswith("g6: timeout_s") for p in problems(root))
    # a second sabotage: a ledger comment that A3 does not give
    (root / "steps.toml").write_text(re.sub(r"(# A3: ledger max )34\.6 s", r"\g<1>340.6 s", text, count=1),
                                     encoding="utf-8")
    assert any("not A3" in p for p in problems(root))
