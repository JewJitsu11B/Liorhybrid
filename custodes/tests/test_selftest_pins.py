"""The advanced self-test's tool-pin claims and its script/code planted faults.

nanoda: G3 pins nanoda_bin by sha256 (gates/replay/binaries.toml), so the claim holds exactly when the
installed binary's hash equals the pin and the paper does not call it unpinned. lean4export: G3 runs no
leanexport binary and checks only the export format version, so the paper must carry the 'not
gate-enforced' note unless the pin file lists it (it does since v0.1.8.1 step 8: the preflight pins it). Script/code faults: a fault is caught only for its stated reason (`expect`), and a
no-op fault is never counted as caught.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # tools.* as a namespace package, as tests/test_beartype_claw.py does

from tools import selftest_advanced as sa  # noqa: E402

TC = "leanprover/lean4:v4.35.0"
TEX = (REPO / "docs" / "explainer" / "gluing_obstructions.tex").read_text(encoding="utf-8")
GAMES_FIND = ("        return all(self.u[self.dev(p, i, a)][i] <= self.u[p][i] for i in range(self.n) "
              "for a in range(self.s[i]))")


def _pins(tmp: Path, body: bytes, key: str = "nanoda_bin") -> tuple[Path, Path]:
    binary = tmp / "nanoda_bin"
    binary.write_bytes(body)
    pins = tmp / "binaries.toml"
    pins.write_text(f'["{TC}"]\n{key} = "{hashlib.sha256(b"pinned bytes").hexdigest()}"\n')
    return binary, pins


def test_nanoda_held_when_hash_equals_pin(tmp_path: Path) -> None:
    binary, pins = _pins(tmp_path, b"pinned bytes")
    c = sa.binary_pin_claim("nanoda", "0.4.19", "nanoda 0.4.19 (pinned by binary hash in G3)", binary,
                            "nanoda_bin", pins, TC)
    assert c["ok"] is True and str(c["got"]).endswith("= pin")


def test_nanoda_fails_on_hash_mismatch(tmp_path: Path) -> None:
    binary, pins = _pins(tmp_path, b"other bytes")
    c = sa.binary_pin_claim("nanoda", "0.4.19", "", binary, "nanoda_bin", pins, TC)
    assert c["ok"] is False and "the pin is" in c["why"]


def test_nanoda_fails_without_a_pin(tmp_path: Path) -> None:
    binary, pins = _pins(tmp_path, b"pinned bytes", key="lean")
    c = sa.binary_pin_claim("nanoda", "0.4.19", "", binary, "nanoda_bin", pins, TC)
    assert c["ok"] is False and "no nanoda_bin pin" in c["why"]
    c = sa.binary_pin_claim("nanoda", "0.4.19", "", binary, "nanoda_bin", pins, "leanprover/lean4:v0.0.0")
    assert c["ok"] is False


def test_nanoda_fails_when_the_paper_calls_it_unpinned(tmp_path: Path) -> None:
    binary, pins = _pins(tmp_path, b"pinned bytes")
    c = sa.binary_pin_claim("nanoda", "0.4.19", "nanoda 0.4.19 (tested version, not gate-enforced)", binary,
                            "nanoda_bin", pins, TC)
    assert c["ok"] is False and "calls it not gate-enforced" in c["why"]


def test_nanoda_pin_on_this_machine() -> None:
    """The real pin file and, when the toolchain is installed, the real binary."""
    tc = (REPO / "lean" / "lean-toolchain").read_text().strip()
    binary = Path.home() / ".elan" / "toolchains" / tc.replace("/", "--").replace(":", "---") / "bin" / "nanoda_bin"
    if not binary.is_file():
        pytest.skip(f"nanoda_bin not installed at {binary}")
    c = sa.binary_pin_claim("nanoda", "0.4.19", sa.paper_entry(TEX, "nanoda"), binary, "nanoda_bin",
                            REPO / sa.PIN_FILE, tc)
    assert c["ok"] is True, c


def test_lean4export_needs_the_note_unless_pinned() -> None:
    g3 = (REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8")
    assert sa.G3_FORMAT_CHECK in g3, "G3's export format check moved: update the claim"
    with_note = sa.lean4export_claim("lean4export 3.1.0 (tested version, not gate-enforced)", {}, g3)
    assert with_note["ok"] is True and with_note["got"] == "G3 enforces: export format 3.x only"
    without = sa.lean4export_claim("lean4export 3.1.0 and leanchecker (export and re-check)", {}, g3)
    assert without["ok"] is False and "not gate-enforced" in without["why"]
    pinned = sa.lean4export_claim("lean4export 3.1.0", {TC: {"leanexport": "ab"}}, g3)
    assert pinned["ok"] is True


def test_paper_entries_as_now_written() -> None:
    lx, nd = sa.paper_entry(TEX, "lean4export"), sa.paper_entry(TEX, "nanoda")
    # since v0.1.8.1 step 8 the paper states the preflight pin; the claim holds by the pin, not by a note
    assert sa.UNPINNED_NOTE not in lx and "3.1.0" in lx and "pinned by binary hash in the preflight" in lx
    assert sa.UNPINNED_NOTE not in nd and "pinned by binary hash" in nd
    assert all(c["ok"] for c in sa.gate_findings(REPO, TEX))


def _games_mutant(replace: str, expect: str | None) -> sa.Table:
    m: sa.Table = {"id": "t", "layer": "code", "file": "python/check_games.py", "find": GAMES_FIND,
                   "replace": replace, "run": "check_games"}
    if expect is not None:
        m["expect"] = expect
    return m


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the self-test needs tomllib")
def test_games_fault_caught_for_its_reason_and_noop_not_caught() -> None:
    real = GAMES_FIND.replace("range(self.s[i]))", "range(self.s[i] - 1))")
    reason = "matching_pennies_no_pure: every profile has a profitable deviation"
    caught = sa.b_script(REPO, _games_mutant(real, reason), {})
    assert caught["caught"] is True, caught
    noop = sa.b_script(REPO, _games_mutant(GAMES_FIND, reason), {})
    assert noop["caught"] is False and "still passed" in noop["why"], noop
    wrong = sa.b_script(REPO, _games_mutant(real, "no such reason"), {})
    assert wrong["caught"] is False and "not for the stated reason" in wrong["why"], wrong
