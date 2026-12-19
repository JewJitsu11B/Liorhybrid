"""The key-compatibility screen (tools/key_screen.py) and the claim that the compat layer re-keys nothing.

The screen compares the reuse keys of a fixed fixture with tests/golden_reuse_keys.json. It detects a change in
key generation for those inputs; it does not establish dependency coverage (tests/test_key_soundness.py does)."""
from __future__ import annotations
# pyright: reportPrivateUsage=false

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import g3_replay as g3  # noqa: E402
from gates.common import CUSTODES, GATES  # noqa: E402
from tools import key_screen as ks  # noqa: E402
from custodes_cert import keycompat  # noqa: E402

GOLDEN = REPO / ks.GOLDEN_REL


def golden() -> dict[str, object]:
    d = ks.load(GOLDEN)
    assert d is not None, f"{GOLDEN} missing"
    return d


def base_golden() -> dict[str, object] | None:
    """The golden file at the merge base with origin/main (CI), else at HEAD."""
    for rev in ("origin/main", "HEAD"):
        r = subprocess.run(["git", "-C", str(REPO), "merge-base", "HEAD", rev], capture_output=True, text=True)
        if r.returncode == 0:
            return ks.load_at(r.stdout.strip())
    return None


def test_screen_passes_on_this_tree() -> None:
    assert ks.screen(ks.compute(), golden(), base_golden()) == []


def test_sabotage_one_keyed_line_trips_the_screen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Change one keyed line of a keyed file (a copy, read through GATES): the screen must report the key change."""
    root = tmp_path / "cust"
    for p in keycompat.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE):
        dst = root / p.relative_to(CUSTODES)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(p.read_bytes())
    f = root / "gates" / "g3_replay.py"
    s = f.read_text(encoding="utf-8")
    assert s.count("UNIT_JOBS = 3") == 1
    f.write_text(s.replace("UNIT_JOBS = 3", "UNIT_JOBS = 4"), encoding="utf-8")
    monkeypatch.setattr(g3, "GATES", root / "gates")
    monkeypatch.setattr(g3, "CUSTODES", root)
    found = ks.screen(ks.compute(), golden(), None)
    assert found and "g3.unit.library" in found[0]


def keys_of(g: dict[str, object]) -> dict[str, str]:
    return dict(cast(dict[str, str], g["keys"]))


def changes_of(g: dict[str, object]) -> list[dict[str, object]]:
    return [dict(c) for c in cast(list[dict[str, object]], g["changes"])]


def test_key_change_with_entry_passes_and_without_fails() -> None:
    g = golden()
    keys = keys_of(g)
    keys["g3.unit.library"] = "0" * 64
    edited: dict[str, object] = {**g, "keys": keys}
    assert any("without an entry" in x for x in ks.screen(keys, edited, g))
    entry: dict[str, object] = {"kind": "key_break", "reason": "test: a deliberate change of the unit key",
                                "previous": changes_of(g)[-1]["keys_sha"], "keys_sha": ks.keys_sha(keys)}

    def with_last(last: dict[str, object]) -> dict[str, object]:
        return {**g, "keys": keys, "changes": changes_of(g) + [last]}

    assert ks.screen(keys, with_last(entry), g) == []
    found = ks.screen(keys, with_last({**entry, "kind": "compat", "rule": "made-up-rule"}), g)
    assert any("not one keycompat.RULES" in x for x in found)
    assert any("without a reason" in x for x in ks.screen(keys, with_last({**entry, "reason": ""}), g))


def test_history_is_append_only() -> None:
    g = golden()
    ch = changes_of(g)
    ch[0]["reason"] = "rewritten history entry"
    rewritten: dict[str, object] = {**g, "changes": ch}
    assert any("append-only" in x for x in ks.screen(ks.compute(), rewritten, g))
    dropped: dict[str, object] = {**g, "changes": changes_of(g)[1:]}
    assert ks.screen(ks.compute(), dropped, g) != []


def test_compat_layer_and_screen_are_outside_every_key() -> None:
    """keycompat, reuseforecast and the screen are no key input: not a keyed file, and the only keyed file they
    touch (g3_replay.py) wires them in from gate(), which is KEY_EXEMPT."""
    keyed = {p.name for p in keycompat.keyed_code_paths(GATES, CUSTODES, g3.LEDGER_CODE)}
    assert not keyed & {"keycompat.py", "reuseforecast.py", "key_screen.py", "reuse_forecast.py"}
    tree = ast.parse((REPO / "gates" / "g3_replay.py").read_text(encoding="utf-8"))
    users = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and "keycompat" in ast.unparse(n)}
    assert users == {"gate"} and users <= g3.KEY_EXEMPT
    top = [ast.unparse(n) for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert not any("keycompat" in t for t in top)


def test_golden_note_does_not_claim_stability() -> None:
    text = json.dumps(golden()).lower()
    assert "do not establish dependency coverage" in text and "stability" not in text
