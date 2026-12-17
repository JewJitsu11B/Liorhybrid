"""The content-addressed reuse key (python/custodes_cert/reuse.py, v0.1.8 speed item 3).

The property: changing any single verdict-relevant input changes the key. Every input of a G3 unit is changed
in turn (one byte of a file, one config value, one environment variable, one resolved tool path), and the key
must differ from the baseline each time; the key must not depend on the order inputs are listed in, and must
refuse duplicates, missing files, malformed digests and an empty input list."""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import reuse  # noqa: E402

FILES = ("x.ndjson", "x.roots", "x.roots.skipped", "bin/lean", "bin/leanchecker", "bin/nanoda_bin",
         "bin/leanexport", "gates/g3_replay.py", "gates/common.py", "gates/replay/ExportModules.lean",
         "gates/replay/OleanDigest.lean")


class Unit:
    """A G3 unit's inputs in a temporary folder, with knobs for each non-file input."""

    def __init__(self, root: Path) -> None:
        self.root = root
        for f in FILES:
            p = root / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"content of {f}\n".encode())
        self.target: dict[str, object] = {"files": ["X.lean"], "library": False}
        self.steps: dict[str, object] = {"id": "g3", "command": ["{python}", "gates/g3_replay.py"]}
        self.nanoda: dict[str, object] = {"nat_extension": True, "permitted_axioms": ["Quot.sound", "propext"]}
        self.env = {"LEAN_PATH": "/a:/b", "HOME": "/home/x"}
        self.resolved = {"lean": "/tc/bin/lean", "leanchecker": "/tc/bin/leanchecker"}

    def key(self) -> str:
        r = self.root
        return reuse.reuse_key(reuse.g3_unit_inputs(
            export=r / "x.ndjson", roots=r / "x.roots",
            binaries={t: r / "bin" / t for t in ("lean", "leanchecker", "nanoda_bin", "leanexport")},
            code_root=r, code=[r / f for f in FILES if f.startswith("gates/")],
            target_section=self.target, steps_entry=self.steps, nanoda_cfg=self.nanoda,
            env=self.env, resolved=self.resolved))


def flip_last_byte(p: Path) -> None:
    b = bytearray(p.read_bytes())
    b[-2] ^= 1
    p.write_bytes(bytes(b))


@pytest.mark.parametrize("f", FILES)
def test_any_file_byte_changes_the_key(tmp_path: Path, f: str) -> None:
    u = Unit(tmp_path)
    base = u.key()
    flip_last_byte(tmp_path / f)
    assert u.key() != base


MUTATIONS: dict[str, Callable[[Unit], None]] = {
    "target value": lambda u: u.target.__setitem__("library", True),
    "target new key": lambda u: u.target.__setitem__("tamper", {"from": "1", "to": "2"}),
    "steps entry": lambda u: u.steps.__setitem__("command", ["{python}", "gates/g3_replay.py", "--release"]),
    "nanoda config": lambda u: u.nanoda.__setitem__("nat_extension", False),
    "nanoda axioms": lambda u: u.nanoda.__setitem__("permitted_axioms", ["Quot.sound", "propext", "bogus"]),
    "LEAN_PATH": lambda u: u.env.__setitem__("LEAN_PATH", "/a:/b:/c"),
    "LEAN_PATH unset": lambda u: u.env.__delitem__("LEAN_PATH"),
    "LEAN_PATH empty": lambda u: u.env.__setitem__("LEAN_PATH", ""),
    "lean resolves elsewhere": lambda u: u.resolved.__setitem__("lean", "/other/bin/lean"),
    "new resolved tool": lambda u: u.resolved.__setitem__("nanoda_bin", "/tc/bin/nanoda_bin"),
}


@pytest.mark.parametrize("what", sorted(MUTATIONS))
def test_any_config_or_environment_change_changes_the_key(tmp_path: Path, what: str) -> None:
    u = Unit(tmp_path)
    base = u.key()
    MUTATIONS[what](u)
    assert u.key() != base


def test_irrelevant_environment_does_not_change_the_key(tmp_path: Path) -> None:
    u = Unit(tmp_path)
    base = u.key()
    u.env["HOME"] = "/home/y"   # not a verdict-relevant variable
    assert u.key() == base


def test_key_is_full_sha256_and_deterministic(tmp_path: Path) -> None:
    u = Unit(tmp_path)
    k = u.key()
    assert len(k) == 64 and all(c in "0123456789abcdef" for c in k)
    assert Unit(tmp_path).key() == k


def test_order_of_inputs_does_not_matter() -> None:
    a = [("export", "a" * 64), ("roots", "b" * 64), ("binary:lean", "c" * 64)]
    assert reuse.reuse_key(a) == reuse.reuse_key(list(reversed(a)))


def test_rename_add_drop_and_swap_change_the_key() -> None:
    a = [("export", "a" * 64), ("roots", "b" * 64)]
    base = reuse.reuse_key(a)
    assert reuse.reuse_key([("export2", "a" * 64), ("roots", "b" * 64)]) != base         # renamed
    assert reuse.reuse_key(a + [("binary:lean", "c" * 64)]) != base                      # added
    assert reuse.reuse_key(a[:1]) != base                                                # dropped
    assert reuse.reuse_key([("export", "b" * 64), ("roots", "a" * 64)]) != base          # contents swapped


def test_cache_format_version_is_in_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    a = [("export", "a" * 64)]
    base = reuse.reuse_key(a)
    assert ["cache_format", reuse.sha256_bytes(reuse.CACHE_FORMAT.encode())] in reuse.key_entries(a)
    monkeypatch.setattr(reuse, "CACHE_FORMAT", "custodes.reuse/2")
    assert reuse.reuse_key(a) != base


@pytest.mark.parametrize("inputs, why", [
    ([], "no inputs"),
    ([("export", "a" * 64), ("export", "a" * 64)], "given twice"),
    ([("export", "A" * 64)], "not a sha256"),
    ([("export", "a" * 63)], "not a sha256"),
    ([("cache_format", "a" * 64)], "invalid input name"),
    ([("bad name", "a" * 64)], "invalid input name"),
])
def test_malformed_inputs_are_refused(inputs: list[tuple[str, str]], why: str) -> None:
    with pytest.raises(reuse.ReuseKeyError, match=why):
        reuse.reuse_key(inputs)


def test_missing_file_is_an_error_not_an_absent_input(tmp_path: Path) -> None:
    u = Unit(tmp_path)
    (tmp_path / "x.roots.skipped").unlink()
    with pytest.raises(reuse.ReuseKeyError, match="cannot hash"):
        u.key()
