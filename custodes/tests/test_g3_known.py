"""G3 cross-check against Library certificates (the Library Builder's skip): an export declaration that
OleanDigest did not walk (`--known`) is accepted only if it is known with equal kind, type hash and value hash;
without `known` the cross-check is unchanged. And the unsigned-measurement switch of declcert.Index."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from gates import g3_replay as g3  # noqa: E402
from gates.common import Report  # noqa: E402
from custodes_cert import declcert, sign  # noqa: E402

ROOT = ("Foo", "root")
LOW = ("Nat", "add")
D = ("def", "t" * 64, "v" * 64)


def _run(monkeypatch: pytest.MonkeyPatch, want: g3.Digests, got: g3.Digests,
         known: g3.Digests | None) -> Report:
    def read(p: Path) -> tuple[g3.Digests, set[g3.Name]]:
        return dict(want), {ROOT}

    def digest(p: Path) -> g3.Digests:
        return dict(got)
    monkeypatch.setattr(g3, "read_olean_digests", read)
    monkeypatch.setattr(g3, "digest_export", digest)
    rep = Report("G3")
    g3.cross_check("u", Path("x"), Path("d"), [ROOT], rep, known)
    return rep


def test_known_declaration_with_equal_hashes_is_matched(monkeypatch: pytest.MonkeyPatch) -> None:
    rep = _run(monkeypatch, {ROOT: D}, {ROOT: D, LOW: D}, {LOW: D})
    assert rep.findings == []
    assert any("1 of them through their Library certificates" in n for n in rep.notes)


def test_known_declaration_with_other_hash_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    changed = ("def", "x" * 64, "v" * 64)
    rep = _run(monkeypatch, {ROOT: D}, {ROOT: D, LOW: changed}, {LOW: D})
    assert "u: export differs from its Library certificate: Nat.add" in rep.findings


def test_unknown_extra_declaration_still_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    rep = _run(monkeypatch, {ROOT: D}, {ROOT: D, LOW: D, ("Evil",): D}, {LOW: D})
    assert any("not in the .olean closure: 1 declaration(s), e.g. Evil" in f for f in rep.findings)


def test_without_known_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    rep = _run(monkeypatch, {ROOT: D}, {ROOT: D, LOW: D}, None)
    assert any("not in the .olean closure" in f for f in rep.findings)


def test_known_does_not_override_an_olean_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A declaration OleanDigest did hash is compared with the .olean, never with the Library."""
    other = ("def", "y" * 64, "v" * 64)
    rep = _run(monkeypatch, {ROOT: D, LOW: other}, {ROOT: D, LOW: D}, {LOW: D})
    assert "u: export differs from .olean: type hash of Nat.add" in rep.findings


class _V:
    def __init__(self, ok: bool) -> None:
        self.ok, self.reason = ok, "signature missing: x"


def test_index_unsigned_only_when_asked_and_never_with_a_bad_signature(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("h\n")
    b.write_text("h\n")
    (tmp_path / "b.jsonl.sig").write_text("forged")
    def verify(p: Path, root: Path, kind: str) -> _V:
        return _V(False)

    def check(p: Path) -> tuple[dict[str, object], dict[str, set[str]]]:
        return {"run": "r", "facts": declcert.FACTS}, {"k": {"N"}}
    monkeypatch.setattr(sign, "verify", verify)
    monkeypatch.setattr(declcert, "check_bundle", check)
    assert declcert.Index.load([a, b], tmp_path).bundles == []                       # default: signed only
    assert declcert.Index.load([a, b], tmp_path, require_signature=False).bundles == [a]
