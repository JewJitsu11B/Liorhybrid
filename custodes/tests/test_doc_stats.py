"""tools/doc_stats.py never edits or rebuilds a released edition (docs/manual/errata/released.toml).

Pull request 79: docstats rewrote the self-test counts in FM 3-21.LEAN rev. 17 and the novelty review v0.6 and
rebuilt both, and the errata CI refused the change. Released editions are frozen and corrected only through
tools/errata.py; the config check below makes the edit impossible to reintroduce by config. The sabotage copy
(`tools/doc_stats_sabotage_tmp.py`, deleted afterwards) drops the check and must make the refusal test fail.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gates.common import toml_loads  # noqa: E402
from tools import doc_stats  # noqa: E402

DOC_STATS = ROOT / "tools" / "doc_stats.py"
MSG = "is a released edition; correct it through tools/errata.py"
ENTRY = ('[[entry]]\nid = "x"\nfile = "{f}"\npattern = \'a\'\ntemplate = "a"\n')
PAPER = ('[[paper]]\nid = "p"\nsrc = "{s}"\nmain = "m.tex"\nengine = "pdflatex"\npdf = "p.pdf"\nmd = "p.md"\n')


def _cfg(tmp: Path, text: str) -> Path:
    p = tmp / "doc_stats.toml"
    p.write_text(text, encoding="utf-8")
    return p


def _refuses(script: Path, cfg: Path, target: str, tmp: Path) -> None:
    """The refusal test, run against `script`: exit 2 and the released-edition message, before any results."""
    r = subprocess.run([sys.executable, str(script), "--config", str(cfg), "--results", str(tmp / "none.json")],
                       capture_output=True, text=True, cwd=ROOT)
    out = r.stdout + r.stderr
    assert r.returncode == 2, out
    assert f"docstats: {target} {MSG}" in out, out
    assert "not found; run the self-test first" not in out, out


def test_real_config_loads() -> None:
    cfg = doc_stats.load_config(ROOT / "tools" / "doc_stats.toml")
    assert cfg["entry"], "the real config lists no passage"
    assert doc_stats.released_targets(cfg) == []
    assert all(p["id"] not in {"fm", "fm17", "novelty", "novelty06"} for p in cfg.get("paper", []))


def test_registry_folders_cover_every_release() -> None:
    folders = dict(doc_stats.released_folders())
    for f in ("docs/manual/src/fm_rev18", "docs/manual/src/fm_rev17", "docs/manual/src/novelty_v0.6",
              "docs/manual/src/fm_rev16",
              "docs/manual/src/novelty_v0.5", "docs/manual/deprecated/fm16/src"):
        assert f in folders, f


def test_errata_build_recipes_survive_in_tex2md_toml() -> None:
    """The errata SOP's build step (tools/tex2md.py --paper <id>) still finds the released editions' recipes."""
    papers = toml_loads((ROOT / "tools" / "tex2md.toml").read_text(encoding="utf-8"))["paper"]
    ids = {p["id"]: p["src"] for p in papers}
    assert ids == {"fm17": "docs/manual/src/fm_rev17", "novelty06": "docs/manual/src/novelty_v0.6",
                   "fm18": "docs/manual/src/fm_rev18"}
    reg = {e["paper"] for e in toml_loads((ROOT / "docs/manual/errata/released.toml").read_text())["edition"]}
    assert set(ids) <= reg


@pytest.mark.parametrize(("text", "target"), [
    (ENTRY.format(f="docs/manual/src/fm_rev18/fm_rev18.tex"), "docs/manual/src/fm_rev18/fm_rev18.tex"),
    (PAPER.format(s="docs/manual/src/fm_rev18"), "docs/manual/src/fm_rev18"),
    (ENTRY.format(f="docs/manual/src/fm_rev17/fm_rev17.tex"), "docs/manual/src/fm_rev17/fm_rev17.tex"),
    (ENTRY.format(f="docs/manual/src/novelty_v0.6/novelty_review.tex"),
     "docs/manual/src/novelty_v0.6/novelty_review.tex"),
    (ENTRY.format(f="docs/manual/src/fm_rev16/fm_rev16.tex"), "docs/manual/src/fm_rev16/fm_rev16.tex"),
    (ENTRY.format(f="./docs/manual/src/fm_rev17/../fm_rev17/sec.tex"), "./docs/manual/src/fm_rev17/../fm_rev17/sec.tex"),
    (ENTRY.format(f="docs/manual/deprecated/fm16/src/fm_rev16.tex"), "docs/manual/deprecated/fm16/src/fm_rev16.tex"),
    (PAPER.format(s="docs/manual/src/novelty_v0.6"), "docs/manual/src/novelty_v0.6"),
    (PAPER.format(s="docs/manual/src/fm_rev16"), "docs/manual/src/fm_rev16"),
    (PAPER.format(s="docs/manual/src"), "docs/manual/src"),
])
def test_released_target_refused(tmp_path: Path, text: str, target: str) -> None:
    cfg = _cfg(tmp_path, text)
    with pytest.raises(doc_stats.ConfigError, match=f"docstats: {target.replace('.', '[.]')} is a released"):
        doc_stats.load_config(cfg)
    assert doc_stats.main(["--config", str(cfg), "--results", str(tmp_path / "none.json")]) == 2


@pytest.mark.parametrize("text", [
    ENTRY.format(f="README.md"),
    ENTRY.format(f="docs/manual/src/fm_rev19/fm_rev19.tex"),
    ENTRY.format(f="docs/manual/src/fm_rev18_draft/fm.tex"),
    PAPER.format(s="docs/manual/src/fm_rev19"),
])
def test_draft_targets_accepted(tmp_path: Path, text: str) -> None:
    assert doc_stats.released_targets(doc_stats.load_config(_cfg(tmp_path, text))) == []


def test_missing_registry_is_a_setup_error(tmp_path: Path) -> None:
    with pytest.raises(doc_stats.ConfigError, match="released.toml not found"):
        doc_stats.load_config(_cfg(tmp_path, ENTRY.format(f="README.md")), tmp_path / "released.toml")


def test_cli_refuses_entry_on_released_source(tmp_path: Path) -> None:
    f = "docs/manual/src/fm_rev17/fm_rev17.tex"
    _refuses(DOC_STATS, _cfg(tmp_path, ENTRY.format(f=f)), f, tmp_path)


def test_sabotage_without_the_check_is_caught(tmp_path: Path) -> None:
    src = DOC_STATS.read_text(encoding="utf-8")
    old = "    bad = released_targets(cfg, registry)\n"
    assert src.count(old) == 1
    sab = DOC_STATS.with_name("doc_stats_sabotage_tmp.py")
    f = "docs/manual/src/fm_rev17/fm_rev17.tex"
    try:
        sab.write_text(src.replace(old, "    bad: list[str] = []\n"), encoding="utf-8")
        with pytest.raises(AssertionError):
            _refuses(sab, _cfg(tmp_path, ENTRY.format(f=f)), f, tmp_path)
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()
