"""tools/doc_stats.py never edits or rebuilds a released edition (docs/manual/errata/released.toml).

Pull request 79: docstats rewrote the self-test counts in FM 3-21.LEAN rev. 17 and the novelty review v0.6 and
rebuilt both, and the errata CI refused the change. Released editions are frozen and corrected only through
tools/errata.py; the config check below makes the edit impossible to reintroduce by config. The sabotage copy
(`doc_stats_*_sabotage_tmp.py`, in tmp_path) drops the check and must make the refusal test fail.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gates.common import toml_loads  # noqa: E402
from tools import doc_stats  # noqa: E402
from tools import drafts  # noqa: E402
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies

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


def test_every_bundled_certificate_has_a_family() -> None:
    """The README names the families of the bundle. It once called every certificate that is neither a linear program
    nor a game algebra (31, of which 20 were voting, marginal problems, imaging and others)."""
    names = sorted(p.stem for p in doc_stats.CERTS.glob("*.json"))
    fams = doc_stats.families(names)
    assert sum(fams.values()) == len(names)
    assert fams["algebra"] == len(doc_stats.ALGEBRA), "a name in ALGEBRA has no bundled certificate"
    entry = next(e for e in doc_stats.load_config(ROOT / "tools" / "doc_stats.toml")["entry"] if e["id"] == "readme_pool")
    assert all(f"{{bundled_{f}}}" in entry["template"] for f in fams), "the README entry leaves out a family"


def test_certificate_of_no_family_is_refused() -> None:
    assert doc_stats.families(["det", "vote_borda", "arrow_base"])["algebra"] == 1
    with pytest.raises(SystemExit, match="no known family: newfam_one"):
        doc_stats.families(["det", "newfam_one"])


def test_registry_folders_cover_every_release() -> None:
    folders = dict(doc_stats.released_folders())
    for f in ("docs/manual/src/fm_rev18", "docs/manual/src/fm_rev17", "docs/manual/src/novelty_v0.6",
              "docs/manual/src/fm_rev16",
              "docs/manual/src/novelty_v0.5", "docs/manual/deprecated/fm16/src"):
        assert f in folders, f


RELEASED_RECIPES = {"fm17": "docs/manual/src/fm_rev17", "novelty06": "docs/manual/src/novelty_v0.6",
                    "fm18": "docs/manual/src/fm_rev18", "fm20": "docs/manual/src/fm_rev20",
                    "novelty07": "docs/manual/src/novelty_v0.7"}


def _recipe_problems(papers: list[dict[str, str]], released: set[str], root: Path) -> list[str]:
    """Every tools/tex2md.toml recipe is a released edition's (an id in released.toml) or builds a DRAFT-stamped
    source (a draft, filed by tools/drafts.py register-built). Anything else is a recipe for an unreleased,
    unstamped document, which the errata SOP does not cover."""
    return [f"{p['id']}: neither a released edition nor a DRAFT-stamped source"
            for p in papers
            if p["id"] not in released
            and not drafts.source_is_stamped(root / p["src"] / p["main"])]


def _papers(text: str) -> list[dict[str, str]]:
    return list(toml_loads(text)["paper"])


def _released() -> set[str]:
    return {e["paper"] for e in toml_loads((ROOT / "docs/manual/errata/released.toml").read_text())["edition"]}


def test_errata_build_recipes_survive_in_tex2md_toml() -> None:
    """The errata SOP's build step (tools/tex2md.py --paper <id>) still finds the released editions' recipes, and
    every other recipe builds a draft. Pull request 89 added the rev. 19 draft recipe (fm19), which drafts.py
    supports by design; the earlier test pinned the whole recipe set to the released editions."""
    papers = _papers((ROOT / "tools" / "tex2md.toml").read_text(encoding="utf-8"))
    ids = {p["id"]: p["src"] for p in papers}
    released = _released()
    assert {k: v for k, v in ids.items() if k in released} == RELEASED_RECIPES
    assert _recipe_problems(papers, released, ROOT) == []


def test_unstamped_unreleased_recipe_is_flagged(tmp_path: Path) -> None:
    """Sabotage of the rule above: a recipe for a source that is neither released nor DRAFT-stamped is flagged,
    and the same source with the stamp is not."""
    src = tmp_path / "docs/manual/src/x"
    src.mkdir(parents=True)
    tex = src / "x.tex"
    recipe = '[[paper]]\nid = "x1"\nsrc = "docs/manual/src/x"\nmain = "x.tex"\n'
    tex.write_text("\\documentclass{article}\\begin{document}x\\end{document}\n", encoding="utf-8")
    assert _recipe_problems(_papers(recipe), set(), tmp_path) == [
        "x1: neither a released edition nor a DRAFT-stamped source"]
    tex.write_text("\\documentclass{article}\\usepackage{draftwatermark}"
                   "\\SetWatermarkText{DRAFT, pending audits and checks}\\begin{document}x\\end{document}\n",
                   encoding="utf-8")
    assert _recipe_problems(_papers(recipe), set(), tmp_path) == []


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
    sab = tmp_path / f"doc_stats_{SBT}_sabotage_tmp.py"
    f = "docs/manual/src/fm_rev17/fm_rev17.tex"
    try:
        sab.write_text(sbt.stub(src.replace(old, "    bad: list[str] = []\n"), DOC_STATS), encoding="utf-8")
        with pytest.raises(AssertionError):
            _refuses(sab, _cfg(tmp_path, ENTRY.format(f=f)), f, tmp_path)
    finally:
        sab.unlink(missing_ok=True)
    assert not sab.exists()
