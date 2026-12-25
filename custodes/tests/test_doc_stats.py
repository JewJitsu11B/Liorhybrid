"""tools/doc_stats.py never edits or rebuilds a released edition (docs/manual/errata/released.toml).

Pull request 79: docstats rewrote the self-test counts in FM 3-21.LEAN rev. 17 and the novelty review v0.6 and
rebuilt both, and the errata CI refused the change. Released editions are frozen and corrected only through
tools/errata.py; the config check below makes the edit impossible to reintroduce by config. The sabotage copy
(`doc_stats_*_sabotage_tmp.py`, in tmp_path) drops the check and must make the refusal test fail.
"""
from __future__ import annotations

import json
import os
import string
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


# --static: what a release preflight asks (v0.1.9.1)

def _checkout(tmp: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> Path:
    """A small checkout with one counted passage; doc_stats works on it, the certificates stay the real ones."""
    root = tmp / "co"
    base = {"pyproject.toml": '[project]\nversion = "0.1.9.1"\n',
            "cfg.toml": ('[versions]\nskip = ["docs/plans"]\n[[entry]]\nid = "n"\nfile = "README.md"\ndated = true\n'
                         "pattern = '[\\d,]+ sheets, [\\d,]+ copies in \\d+ seconds'\n"
                         'template = "{bundled} sheets, {corrupted} copies in {seconds10} seconds"\n')}
    for name, text in {**base, **files}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    monkeypatch.setattr(doc_stats, "ROOT", root)
    return root


def _static(root: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    rc = doc_stats.main(["--static", "--config", str(root / "cfg.toml"), "--results", str(root / "none.json")])
    return rc, capsys.readouterr().out


def _counts() -> str:
    st = doc_stats.static_stats()
    return doc_stats.render("{bundled} sheets, {corrupted} copies in 70 seconds\n", st)


def test_static_counts_are_the_self_tests_own() -> None:
    from custodes_cert import selftest
    st = doc_stats.static_stats()
    assert st["bundled"] == selftest.N_BUNDLED
    assert st["should_accept"] + st["should_refuse"] == st["total"] == st["bundled"] + st["corrupted"]


def _results(tmp: Path) -> Path:
    """The results file of a passing run over the bundle, as far as `stats` reads it."""
    st = doc_stats.static_stats()
    p = tmp / "results.json"
    p.write_text(json.dumps({"summary": {"passed": True, "certificates": st["total"], "seconds": 71.0,
                                         "should_accept": st["should_accept"], "should_refuse": st["should_refuse"],
                                         "layers": {"check": {"false_accepts": 0, "false_rejects": 0}}},
                             "results": [{"family": "A"}] * st["bundled"]}), encoding="utf-8")
    return p


def test_both_sources_give_every_count_the_real_templates_name(tmp_path: Path) -> None:
    """The templates came to name the families while --static still counted three groups of its own: a KeyError, so the
    preflight would have refused every release."""
    static, run = doc_stats.static_stats(), doc_stats.stats(_results(tmp_path))
    assert set(static) == set(run)
    assert {k: v for k, v in static.items() if v != doc_stats.MEASURED} == {
        k: v for k, v in run.items() if static[k] != doc_stats.MEASURED}
    used: set[str] = set()
    for e in doc_stats.load_config(ROOT / "tools" / "doc_stats.toml")["entry"]:
        names = {n for _, n, _, _ in string.Formatter().parse(e["template"]) if n}
        assert names and names <= set(static), (e["id"], names - set(static))
        assert e.get("guard", "bundled") in static, e["id"]
        doc_stats.render(e["template"], static)
        used |= names
    assert "bundled_algebra" in used


def test_static_passes_on_this_checkout() -> None:
    """The release preflight asks exactly this; the real documents, the real templates, the real bundle."""
    r = subprocess.run([sys.executable, "-B", str(DOC_STATS), "--static"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_static_needs_no_results_and_judges_no_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _static(_checkout(tmp_path, monkeypatch, {"README.md": _counts()}), capsys)
    assert rc == 0, out


def test_static_finds_a_stale_count_in_a_dated_passage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    root = _checkout(tmp_path, monkeypatch, {"README.md": "28 sheets, 750 copies in 70 seconds\n"})
    rc, out = _static(root, capsys)
    assert rc == 1 and "STALE README.md [n]" in out, out


@pytest.mark.parametrize("text", [
    "| v0.1.8.3 | A plain install | released 2026-12-19 (on PyPI, current), on sign-off | |",
    "Fairness came with 0.1.8.1; version 0.1.8.3 is the current one.",
    "Version **0.1.8.3** is now\nthe latest.", "The current version is v0.1.8.3.", "Latest release: `v0.1.8.3`",
    "Install 0.1.8.3 (current).", "The newest release, 0.1.9, checks it.",
    "**Current version:** 0.1.8.3", "Latest: v0.1.8.3", "**Latest:** `0.1.8.3`", "This is 0.1.8.3, the current version.",
    "The latest release on PyPI is 0.1.8.3.", "The current version of Custodiet Scientiam is **0.1.8.3**.",
    "Version 0.1.8.3 (latest release)", "Version 0.1.8.3 (the current version, on PyPI)",
    "Version 0.1.8.3 is currently the latest.", "Current release: [0.1.8.3](https://pypi.org/project/x)",
    "| Item | Value |\n| --- | --- |\n| Current version | 0.1.8.3 |", "| **Latest** | `v0.1.8.3` |",
    "| 0.1.8.3 | current |", "| v0.1.8.3 | A plain install | **latest release** |"])
def test_static_refuses_an_older_version_named_as_current(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    root = _checkout(tmp_path, monkeypatch, {"README.md": _counts(), "docs/A.md": f"Intro.\n\n{text}\n"})
    rc, out = _static(root, capsys)
    assert rc == 1 and "docs/A.md:" in out and "as the current version" in out, out


@pytest.mark.parametrize("text", [
    "| v0.1.9.1 | Repairs | released (on PyPI, current) | |", "Version 0.1.9.1 is the current one.",
    "Version 0.1.8.3 was the current one until December.", "Released with version 0.1.8.",
    "As of version 0.1.8 the current behavior is kept.", "The current version of the paper is edition 5.",
    "**Current version:** 0.1.9.1", "| Current version | 0.1.9.1 |", "Latest: v0.1.9.1",
    "The latest release of ruff is 0.12.3.", "It came with 0.1.8.3, the current version until December.",
    "| 0.1.8.3 | superseded | 0.1.9.1 is the latest |", "Since 0.1.8.3, the latest results file is kept.",
    "| 0.1.8.3 | currently unsupported |", "The latest: see 0.1.8.3 for the older text."])
def test_static_lets_other_mentions_stand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    root = _checkout(tmp_path, monkeypatch, {"README.md": _counts(), "docs/A.md": f"{text}\n",
                                             "docs/plans/P.md": "Version 0.1.7 is the current one.\n"})
    rc, out = _static(root, capsys)
    assert rc == 0, out
