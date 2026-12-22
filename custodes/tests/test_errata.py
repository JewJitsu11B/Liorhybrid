"""tools/errata.py: the errata SOP for released editions (docs/ERRATA_SOP.md)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import errata  # noqa: E402

DOC = (
    "\\documentclass{article}\n\\usepackage{eso-pic}\n\\begin{document}\n"
    "\\begin{tcolorbox}[colback=blue!3]status\\end{tcolorbox}\n"
    "Alpha says one thing. Beta is wrong here. Gamma. Gamma.\n"
    "\\begin{figure}\\input{fig.tex}\\caption{Old caption.}\\end{figure}\n"
    "\\end{document}\n"
)


def manifest(**over: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "_path": "errata/t.toml", "paper": "t", "main": "t.tex", "date": "1 January 2027",
        "found_by": "found in review", "box_before": "\\begin{tcolorbox}[colback=blue!3]",
        "appendix_intro": "Errors.",
        "erratum": [{"id": "E1", "where": "body", "original": "Beta is wrong here.",
                     "corrected": "Beta is right here.", "correction": "fixed", "reason": "it was wrong"}],
    }
    m.update(over)
    return m


def run(m: dict[str, Any], tmp: Path | None = None) -> str:
    files = {"t.tex": DOC.encode(), "fig.tex": b"old figure"}
    out = errata.apply_errata(files, m, tmp or Path("."))
    return out["t.tex"].decode()


def test_apply_marks_links_and_appends() -> None:
    t = run(manifest())
    assert "\\errloc{E1}\\erratum{E1}{Beta is right here.}" in t
    assert "Beta is wrong here." not in t.split("\\sect{Appendix")[0]
    assert "ERRATA" in t and "\\usepackage[normalem]{ulem}" in t
    box = t.index("Errata (1 January 2027)")
    assert box < t.index("\\begin{tcolorbox}[colback=blue!3]")
    assert "contain 1 error (" in t and "It is corrected" in t and "hyperlink" in t and "underlined in red" in t
    two = manifest()
    two["erratum"].append({"id": "E2", "where": "body", "original": "Alpha says one thing.",
                           "corrected": "Alpha says another.", "correction": "fixed", "reason": "it was wrong"})
    assert "contain 2 errors" in run(two) and "They are corrected" in run(two)
    app = t[t.index("\\sect{Appendix: errata"):]
    assert "\\hypertarget{erratum-E1}" in app and "\\pageref{errloc:E1}" in app
    assert "Beta is wrong here." in app and t.rstrip().endswith("\\end{document}")


@pytest.mark.parametrize(("original", "found"), [("Not in the text.", "found 0"), ("Gamma.", "found 2")])
def test_original_must_occur_exactly_once(original: str, found: str) -> None:
    m = manifest()
    m["erratum"][0]["original"] = original
    with pytest.raises(errata.SetupError, match=f"erratum E1: expected exactly one occurrence, {found}"):
        run(m)


def test_duplicate_id_and_empty_field_and_paragraph_refused() -> None:
    m = manifest()
    m["erratum"].append(dict(m["erratum"][0], original="Alpha says one thing."))
    with pytest.raises(errata.SetupError, match="duplicate"):
        run(m)
    m = manifest()
    m["erratum"][0]["reason"] = " "
    with pytest.raises(errata.SetupError, match="reason"):
        run(m)
    m = manifest()
    m["erratum"][0]["corrected"] = "one\n\ntwo"
    with pytest.raises(errata.SetupError, match="one paragraph"):
        run(m)


def test_caption_label_at_protect_and_file(tmp_path: Path) -> None:
    (tmp_path / "fig_new.tex").write_bytes(b"new figure")
    m = manifest(erratum=[{"id": "E1", "where": "figure", "original": "Old caption.", "corrected": "New caption.",
                           "correction": "redrawn", "reason": "stale", "protect": True,
                           "label_at": "\\caption{\\protect\\erratum{E1}",
                           "replace_file": [{"target": "fig.tex", "with": "fig_new.tex"}]}])
    files = {"t.tex": DOC.encode(), "fig.tex": b"old figure"}
    out = errata.apply_errata(files, m, tmp_path)
    t = out["t.tex"].decode()
    assert "\\errloc{E1}\\caption{\\protect\\erratum{E1}{New caption.}}" in t
    assert out["fig.tex"] == b"new figure"


def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout


def test_check_refuses_hand_edit_and_accepts_regeneration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_problems(eds: list[dict[str, Any]]) -> list[str]:
        return []
    monkeypatch.setattr(errata, "pre_errata_problems", no_problems)  # covered by its own test
    root = tmp_path / "repo"
    src = root / "docs/src/t"
    src.mkdir(parents=True)
    (src / "t.tex").write_text(DOC, encoding="utf-8")
    (src / "fig.tex").write_text("old figure", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "release")
    rel = git(root, "rev-parse", "--short", "HEAD").strip()
    (root / "docs/errata").mkdir(parents=True)
    reg = root / "docs/errata/released.toml"
    reg.write_text(f'[[edition]]\npaper = "t"\nsrc = "docs/src/t"\nreleased_at = "{rel}"\n', encoding="utf-8")
    monkeypatch.setattr(errata, "ROOT", root)
    monkeypatch.setattr(errata, "REGISTRY", reg)
    git(root, "add", "-A")
    assert errata.cmd_check() == 0
    # a hand edit of a released edition, with no manifest: refused
    (src / "t.tex").write_text(DOC.replace("wrong", "right"), encoding="utf-8")
    assert errata.cmd_check() == 1
    # the same change as a registered erratum: refused until regenerated, then accepted
    (src / "t.tex").write_text(DOC, encoding="utf-8")
    man = root / "docs/errata/t.toml"
    man.write_text(
        "paper = \"t\"\nmain = \"t.tex\"\ndate = \"1 January 2027\"\nfound_by = \"review\"\n"
        "box_before = '''\\begin{tcolorbox}[colback=blue!3]'''\nappendix_intro = \"Errors.\"\n"
        "[[erratum]]\nid = \"E1\"\nwhere = \"body\"\noriginal = \"Beta is wrong here.\"\n"
        "corrected = \"Beta is right here.\"\ncorrection = \"fixed\"\nreason = \"wrong\"\n", encoding="utf-8")
    reg.write_text(reg.read_text(encoding="utf-8") + 'errata = "docs/errata/t.toml"\n', encoding="utf-8")
    assert errata.cmd_check() == 1
    assert errata.cmd_apply("t") == 0
    assert errata.cmd_check() == 0
    # an edit on top of the regenerated edition: refused again
    (src / "t.tex").write_text((src / "t.tex").read_text(encoding="utf-8") + "%", encoding="utf-8")
    assert errata.cmd_check() == 1


def test_addition_marked_listed_and_checked() -> None:
    add = {"id": "D1", "where": "page 1", "before": "Alpha says one thing.",
           "text": "\\erratum{D1}{Notice.} ", "correction": "added a notice", "reason": "a rule"}
    t = run(manifest(addition=[add]))
    assert "\\errloc{D1}\\erratum{D1}{Notice.} Alpha says one thing." in t
    assert "1 addition (D1) was also made" in t
    assert "\\hypertarget{erratum-D1}" in t and "(not in the edition as released)" in t
    with pytest.raises(errata.SetupError, match="must mark itself"):
        run(manifest(addition=[dict(add, text="Notice. ")]))
    with pytest.raises(errata.SetupError, match="duplicate"):
        run(manifest(addition=[dict(add, id="E1")]))


def test_disclosure_required_unless_predating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(errata, "ROOT", tmp_path)
    src = tmp_path / "src"
    for name, body in (("old", "no box"), ("new", "no box"),
                       ("ok", "\\label{disclosure} The text was compiled by an AI assistant.")):
        (src / name).mkdir(parents=True)
        (src / name / "m.tex").write_text(body, encoding="utf-8")
    eds = [{"src": "src/old", "predates_disclosure": True}]
    bad = errata.disclosure_missing(src, eds)
    assert len(bad) == 1 and bad[0].startswith("src/new:")
    assert errata.disclosure_missing(src, eds + [{"src": "src/new", "predates_disclosure": True}]) == []


def test_deprecated_edition_must_live_only_in_the_deprecated_folder(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(errata, "ROOT", tmp_path)
    home = tmp_path / "docs/manual/deprecated/old"
    (home / "src").mkdir(parents=True)
    (home / "old.pdf").write_bytes(b"pdf")
    (tmp_path / "docs/manual/README.md").write_text("| x | [PDF](new.pdf) |\n", encoding="utf-8")
    ed = {"paper": "old", "deprecated": "1 January 2027", "src": "docs/manual/deprecated/old/src",
          "moved": [["docs/manual/old.pdf", "docs/manual/deprecated/old/old.pdf"]]}
    assert errata.deprecated_problems([ed]) == []
    (tmp_path / "docs/manual/old.pdf").write_bytes(b"pdf")
    (tmp_path / "docs/manual/README.md").write_text("| x | [PDF](old.pdf) |\n", encoding="utf-8")
    bad = errata.deprecated_problems([dict(ed, src="docs/manual/src/old")])
    assert len(bad) == 3
    assert any("outside" in b for b in bad) and any("README" in b for b in bad) and any("not under" in b for b in bad)


def test_layout_in_another_file() -> None:
    m = manifest(layout=[{"file": "fig.tex", "original": "old figure", "corrected": "new figure"}])
    out = errata.apply_errata({"t.tex": DOC.encode(), "fig.tex": b"old figure"}, m, Path("."))
    assert out["fig.tex"] == b"new figure" and "Beta is right here." in out["t.tex"].decode()
    m = manifest(layout=[{"file": "missing.tex", "original": "x", "corrected": "y"}])
    with pytest.raises(errata.SetupError, match="layout 1: missing.tex is not a released file"):
        run(m)
    m = manifest(layout=[{"file": "fig.tex", "original": "absent", "corrected": "y"}])
    with pytest.raises(errata.SetupError, match="layout 1 \\(fig.tex\\): expected exactly one occurrence"):
        run(m)


def test_pre_errata_copy_required_and_byte_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"
    (root / "docs/manual").mkdir(parents=True)
    git(root, "init", "-q")
    (root / "docs/manual/ed.pdf").write_bytes(b"as released")
    git(root, "add", "-A")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "release")
    rel = git(root, "rev-parse", "--short", "HEAD").strip()
    (root / "docs/manual/ed.pdf").write_bytes(b"errata edition")
    monkeypatch.setattr(errata, "ROOT", root)
    ed: dict[str, Any] = {"paper": "ed", "errata": "m.toml", "released_at": rel}
    assert any("without its pre-errata copy" in b for b in errata.pre_errata_problems([ed]))
    copy = root / "docs/manual/deprecated/ed-pre-errata/ed.pdf"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"as released")
    ed.update(pre_errata="docs/manual/deprecated/ed-pre-errata",
              pre_errata_files=[["docs/manual/ed.pdf", "docs/manual/deprecated/ed-pre-errata/ed.pdf"]])
    assert errata.pre_errata_problems([ed]) == []
    copy.write_bytes(b"tampered")
    assert any("differs from docs/manual/ed.pdf" in b for b in errata.pre_errata_problems([ed]))
    copy.unlink()
    assert any("pre-errata copy missing" in b for b in errata.pre_errata_problems([ed]))
    assert errata.pre_errata_problems([dict(ed, errata=None)]) == []


def test_erratum_in_an_included_file() -> None:
    files = {"t.tex": DOC.encode(), "sec.tex": b"Delta is wrong too."}
    m = manifest(erratum=[{"id": "E1", "where": "sec", "file": "sec.tex", "original": "Delta is wrong too.",
                           "corrected": "Delta is right.", "correction": "fixed", "reason": "it was wrong"}])
    out = errata.apply_errata(files, m, Path("."))
    assert out["sec.tex"] == b"\\errloc{E1}\\erratum{E1}{Delta is right.}"
    main = out["t.tex"].decode()
    assert "Beta is wrong here." in main and "\\erratum{E1}" not in main and "E1" in main.split("\\end{document}")[0]
    m["erratum"][0]["file"] = "missing.tex"
    with pytest.raises(errata.SetupError, match="erratum E1: missing.tex is not a released file"):
        errata.apply_errata(files, m, Path("."))
    m["erratum"][0]["file"] = "sec.tex"
    m["erratum"][0]["original"] = "absent"
    with pytest.raises(errata.SetupError, match="erratum E1 \\(sec.tex\\): expected exactly one occurrence"):
        errata.apply_errata(files, m, Path("."))
    m["erratum"][0].update(original="Delta is wrong too.", label_at="Gamma")
    with pytest.raises(errata.SetupError, match="label_at works in the main file only"):
        errata.apply_errata(files, m, Path("."))


def test_box_states_what_is_unchanged() -> None:
    assert "with no change to any result, count or claim. " in run(manifest())
    out = run(manifest(unchanged="; no measured count changes"))
    assert "corrected in this edition; no measured count changes. " in out and "no change to any result" not in out
