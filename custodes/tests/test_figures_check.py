"""tools/figures_check.py: a figure of an unreleased edition has a source, is what its script writes, and carries no
status word that nobody has compared with the world for this edition.

FIGURES_CHECK_TOOL names another copy of the tool, so that a weakened copy can be shown to fail these tests.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = Path(os.environ.get("FIGURES_CHECK_TOOL", str(REPO / "tools" / "figures_check.py")))
SRC = "docs/manual/src/fm_rev2"
TODAY = dt.date(2026, 12, 23)

MAIN = r"""\documentclass{article}\begin{document}
\AddToShipoutPictureFG{\begin{tikzpicture}[remember picture,overlay]\node{DRAFT};\end{tikzpicture}}
\begin{figure}\input{fig_one.tex}\caption{The plan, \emph{drawn}. Source: \code{plan\_a.md}.}\label{fig:one}\end{figure}
\input{sec_two}
\end{document}
"""
SECTION = r"""\begin{figure}\begin{tikzpicture}\input{data}\end{tikzpicture}\caption{Values
of \code{gen.py}.}\label{fig:two}\end{figure}
"""
ONE = "% planned long ago\n" + r"\begin{tikzpicture}\node{done};\end{tikzpicture}" + "\n"
GEN = """import sys
from pathlib import Path
want = "\\\\draw (0,0) -- (1,2);\\n"
sys.exit(0 if Path("made/data.tex").read_text() == want else "the values are not the ones of the source")
"""
RECORD = """schema = "custodes.figures/1"
paper = "fm2"
begun = "2026-12-20"
[[figure]]
label = "fig:one"
source = "the plan"
paths = ["plan_a.md"]
cited = "Source: plan_a.md"
[[figure]]
label = "fig:two"
source = "gen.py"
cited = "gen.py"
generated = [{ file = "data.tex", check = "gen.py", copy_of = "made/data.tex" }]
"""


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("figures_check_under_test", TOOL)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def put(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """An unreleased edition with a drawn and a generated figure, beside a released one that breaks every rule."""
    put(tmp_path, {
        "tools/tex2md.toml": f'[[paper]]\nid = "fm1"\nsrc = "docs/manual/src/fm_rev1"\nmain = "a.tex"\n'
                             f'[[paper]]\nid = "fm2"\nsrc = "{SRC}"\nmain = "a.tex"\n'
                             f'[[paper]]\nid = "other"\nsrc = "docs/other"\nmain = "a.tex"\n',
        "docs/manual/errata/released.toml": '[[edition]]\npaper = "fm1"\nsrc = "docs/manual/src/fm_rev1"\n',
        "docs/manual/src/fm_rev1/a.tex": r"\begin{figure}planned\caption{open}\label{fig:old}\end{figure}",
        "plan_a.md": "a", "gen.py": GEN, "made/data.tex": "\\draw (0,0) -- (1,2);\n",
        f"{SRC}/a.tex": MAIN, f"{SRC}/sec_two.tex": SECTION, f"{SRC}/fig_one.tex": ONE,
        f"{SRC}/data.tex": "\\draw (0,0) -- (1,2);\n", f"{SRC}/figures.toml": RECORD})
    return tmp_path


def edit(root: Path, name: str, old: str, new: str) -> None:
    p = root / name
    t = p.read_text(encoding="utf-8")
    assert t.count(old) == 1, (name, old)
    p.write_text(t.replace(old, new), encoding="utf-8")


def problems(tool: ModuleType, root: Path) -> list[str]:
    found: list[str] = tool.check(root, TODAY)[0]
    return found


def notes(tool: ModuleType, root: Path) -> list[str]:
    said: list[str] = tool.check(root, TODAY)[1]
    return said


def test_a_good_edition_passes_and_a_released_one_is_not_judged(tool: ModuleType, root: Path) -> None:
    assert problems(tool, root) == []
    assert notes(tool, root) == ["fm1: released, not judged", "fm2: 2 figures"]


@pytest.mark.parametrize("old, new", [('source = "the plan"\n', ""), ('source = "the plan"\n', 'source = " "\n'),
                                      ('label = "fig:one"', 'label = "fig:gone"')])
def test_a_figure_without_a_source_is_refused(tool: ModuleType, root: Path, old: str, new: str) -> None:
    edit(root, f"{SRC}/figures.toml", old, new)
    assert "fm2: fig:one: no source stated in figures.toml" in problems(tool, root)


def test_an_edition_with_figures_and_no_record_is_a_setup_error(tool: ModuleType, root: Path) -> None:
    (root / SRC / "figures.toml").unlink()
    assert tool.main(["--root", str(root)]) == 2


def test_an_entry_without_its_figure_and_a_drawing_without_one_are_refused(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/a.tex", r"\input{sec_two}", "")
    assert problems(tool, root) == ["fm2: fig:two: listed in figures.toml, but the edition has no such figure"]
    put(root, {f"{SRC}/fig_lost.tex": ONE})
    assert "fm2: fig_lost.tex: a drawing that no figure uses" in problems(tool, root)


def test_a_drawing_outside_a_figure_is_refused(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/a.tex", r"\input{sec_two}", r"\input{sec_two}\begin{tikzpicture}\end{tikzpicture}")
    assert problems(tool, root) == ["fm2: a.tex: a drawing that no figure uses"]


def test_a_figure_needs_one_label(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/a.tex", r"\label{fig:one}", "")
    assert any("a figure with 0 fig: labels" in p for p in problems(tool, root))


def test_a_source_file_that_is_gone_is_refused(tool: ModuleType, root: Path) -> None:
    (root / "plan_a.md").unlink()
    assert problems(tool, root) == ["fm2: fig:one: its source plan_a.md does not exist"]


def test_the_caption_must_say_what_the_record_cites(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/a.tex", r"Source: \code{plan\_a.md}", r"Source: \code{plan\_b.md}")
    assert problems(tool, root) == ["fm2: fig:one: the caption does not say 'Source: plan_a.md', which figures.toml "
                                    "gives as its source"]
    edit(root, f"{SRC}/figures.toml", 'cited = "Source: plan_a.md"\n', "")
    assert problems(tool, root) == []
    assert "fm2: fig:one: the caption does not name the source (the plan)" in notes(tool, root)


# ------------------------------------------------------------------------------------------------ generated drawings

def test_a_generated_drawing_changed_by_hand_is_refused(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/data.tex", "(1,2)", "(1,3)")
    assert problems(tool, root) == ["fm2: fig:two: data.tex differs from its source made/data.tex"]


def test_both_copies_changed_by_hand_are_refused_by_the_script(tool: ModuleType, root: Path) -> None:
    for name in (f"{SRC}/data.tex", "made/data.tex"):
        edit(root, name, "(1,2)", "(1,3)")
    found = problems(tool, root)
    assert len(found) == 1 and "data.tex differs from its source: gen.py exits 1" in found[0]
    assert "not the ones of the source" in found[0]


def test_a_generated_drawing_needs_a_check(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/figures.toml", 'check = "gen.py", ', "")
    assert problems(tool, root) == ["fm2: fig:two: data.tex: no command that compares it with its source"]


def outside(root: Path, needs: str, text: str) -> None:
    """The drawing's source is outside the repository: a recorded hash of `text`, and the check where `needs` is."""
    sha = hashlib.sha256(text.encode()).hexdigest()
    edit(root, f"{SRC}/figures.toml", 'copy_of = "made/data.tex"', f'sha256 = "{sha}", needs = ["{needs}"]')


def test_without_its_records_a_drawing_is_compared_with_the_hash_and_the_output_says_so(
        tool: ModuleType, root: Path) -> None:
    good = (root / SRC / "data.tex").read_text(encoding="utf-8")
    outside(root, str(root / "absent"), good)
    edit(root, "made/data.tex", "(1,2)", "(1,3)")    # the script would refuse; its records are not here
    assert problems(tool, root) == []
    assert any("compared with its recorded sha256 only; not on this machine: " in n for n in notes(tool, root))
    edit(root, f"{SRC}/data.tex", "(1,2)", "(1,3)")
    assert problems(tool, root) == ["fm2: fig:two: data.tex differs from its source: not the recorded sha256"]


def test_with_its_records_present_the_script_runs_too(tool: ModuleType, root: Path) -> None:
    outside(root, str(root / "made"), (root / SRC / "data.tex").read_text(encoding="utf-8"))
    assert problems(tool, root) == []
    edit(root, "made/data.tex", "(1,2)", "(1,3)")
    assert len(problems(tool, root)) == 1


def test_records_outside_the_repository_need_a_hash(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/figures.toml", 'copy_of = "made/data.tex"', 'needs = ["~/runs"]')
    assert problems(tool, root) == [
        "fm2: fig:two: data.tex: its source is outside the repository, and no sha256 is recorded"]


# ------------------------------------------------------------------------------------------------------ status words

def reviewed(root: Path, day: str, seen: str) -> None:
    edit(root, f"{SRC}/figures.toml", 'cited = "Source: plan_a.md"\n',
         f'cited = "Source: plan_a.md"\nreviewed = "{day}"\nstatus = [{seen}]\n')


@pytest.mark.parametrize("name, old, new", [
    ("fig_one.tex", "done", "in progress"), ("fig_one.tex", "done", r"not\\[-1pt]merged"),
    ("a.tex", "The plan,", "The plan, step 2 planned,"), ("a.tex", "The plan,", "Pull request~9, Open,"),
    ("a.tex", "The plan,", "Not~yet built,"), ("a.tex", "The plan,", "Built on a\nbranch,"),
    ("a.tex", "The plan,", r"Not \emph{yet} built,")])
def test_a_status_word_without_a_review_is_refused(tool: ModuleType, root: Path, name: str, old: str,
                                                   new: str) -> None:
    edit(root, f"{SRC}/{name}", old, new)
    found = problems(tool, root)
    assert len(found) == 1 and found[0].startswith("fm2: fig:one: says ") and found[0].endswith("no review recorded")


def test_a_reviewed_status_word_is_listed_with_its_date(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/fig_one.tex", "done", "planned")
    reviewed(root, "2026-12-21", '"planned"')
    assert problems(tool, root) == []
    assert "fm2: fig:one: says planned; last reviewed 2026-12-21" in notes(tool, root)


@pytest.mark.parametrize("day", ["2026-12-19", "2026-12-24"])
def test_a_review_of_an_earlier_edition_or_of_the_future_does_not_count(tool: ModuleType, root: Path,
                                                                       day: str) -> None:
    edit(root, f"{SRC}/fig_one.tex", "done", "planned")
    reviewed(root, day, '"planned"')
    found = problems(tool, root)
    assert len(found) == 1 and f"reviewed {day}, not between 2026-12-20" in found[0]


def test_a_status_word_added_after_the_review_is_refused(tool: ModuleType, root: Path) -> None:
    edit(root, f"{SRC}/fig_one.tex", "done", "planned; in progress")
    reviewed(root, "2026-12-21", '"planned"')
    assert problems(tool, root) == ["fm2: fig:one: says in progress, which the review of 2026-12-21 did not see"]


# ------------------------------------------------------------------------------------------- the record and the output

@pytest.mark.parametrize("old, new", [
    ('paper = "fm2"', 'paper = "fm1"'), ('schema = "custodes.figures/1"', 'schema = "x"'),
    ('begun = "2026-12-20"', 'begun = "soon"'), ('cited = "gen.py"', 'sited = "gen.py"'),
    ('copy_of = ', 'copyof = '), ('label = "fig:two"', 'label = "fig:one"')])
def test_a_malformed_record_is_an_error_not_a_pass(tool: ModuleType, root: Path, old: str, new: str,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    edit(root, f"{SRC}/figures.toml", old, new)
    assert tool.main(["--root", str(root)]) == 2
    assert "figures check: ERROR" in capsys.readouterr().err


def test_exit_codes_and_last_line(tool: ModuleType, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert tool.main(["--root", str(root)]) == 0
    assert capsys.readouterr().out.endswith("figures check: OK (0 refused)\n")
    (root / "plan_a.md").unlink()
    assert tool.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "REFUSED fm2: fig:one: its source plan_a.md does not exist\n" in out
    assert out.endswith("figures check: REFUSED (1 refused)\n")


# ---------------------------------------------------------------------------------------------- the editions of this tree

def test_the_figures_of_this_tree_pass() -> None:
    r = subprocess.run([sys.executable, str(REPO / "tools" / "figures_check.py")], cwd=REPO, capture_output=True,
                       text=True, timeout=300, stdin=subprocess.DEVNULL, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "does not name the source" not in r.stdout, r.stdout


def test_a_hand_edit_of_a_generated_figure_of_this_tree_is_refused(tool: ModuleType, tmp_path: Path) -> None:
    """The real records, on a copy: every generated drawing of an unreleased edition, each with one digit changed."""
    released = set(tool.released_sources(REPO))
    tried = 0
    for paper in tool.toml_file(REPO / "tools" / "tex2md.toml")["paper"]:
        edition = REPO / paper["src"]
        record = edition / "figures.toml"
        if paper["src"] in released or not record.is_file():
            continue
        copy = tmp_path / paper["id"]
        shutil.copytree(edition, copy)
        for g in (g for e in tool.toml_file(record)["figure"] for g in e.get("generated", [])):
            f = copy / g["file"]
            text = f.read_text(encoding="utf-8")
            at = next(i for i, c in enumerate(text) if c.isdigit() and i > len(text) // 2)
            f.write_text(text[:at] + str((int(text[at]) + 1) % 10) + text[at + 1:], encoding="utf-8")
            problem, _ = tool.generated_problem(REPO, copy, g)
            assert f"{g['file']} differs from its source" in problem
            tried += 1
    if not tried:
        pytest.skip("no unreleased edition with a generated drawing")
