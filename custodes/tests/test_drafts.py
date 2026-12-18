"""tools/drafts.py: register (copy, record, idempotence, supersede), register-built (the post-build step), the
stamp detector, each failure of `check` on a temporary project tree, and a sabotage run: a copy of the tool with
one check disabled must fail that check's test.

DRAFTS_TOOL points the tests at another copy of the tool (used by the sabotage tests).
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TOOL = Path(os.environ.get("DRAFTS_TOOL", Path(__file__).resolve().parents[1] / "tools" / "drafts.py"))


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("drafts_under_test", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


drafts = _load()

GROUPS = """\
[[group]]
name = "fm"
folder = "fm"
description = "Field Manual"
sources = ["docs/manual/src/fm_rev*/*.tex"]

[[group]]
name = "papers"
folder = "papers"
description = "papers"
sources = ["docs/explainer/*.tex"]

[[group]]
name = "reviews"
folder = "reviews"
description = "reviews"
sources = ["docs/status/*"]
"""

STAMPED = ("\\documentclass{article}\n\\usepackage{draftwatermark}\n"
           "\\SetWatermarkText{DRAFT, pending audits and checks}\n\\begin{document}x\\end{document}\n")
PLAIN = "\\documentclass{article}\n\\begin{document}See the plan (DRAFT; docs/plans).\\end{document}\n"


def tree(tmp: Path) -> Path:
    """A minimal project: groups, a released edition (unstamped), a tex2md recipe."""
    root = tmp / "proj"
    (root / "docs" / "drafts").mkdir(parents=True)
    (root / "docs" / "drafts" / "groups.toml").write_text(GROUPS, encoding="utf-8")
    rel_src = root / "docs" / "manual" / "src" / "fm_rev18"
    rel_src.mkdir(parents=True)
    (rel_src / "fm_rev18.tex").write_text(PLAIN, encoding="utf-8")
    (root / "docs" / "manual" / "errata").mkdir(parents=True)
    (root / "docs" / "manual" / "errata" / "released.toml").write_text(
        '[[edition]]\npaper = "fm18"\nsrc = "docs/manual/src/fm_rev18"\n', encoding="utf-8")
    (root / "tools").mkdir()
    (root / "tools" / "tex2md.toml").write_text(
        '[[paper]]\nid = "fm19"\nsrc = "docs/manual/src/fm_rev19"\nmain = "fm_rev19.tex"\n'
        'pdf = "docs/manual/FM_3-21_LEAN_rev19.pdf"\n', encoding="utf-8")
    return root


def pdf(path: Path, body: bytes = b"one") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.5\n" + body + b"\n%%EOF\n")
    return path


def manifest(root: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = drafts.parse_toml(
        (root / "docs" / "drafts" / "MANIFEST.toml").read_text(encoding="utf-8")).get("draft", [])
    return data


def run(root: Path, *args: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(TOOL), "--root", str(root), *args], capture_output=True, text=True,
                       check=False)
    return r.returncode, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ the stamp

@pytest.mark.parametrize(("tex", "want"), [
    (STAMPED, True),
    ("\\usepackage[text={DRAFT: machine review, pending author review}]{draftwatermark}\n", True),
    ("\\usepackage{eso-pic}\n\\AddToShipoutPictureFG{\\put(0,0){\\textbf{DRAFT, pending audits and checks}}}\n",
     True),
    (PLAIN, False),
    ("\\usepackage{draftwatermark}\n\\SetWatermarkText{CONFIDENTIAL}\n", False),
    ("% \\usepackage{draftwatermark}\n% \\SetWatermarkText{DRAFT}\n", False),
    ("\\SetWatermarkText{DRAFT}\n", False),  # no draftwatermark package: no stamp is drawn
])
def test_stamp_detected_from_the_source(tex: str, want: bool) -> None:
    assert drafts.is_stamped(tex) is want


# ------------------------------------------------------------------------------------------------ register

def test_register_copies_and_records(tmp_path: Path) -> None:
    root = tree(tmp_path)
    src = pdf(tmp_path / "out" / "corrected.pdf")
    code, out = run(root, "register", str(src), "--group", "papers", "--subdir", "nlemmas13", "--stem", "nlemmas13",
                    "--version", "cr1", "--source", "rewrite/corrected.tex", "--date", "2026-12-18")
    assert code == 0, out
    filed = root / "docs" / "drafts" / "papers" / "nlemmas13" / "nlemmas13_cr1.pdf"
    assert filed.read_bytes() == src.read_bytes()
    [e] = manifest(root)
    assert e["path"] == "docs/drafts/papers/nlemmas13/nlemmas13_cr1.pdf"
    assert (e["group"], e["version"], e["date"], e["source"]) == ("papers", "cr1", "2026-12-18",
                                                                  "rewrite/corrected.tex")
    assert e["sha256"] == drafts.sha256(src) and "superseded_by" not in e
    assert run(root, "check")[0] == 0


def test_register_same_sha_is_a_noop(tmp_path: Path) -> None:
    root = tree(tmp_path)
    src = pdf(tmp_path / "a.pdf")
    assert run(root, "register", str(src), "--group", "reviews", "--version", "v1")[0] == 0
    before = (root / "docs" / "drafts" / "MANIFEST.toml").read_bytes()
    code, out = run(root, "register", str(src), "--group", "reviews", "--version", "v2")
    assert code == 0 and "already registered" in out
    assert (root / "docs" / "drafts" / "MANIFEST.toml").read_bytes() == before
    assert not (root / "docs" / "drafts" / "reviews" / "a_v2.pdf").exists()


def test_newer_version_supersedes_the_old(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert run(root, "register", str(pdf(tmp_path / "x" / "fm.pdf", b"v1")), "--group", "fm", "--version", "d1")[0] == 0
    assert run(root, "register", str(pdf(tmp_path / "y" / "fm.pdf", b"v2")), "--group", "fm", "--version", "d2")[0] == 0
    old, new = manifest(root)
    assert (root / old["path"]).is_file() and (root / new["path"]).is_file()
    assert old["superseded_by"] == new["path"] == "docs/drafts/fm/fm_d2.pdf"
    assert "superseded_by" not in new


def test_filed_draft_is_never_overwritten(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert run(root, "register", str(pdf(tmp_path / "x" / "r.pdf", b"1")), "--group", "fm", "--version", "a")[0] == 0
    code, out = run(root, "register", str(pdf(tmp_path / "y" / "r.pdf", b"2")), "--group", "fm", "--version", "a")
    assert code == 1 and "superseded, not edited" in out
    assert (root / "docs" / "drafts" / "fm" / "r_a.pdf").read_bytes().endswith(b"1\n%%EOF\n")


def test_same_day_rebuild_gets_a_numbered_version(tmp_path: Path) -> None:
    root = tree(tmp_path)
    for body in (b"1", b"2"):
        assert run(root, "register", str(pdf(tmp_path / body.decode() / "r.pdf", body)), "--group", "fm",
                   "--date", "2026-12-18")[0] == 0
    assert [e["version"] for e in manifest(root)] == ["2026-12-18", "2026-12-18-2"]


def test_unknown_group_is_a_setup_error(tmp_path: Path) -> None:
    root = tree(tmp_path)
    code, out = run(root, "register", str(pdf(tmp_path / "a.pdf")), "--group", "nope")
    assert code == 2 and "not declared" in out


# ------------------------------------------------------------------------------------------------ register-built

def test_register_built_files_a_stamped_build_in_its_group(tmp_path: Path) -> None:
    root = tree(tmp_path)
    tex = root / "docs" / "explainer" / "gluing.tex"
    tex.parent.mkdir(parents=True)
    tex.write_text(STAMPED, encoding="utf-8")
    pdf(tex.with_suffix(".pdf"))
    code, out = run(root, "register-built", str(tex), "--version", "r9")
    assert code == 0, out
    [e] = manifest(root)
    assert (e["path"], e["group"], e["source"]) == ("docs/drafts/papers/gluing_r9.pdf", "papers",
                                                    "docs/explainer/gluing.tex")
    assert run(root, "check")[0] == 0


def test_register_built_leaves_an_unstamped_build_alone(tmp_path: Path) -> None:
    root = tree(tmp_path)
    tex = root / "docs" / "manual" / "src" / "fm_rev18" / "fm_rev18.tex"
    pdf(tex.with_suffix(".pdf"))
    code, out = run(root, "register-built", str(tex))
    assert code == 0 and "nothing to file" in out
    assert not (root / "docs" / "drafts" / "MANIFEST.toml").exists()


def test_register_built_refuses_a_stamped_source_with_no_group(tmp_path: Path) -> None:
    root = tree(tmp_path)
    tex = root / "elsewhere" / "note.tex"
    tex.parent.mkdir()
    tex.write_text(STAMPED, encoding="utf-8")
    pdf(tex.with_suffix(".pdf"))
    code, out = run(root, "register-built", str(tex))
    assert code == 1 and "matches no group" in out


# ------------------------------------------------------------------------------------------------ check failures

def test_check_passes_on_a_clean_tree(tmp_path: Path) -> None:
    code, out = run(tree(tmp_path), "check")
    assert code == 0 and "OK" in out, out


def _stamped_fm19(root: Path) -> Path:
    tex = root / "docs" / "manual" / "src" / "fm_rev19" / "fm_rev19.tex"
    tex.parent.mkdir(parents=True)
    tex.write_text(STAMPED, encoding="utf-8")
    return tex


def test_check_fails_on_unregistered_stamped_build(tmp_path: Path) -> None:
    root = tree(tmp_path)
    tex = _stamped_fm19(root)
    pdf(tex.with_suffix(".pdf"))
    code, out = run(root, "check")
    assert code == 1 and "docs/manual/src/fm_rev19/fm_rev19.pdf: built from the DRAFT-stamped" in out, out
    assert run(root, "register-built", str(tex))[0] == 0
    assert run(root, "check")[0] == 0


def test_check_fails_on_unregistered_recipe_output(tmp_path: Path) -> None:
    root = tree(tmp_path)
    _stamped_fm19(root)
    pdf(root / "docs" / "manual" / "FM_3-21_LEAN_rev19.pdf")  # the tex2md recipe's output, away from the source
    code, out = run(root, "check")
    assert code == 1 and "docs/manual/FM_3-21_LEAN_rev19.pdf: built from the DRAFT-stamped" in out, out


def test_check_fails_on_sha_mismatch(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert run(root, "register", str(pdf(tmp_path / "a.pdf")), "--group", "reviews", "--version", "v1")[0] == 0
    (root / "docs" / "drafts" / "reviews" / "a_v1.pdf").write_bytes(b"%PDF-1.5\nedited\n%%EOF\n")
    code, out = run(root, "check")
    assert code == 1 and "a_v1.pdf: sha256 does not match" in out, out


def test_check_fails_on_stamped_released_source(tmp_path: Path) -> None:
    root = tree(tmp_path)
    (root / "docs" / "manual" / "src" / "fm_rev18" / "fm_rev18.tex").write_text(STAMPED, encoding="utf-8")
    code, out = run(root, "check")
    assert code == 1 and "fm_rev18.tex: source of a released edition" in out, out


def test_check_fails_on_missing_listed_file(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert run(root, "register", str(pdf(tmp_path / "a.pdf")), "--group", "reviews", "--version", "v1")[0] == 0
    (root / "docs" / "drafts" / "reviews" / "a_v1.pdf").unlink()
    code, out = run(root, "check")
    assert code == 1 and "a_v1.pdf: listed in docs/drafts/MANIFEST.toml but does not exist" in out, out


def test_word_draft_in_a_released_source_is_not_a_stamp(tmp_path: Path) -> None:
    root = tree(tmp_path)  # fm_rev18.tex says "DRAFT" in its text, as the real rev. 18 does
    assert run(root, "check")[0] == 0


# ------------------------------------------------------------------------------------------------ sabotage

SABOTAGE = {
    "test_check_fails_on_unregistered_stamped_build": ("if sha256(root / b) not in known:", "if False:"),
    "test_check_fails_on_sha_mismatch": ("elif sha256(p) != d[\"sha256\"]:", "elif False:"),
    "test_check_fails_on_stamped_released_source": ("if src.startswith(folder + \"/\"):", "if False:"),
    "test_check_fails_on_missing_listed_file": ("if not p.is_file():", "if False:"),
}


def _pytest_against(tool: Path, test: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, DRAFTS_TOOL=str(tool), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(Path(__file__)),
                           "-k", test], capture_output=True, text=True, check=False, env=env,
                          cwd=Path(__file__).resolve().parents[1])


@pytest.mark.skipif("DRAFTS_TOOL" in os.environ, reason="already running against a copy")
@pytest.mark.parametrize("test", sorted(SABOTAGE))
def test_sabotaged_check_fails_its_test(tmp_path: Path, test: str) -> None:
    old, new = SABOTAGE[test]
    text = TOOL.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"sabotage target not unique: {old}"
    intact = tmp_path / "intact" / "drafts.py"
    broken = tmp_path / "broken" / "drafts.py"
    for p, t in ((intact, text), (broken, text.replace(old, new))):
        p.parent.mkdir()
        p.write_text(t, encoding="utf-8")
    good = _pytest_against(intact, test)
    assert good.returncode == 0, good.stdout[-2000:]  # the harness itself passes on an intact copy
    bad = _pytest_against(broken, test)
    assert bad.returncode == 1 and "1 failed" in bad.stdout, bad.stdout[-2000:]
