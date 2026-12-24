"""Document housekeeping (docs/plans/DOC_HOUSEKEEPING.md): the status registry and its refresher
(tools/docs_status.py), the lint (tools/docs_lint.py), the page recap check (tools/docs_recaps.py), the build counts
behind \\DocBuildStatus (tools/docs_build.py) and the gate in tools/drafts.py check.

Each of the six properties below is a function run twice: on the real tool, where it must hold, and on a sabotaged
copy of the tool (written under the test's tmp_path, so the sabotage is undone when the test ends), where it must
fail. A sabotage edits one named anchor of the tool's source, and the anchor must occur exactly once, so a
refactor that moves the code makes the sabotage test fail loudly instead of passing vacuously.

  property                                          sabotage
  a status moved without evidence is refused        check skips the evidence-record test
  an unreadable source gives `unknown`              refresh copies the old status when the source is missing
  lint catches a UTC time and passes an MST one     the UTC rule is dropped
  --fix leaves an \\OwnerQuote untouched             --fix edits inside quotes (mask and write guard removed)
  a recap swapped with another page's is flagged    the recap check always passes
  \\DocBuildStatus matches the log                   the build count reads no overfull boxes

The tools are loaded by file path under names outside the beartype claw's packages (as tests/test_drafts.py does).
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
REV19_DRAFTS = REPO / "docs" / "drafts" / "fm"
_REV19_NAME = re.compile(r"FM_3-21_LEAN_rev19_(\d{4}-\d{2}-\d{2})(?:-(\d+))?\.pdf")


def newest_rev19_draft(folder: Path = REV19_DRAFTS) -> Path:
    """The newest filed rev. 19 draft (date, then serial). The recaps source moves with every update of the draft, so
    the test reads the PDF built from it, never a fixed older one (the 19 Dec 2026 cold battery failed here: the test
    named the 18 Dec draft, and the recaps of pages 8 and 24 no longer matched it after the next update)."""
    found: list[tuple[tuple[str, int], Path]] = []
    for p in folder.glob("FM_3-21_LEAN_rev19_*.pdf"):
        m = _REV19_NAME.fullmatch(p.name)
        if m is not None:
            found.append(((m.group(1), int(m.group(2) or 0)), p))
    return max(found)[1] if found else folder / "FM_3-21_LEAN_rev19_absent.pdf"


REV19_PDF = newest_rev19_draft()
REV19_SRC = REPO / "docs" / "manual" / "src" / "fm_rev19"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses resolve their module's annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


status = load(TOOLS / "docs_status.py", "docs_status_under_test")
lint = load(TOOLS / "docs_lint.py", "docs_lint_under_test")
recaps = load(TOOLS / "docs_recaps.py", "docs_recaps_under_test")
build = load(TOOLS / "docs_build.py", "docs_build_under_test")


def sabotaged(tool: str, tmp: Path, name: str, edits: list[tuple[str, str]]) -> ModuleType:
    """A copy of tools/<tool>.py with each anchor (which must occur exactly once) replaced, loaded as a module."""
    src = (TOOLS / f"{tool}.py").read_text(encoding="utf-8")
    for old, new in edits:
        assert src.count(old) == 1, f"sabotage {name!r}: anchor found {src.count(old)} times in {tool}.py: {old!r}"
        src = src.replace(old, new)
    p = tmp / f"{tool}_{name}_sabotage_tmp.py"
    p.write_text(src, encoding="utf-8")
    return load(p, f"{tool}_{name}_sabotage")


def no_gh(argv: list[str]) -> tuple[int, str]:
    return 127, ""


# ---------------------------------------------------------------------------------------------------- registry

REGISTRY = """\
schema = "custodes.docstatus/1"

[[item]]
id = "X1"
label = "item X1"
status = "unknown"
[item.evidence]
kind = "file"
path = "evidence/x1.log"
rules = [
  { status = "done", regex = "X1 finished" },
  { status = "in progress", regex = "X1 started" },
]
"""


def registry(tmp: Path, log: str | None) -> tuple[Path, Path]:
    root = tmp / "proj"
    (root / "evidence").mkdir(parents=True, exist_ok=True)
    reg = root / "status.toml"
    reg.write_text(REGISTRY, encoding="utf-8")
    ev = root / "evidence" / "x1.log"
    if log is not None:
        ev.write_text(log, encoding="utf-8")
    return root, reg


def prop_moved_without_evidence_refused(mod: ModuleType, tmp: Path) -> None:
    root, reg_path = registry(tmp, "10:00 MST X1 started\n")
    reg = mod.load(reg_path)
    mod.refresh(reg, root, True, "2026-12-18 10:00 MST", no_gh)
    assert reg["item"][0]["status"] == "in progress"
    errors, _ = mod.check(reg, root, no_gh)
    assert errors == [], errors
    # moved by hand to "done", without evidence; the source then becomes unreadable where the check runs
    reg["item"][0]["status"] = "done"
    reg_path.write_text(mod.dump(reg), encoding="utf-8")
    (root / "evidence" / "x1.log").unlink()
    errors, _ = mod.check(mod.load(reg_path), root, no_gh)
    assert any("no evidence record" in e for e in errors), errors


def prop_unreadable_source_unknown(mod: ModuleType, tmp: Path) -> None:
    root, reg_path = registry(tmp, "10:00 MST X1 finished\n")
    reg = mod.load(reg_path)
    mod.refresh(reg, root, True, "2026-12-18 10:00 MST", no_gh)
    assert reg["item"][0]["status"] == "done"
    (root / "evidence" / "x1.log").unlink()
    changes = mod.refresh(reg, root, True, "2026-12-18 11:00 MST", no_gh)
    it = reg["item"][0]
    assert it["status"] == "unknown", it
    assert it["record"]["matched"].startswith("unreadable"), it["record"]
    assert [c.new for c in changes] == ["unknown"]
    errors, _ = mod.check(reg, root, no_gh)
    assert any("status unknown" in e for e in errors), errors


def test_status_moved_without_evidence_refused(tmp_path: Path) -> None:
    prop_moved_without_evidence_refused(status, tmp_path)


def test_status_sabotage_check_skips_record(tmp_path: Path) -> None:
    sab = sabotaged("docs_status", tmp_path, "norecord", [
        ('if rec.get("status") != st or not rec.get("matched") or not rec.get("time"):', "if False:")])
    with pytest.raises(AssertionError):
        prop_moved_without_evidence_refused(sab, tmp_path / "s")


def test_status_unreadable_source_unknown(tmp_path: Path) -> None:
    prop_unreadable_source_unknown(status, tmp_path)


def test_status_sabotage_refresh_copies_old_status(tmp_path: Path) -> None:
    sab = sabotaged("docs_status", tmp_path, "copyold", [
        ('return Evidence(UNKNOWN, src, f"unreadable: {type(e).__name__}", False)',
         'return Evidence(str(item["status"]), src, f"unreadable: {type(e).__name__}", False)')])
    with pytest.raises(AssertionError):
        prop_unreadable_source_unknown(sab, tmp_path / "s")


def test_status_no_rule_matched_and_gh_and_json(tmp_path: Path) -> None:
    root, reg_path = registry(tmp_path, "nothing relevant\n")
    reg = status.load(reg_path)
    status.refresh(reg, root, True, "t", no_gh)
    assert reg["item"][0]["status"] == "unknown"
    pr: dict[str, Any] = {"id": "P", "label": "p", "status": "unknown",
                          "evidence": {"kind": "gh_pr", "pr": 7, "rules": [{"status": "done", "state": "MERGED"}]}}
    def merged(argv: list[str]) -> tuple[int, str]:
        return 0, '{"state": "MERGED"}'

    def opened(argv: list[str]) -> tuple[int, str]:
        return 0, '{"state": "OPEN"}'
    assert status.derive(pr, root, no_gh).status == "unknown"
    assert status.derive(pr, root, merged).status == "done"
    assert status.derive(pr, root, opened).status == "unknown"
    (root / "r.json").write_text('{"result": {"verdict": "PASS"}}', encoding="utf-8")
    js: dict[str, Any] = {"id": "J", "label": "j", "status": "unknown",
                          "evidence": {"kind": "json", "path": "r.json", "key": "result.verdict",
                                       "rules": [{"status": "done", "equals": "PASS"}]}}
    assert status.derive(js, root, no_gh).status == "done"
    js["evidence"]["key"] = "result.missing"
    assert status.derive(js, root, no_gh).status == "unknown"


def test_status_registry_committed_is_well_formed() -> None:
    reg = status.load(REPO / "docs" / "manual" / "status.toml")
    for it in reg["item"]:
        assert it["status"] in (*status.VOCABULARY, status.UNKNOWN)
        assert it.get("record", {}).get("status") == it["status"], it["id"]
    assert status.dump(status.load(REPO / "docs" / "manual" / "status.toml")) == \
        (REPO / "docs" / "manual" / "status.toml").read_text(encoding="utf-8")


def test_status_tex(tmp_path: Path) -> None:
    root, reg_path = registry(tmp_path, "X1 finished\n")
    reg = status.load(reg_path)
    status.refresh(reg, root, True, "2026-12-18 10:00 MST", no_gh)
    out = status.write_tex(reg, tmp_path / "out", "status.toml")
    t = (tmp_path / "out" / "status.tex").read_text(encoding="utf-8")
    assert "\\DocStatusItem{X1}{done}{2026-12-18}{item X1}" in t
    assert (tmp_path / "out" / "docstatus.sty").is_file() and len(out) == 2


# ---------------------------------------------------------------------------------------------------- lint

TERMS = lint.load_terms(REPO / "docs" / "manual" / "terms.toml")


def rules_of(text: str, terms: Any = None) -> list[str]:
    return [f.rule for f in lint.lint_text(text, "x.tex", terms or TERMS)]


def prop_lint_utc(mod: ModuleType) -> None:
    terms = mod.load_terms(REPO / "docs" / "manual" / "terms.toml")
    bad = [f for f in mod.lint_text("The battery started 19:55 UTC on 16 December 2026.\n", "x.tex", terms)
           if f.rule == "mst"]
    assert len(bad) == 1 and bad[0].replacement == "12:55 MST", bad
    assert [f for f in mod.lint_text("The battery started 12:55 MST on 16 December 2026.\n", "x.tex", terms)
            if f.level == "ERROR"] == []


def test_lint_catches_utc_passes_mst() -> None:
    prop_lint_utc(lint)


def test_lint_sabotage_drop_utc_rule(tmp_path: Path) -> None:
    sab = sabotaged("docs_lint", tmp_path, "noutc", [
        ('r"(?<![\\d:T])((?:" + TIME + SEP + r"?)+?)\\s*~?UTC\\b"', 'r"(?!x)x"')])
    with pytest.raises(AssertionError):
        prop_lint_utc(sab)


def test_lint_rules() -> None:
    assert rules_of("from 3:24 to 4:31 PM Arizona time.") == ["mst"]
    f = [x for x in lint.lint_text("from 3:24 to 4:31 PM Arizona time.", "x", TERMS)][0]
    assert f.replacement == "15:24 to 16:31 MST"
    assert rules_of("(15:39, 15:51 and 16:03 UTC)") == ["mst"]
    assert lint.lint_text("(15:39, 15:51 and 16:03 UTC)", "x", TERMS)[0].replacement == "08:39, 08:51 and 09:03 MST"
    assert lint.lint_text("at 03:10 UTC", "x", TERMS)[0].replacement is None   # crosses midnight: by hand
    assert rules_of("published at 10:05:59, then") == ["mst"]
    assert rules_of("from 07:42 to 08:26 MST") == []
    assert rules_of("a stamp 2026-12-18T16:49:16-07:00 in a log") == []
    assert rules_of("one---two") == ["em-dash"]
    assert rules_of("one \u2014 two") == ["em-dash"]
    assert rules_of("if you run it") == ["second-person"]
    assert rules_of("Build the rope bridge so that you don't waste the concrete") == []
    assert rules_of("a rocket \U0001F680 here") == ["emoji"]
    assert rules_of("the colour of it") == ["british"]
    assert rules_of("\\lean{PhysCheck.colour_flat} and sm_colour_inequiv") == []
    assert rules_of("\\code{19:55 UTC} and $a---b$ % 19:55 UTC you\n") == []
    assert rules_of("merged as pull request 63.") == ["term"]
    assert rules_of("merged as pull request~63.") == []
    assert rules_of("SymPy re-check: 1121 PASS, 0 FAIL.") == ["number"]
    assert rules_of("on 18 December 2026 in 2026") == []
    assert rules_of("in 638 s at a peak") == ["number"]
    assert rules_of("see the next section") == ["xref"]
    assert rules_of("\\\\[6pt] then 19:55 UTC") == ["mst"]   # a line break with spacing is not display math
    assert rules_of("\\OwnerQuote{an unregistered quote}") == ["quote-altered"]
    assert rules_of("\\OwnerQuote{Build the rope bridge so that you don't waste the concrete}") == []


QUOTED = "it ended at 21:08 UTC with PASS 32, FAIL 0, 1440 mutants and the colour grey"


def quote_terms(mod: ModuleType, tmp: Path) -> Any:
    t = (REPO / "docs" / "manual" / "terms.toml").read_text(encoding="utf-8")
    p = tmp / "terms.toml"
    p.write_text(t + f'\n[[quote]]\ntext = "{QUOTED}"\nsource = "test"\n', encoding="utf-8")
    return mod.load_terms(p)


def prop_fix_leaves_quote(mod: ModuleType, tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    terms = quote_terms(mod, tmp)
    text = f"Outside: {QUOTED}.\n\\OwnerQuote{{{QUOTED}}}\n"
    try:
        new, n = mod.apply_fixes(text, mod.lint_text(text, "x.tex", terms))
    except mod.SetupError:
        new, n = text, 0   # refusing to write is also safe
    assert n > 0 or new == text
    assert f"\\OwnerQuote{{{QUOTED}}}" in new, new
    assert "Outside: it ended at 14:08 MST with 32 PASS, 0 FAIL, 1,440 mutants and the color gray." in new, new
    assert [f for f in mod.lint_text(new, "x.tex", terms) if f.rule == "quote-altered"] == []


def test_lint_fix_leaves_owner_quote(tmp_path: Path) -> None:
    prop_fix_leaves_quote(lint, tmp_path)


def test_lint_sabotage_fix_edits_inside_quotes(tmp_path: Path) -> None:
    sab = sabotaged("docs_lint", tmp_path, "quotes", [
        ("    spans.extend(quote_spans(text))   # an owner quote is never checked or fixed except by quote-altered\n",
         ""),
        ("    if before != after:\n", "    if False:\n")])
    with pytest.raises(AssertionError):
        prop_fix_leaves_quote(sab, tmp_path / "s")


def test_lint_cli_fix_on_files(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.tex").write_text("ran 19:55 UTC; in 638 s; one---two\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(TOOLS / "docs_lint.py"), str(src), "--fix"], capture_output=True,
                       text=True, check=False)
    assert r.returncode == 1, r.stdout   # the em dash is an error --fix cannot fix
    assert (src / "a.tex").read_text(encoding="utf-8") == "ran 12:55 MST; in 638~s; one---two\n"
    assert "1 error(s)" in r.stdout and "2 fix(es) applied" in r.stdout, r.stdout


# ---------------------------------------------------------------------------------------------------- recaps

PAGES = {
    1: "Strategic games: the prisoner's dilemma and matching pennies drawn as best responses.\nPage recap. x",
    2: "Linear programs: the simplex method, dual certificates, Farkas infeasibility witnesses.\nPage recap. y",
}
RECAPS = {1: "Two classic games drawn as best responses: the prisoner's dilemma and matching pennies.",
          2: "Linear programs get dual certificates and Farkas witnesses of infeasibility."}


def prop_recap_swap_flagged(mod: ModuleType, rec: dict[int, str], pages: dict[int, str], a: int, b: int) -> None:
    assert [f.page for f in mod.check(rec, pages)] == [], "the true recaps must pass"
    swapped = dict(rec)
    swapped[a], swapped[b] = rec[b], rec[a]
    assert sorted(f.page for f in mod.check(swapped, pages)) == sorted([a, b])


def test_recap_swap_flagged_synthetic() -> None:
    pages = {k: recaps.strip_footer(v) for k, v in PAGES.items()}
    prop_recap_swap_flagged(recaps, RECAPS, pages, 1, 2)


def test_recap_sabotage_always_pass(tmp_path: Path) -> None:
    sab = sabotaged("docs_recaps", tmp_path, "alwayspass", [("        if cov < threshold:\n", "        if False:\n")])
    pages = {k: sab.strip_footer(v) for k, v in PAGES.items()}
    with pytest.raises(AssertionError):
        prop_recap_swap_flagged(sab, RECAPS, pages, 1, 2)


@pytest.mark.skipif(shutil.which("pdftotext") is None or not REV19_PDF.is_file(), reason="needs pdftotext")
def test_recap_swap_flagged_on_the_rev19_draft() -> None:
    rec = recaps.recaps_of(REV19_SRC / "page_recaps.tex")
    pages = recaps.pdf_pages(REV19_PDF)
    pick = {k: rec[k] for k in (8, 24)}   # the Kan band and the two classic games
    prop_recap_swap_flagged(recaps, pick, pages, 8, 24)


# Where the items that page recaps name begin and end in the manual: the name, as a pattern of the recap's words, with
# the first and the last words of the item's own text. The words are read from the built draft, so a new page break needs
# no change here; a rewritten passage does. On 23 December 2026 four rewritten recaps named something that stood on
# another page, and two more did after new rows had moved the text on: the check of key terms above accepts a recap whose
# other half fits.
RECAP_ITEMS = {
    r"updates record": ("Updates since the 60-page draft (19", "publish check for warm releases"),
    r"feature audit": ("The feature audit refuses to write", "The feature audit refuses to write"),
    r"erratum E11": ("Rev. 18 erratum E11 amended", "Rev. 18 erratum E11 amended"),
    r"readiness fixes": ("Two blockers from the v0.1.8.2 readiness audit", "Two blockers from the v0.1.8.2 readiness audit"),
    r"publication of v0\.1\.8\.2": ("v0.1.8.2 published to PyPI from a stale commit",
                                    "v0.1.8.2 published to PyPI from a stale commit"),
    r"doctrine of minimal-to-zero trust": ("An expedition into unmapped mathematics cannot afford",
                                           "is a map of where not to build"),
    r"learning loop: a guess that is good enough": ("The rope bridge has a second use", "a guess that is good enough to try"),
    r"snapped to an exact grid": ("The tools then snap it to", "nothing they produce is believed until step 4"),
    r"three rungs": ("Three rungs, each built with the one below", "The three rungs (concept)"),
    r"what accumulates": ("What accumulates, and where", "the tools it now improves"),
    r"release roadmap": ("Released (in the order of work)", "the merged pull requests and docs/plans."),
    r"families v0\.1\.8\.1 shipped": ("F3b Social-choice impossibility by SAT (v0.1.8.1",
                                      "the 60/40 example and the three fair coins"),
    r"v0\.1\.8\.2(?= and |\.$)": ("v0.1.8.2: a plain install that works without a clone (",
                                  "custodiet setup lean online (its duration"),
    r"corrected editions": ("The corrected editions of the four benchmark papers (page", "merged through pull request 87"),
    r"iteration-time plan": ("The iteration-time plan: no mathematics is checked twice", "cost never silently redefines compliance"),
    r"shared packages": ("P3, one build of the shared mathematics", "keyed by its lake-manifest.json"),
    r"battery work": ("P5, battery structure and a time gate", "time_lost_s in every incident are"),
    r"random audits": ("P7, random audits of certified declarations", "the defective fraction is"),
    r"release rule with its amendment": ("Release reuse. The owner's ruling of 18 December", "none has done so yet"),
    r"owner's decisions": ("The owner's decisions (18 December 2026). Approved", "cost never silently redefines compliance"),
    r"phase-line addressing": ("Phase-line addressing for the Cert Library of Alexandria (plan", "Hazards when the name is the address"),
}


def squeezed(text: str) -> str:
    """The text without what a new line break changes (blanks, hyphens) and without the watermark's letters, which
    pdftotext puts on lines of their own between two lines of the page."""
    kept = re.sub(r"(?m)^\s*[A-Za-z]{1,3}\s*$", "", text.replace("\u2019", "'"))
    return re.sub(r"[\s-]+", "", kept)


def page_with(words: str, flat: dict[int, str]) -> int:
    found = [n for n, text in flat.items() if squeezed(words) in text]
    assert len(found) == 1, f"{words!r} stands on pages {found}; RECAP_ITEMS needs words that stand on one page"
    return found[0]


def recap_items(rec: dict[int, str], pages: dict[int, str], items: dict[str, tuple[str, str]]) -> list[tuple[int, str, bool]]:
    """Each item a recap names, with whether that is right: the page lies between the item's first and last page; "the
    start of" the item is said on its first page, "the last of" it and "concluded" on its last, "continued" after its
    first."""
    flat = {n: squeezed(text) for n, text in pages.items()}
    out: list[tuple[int, str, bool]] = []
    for name, (begins, ends) in items.items():
        first, last = page_with(begins, flat), page_with(ends, flat)
        form = re.compile(rf"(?i)\b(?:(?P<at>start|last) (?:of )?(?:the )?)?{name}(?P<then> concluded| continued)?")
        for n, recap in rec.items():
            for m in form.finditer(" ".join(recaps.plain(recap).split())):
                at, then = (m["at"] or "").lower(), (m["then"] or "").strip().lower()
                right = (first <= n <= last and (at != "start" or n == first) and (at != "last" or n == last)
                         and (then != "concluded" or n == last) and (then != "continued" or n > first))
                out.append((n, m[0], right))
    return out


BOOK = {4: "here the record begins", 5: "its middle", 6: "here the record ends", 25: "another matter",
        26: "here the plain in-\n AF\nstall begins", 27: "here the plain install ends; the corrected drafts",
        29: "one shared build", 30: "the audits"}
BOOK_ITEMS = {
    r"updates record": ("here the record begins", "here the record ends"),
    r"v0\.1\.8\.2(?= and |\.$)": ("here the plain install begins", "here the plain install ends"),
    r"corrected editions": ("the corrected drafts", "the corrected drafts"),
    r"shared packages": ("one shared build", "one shared build"),
}


@pytest.mark.parametrize("page, recap, right", [
    # the four recaps of 23 December, as they stood
    (5, "The updates record concluded: the feature audit and the publication of v0.1.8.2 in error with its yank.", [False]),
    (25, "Arrow's base case, the families v0.1.8.1 shipped, and the start of v0.1.8.2.", [False]),
    (26, "Then v0.1.8.2 and its items, and the corrected editions of the benchmark papers.", [True, False]),
    (30, "The iteration-time plan continued: shared packages, the battery optimizations, random audits.", [False]),
    # each word that says where in the item the page lies, on the right page and on a wrong one inside the item
    (5, "The updates record continued: the feature audit.", [True]),
    (6, "The updates record concluded: the release.", [True]),
    (5, "Updates record concluded.", [False]),
    (4, "The updates record continued.", [False]),
    (4, "The start of the updates record: what changed.", [True]),
    (5, "The start of the updates record: what changed.", [False]),
    (6, "The last of the updates record.", [True]),
    (5, "The last of the updates record.", [False]),
    (27, "The corrected editions and the end of the items.", [True]),
    (29, "One build: shared packages.", [True]),
    (27, "The certificate library and the full v0.1.8.2 battery.", []),
])
def test_recap_items_are_compared_with_their_pages(page: int, recap: str, right: list[bool]) -> None:
    assert [ok for _, _, ok in recap_items({page: recap}, BOOK, BOOK_ITEMS)] == right


@pytest.mark.parametrize("words", ["here the record goes on", "here the"])
def test_recap_item_whose_words_are_not_on_one_page_is_an_error(words: str) -> None:
    with pytest.raises(AssertionError, match="stand on one page"):
        recap_items({5: "The updates record."}, BOOK, {"updates record": (words, "here the record ends")})


@pytest.mark.skipif(shutil.which("pdftotext") is None or not REV19_PDF.is_file(), reason="needs pdftotext")
def test_recaps_of_the_rev19_draft_name_what_stands_on_their_page() -> None:
    found = recap_items(recaps.recaps_of(REV19_SRC / "page_recaps.tex"), recaps.pdf_pages(REV19_PDF), RECAP_ITEMS)
    assert [f"page {n}: {words}" for n, words, ok in found if not ok] == []
    assert len(found) >= 12, f"only {len(found)} items are named by a recap; RECAP_ITEMS no longer fits the recaps"


def test_newest_rev19_draft_is_the_last_by_date_then_serial(tmp_path: Path) -> None:
    for n in ("2026-12-18-2", "2026-12-19", "2026-12-19-9", "2026-12-19-10", "2026-12-17-30"):
        (tmp_path / f"FM_3-21_LEAN_rev19_{n}.pdf").write_bytes(b"%PDF")
    (tmp_path / "FM_3-21_LEAN_rev19_notes.pdf").write_bytes(b"%PDF")   # not a dated draft
    assert newest_rev19_draft(tmp_path).name == "FM_3-21_LEAN_rev19_2026-12-19-10.pdf"
    assert not newest_rev19_draft(tmp_path / "none").is_file()


def test_recap_footer_is_not_evidence() -> None:
    page = "Unrelated body text about kernels.\nPage recap. Two classic games drawn as best responses.\n"
    assert [f.page for f in recaps.check({1: RECAPS[1]}, {1: recaps.strip_footer(page)})] == [1]


# ---------------------------------------------------------------------------------------------------- build counts

def test_build_counts_from_a_wrapped_log() -> None:
    long_name = "/tmp/" + "x" * 60 + "/doc.pdf"
    line = f"Output written on {long_name} (12 pages, 345 bytes)."
    wrapped = "\n".join(line[i:i + 79] for i in range(0, len(line), 79))
    log = ("LaTeX Warning: Reference `a' on page 3 undefined on input line 5.\n"
           "Overfull \\hbox (1.0pt too wide) in paragraph\nOverfull \\vbox (2pt too high)\n"
           "Package docstatus Warning: Status id `N9' undefined on input line 7.\n" + wrapped + "\n")
    c = build.log_counts(log)
    assert (c.pages, c.errors, c.undefined, c.overfull) == (12, 0, 2, 2)
    assert build.verify(build.docbuild_tex(c, "t"), log) == []
    assert build.verify(build.docbuild_tex(build.Counts(11, 0, 2, 2), "t"), log) == ["pages: stated 11, log 12"]


DOC = r"""\documentclass{article}
\usepackage{docstatus}
\begin{document}
Status of X1: \Status{X1}. Missing: \Status{NOPE}.

\noindent\hbox to 2cm{\vrule width 5cm height 1pt\hfil}

\newpage
Build: \DocBuildStatus.
\end{document}
"""


def prop_docbuildstatus_matches_log(mod: ModuleType, tmp: Path) -> None:
    work = tmp / "work"
    work.mkdir(parents=True)
    root, reg_path = registry(tmp, "X1 finished\n")
    reg = status.load(reg_path)
    status.refresh(reg, root, True, "2026-12-18 10:00 MST", no_gh)
    status.write_tex(reg, work, "status.toml")
    (work / "doc.tex").write_text(DOC, encoding="utf-8")
    exe = shutil.which("pdflatex")
    assert exe is not None

    def run_pass() -> None:
        subprocess.run([exe, "-interaction=nonstopmode", "doc.tex"], cwd=work, capture_output=True, check=False)
    run_pass()
    counts = mod.fixed_point(work, "doc", run_pass, "2026-12-18 10:00 MST")
    log = (work / "doc.log").read_text(encoding="utf-8", errors="replace")
    # independent of the tool: pdfinfo's pages and the log's own Overfull lines
    pages = int(subprocess.run(["pdfinfo", str(work / "doc.pdf")], capture_output=True, text=True,
                               check=True).stdout.split("Pages:")[1].split()[0])
    overfull = sum(1 for ln in log.splitlines() if ln.startswith("Overfull \\"))
    assert (counts.pages, counts.overfull, counts.undefined) == (pages, overfull, 1), (counts, pages, overfull)
    assert overfull == 1 and pages == 2
    text = subprocess.run(["pdftotext", str(work / "doc.pdf"), "-"], capture_output=True, text=True,
                          check=True).stdout
    assert " ".join(text.split()).count(f"{pages} pages, 0 errors, 1 undefined references and {overfull} overfull") \
        == 1, text


needs_tex = pytest.mark.skipif(not all(shutil.which(t) for t in ("pdflatex", "pdfinfo", "pdftotext")),
                               reason="needs pdflatex and poppler-utils")


@needs_tex
def test_docbuildstatus_matches_log(tmp_path: Path) -> None:
    prop_docbuildstatus_matches_log(build, tmp_path)


@needs_tex
def test_docbuildstatus_sabotage_no_overfull(tmp_path: Path) -> None:
    sab = sabotaged("docs_build", tmp_path, "nooverfull", [
        ('overfull = len(re.findall(r"^Overfull \\\\[hv]box", log, re.M))', "overfull = 0")])
    with pytest.raises(AssertionError):
        prop_docbuildstatus_matches_log(sab, tmp_path / "s")


# ---------------------------------------------------------------------------------------------------- drafts gate

STAMPED = ("\\documentclass{article}\n\\usepackage{draftwatermark}\n\\SetWatermarkText{DRAFT, pending audits}\n"
           "\\usepackage{docstatus}\n\\begin{document}\n{body}\n\\end{document}\n")
GROUPS = '[[group]]\nname = "fm"\nfolder = "fm"\ndescription = "fm"\nsources = ["docs/manual/src/*/*.tex"]\n'


def draft_project(tmp: Path, body: str, log: str | None) -> Path:
    root = tmp / "proj"
    (root / "docs" / "drafts").mkdir(parents=True)
    (root / "docs" / "drafts" / "groups.toml").write_text(GROUPS, encoding="utf-8")
    src = root / "docs" / "manual" / "src" / "fm_rev99"
    src.mkdir(parents=True)
    (src / "fm_rev99.tex").write_text(STAMPED.replace("{body}", body), encoding="utf-8")
    shutil.copyfile(REPO / "docs" / "manual" / "terms.toml", root / "docs" / "manual" / "terms.toml")
    (root / "docs" / "manual" / "status.toml").write_text(REGISTRY, encoding="utf-8")
    (root / "evidence").mkdir()
    if log is not None:
        (root / "evidence" / "x1.log").write_text(log, encoding="utf-8")
    subprocess.run([sys.executable, str(TOOLS / "docs_status.py"), "--root", str(root), "refresh", "--write"],
                   capture_output=True, check=False)
    return root


def drafts_check(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(TOOLS / "drafts.py"), "--root", str(root), "check"],
                          capture_output=True, text=True, check=False)


def test_drafts_check_passes_a_clean_adopted_draft(tmp_path: Path) -> None:
    r = drafts_check(draft_project(tmp_path, "X1 is \\Status{X1}; built 12:55 MST.", "X1 finished\n"))
    assert r.returncode == 0, r.stdout


def test_drafts_check_fails_lint_error(tmp_path: Path) -> None:
    r = drafts_check(draft_project(tmp_path, "built 19:55 UTC, so you see.", "X1 finished\n"))
    assert r.returncode == 1 and "mst" in r.stdout and "second-person" in r.stdout, r.stdout


def test_drafts_check_fails_unknown_status(tmp_path: Path) -> None:
    r = drafts_check(draft_project(tmp_path, "X1 is \\Status{X1}.", None))
    assert r.returncode == 1 and "status registry: X1: status unknown" in r.stdout, r.stdout


def test_drafts_check_ignores_a_draft_that_has_not_adopted(tmp_path: Path) -> None:
    root = draft_project(tmp_path, "built 19:55 UTC.", None)
    tex = root / "docs" / "manual" / "src" / "fm_rev99" / "fm_rev99.tex"
    tex.write_text(tex.read_text(encoding="utf-8").replace("\\usepackage{docstatus}\n", ""), encoding="utf-8")
    r = drafts_check(root)
    assert r.returncode == 0, r.stdout


def test_property_functions_are_callable() -> None:
    fns: list[Callable[..., None]] = [prop_moved_without_evidence_refused, prop_unreadable_source_unknown,
                                      prop_lint_utc, prop_fix_leaves_quote, prop_recap_swap_flagged,
                                      prop_docbuildstatus_matches_log]
    assert len(fns) == 6
