# Document housekeeping

Owner's request, 18 December 2026: "auto update those housekeeping things". The rev. 19 cleanup scan found 113
issues, almost all of kinds a machine can catch or keep current: stale status (31), clock times not in MST,
number, date and terminology variants, plain-text cross-references, page recaps that no longer match their page,
and a stale page count in `\DocBuildStatus`. This plan replaces the manual scan with a path that runs on every
build and gates every adopted draft.

## The path

1. **Evidence.** Every status the manual prints has a source a machine can read: a file and a regex (a progress
   log, a Lean `#print axioms` dump, a result report), a JSON key of a result file, or the state of a pull
   request (`gh pr view N --json state`). The source and the rules that map it to a status are declared once,
   in the item's `[item.evidence]` table.
2. **Refresh.** `python tools/docs_status.py refresh` reads every source and proposes the status it supports;
   `--write` applies the proposals. Each change records its evidence in `[item.record]`: the source, the matched
   text (the whole line of the last match, so the latest line of a log) and the time in MST. The rule: a status
   only moves when evidence supports the new value. A source that is missing or unreadable, or that matches no
   rule, makes the item `unknown`; the old status is never carried over and never guessed.
3. **Registry.** `docs/manual/status.toml` (schema `custodes.docstatus/1`) is the single source of truth. Each
   `[[item]]` has an id, a label, a status from one vocabulary (done, in progress, planned, prepared, blocked;
   `unknown` when the evidence supports none), the time it last changed, the evidence declaration and the
   record. The file is written by the refresher, never by hand: a hand-edited status has no matching record and
   is refused.
4. **Macros.** `tools/tex/docstatus.sty` prints from generated files: `\Status{ID}`, `\StatusDate{ID}`,
   `\StatusLabel{ID}` from `status.tex` (written by `tools/docs_status.py tex`), `\DocBuildStatus` from
   `docbuild.tex`, and `\OwnerQuote{...}` for owner quotes. An unknown id prints a red `??ID` and is counted as
   an undefined reference. A status is then never typed by hand.
5. **Build.** `tools/tex2md.py` builds the paper in a scratch copy. For a source that loads `docstatus` it writes
   `status.tex` and `docstatus.sty` into the scratch copy, and after the final LaTeX pass it counts pages,
   errors, undefined references and overfull boxes from the final log (`tools/docs_build.py`), writes
   `docbuild.tex`, and reruns until the counts the PDF prints are the counts of the pass that printed them (at
   most four extra passes; pdfinfo's page count must agree). Then, on every build of every paper, it runs the
   refresh in proposal mode, the lint and the recap check, and prints a housekeeping summary.
6. **Checks.** `tools/drafts.py check` (pre-commit and CI) fails a DRAFT-stamped source that loads `docstatus`
   when the registry has an `unknown` status, a status without an evidence record, or a status the evidence
   now contradicts (`tools/docs_status.py check`), or when its source folder has a lint error in the error class
   (`tools/docs_lint.py --errors-only`): a clock time not in MST, an em dash, an emoji, second person, or an
   altered owner quote. Style variants (terminology, number and date formats, plain-text references, British
   spellings) are warnings: printed by every build, never a failure. A source that cannot be read where the
   check runs (a progress log outside the checkout, no `gh`) is a warning there, never a pass of the
   contradiction test.
7. **What stays manual.** The text of the page recaps and every substantive claim. The recap check
   (`tools/docs_recaps.py`) compares each recap's key terms with the text of its page (from `pdftotext`, the
   footer that prints the recap cut off) and flags a recap whose terms are mostly absent; it never rewrites one.
   Rewriting a recap needs a language model: the docs hook dispatch that could do it waits on
   `ANTHROPIC_API_KEY`, which is the owner's to set. Until then a flagged recap is rewritten by hand. Which
   evidence counts for an item, and the rules that map it to a status, are also a person's decision, made once
   per item in the registry.

## The lint

`python tools/docs_lint.py PATH... [--fix] [--errors-only]`, over the TeX sources.

| class | rule | fix |
|---|---|---|
| error | `mst`: a UTC time (one or a list), AM or PM, "Arizona time", or a bare time | UTC and AM/PM converted to 24-hour MST; not when UTC-7 crosses midnight (the date must move too) |
| error | `em-dash`: `---`, U+2014, `\textemdash` | none: the sentence needs rewriting |
| error | `emoji` | none |
| error | `second-person`: you, your, yours, yourself | none |
| error | `quote-altered`: `\OwnerQuote{...}` text not exactly a registered quote | none |
| warning | `term`: variants from `docs/manual/terms.toml` (seeded from scan category 2) | only for entries with a `replace` |
| warning | `number`: thousands separators, `N~s`, `N~h~M~min`, `\%`, "N PASS, M FAIL", GiB and KB, short months, dates without a year, long durations in minutes (seeded from scan category 3) | the first five |
| warning | `xref`: "(below)", "the next section", "the table below", "Fig. 9" | none: needs a label |
| warning | `british`: colour, behaviour, catalogue, analyse and the like | to American spelling |

Never checked, never fixed: comments, math, verbatim, control words, the arguments of `\code`, `\lean`,
`\texttt`, `\url`, `\label`, `\ref`, `\pageref`, `\cite` and the other reference and file commands, the
allow-list of the terms file (identifiers such as `PhysCheck.colour_flat`, package strings such as
`custodiet==0.1.8.1`, the motto until it is wrapped in `\OwnerQuote`), and the text of every `\OwnerQuote`.
`--fix` never edits inside a quote, and refuses to write a file whose quotes would change.

## The figure check

`python tools/figures_check.py`, over every unreleased manual edition of `tools/tex2md.toml`; it runs on every build
and in `tests/test_figures_check.py`. The edition's `figures.toml`, beside its drawings, states where each figure
comes from. Refused: a figure without a source, a generated drawing that differs from its source, and a status word
("in progress", "planned", "not merged", "open" and similar) in a drawing or caption without a review of this edition
that saw it. Listed: each status word with the date of its last review, and each figure whose caption does not name
its source. Released editions are not judged. The exact rules are in the tool's docstring.

## Tests and sabotages

`tests/test_docs_housekeeping.py`. Each property runs on the real tool, where it must hold, and on a sabotaged
copy written under the test's temporary folder (so the sabotage is undone when the test ends), where it must
fail. Each sabotage edits one anchor that must occur exactly once in the tool.

| property | sabotage |
|---|---|
| a status moved without evidence is refused | `check` skips the evidence-record test |
| an unreadable source gives `unknown` | refresh copies the old status when the source is missing |
| lint catches a UTC time and passes an MST one | the UTC rule is dropped |
| `--fix` leaves an `\OwnerQuote` untouched | `--fix` edits inside quotes |
| a recap swapped with another page's recap is flagged (synthetic pages, and pages 8 and 24 of the filed rev. 19 draft) | the recap check always passes |
| `\DocBuildStatus` matches the log (a two-page document with one overfull box and one undefined status id, built with pdflatex) | the build count reads no overfull boxes |

## Revision criteria

Every proposed change to a document's content is classified before it is applied. Four classes may be applied:

1. **False.** The statement disagrees with the computation, the record or the cited source. The text is corrected
   to agree. Data, numbers, check scripts and Lean statements never move to agree with text; on a disagreement
   about which is right, the change stops and is reported.
2. **Unsupported.** No evidence in the document or its records carries the claim. The support is added, or the
   claim is weakened to what is supported.
3. **Non sequitur.** The conclusion does not follow from what precedes it. The missing step is added, or the
   conclusion is withdrawn.
4. **Duplicate** (owner, 19 December 2026: "deduplication is a valid reason to cut content"). A passage that tells
   again, at length, what the same document or a filed document already tells may be cut, on four conditions:
   - every fact in the cut passage is checked, before the cut, to remain told in full in one place: the body of
     the same document, a filed edition, or a file in the repository;
   - the cut leaves a pointer to that place (a page reference, or the file's path);
   - a fact told nowhere else is moved there, not cut.
   - every reading path that passed through the cut passage still reaches its facts (owner, 19 December 2026):
     the path's note at that stop names where they now live, or the path gains a stop there. The path checks
     (`pathcheck.py` on the source, `navcheck.py` on the built PDF) pass after the change.

   The revision record lists each such cut with where its facts now live.

Anything else is reported and not applied unless the owner approves it: proportion or style alone, matching a
source or a writer's brief, and length targets. A released edition changes only through the errata procedure
(`docs/ERRATA_SOP.md`), which corrects errors; a duplicate is not an error, so a released edition keeps
its duplicates and the cut is made in the next revision.

## Adoption in rev. 19

Rev. 19 adopts the path after its current edit lands (another agent is editing it in `~/custodes-fm19b`). Steps,
in order, on the rev. 19 branch:

1. `python tools/docs_status.py refresh --write`, then `python tools/docs_status.py check`: every item `done`,
   `in progress`, `planned`, `prepared` or `blocked`, none `unknown`. Add an item for every status the draft
   states that the registry lacks (the evidence declaration is a person's decision; the status is not).
2. In the preamble of `fm_rev19.tex`, add `\usepackage{docstatus}` and delete the hand-written
   `\newcommand{\DocBuildStatus}{...}`; keep the prose around it ("Built from this source with pdflatex and
   BibTeX in a scratch copy on ...: \DocBuildStatus.").
3. Replace every typed status with the macro: for example "\textbf{N1}, in progress" becomes
   "\textbf{N1}, \Status{N1}" and the structures table's Status column uses `\Status{...}`. The rows of scan
   category 1 are the list of places.
4. Wrap the motto (fm:106, fm:716) in `\OwnerQuote{...}`, and any other owner quote after registering its exact
   text in `docs/manual/terms.toml` (`[[quote]]`, with its source). The fm:307 quote is registered only after
   the owner confirms its exact words.
5. `python tools/docs_lint.py docs/manual/src/fm_rev19 --fix`, then fix by hand what remains in the error class
   (bare times, em dashes, second person). Review the warnings; the figure abbreviations (PR, 18 Dec.) may stay
   if the caption says so.
6. `python tools/tex2md.py --paper fm19`: the build prints the housekeeping summary and `\DocBuildStatus` comes
   from the final log.
7. Rewrite the recaps the summary flags, and every recap of a page whose breaks moved (the recaps are keyed by
   printed page number), then rebuild.
8. `python tools/drafts.py check` must pass before the draft is committed.

## Files

- `docs/manual/status.toml`, `docs/manual/terms.toml`: the registry and the terms list.
- `tools/docs_status.py`, `tools/docs_lint.py`, `tools/docs_recaps.py`, `tools/docs_build.py`, `tools/figures_check.py`,
  `tools/tex/docstatus.sty`: the tools and the macro package.
- `tools/tex2md.py` (wiring on every build), `tools/drafts.py` (the gate).
- `tests/test_docs_housekeeping.py`, `tests/test_figures_check.py`.
