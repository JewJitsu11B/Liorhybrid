# Errata SOP: correcting a released edition

A released edition of the field manual or the novelty review is never edited by hand. An error found after
release is corrected under this procedure, which a CI check enforces. The procedure guarantees five things:

| Property | How |
|---|---|
| Notification | A red box on page 1 states that the edition has errata, how many, when and how they were found, and that no result, count or claim changed (or says what did). |
| Identification | Every page carries an ERRATA stamp; the running header says ERRATA; every corrected passage is underlined in red, its text left black. |
| Traceability | An errata appendix maps each error to its correction: entry, where, the text as released, the correction and the reason. |
| Accessibility | Each underlined passage is a hyperlink to its appendix entry, and each entry links back to its passage by page. The red box says so. The Markdown edition marks each passage `[errata: En]`, linked the same way. |
| Continuity | The procedure is code: a manifest per edition, `tools/errata.py`, and the CI check below. |

## Files

- `docs/manual/errata/released.toml`: every released edition, its source folder and the commit holding its
  released sources. A new release edition is added here when it is released.
- `docs/manual/errata/<paper>.toml`: the errata manifest of one edition (`<paper>` is its id in
  `released.toml` and its build recipe's id in `tools/tex2md.toml`). Replacement files (a redrawn figure) live in
  `docs/manual/errata/<paper>/`.
- `tools/doc_stats.py` never edits or rebuilds a released edition: it refuses (exit 2) a config entry under a
  released edition's `src` or `released_src`. Self-test counts go stale in a released edition by design; the
  current counts belong in the next draft.
- `tools/errata.py`: `apply --paper <id>` regenerates the edition's source folder from the released source
  plus the manifest; `check` compares every released edition with its released source plus its manifest.
- `.github/workflows/custodes-errata.yml`: runs `tools/errata.py check` on every pull request and push that
  touches the manual or the tool.

## Steps

1. **Record the error.** Add an `[[erratum]]` to the edition's manifest (create the manifest and register it
   in `released.toml` for the first erratum). Fields:
   - `id`: `E1`, `E2`, ... in reading order of the appendix; never reused or renumbered once published.
   - `where`: the section and passage, in words.
   - `original`: the LaTeX exactly as released; it must occur exactly once in the released source.
   - `corrected`: the corrected LaTeX, inside one paragraph or table cell (no `\par`, no blank line).
   - `correction`: what changed, in one or two sentences; `reason`: why the original was wrong.
   - Optional: `protect = true` inside a caption or other moving argument; `label_at` when the location label
     cannot sit inside the passage (a caption): a unique string before which the label goes;
     `[[erratum.replace_file]]` with `target` and `with` for a whole file (a figure).
     `file = "..."` when the passage is in a released file the main file includes (`\input`); the
     location label then sits in that file, and `label_at` is refused.
   - Text added rather than corrected (a notice) is an `[[addition]]`: `id` (`D1`, ...), `where`, `before` (a
     unique string the text goes in front of), `text` (which marks itself with `\erratum{D1}{...}`), `correction`
     and `reason`. It is listed in the same appendix as "not in the edition as released".
   - Manifest-level options: `stamp = "banner"` replaces the diagonal ERRATA watermark with a red banner across
     the top of every page, for documents whose design a watermark would spoil (the novelty review);
     `heading` sets the appendix heading in the document's own house style.
     `unchanged` replaces the box's default ", with no change to any result, count or claim" when a
     correction changes a stated status, so the box itself stays true.
   - Layout changes needed by a correction (a float placement, the header) go in `[[layout]]`; they are not
     highlighted and the appendix says so.
     A layout entry edits the main file unless it names another released file with `file = "..."`.
2. **Regenerate.** `python tools/errata.py apply --paper <id>`. Never edit the generated sources.
3. **Build.** `python tools/tex2md.py --paper <id>` rebuilds the PDF and the Markdown edition; refresh the
   top-folder copies (`tools/doc_stats.py --fix`, or its `mirror_text` for the copies alone).
4. **Check.** `python tools/errata.py check` (exit 0), the build with 0 undefined references and 0 overfull
   lines, and the links: every underlined passage opens its entry, every entry's page link returns to the passage.
5. **Carry forward.** Apply the same corrections to the current draft, and say so in the manifest's `note`.
6. **Index.** Mark the edition "with errata (date)" in `docs/manual/README.md`.

## Pre-errata copies

The first time an edition receives errata, its outputs as released (the PDF, the Markdown, their figures) are
kept, byte for byte, with `python tools/errata.py deprecate-original --paper <id>`. The tool reads them from git
at the edition's release commit (registry field `outputs` names them) and writes them to
`docs/manual/deprecated/<id>-pre-errata/`. The registry entry gains `pre_errata`, `pre_errata_deprecated` and
`pre_errata_files`, and `deprecated/README.md` lists the copy. The check refuses an errata edition with no
pre-errata copy, a missing copy, and a copy that differs from the released bytes.

## What the check refuses

Any tracked file in a released edition's source folder that differs from (released source + manifest),
including a hand edit, a stale regeneration, an added or deleted file, and an `original` that no longer
occurs exactly once. A release edition with no manifest must be byte-identical to its released source.
The check reads the released source from git, so CI checks out the full history.

Exit codes: 0 current, 1 refused, 2 setup error.

## The page-1 disclosure (from 17 December 2026)

Every edition of the field manual and the novelty review carries, on page 1 under the revision box, a box
headed "What this document is" with `\label{disclosure}`. It states that the document's several roles
(technical report, architecture specification, roadmap, operating doctrine, release-assurance record) are
deliberate; that the text was compiled by an AI assistant (Claude, Anthropic) at the author's direction from
the project's code, run records and earlier editions; and that the prose is not the evidence: proofs are
re-checked by two kernels, computations by the gates, quoted counts come from signed run records, and the
records govern where the text disagrees. `tools/errata.py check` refuses any edition folder under
`docs/manual/src/` without it, except released editions marked `predates_disclosure` in `released.toml`
(rev. 16 and the novelty review v0.5). Rev. 17 and the novelty review v0.6, current at the time of the rule,
carry it as errata addition D1. The README and ELI15 carry a one-paragraph version.

## Deprecation

A superseded edition is deprecated, never deleted: `python tools/errata.py deprecate --paper <id> --by <successor>`.

1. Its entry in `released.toml` lists `outputs` (the PDF, the Markdown, its figure files). The tool moves the
   sources and outputs with `git mv`, byte for byte, into `docs/manual/deprecated/<paper>/` (sources under
   `src/`, figures under `md_figs/`, so the Markdown's links still resolve). A figure that any other document
   links is refused rather than moved.
2. The registry entry gains `deprecated` (date), `superseded_by`, `released_src` (where its sources lived at
   release) and `moved` (every old and new path).
3. Its row leaves `docs/manual/README.md`, which points to `deprecated/README.md`; that file lists every
   deprecated edition, when, and what superseded it.
4. `tools/errata.py check` keeps holding the deprecated sources to their released bytes, and refuses a copy left
   outside `deprecated/`, a moved file missing from it, or an index row that still links it. Deprecated
   editions receive no errata.
