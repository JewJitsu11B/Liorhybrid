# Errata SOP: correcting a released edition

A released edition of the field manual or the novelty review is never edited by hand. An error found after
release is corrected under this procedure, which a CI check enforces. The procedure guarantees five things:

| Property | How |
|---|---|
| Notification | A red box on page 1 states that the edition has errata, how many, when and how they were found, and that no result, count or claim changed (or says what did). |
| Identification | Every page carries an ERRATA stamp; the running header says ERRATA; every corrected passage is underlined in red, its text left black. |
| Traceability | An errata appendix maps each error to its correction: entry, where, the text as released, the correction and the reason. |
| Accessibility | Each underlined passage is a hyperlink to its appendix entry, and each entry links back to its passage by page. The red box says so. The Markdown edition marks each passage `[corrected: En]`, linked the same way. |
| Continuity | The procedure is code: a manifest per edition, `tools/errata.py`, and the CI check below. |

## Files

- `docs/manual/errata/released.toml`: every released edition, its source folder and the commit holding its
  released sources. A new release edition is added here when it is released.
- `docs/manual/errata/<paper>.toml`: the errata manifest of one edition (`<paper>` is its id in
  `tools/doc_stats.toml`). Replacement files (a redrawn figure) live in `docs/manual/errata/<paper>/`.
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
   - Layout changes needed by a correction (a float placement, the header) go in `[[layout]]`; they are not
     highlighted and the appendix says so.
2. **Regenerate.** `python tools/errata.py apply --paper <id>`. Never edit the generated sources.
3. **Build.** `python tools/tex2md.py --paper <id>` rebuilds the PDF and the Markdown edition; refresh the
   top-folder copies (`tools/doc_stats.py --fix`, or its `mirror_text` for the copies alone).
4. **Check.** `python tools/errata.py check` (exit 0), the build with 0 undefined references and 0 overfull
   lines, and the links: every underlined passage opens its entry, every entry's page link returns to the passage.
5. **Carry forward.** Apply the same corrections to the current draft, and say so in the manifest's `note`.
6. **Index.** Mark the edition "with errata (date)" in `docs/manual/README.md`.

## What the check refuses

Any tracked file in a released edition's source folder that differs from (released source + manifest),
including a hand edit, a stale regeneration, an added or deleted file, and an `original` that no longer
occurs exactly once. A release edition with no manifest must be byte-identical to its released source.
The check reads the released source from git, so CI checks out the full history.

Exit codes: 0 current, 1 refused, 2 setup error.
