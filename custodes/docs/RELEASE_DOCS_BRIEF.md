# Release documentation update: brief for the automated updater

Read by `.github/workflows/custodes-release-docs.yml` after a new version of `custodiet-scientiam` appears on PyPI.
The workflow writes the facts of the deployment to `release_facts.md` in the repository root. Use those facts and
the repository itself; invent nothing. Every number must come from the facts file, a committed report, or a file in
the repository.

## Released editions are never edited

Every edition registered in `docs/manual/errata/released.toml` is released and frozen: its source folder, its
outputs (PDF, Markdown, figures), its errata manifest and its pre-errata copy. Do not edit, rebuild or regenerate
any of them, and do not run `tools/tex2md.py` on a released edition. A correction to a released edition goes
through the errata SOP (`docs/ERRATA_SOP.md`) only, by the maintainer, never through this update. If the holistic
review finds an error in a released edition, record it in `release_docs_summary.md` as an errata candidate and
leave the edition untouched. `tools/release_docs_check.py` refuses any change to a released edition's files.

## Documents to bring up to the deployed version

| Document | Rule |
|---|---|
| `custodes/README.md` | Release table: the deployed version is released (with its PyPI date); the next version row says what is next; the "As of" status sentence and the manual link point to the current editions; the "Releasing" section describes the path as it now runs. |
| `custodes/ELI15.md` and `custodes/ELI15.pdf` | Plain register for a reader of fifteen. What the deployed version adds, in one or two short paragraphs; nothing technical left unexplained. Rebuild the PDF the same way the existing one was built. |
| FM 3-21.LEAN | See "Editions" below. A new revision: copy `docs/manual/src/fm_revN` to `fm_rev(N+1)` (with `fm_rev(N+1).tex`), add a `[[paper]]` build recipe `fm(N+1)` to `tools/tex2md.toml` modelled on the current one, and update it to everything through the deployment. The previous revision's files stay byte-identical. |
| Novelty review | See "Editions" below. A new minor version (`novelty_vX.(Y+1)`, recipe in `tools/tex2md.toml`), the same way. The previous version stays byte-identical. |
| `custodes/docs/manual/README.md` | The index: the new editions are current, the previous ones are listed as previous editions. |

## Editions: create one only when the deployed version has none

Before creating an edition, read its row in `docs/manual/README.md`.

- If the current FM 3-21.LEAN edition (or the current novelty review version) already names the deployed version
  as its release in the Status cell of its row ("current release edition (v<version>, <date>)", or a draft's
  "current edition, v<version>, <date>"), do **not** create a new one; it is the deployed version's edition.
  Update the rest. If that edition is registered in `released.toml`, it is frozen (see above). If it is not yet
  registered, bring it to release form only: its row reads "current release edition (v<version>, <date>)", and
  its DRAFT stamp and any "pending audits and checks" line are removed; rebuild it.
- Otherwise create the new edition as in the table above. Its index row reads
  "current release edition (v<version>, <date>)" with the PyPI date, and the previous edition's row becomes a
  previous edition.

Build recipes live in `tools/tex2md.toml` (`[[paper]]` entries), not in `tools/doc_stats.toml`. A new edition gets
a `[[paper]]` there. When it is released it also gets an `[[edition]]` in `docs/manual/errata/released.toml`, as
the errata SOP says; its `released_at` names the commit holding the released sources, so the maintainer adds that
entry once the documentation pull request is merged. Do not add it in this update.

Build each new (or newly finished) LaTeX edition with `python3 tools/tex2md.py --paper <id>` from `custodes/` (PDF and Markdown): 0
undefined references and 0 overfull boxes. Then `python3 tools/doc_stats.py` (check only) must exit 0 when
`custodiet-selftest-results.json` exists (it refuses any rule aimed at a released edition), and
`python3 tools/release_docs_check.py --version <version>` must exit 0.

## Figures

`python3 tools/figures_check.py` must exit 0. Each new edition keeps a `figures.toml` beside its drawings (set `paper`
and `begun` for the new edition) with the source of every figure. A drawing that a script writes is changed through
that script, never by hand. For every figure whose drawing or caption states a status ("in progress", "planned",
"not merged", "open"), compare the words with `release_facts.md` and the repository, correct what is no longer true,
and only then record the day in `reviewed` and the words in `status`.

## Holistic review (every update, all documents above plus `custodes/docs/*.md`)

Clean the artifacts that earlier updates left behind. A released edition is outside the holistic review: it is
read, never edited (errors found in it go to the summary as errata candidates). Check, and fix where found:

1. Status labels that are no longer true: "pending", "in progress", "not yet merged", "not yet run", "release
   pending", "draft", "still running", development branch names given as where finished work lives.
2. Old version numbers or revision numbers stated as current; links to superseded editions presented as current.
3. Numbers that disagree between documents (gate counts, attack counts, test counts, certificate counts). The most
   recent committed report wins; record which one.
4. Duplicated or contradictory passages, and passages that describe a plan as if it were done, or done work as if
   it were planned.
5. DRAFT stamps or "pending audits and checks" on an edition that is now released (in an edition created or
   brought to release form by this update; a registered released edition is changed only through the errata SOP).
6. House style: no em dashes, no emojis, no second person ("you", "your") except a quoted motto.

Planned work stays labelled planned. Never upgrade a claim beyond the facts. A release that failed and was rerun is
recorded as a correction, not hidden.

## Output

Edit files only; the workflow commits and opens the pull request. At the end, write `release_docs_summary.md` in the
repository root: what changed per document, whether each edition was created or already belonged to the deployed
version, the holistic-review findings fixed (one line each), errata candidates in released editions, build counts
and page counts. The workflow puts it in the pull request body.
