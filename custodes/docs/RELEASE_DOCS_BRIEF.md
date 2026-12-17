# Release documentation update: brief for the automated updater

Read by `.github/workflows/custodes-release-docs.yml` after a new version of `custodiet-scientiam` appears on PyPI.
The workflow writes the facts of the deployment to `release_facts.md` in the repository root. Use those facts and
the repository itself; invent nothing. Every number must come from the facts file, a committed report, or a file in
the repository.

## Documents to bring up to the deployed version

| Document | Rule |
|---|---|
| `custodes/README.md` | Release table: the deployed version is released (with its PyPI date); the next version row says what is next; the "As of" status sentence and the manual link point to the current editions; the "Releasing" section describes the path as it now runs. |
| `custodes/ELI15.md` and `custodes/ELI15.pdf` | Plain register for a reader of fifteen. What the deployed version adds, in one or two short paragraphs; nothing technical left unexplained. Rebuild the PDF the same way the existing one was built. |
| FM 3-21.LEAN | A new revision: copy `docs/manual/src/fm_revN` to `fm_rev(N+1)` (with `fm_rev(N+1).tex`), add a `[[paper]]` entry `fm(N+1)` to `tools/doc_stats.toml` modelled on the current one, and update it to everything through the deployment. The previous revision's files stay byte-identical. |
| Novelty review | A new minor version (`novelty_vX.(Y+1)`), the same way. The previous version stays byte-identical. |
| `custodes/docs/manual/README.md` | The index: the new editions are current, the previous ones are listed as previous editions. |

Build each LaTeX edition with `python3 tools/tex2md.py --paper <id>` from `custodes/` (PDF and Markdown): 0 undefined
references and 0 overfull boxes. Then `python3 tools/doc_stats.py` (check only) must exit 0 when `custodiet-selftest-results.json` exists, and
`python3 tools/release_docs_check.py --version <version>` must exit 0.

## Holistic review (every update, all documents above plus `custodes/docs/*.md`)

Clean the artifacts that earlier updates left behind. Check, and fix where found:

1. Status labels that are no longer true: "pending", "in progress", "not yet merged", "not yet run", "release
   pending", "draft", "still running", development branch names given as where finished work lives.
2. Old version numbers or revision numbers stated as current; links to superseded editions presented as current.
3. Numbers that disagree between documents (gate counts, attack counts, test counts, certificate counts). The most
   recent committed report wins; record which one.
4. Duplicated or contradictory passages, and passages that describe a plan as if it were done, or done work as if
   it were planned.
5. DRAFT stamps or "pending audits and checks" on an edition that is now released.
6. House style: no em dashes, no emojis, no second person ("you", "your") except a quoted motto.

Planned work stays labelled planned. Never upgrade a claim beyond the facts. A release that failed and was rerun is
recorded as a correction, not hidden.

## Output

Edit files only; the workflow commits and opens the pull request. At the end, write `release_docs_summary.md` in the
repository root: what changed per document, the holistic-review findings fixed (one line each), build counts and
page counts. The workflow puts it in the pull request body.
