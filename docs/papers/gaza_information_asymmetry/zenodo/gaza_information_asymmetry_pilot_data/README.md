# Gaza information asymmetry: quantitative pilot, derived data

Derived, aggregate data behind the quantitative pilot in "Information asymmetry in the Gaza conflict:
a comparative analysis" (Sam Leizerman, LIOR Research Initiative; ORCID 0009-0000-0133-2291).
Paper source and checks: https://github.com/JewJitsu11B/Liorhybrid (folder docs/papers/gaza_information_asymmetry/).
Software pipeline: https://github.com/JewJitsu11B/custodiet-scientiam.

## What is in this deposit

- `tables/` the CSV tables the paper prints (prevalence, contrasts, divergence, agreement, frames, ...).
- `results/` the JSON outputs that the tables are built from (frame counts, attrition, gold-cell counts,
  intercoder agreement, posterior summaries, coverage simulations on synthetic populations).
- `results/target_act_exploratory.json` and `tables/target_act_{counts,flags}.csv`: counts and flag estimates of a
  subsequent, exploratory coding round on target and act (post-hoc; the first-round results are unchanged).
- `results/larger_sample.json` and `tables/larger_sample_counts.csv`: counts and estimates of the larger random sample (270 posts from each of two subreddit frames) on the target/act, structural and register passes of the codebook. Counts only; no post text, identifiers or handles. The posts and the coders' files are not included (restricted-access archive).
- `results/rehearsal_e1.json`: counts of the same 540 posts coded again from full text under revised rules; the target and act counts of `larger_sample.json` are provisional.
- `docs/codebook.md` the codebook the coders received (Sections 6 to 9 are the target and act round, the structural pass, the register pass and the euphemism field); `docs/frames.toml` the sampling frames.

## What is deliberately not in this deposit

No post text, no post identifiers, no author handles or profile data, and no post-level labels.
Every file is an aggregate (counts, rates, intervals, agreement statistics). The posts were public, but
re-identification of a person from a post is possible and an anonymization slip is treated as an incident
whether or not anyone is identified (the paper's "no-near-miss" standard). The only names that appear are
public news outlets (the Telegram channels that define the media frames), subreddit names, and the two
cited open corpora (see the paper's reference list).

## How to read it

- Strata are labelled `P1|scrape` etc.: P1 is the Gaza-side news channel, P2 the Israeli-side frames,
  P3 the Western frames. A frame describes a text source, not a population of people.
- Coding was done by language models of one family, not human coders; agreement statistics overstate
  independent reliability. Coding by native speakers is required before any substantive use.
- The pilot is a validation of a design, not a measurement of prevalence in any population. Empirical
  premises of the paper are labelled "taken as given" there.
- `results/classifier_rg_inadmissible.json` contains `NaN` (not valid strict JSON); Python's `json`
  module reads it. It records a classifier-based estimator that failed validation and is not used.
- `results/coverage_posterior.json` comes from synthetic populations (seed 20261222), not from data.

## Provenance and integrity

Files are copied unchanged from the paper's `quant/` folder. `MANIFEST.sha256` lists a SHA-256 checksum
of every file. The paper's `check_tables.py` verifies every number the paper prints against these files.

## Licence

Data: CC BY 4.0. Cite the paper and this deposit.
