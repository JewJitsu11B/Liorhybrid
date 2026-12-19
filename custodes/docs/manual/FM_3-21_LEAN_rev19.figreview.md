DOC: docs/manual/FM_3-21_LEAN_rev19.pdf
CREATED: 2026-12-19T10:49:31Z

Figure review of the rev. 19 draft update of 19 December 2026, under the documentation standard (every update
reviews each figure for currency, accuracy and relevance, and says where new figures belong).

## Currency

- fig_roadmap: stale before this update (PR 84 shown open; step 0 shown as future only). Updated: PR 84 merged
  18 Dec., the v0.1.8.2 column names G3 on the declaration ledger and the sampled self-test, step 0 marked built
  on branches with the Rust re-check at 46 of 46. Caption updated to match.
- fig_witness: the Rust re-check route was drawn "planned, v0.1.9"; it is built on a branch, not merged. Label
  changed to "built, not merged"; still dotted, because the main branch does not have it. Caption updated.
- fig_flow, fig_kan, fig_lp, fig_band, fig_games, fig_mediation, fig_pipeline, fig_review, fig_bench,
  fig_duties: current; no statement in them changed between rev. 18 and 19 December 2026.

## Accuracy

- fig_g3cost (new): values traced to the battery logs of 18 Dec. 2026 as summarized in the savings audit:
  leanchecker 1,993 s and nanoda 452 s (cold v0.1.8.1 release run), 7.7 s and 2.7 s (battery on the ledger,
  20:00 MST); unit wall time 2,546 s and 648 s. Printed labels read from the plotted values (point meta = x),
  so a label cannot disagree with its bar. Log axis stated on the axis and in the caption.
- fig_roadmap: PR 84 merge time checked with gh (2026-12-18T21:20:31Z = 14:20 MST); 46 Rust specs and the step 0
  state taken from the v0.1.9 plan rev. 2 status table, which was traced to the agent reports.
- fig_flow: matches the code (A30 cold rule, exit codes 3, 4 and 5 from the runner).

## Relevance

- All existing figures still carry a point the text relies on; none is decoration. fig_g3cost earns its place:
  the text claims a reduction of about 2,435 s of kernel time, and the chart is the evidence for it, with the
  caveat that it is not yet measured in a completed release.
- fig_bench and fig_review remain relevant to the benchmark section; no figure removed.

## New figures

- Added: fig_g3cost, the G3 cost before and after the declaration ledger (release-path item, page 21).
- Considered, not added: a verification-types figure (mathematical, installation, regression); deferred until
  the release-time reuse decision is made, since its release column depends on it.
- Considered, not added: a release timeline after v0.1.8.2; belongs in the v0.1.9 plan (its DAG already shows
  the order), not in the manual, until the tag exists.
