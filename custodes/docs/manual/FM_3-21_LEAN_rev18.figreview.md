DOC: docs/manual/FM_3-21_LEAN_rev18.pdf
CREATED: 2026-12-19T10:49:31Z

Figure review of the rev. 18 errata edition of 19 December 2026 (E2 to E14). A released edition changes only
through the errata procedure, so a figure is changed only where it was false or unsupported at release.

## Currency

- Currency is judged at the release time (18 Dec. 2026, 10:19 MST), not today: a released edition is not
  brought up to date. Statements that became stale after release are carried in the rev. 19 draft instead.
- All 10 figures were checked by the errata audit against the release commit 3aa3eb2.

## Accuracy

- fig_roadmap: false at release. Its "Release tooling" box said the wave 3 tooling was "being merged"; PRs 77 and
  78 had merged about three hours before release. Replaced under erratum E13 by a copy with that one box
  corrected and marked "corrected, E13" in red; the caption is corrected by the same erratum.
- The other nine figures (flow, verdict, Kan, LP, witness, games, pipeline, torus, mediation): every number
  checked; the mediation bounds were recomputed exactly; no error found.

## Relevance

- No figure is added or removed in an errata edition; relevance was judged when rev. 18 was released and is not
  reopened here. The corrected roadmap keeps its role as the status overview of the edition.

## New figures

- None: an errata edition adds no figures. New figures belong in the rev. 19 draft, which gains fig_g3cost
  (the G3 cost before and after the declaration ledger) in the same update.
