DOC: docs/manual/FM_3-21_LEAN_rev19.pdf
CREATED: 2026-12-19T11:14:55Z

Figure review of the rev. 19 second draft (64 pages, branch fm-rev19-draft-2) merged with the first-draft update
of the same morning, under the documentation standard (every update reviews each figure for currency, accuracy
and relevance, and says where new figures belong). An independent read-only audit of the second draft, 38
findings (T:\tmp\claude\fm\audit19b\findings.md, items A26 and A31 to A35 on figures), was applied before this
review; the merged draft is 65 pages. This record replaces the record of the first-draft update.

## Currency

- fig_roadmap: the v0.1.8.2 release-run box said "next run after the scheduling fix"; the fix merged as
  pull request 109 (02:56 MST). Now "2 deciding steps failed; fixes merged (pull requests 108, 109)". Step 0
  nodes say "built on branches" and "46 of 46, built on a branch". Caption lists merged pull requests 102,
  103, 105 to 109, 111, 113, 116 and 117. Source comment no longer says the release run is in progress (A31).
- fig_orgchart: six status dots (content-keyed ledger, integrity check, revocation, seeding, check once per
  key, git maintenance) were "in progress" after pull requests 97 and 99 merged. Now "built"; git maintenance
  notes the integration as open (pull request 101). Caption date 19 December 2026 (A26).
- fig_g3cost (the second draft's design diagram): left panel was headed "Today" and the merged ledger was drawn
  in the in-progress color. Now "Before the ledger (v0.1.8.1 run, measured)" and green; caption in the past
  tense, and it says the export and path B remain with the ledger (A32).
- fig_runcost: path B bar was the 69-module figure of 17 December; now 889 s on the 80 library modules
  (v0.1.8.2 battery). A measured bar for the v0.1.8.2 battery on ae804d5 (6,216 s) sits beside the 8,200 s
  projection, labeled with its different inputs (Lean changed; ledger in use) (A33, A17).
- fig_witness: Rust re-check labeled "built, not merged", dotted, as on main.
- fig_flow, fig_verdict, fig_kan, fig_lp, fig_games, fig_pipeline, fig_torus, fig_mediation, fig_review,
  fig_bench, fig_duties, fig_band, fig_address, fig_synth: current; the audit found no changed status in them.

## Accuracy

- fig_g3time (new in this merge, the measured chart from the first-draft update): six values traced to the G3
  logs by the audit (A34): leanchecker 1,993.2 s, nanoda 452.4 s, unit 2,545.8 s (v0.1.8.1 release run, cold);
  7.7 s, 2.7 s, 647.5 s (battery on the ledger). Legend time corrected from "20:00 MST" (about when G3 ended)
  to "started 19:07 MST"; caption gives the library unit's record time, 19:22 MST.
- fig_runcost: 889.3 s from battery_v0182/report/logs/g3.log; 6,215.95 s from battery_v0182/run.log; source
  comment and caption updated to name them. The 900 s target line and grid extend to the new row.
- fig_g3cost: no number changed; the audit traced its whole-step numbers (G3 3,367 s; a, b0, b) and found no
  contradiction with fig_g3time, which measures one 80-module unit.
- Every changed figure was rendered and inspected: no overlapping text (the roadmap box and the run-cost
  label overlaps found on first render were fixed and re-rendered).

## Relevance

- fig_g3cost and fig_g3time are both kept: the diagram explains the mechanism (key, lookup, revocation); the
  chart is the only figure showing the saving measured in a real battery, which the text claims. They are
  separate files and separate figures, so the merge has no name clash (audit A34 recommended exactly this).
- All 20 figure files are referenced by the text; none is decorative.

## New figures

- Timeline of the v0.1.8.2 battery and release runs (audit A35): seven runs from 16:05 MST on 18 December to
  02:49 MST on 19 December, one row each with start, end, verdict and stop reason, generated from the
  ~/battery_v0182* run directories and the incident log. Proposed, not added: it belongs in the checks section
  beside the release-attempt prose, and it is held for the owner with the three proportion cuts (A36 to A38),
  since it adds a page while those remove three to four.
- No other claim in the draft lacks a figure that would carry it better than its table or prose.
