DOC: docs/manual/FM_3-21_LEAN_rev19.pdf
CREATED: 2026-12-19T18:29:01Z
SOURCE: //wsl.localhost/ubuntu/home/sam_leizerman/custodes-fm19u3/custodes/docs/manual/src/fm_rev19

Figure review of the rev. 19 second draft (64 pages, branch fm-rev19-draft-2) merged with the first-draft update
of the same morning, under the documentation standard (every update reviews each figure for currency, accuracy
and relevance, and says where new figures belong). An independent read-only audit of the second draft, 38
findings (T:\tmp\claude\fm\audit19b\findings.md, items A26 and A31 to A35 on figures), was applied before this
review; the merged draft was 65 pages. Second pass, the same day: the four findings held for the owner (A35 to A38) were applied on the owner's approval, and the draft is 59 pages. This record replaces the record of the first-draft update.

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

- Fourth pass, 19 December 2026 (updates record, 61 pages): the merges after the 60-page draft (pull requests 114,
  115 and 110) and the held release battery checked against fig_runcost, fig_g3cost, fig_g3time and fig_runs.
  fig_runcost shows a reusing run (all 12 units reused by key); a release does not reuse unit or step results
  until the amendment of the release rule (branch release-reuse-a30, not merged) is in force, so its caption now
  says so and points to the updates record. fig_runs ends at 02:49:53 MST; the release battery launched at 07:27
  MST was held by its own preflight before any step, so it has no run directory row and is not drawn; the caption
  says so. fig_g3cost and fig_g3time: no number or status changed by these merges (pull request 115 adds
  read-time compatibility, which accepted nothing in its forecast, and pull request 114 changes the battery,
  not G3); both stay current. fig_roadmap and fig_orgchart: no node changed status (all three pull requests sit
  inside v0.1.8.2, already drawn as in progress).

- Fifth pass, 19 December 2026 (second updates record, 62 pages): the merges after the 61-page build (pull
  requests 122, 123, 125 and 127), the two open pull requests (101 and 126, not in force) and the v0.1.8.2 release
  battery's relaunch checked against fig_runcost, fig_g3cost, fig_g3time, fig_runs and fig_roadmap.
  fig_runs: the release battery of 07:27 MST (held by its preflight), its relaunch of 07:34 MST (failed G0 on the
  rev. 18 erratum E11, fixed by pull request 123) and the cold rehearsal started 08:18 MST have no row, because
  none has a run directory in runs_v0182.py's list and the rehearsal had no result when this draft was built; the
  caption now names the three launches that are not drawn instead of saying that no release run had started.
  fig_runcost: caption names pull request 126 (open) as the amendment that a release waits for. fig_roadmap: the
  release-run box in the v0.1.8.2 column said only that two steps failed and fixes merged; it now adds that the
  relaunch failed G0 and was fixed (123), and the source comment and the caption (merged pull requests) say so.
  Pull requests 101 and 126 are open and are not drawn as merged anywhere. fig_g3cost and fig_g3time: no value or
  status changed (none of the four merged pull requests touches G3). fig_orgchart: git maintenance still reads
  integration open, pull request 101, which is still true.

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

- fig_runs (new, audit A35): the v0.1.8.2 battery and release runs, one row each, drawn from fig_runs_data.tex,
  which runs_v0182.py generates from the run directories (~/battery_v0182*): start from the directory's birth
  time, end from the `timed:` line or the last log write, failed steps from the FAIL lines. Its `--check` mode
  regenerates the data and compares it with the committed file (run: matches). Three rows have no surviving
  directory (the 16:05 MST battery, whose directory the 19:07 MST run reused, and the two signed runs stopped at
  00:24 and 00:30 MST); they are declared in the script with the manual passage that records them, and drawn
  with "start not recorded" or "end not recorded" rather than an invented time.

- Third pass, 19 December 2026: a sixth reading path (S, AI security executive) and navigation fixes. No figure
  was added, removed or changed. Considered and not added: a diagram of the six paths over the sections, since the
  footer of every page already shows each path's next stop and a seventh full-page figure would push the stops apart.

- Fourth pass: no figure value changed. runs_v0182.py --check regenerated the timeline data from the run
  directories and found it equal to the committed file. The caption sentences added cite only merged pull
  requests and the preflight hold (126 GB free, 160 GB needed); the G3 estimate in the updates record (about 50
  minutes to about 38 s) is stated as an estimate in the text, not drawn.

- Fifth pass: no measured value changed. The new roadmap text cites only pull request 123's merged commit
  (788b519) and the relaunch time given in its description (07:34 MST). runs_v0182.py --check regenerated the
  timeline data from the run directories and found it equal to the committed file (it reads only the directories
  it names, so the release rehearsal's directory is not read). The figures in the updates rows (1,908 and 1,892
  tests in 88 files; 412 of 412 cases and 32 of 32 attacks on the branch of pull request 126) are quoted from the
  pull request descriptions and are not drawn. The roadmap page was rendered and inspected: the changed box fits
  its column and overlaps nothing.

## Relevance

- fig_g3cost and fig_g3time are both kept: the diagram explains the mechanism (key, lookup, revocation); the
  chart is the only figure showing the saving measured in a real battery, which the text claims. They are
  separate files and separate figures, so the merge has no name clash (audit A34 recommended exactly this).
- All 20 figure files are referenced by the text; none is decorative.

- Fourth pass: all 20 figure files remain referenced; none removed. The four figures named in the brief keep
  their place: fig_runcost and fig_runs now carry the release-rule and preflight caveats the updates require.

- Fifth pass: all 20 figure files remain referenced; none removed or added. No figure is drawn for the open pull
  requests (101, 126): a figure of an unmerged change would be redrawn when it lands.

## New figures

- Timeline of the v0.1.8.2 battery and release runs (audit A35): added as fig_runs in the checks section, beside
  the release-attempt record; the summary points to it instead of retelling the runs. Eight rows, not seven:
  the two signed runs stopped at 00:24 and 00:30 MST are separate rows.
- The proportion cuts (A36 to A38) removed no figure; the CAL comparison table moved to the structures plan
  is a table, not a figure.
- No other claim in the draft lacks a figure that would carry it better than its table or prose.

- Fourth pass: the updates record is a dated table (six rows) in the style of the earlier-revisions table, not a
  figure. Considered and not added: a figure of the four places a release is forced cold; it would draw code
  paths of an amendment that is not merged and would be redrawn when it lands. When the release battery of
  v0.1.8.2 completes, a row for it belongs in fig_runs (from its run directory, through runs_v0182.py).

- Fifth pass: the second updates record is a table (eleven rows now), not a figure. Considered and not added: a
  figure of the release-battery history of 19 December (held at 07:27 MST, G0 failure at 07:34 MST, rehearsal at
  08:18 MST); it is three launches with no step result yet, so fig_runs is the place for it. When the rehearsal
  of the release run finishes, it should get a row in fig_runs: add its run directory to runs_v0182.py (start
  from the directory's birth time, end from the timed line, failed steps from the FAIL lines), regenerate
  fig_runs_data.tex with the script, and run its --check. It is not added now because it had no result and
  its directory belongs to a run in progress.

- Fifth pass, 19 December 2026 (third updates record, 63 pages): the merges and events after the second record
  (pull requests 128, 129 and 101; the rehearsal's end at 10:01 MST; the publication and yank of v0.1.8.2) checked
  against every figure. fig_roadmap: three boxes changed. The release-run box now reads "2 steps failed (e370b6f);
  rehearsal 22 of 31 steps (569375b); smoke lane first"; the install box says "published in error, yanked"; the
  git-maintenance box adds the CI type checks and pull request 101 as merged. Caption: v0.1.8.2 published in error
  and yanked, the rehearsal failing nine of 31 steps, and "none in a supported release". fig_runs: not redrawn; its
  caption now says the rehearsal ended at 10:01 MST with 22 of 31 steps (the axis ends at 03:00 MST, and the
  rehearsal has no row because its run directory is not in runs_v0182.py's list). fig_runcost: the caption's
  reference to pull request 126 as open stays true. fig_orgchart: the git-maintenance box said "integration open, pull request 101"; now "integration merged".
  fig_g3cost, fig_g3time and every other figure: no change of status.

- Sixth pass, 19 December 2026 (org chart updated; the figure gate now checks coverage and stale status). The org
  chart, rev. 4: Legislature (signed-decision publish gate, pull request 130), Executive (release launch checklist,
  pull request 130; git maintenance with CI type checks, pytest and the worktree lifecycle, pull request 101,
  merged; smoke lane, in progress), Budget Office (one shared package folder, pull request 110, merged; release
  reuse of verified signed receipts, pull request 126, open, in progress). Body boxes set to one height so the rows
  align. Not re-verified in this pass, kept from rev. 3: the 291 planted faults of G0, 31 of 31 attacks refused,
  124,523 seeded declarations. Figures named one by one for the coverage check: fig_address, fig_band, fig_bench, fig_duties, fig_flow, fig_g3cost, fig_g3time, fig_games, fig_kan, fig_lp, fig_mediation, fig_orgchart, fig_pipeline, fig_review, fig_roadmap, fig_runcost, fig_runs, fig_runs_data, fig_synth, fig_torus, fig_verdict, fig_witness.

- Seventh pass, 19 December 2026 (owner: "update the departments as more were added"). fig_orgchart, rev. 4, now
  has twelve branches: the nine of rev. 3 and a fourth row for the three departments added on 19 December 2026,
  Public Works (charter and wiring plan, drafts; heartbeat and receipt logging on six guards; the first wire
  commissioned end to end; the other guards and the audit's 18 defects in progress), Waste Management (reclaim
  only if registered, retired, expired and unheld; the worktree lifecycle registry, pull request 101; the shared
  package store, pull request 110; the first timer run in progress) and TRADOC (five standing procedures; research
  before rule with the rule ledger; results triage; per-department best-practice research in progress). Their
  charters are drafts the owner has not yet reviewed, and the chart says so in its source comment. The Inspector
  General, Executive and Judiciary also have department folders; their boxes already cover the same ground. The
  chart is drawn at 0.83 of the line width so that four rows fit on the page, and every row has one height; the
  recap and the text that said nine branches now say twelve.

- Eighth pass, 20 December 2026 (owner: "update rev19 to add a causal inference section with visuals", then "merge
  sections and deduplicate"). Three figures are new and all sit in the certified-inference section, after the
  mediation example (the build is 64 pages; the recaps from page 49 on were re-keyed by the two added pages).
  fig_causal_mediation: the string diagram of a mechanism with a direct and a mediated pathway, h = g after
  (identity on X tensor f) after copy; a proposed formulation, the composition law itself elementary; the caption
  says so. fig_causal_moderation: the Kan bounds on an ordered context axis with three measured contexts,
  sorted into guaranteed harm, direction not identified and guaranteed benefit; hypothetical numbers, stated in the
  caption, and the plot range is not drawn as a bound. fig_causal_fiber: the counterfactual coupling fiber for two
  binary outcomes with marginals 0.7 and 0.4; the numbers were checked by hand (joint success s in [0.1, 0.4] from
  the Frechet bounds; benefit 0.7 - s, harm 0.4 - s, net 0.30 on the whole fiber; at s = 0.25, benefit 0.45 and
  harm 0.15). Not yet done: a Lean statement or an exact re-check for the fiber example (the marginal-problem
  module covers the general discrete case), so the text calls the composition and transport statements proposed.
  Existing figures: fig_kan, fig_verdict and fig_mediation are unchanged and still current; the new paragraphs
  refer to them and do not repeat the Kan sandwich or the mediation numbers. Deduplication: an earlier standalone
  causal section (status table, a second statement of the Kan sandwich, the mediation chain, the Frechet class) was
  merged into the existing text; the table and the repeated statements were cut. Figures named one by one for the
  coverage check: fig_causal_fiber, fig_causal_mediation, fig_causal_moderation.

Ninth pass, 20 December 2026 (learning-loop section). A section was added after the doctrine, with fig_loop (one round of the loop: candidate, snap to the exact grid, certificate, independent check, kept result or certified refusal, both feeding the next round) and fig_snap (a toy two-variable problem on the grid: one candidate accepted, one refused with a separating line), plus a three-rung strip drawn inline (abstractions that explain category theory; the same abstractions formalized and verified; the checked infrastructure applied to physics). Existing figures: unchanged and current, since the section states no status, count or pull request; fig_orgchart was corrected in the seventh pass and is untouched. Accuracy: fig_snap coordinates were checked by hand against the polygon edges (candidate A snaps inside, candidate B lies inside and snaps outside, the dashed line separates the snapped point from all vertices). Relevance: the loop figure is the requested diagram; the snap figure shows what a loop figure cannot, a refusal as a separating line. The text states what is not built (an automatic first step) and does not claim the loop improves the person measurably. Figures named one by one for the coverage check: fig_loop, fig_snap.
Addendum, same day: fig_ratchet (the certificate as the tooth of a ratchet: fallible exploration dashed, accepted certificates as steps that stay) was added on page 9 with its paragraph; it is conceptual, labeled as not measured data in its caption, and carries no number. Figures named for the coverage check: fig_ratchet.
