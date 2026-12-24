DOC: docs/manual/FM_3-21_LEAN_rev19.pdf
CREATED: 2026-12-24T05:05:35Z
SOURCE: //wsl.localhost/Ubuntu/home/sam_leizerman/custodes-v19dt/custodes/docs/manual/src/fm_rev19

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

Eleventh pass, 23 December 2026 (every figure, against the main branch at 1fa79e5c, after the merge of pull requests 158 to 161 and 104; the
draft is 67 pages). The figure files were read with their captions, 27 of 28 in full, and every page that carries one was rendered and
looked at.
Correction, 24 December 2026: until this correction the record said that all 28 files had been read in full in this pass. That was
not so: lines 40 to 77 of fig_runcost had not been read. They were read on 24 December 2026. The bar values agree with the sources named at
the head of the file wherever that head gives them, and the parts add up (3,546 + 7,531 = 11,077 of 11,571 s). The head does not
cover every number in those lines. It does not name, for example, 6,216 s for the battery on ae804d5; the projected 100 s and 700 s, for which it
gives only the sample counts and the time per sample; or counts in the labels (12 units, 124,523 keys, 55 bundles, three cold replays). These,
and the logs behind the other values, were not traced again.
Compared again on 24 December 2026 with the main branch at e6a623ba (pull request 162): no figure file changed there. RECHECKED now
holds 52 specs, so "every spec" in fig_witness still holds; the counts of fig_orgchart and fig_roadmap belong to the commit or step they name.
fig_roadmap does not mention pull request 162 either: incomplete, not false.

fig_witness said "all 46 specs"; the main branch now has 50 (RECHECKED in recheck.rs), so the box says "every spec", as its
caption does. fig_orgchart keeps 46 specs and 417 planted cases, and shows the beacon items as planned, because its caption names the commit
they are counted at (49c427a); at 1fa79e5c they are 50 and 441, and the beacon driver is merged (104). fig_roadmap keeps 46 for step 0,
which delivered that many; it does not yet say that the first semiotics corpora are merged (161): incomplete, not false. fig_flow: G7 also
compares the installed packages with the lock file now, and its box still holds. The gate and policy programs that fig_flow, fig_pipeline and
fig_g3cost are drawn from are otherwise unchanged between 49c427a and 1fa79e5c.

Checked again: fig_kan and fig_mediation (check_inference_figs.py, 8 of 8), fig_torus (check_explainer_figs.py, 8 of 8), fig_runs and
fig_runs_data (runs_v0182.py), fig_lp against its three certificates, fig_bench against SUMMARY.tex, fig_synth against audit.md, fig_g3time
against the G3 logs of both runs, and the ledger numbers of fig_g3cost and fig_runcost against ONDEMAND_INVENTORY.md. The four certificates
named by fig_games exist. The other numbers of fig_runcost and the plans behind fig_address, fig_duties and fig_band were not traced again.

Found and not changed, because these figures are outside the texts approved on 23 December: the legend of fig_g3time is cut off after
"(18 Dec." (a comma in \legend ends the entry; the caption gives the full date and time). Cosmetic: in fig_loop an arrow crosses the note
"only this and below is believed", in fig_ratchet the axis touches "fallible exploration", and in fig_causal_moderation a line crosses the
label of z = 9.

Tenth pass, 23 December 2026 (every figure, against the main branch at 49c427a; the draft is 67 pages).

| Figure | Where | Currency | Accuracy |
| --- | --- | --- | --- |
| fig_orgchart | Fig. 1, p. 7 | REDRAWN. States of 19 December: smoke lane and release reuse are merged (pull requests 133, 126); the Rust re-check covers all 46 specs (147); past certificates enter only through mechanical checks since the ledger (99). | 417 planted cases (was 291 "faults") from the feature audit of 23 December; 32 of 32 attacks (was 31 of 31) measured on the branch of pull request 126; the limit on reused results restated after Gate.lean. The last row keeps its content: the departments' plans are drafts last changed on 19 December, and the caption says so. |
| fig_loop | Fig. 2, p. 8 | Current: a concept, no state in it. | The stages are those of the text. Drawn smaller (0.77 instead of 0.9 of the line) so that the pages, and the page recaps tied to them, stay where they were. Caption now says (concept). |
| fig_snap | Fig. 3, p. 8 | Current: a toy problem. | Coordinates checked in the ninth pass; unchanged. |
| fig_ratchet | Fig. 4, p. 9 | Current: an illustration. | The caption says it is not measured data; unchanged. |
| (inline in sec_loop.tex) | Fig. 5, p. 10 | Current: the three rungs of the text. | No number. Caption now says (concept). |
| fig_flow | Fig. 6, p. 13 | REDRAWN. Said that a reused verdict never counts, which pull request 126 changed. | Release decision after the theorems of Gate.lean (waived_refuses, missing_refuses, okIn_warm, reused_refuses_cold). Outcomes: exit 0, or 5 for a warm release that reused a verdict; exit 3 or 4 is not a release. The publish check accepts exit 5 since pull request 157 (merged on 23 December). |
| fig_verdict | Fig. 7, p. 14 | Current. | The rule of KanBounds.lean on illustrative intervals; the file is on main. |
| fig_kan | Fig. 8, p. 15 | Current. | Recomputed by python/check_inference_figs.py: PASS=8 FAIL=0. |
| fig_lp | Fig. 9, p. 16 | Current. | Compared with the three certificates of python/corpus/lp: matrices, right-hand sides, x* = (8/5, 6/5), y = (2/5, 1/5), value 14/5; the Farkas sum 0 <= -1/2; the ray (1, 1) from (2, 1). |
| fig_review | Fig. 10, p. 17 | Current for the run of 18 December. The gap drawn in red (checks missing from the released wheel) is closed on main and still true of the released 0.1.8.3. | Agrees with the review summary of 18 December. To be redrawn or dated once 0.1.9 is released. |
| fig_bench | Fig. 11, p. 17 | Current. | Counts agree with the review summary (SUMMARY.tex). |
| fig_witness | Fig. 12, p. 18 | REDRAWN. Said "built, not merged"; merged on 22 December (pull request 147). | 46 entries in RECHECKED (recheck.rs). The arrow used to end at the gates; no battery step runs the Rust re-check and rust/README.md calls it advisory, so the arrow now ends at a note. |
| fig_roadmap | Fig. 13, p. 19 | REDRAWN. 0.1.8.3 is released and 0.1.8.2 withdrawn; the column carries both, all green; the two boxes of step 0 are merged (147, 150, 156), and the second now names the fourth part. | The legend's green says released, not verified: the battery of 0.1.8.1 was refused after publication and 0.1.8.3 had none. The caption called the cyan boxes red. All four parts of step 0 are merged; none is in a release. |
| fig_g3cost | Fig. 14, p. 29 | Current: the time before and with the ledger, dated. | Numbers agree with ONDEMAND_INVENTORY.md, sections 4 and 5. |
| fig_g3time | Fig. 15, p. 30 | Current. "Not yet measured in a completed release" still holds: no release battery completed since. | Six measured values, traced in the earlier passes; unchanged. |
| fig_runcost | Fig. 16, p. 31 | Drawing current; the caption was not: it described the release rule of pull request 126 as pending. | Bars agree with ONDEMAND_INVENTORY.md (0.131, 37.95, 57.7, 442, 645.7 and 3,335 s). The caption now says what a release may reuse and what it may not (no stored result of a G3 unit; g3_replay.py). |
| fig_address | Fig. 17, p. 32 | Current: planned, nothing built. No program on main contains such an address. | Agrees with ALEXANDRIA_ADDRESSING_PLAN.md. |
| fig_games | Fig. 18, p. 41 | Current. | Equilibria (1/2, 1/2) and (0, 0), (1, 1), (2/3, 1/3) recomputed from the payoffs; the four corpus certificates named in the caption exist. |
| fig_synth | Fig. 19, p. 43 | Current: a run of 18 December. | Counts agree with synthesis/eval/audit.md. |
| fig_duties | Fig. 20, p. 44 | Current: planned, nothing built. There is no Review.lean on main. | Agrees with PAPER_STANDARDS_PLAN.md. |
| fig_pipeline | Fig. 21, p. 47 | REDRAWN. Two inputs of G3 were missing. | The declaration ledger (certified declarations are not checked again) and the signed receipts of whole units, which g3_replay.py switches off in a release. The caption says both are verified before use. |
| fig_torus | Fig. 22, p. 51 | Current. | Recomputed by python/check_explainer_figs.py: PASS=8 FAIL=0. |
| fig_mediation | Fig. 23, p. 53 | Current. | Recomputed by python/check_inference_figs.py: PASS=8 FAIL=0. |
| fig_causal_mediation | Fig. 24, p. 53 | Current: a proposed formulation. | Follows the composition law beside it; the caption now says so. |
| fig_causal_moderation | Fig. 25, p. 54 | Current: hypothetical numbers, as the caption says. | Unchanged since the eighth pass. |
| fig_causal_fiber | Fig. 26, p. 55 | Current. | Marginals 0.7 and 0.4 give joint success between 0.1 and 0.4; the caption gives both. |
| fig_band | Fig. 27, p. 56 | Current: a design candidate. | Illustrative values, as the caption says; the two edges recomputed from the four points. |
| fig_runs | Fig. 28, p. 62 | Current: the runs of 18 and 19 December 2026. | Drawn from fig_runs_data, which runs_v0182.py --check found equal to the run directories today. |

Relevance. Every figure is referenced by the text, and none is removed. The two that carry most dates, fig_roadmap and fig_orgchart,
are the ones that went out of date in four days; both now name the commit or the day they show. fig_g3cost, fig_g3time and
fig_runcost overlap in subject, and each has its own point: the mechanism, one measured unit, the cost of every step.

New figures. No figure is added now. Worth adding after the release of 0.1.9, when there is something to draw: the steps of the first
warm release run, by measured and by reused verdict, from its signed report. Considered and not added: a drawing of the
documentation job's outcomes (the text of tools/release_docs_job.py says it in a few lines), and a history of the audit's gap counts (the
counts changed meaning when a gap kind was added).

To look at again after 0.1.9. After the release of 0.1.9 these have to be looked at again: fig_roadmap (step 0 and the v0.1.9 column), fig_witness (its
caption says that no release has the re-check yet), fig_orgchart (release reuse, the counts, the last row), fig_review (the red gap),
fig_g3time (its caption says that no completed release was measured), fig_runcost (its caption).

Figures named one by one for the coverage check: fig_address, fig_band, fig_bench, fig_causal_fiber, fig_causal_mediation, fig_causal_moderation, fig_duties, fig_flow, fig_g3cost, fig_g3time, fig_games, fig_kan, fig_loop, fig_lp, fig_mediation, fig_orgchart, fig_pipeline, fig_ratchet, fig_review, fig_roadmap, fig_runcost, fig_runs, fig_runs_data, fig_snap, fig_synth, fig_torus, fig_verdict, fig_witness.
