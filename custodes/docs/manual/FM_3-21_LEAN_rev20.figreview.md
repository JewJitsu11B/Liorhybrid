DOC: docs/manual/FM_3-21_LEAN_rev20.pdf
CREATED: 2026-12-24T20:30:45Z
SOURCE: docs/manual/src/fm_rev20

Figure review of the final edition of rev. 20, 24 December 2026. The review of the third draft (23 December 2026) is kept below; the
points on the final edition stand first in each section. For the final edition the pages with the five figures that differ from rev. 19 and
with fig_run019 were rendered and looked at (pages 7, 17, 18, 19, 29, 66). The other figure files were not looked at again.

Figure review of the third draft of rev. 20 (the first draft's review with the changes of the later drafts marked), which accompanies the work on v0.1.9. Its source starts from the last text
of rev. 19, whose figures were reviewed one by one earlier the same day against the main branch at 49c427a (tenth pass
in the rev. 19 record). This review rests on that pass and does not repeat it. It adds three checks: every figure file
was compared with the reviewed one (27 of 28 files are identical, only fig_roadmap differs); the 82 files changed on main
between 49c427a and 746992c (pull requests 158 to 160) were read as a list against the figures; and the scripts
that recompute figure values were run again.

## Currency

Final edition:

- fig_orgchart: CHANGED. States v0.1.9 on main at 6cd8b6d: 445 planted cases, 32 of 32 attacks, 52 specs with a Rust re-check, 131,522
  certified keys. It names the known gap on certificate files. It replaces the count of 417 named below.
- fig_roadmap: CHANGED. v0.1.9 is drawn as released, v0.1.10 and later as planned.
- fig_run019: NEW. The twelve longest steps of the signed release run.
- fig_review, fig_witness, fig_g3cost: wording corrected; the re-check covers every spec, the ledger does not notice a missing certificate file.

Third draft:

- fig_roadmap: CHANGED. The semiotics and imaging boxes said what was planned; steps of both are now built or checked on
  branches. The boxes give those states and the caption says what yellow and purple stand for. It goes out of date
  with the next merge of a v0.1.9 step.
- fig_roadmap, second draft: the semiotics box now says that evolution and networks are checked (steps 4b and 4c, sound
  since 18:30Z), and v0.1.10 has a box for abduction, drawn as planned.
- fig_elements, fig_support, fig_synthesis, fig_abduction: NEW, with the section on abduction. The first three are
  invented cases and carry no state; fig_abduction shows a plan, and its caption says so.
- fig_roadmap, third draft: exposure (step 4) and pixels (step 7) are checked since 19:41Z and 19:31Z; the sources of the
  persuasion claims are still open.
- fig_abduction, third draft: the arrow and the caption said that the open finding is named when nothing is left. An empty
  list names a smallest conflict and not the wrong input; both are corrected.
- fig_routes: NEW, with the part on the history of a case. An invented case; it carries no state.
- fig_orgchart: unchanged, and true at 49c427a, the commit its caption names. Its count of 417 planted cases is older than
  pull request 159, which adds six case folders (three for G7, three for the preflight). The new total was not
  measured, so the figure keeps the dated count; it has to be counted again with the v0.1.9 battery. The override
  ledger is merged but not installed for use, so its box stays as it is.

| Figure, file identical to the reviewed one | What it rests on |
| --- | --- |
| fig_loop | concept, no state in it |
| fig_snap | toy problem |
| fig_ratchet | illustration |
| fig_flow | release decision and outcomes, at 49c427a |
| fig_verdict | rule on illustrative intervals |
| fig_kan | recomputed today by python/check_inference_figs.py, 8 of 8 |
| fig_lp | three certificates of the corpus, unchanged |
| fig_review | the run of 18 December; the red gap is closed on main and still true of the released 0.1.8.3 |
| fig_bench | counts of the run of 18 December |
| fig_witness | 46 specs with a Rust re-check, advisory |
| fig_g3cost | dated measurements |
| fig_g3time | dated measurements; still no completed release battery |
| fig_runcost | dated measurements |
| fig_address | planned, nothing built |
| fig_games | equilibria of fixed payoffs |
| fig_synth | the run of 18 December |
| fig_duties | planned, nothing built |
| fig_pipeline | inputs of G3, no gate added since |
| fig_torus | recomputed today by python/check_explainer_figs.py, 8 of 8 |
| fig_mediation | recomputed today by python/check_inference_figs.py, 8 of 8 |
| fig_causal_mediation | proposed formulation, as its caption says |
| fig_causal_moderation | hypothetical numbers, as its caption says |
| fig_causal_fiber | follows from the two marginals |
| fig_band | design candidate, illustrative values |
| fig_runs, fig_runs_data | runs of 18 and 19 December; runs_v0182.py --check: equal to the run directories |

## Accuracy

Final edition: the counts of fig_orgchart and the claims of fig_roadmap and fig_g3cost were compared with the release records by a separate fact check
(24 December 2026); its findings are applied. The bars of fig_run019 were written by a script from the run log of run 41921cb7.

Third draft:

- fig_roadmap: each state was compared with the reports of the independent checks of steps 1 to 3, 5, 6, 8, 10 and 11
  and with the build reports of steps 4b, 4c and 7. "Checked" stands only where a check ended with the verdict sound.
  The page was rendered and looked at: no box overlaps another in the v0.1.9 column.

- fig_elements: checked by hand against the text: a match needs every element in one column; the first column has every
  element on record and gives no verdict. fig_support: 5/1000, 5/200, 5/40, 5/10, 5/5, printed by check_joint_3394.py.
  fig_synthesis: the three smallest combinations and the one left after the clinic's report are the output of
  check_3390.py, which also finds the list complete. All four were rendered and looked at.

- fig_routes: both rows were followed by hand (1 to 2 to 3; 1 to 1 to 2), are recomputed by narrowing.py of the paper draft
  and proved there as code_order. Rendered and looked at.

## Relevance

Final edition: no figure was removed. fig_run019 shows where the time of a release run goes, which the text gives only as numbers.

Third draft:

- Every figure of rev. 19 is still referenced. The passage that rev. 20 drops, the day-by-day record of updates, held no
  figure, so none lost its place.

- The four new figures each carry one step of the argument: joint matching, support, synthesis, the round of analysis.

- fig_routes shows the least familiar of the four statements on the history of a case; the other three are plain in words.

## New figures

- Considered and not added: a chart of the v0.1.9 steps by state. The table in the new section carries the same facts
  together with what each step decides, and the states change within hours; the roadmap shows the summary.
- Final edition: the v0.1.9 release run has its own figure, fig_run019. fig_runs and fig_runcost keep the dated runs they name.
