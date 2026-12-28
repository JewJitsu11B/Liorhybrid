# v0.1.10 experiment readiness plan: can this run answer its question? (draft, 27 December 2026)

DRAFT, pending audits and checks. Planning only for this repository; a prototype exists outside it.

## Why

`PREFLIGHT_PLAN.md` refuses a run that would fail on its setup. It does not refuse a run that works perfectly and
cannot answer its question. That happened on 27 December 2026: a simulation ran 4,016,000 cases on ratios that were
all computed from the same seven measured series. A product of such ratios around a closed loop is 1 by
construction, so the search for a deviation could only answer "none". Every calculation was right. The planted
control passed as well, because the deviation had been planted in the computed ratios and not in the measurements.

Two lessons:
- What data construction destroys, no number of runs brings back.
- A control planted after the construction tests the scanner and not the experiment.

## Scope

Simulations, statistical trials and benchmarks (kind S of `TESTABILITY_MAP.md`), and the tests of the gates
themselves. Proof checks are not experiments in this sense. For them the rule on tests below applies.

## Rule

1. No experiment starts before its review says GO.
2. An effect is planted in the source world, before data collection and before any derived quantity.
3. The smallest effect worth finding is written down before the review. It comes from the question, never from a result.
4. A NO-GO experiment is redesigned, given other data, or declared an arithmetic control. It is not run and explained afterward.
5. A test counts only after it has caught a planted fault, and it names that fault. G0 already demands this of every gate.

## Checks

| Check | Refuses when | Reason string |
| --- | --- | --- |
| relevance | the question, the result that means yes or the result that means no is not written down | `experiment question not stated` |
| sufficiency | a field that the question needs is missing from the collected data | `required data missing: NAME` |
| structural degeneracy | random worlds all give the same answer | `result fixed by construction` |
| joint adequacy | a world with and a world without the effect give identical collected data | `effect not visible in collected data` |
| planting level | real data and made-up worlds differ in their columns, or the planted world breaks a relation that holds in the real data | `effect planted in a derived quantity` |
| frozen relation | without the effect the result hardly varies between worlds although it moves when the data are shaken, and nobody states how the relation can fail in nature | `result fixed by a relation in the source` |
| dependence | neighboring rows hang together in the real data and not in the made-up worlds | `made-up worlds lack the dependence of the data` |
| variants tried | the number of variants tried is not stated, or false alarms for the best of them exceed the rate | `variants tried not stated` |
| look-ahead | changing later data changes an earlier decision, or it is not stated whether decisions are made in time | `look-ahead: decision at T uses later data` |
| negative control | worlds without the effect raise alarms beyond the stated rate | `false alarm rate above limit` |
| positive control | a large planted effect is not found | `positive control not found` |
| discrimination | worlds with and without the effect are not told apart | `no discrimination` |
| sensitivity | the smallest effect worth finding is found too rarely, counting the uncertainty of the trial | `not sensitive to declared effect: found K of N` |
| external validity | what the result can never show is not written down | `limits not stated` |

Relevance and external validity can only be checked for being stated. Whether they are right is for a reader.

## Receipt

A GO writes a signed receipt that binds the digests of the experiment script, its description, the checker and the
input data. A change to any of them voids it: `readiness receipt stale: NAME`. A NO-GO result is recorded too, with
its reasons. The runner refuses a step declared as an experiment when it has no valid receipt:
`experiment without readiness receipt: NAME`. The verdict is printed beside the result in every report.

## Planted cases for G0

One failing case for each row above, all cases of the independent check, and these in particular:
- ratios computed from shared measurements, searched for a loop that does not close (degeneracy, joint adequacy);
- the same experiment with separately measured ratios, which must pass;
- the effect planted in the derived ratios while the measurements stay unchanged, which must be refused;
- a rule that reads one step of later data;
- a sound experiment with too few cases for its declared effect (sensitivity alone);
- a receipt from an older version of the script, and one copied from another script.

Sabotage: with each check disabled in turn, its own case must fail.

## Prototype results (27 December 2026)

One author's results on made-up worlds, unchanged under the version after the second repair.

| Experiment | Verdict | Reason |
| --- | --- | --- |
| loops over ratios computed from seven series | NO-GO | required data missing; same answer in 30 of 30 random worlds; 145 of 200 pairs of worlds identical; 0 of 50 large effects found |
| the same question on 28 separately measured ratios | GO | declared effect found in 200 of 200 worlds, no false alarm in 200 |
| three decision rules on 17 periods | NO-GO | sensitivity: the declared effect found in 4 to 14 percent of worlds; for one rule discrimination at its limit too |

The third row shows why the reason matters. That experiment is sound but too small, so its negative result is
inconclusive and not a refutation.

## Independent check of the prototype

A second agent, with verdicts sealed beforehand, broke the first version:

| Part | First version | After repair, same cases |
| --- | --- | --- |
| 24 experiments of known quality | 13 judged wrong: 6 bad ones passed, 7 good ones refused | right, except 2 left out and named |
| 44 ways to start an experiment | 28 not seen | all seen |
| 21 harmless commands | 6 refused | none refused |
| second sealed set of 12 | 9 right | 11 right |

What it teaches the port:
- **The very error that started this plan still passed** when the description itself planted the effect in the computed table. Hence the row on the planting level.
- A check that was silently skipped looked like a pass. Every row must be present in a receipt.
- Receipts stored by file name collide. They are bound to the path and to the imported modules.
- 200 worlds are too few near a limit: a true false alarm rate of 10 percent passed one time in five. Near a limit the trial goes on to 1,000, where it no longer passes.
- Matching words in commands misses starts and stops harmless ones. The runner knows its steps and needs no such guess.

The repaired version was tuned on these cases, so they show closed holes and not the absence of others.

## Second attack

A third agent attacked the repaired version with 60 new cases, sealed before it read the program bodies.

| Part | Repaired version, unseen cases | After the second repair, same cases |
| --- | --- | --- |
| 10 sound experiments | 10 right | 9 right, 1 until it states how its relation can fail |
| 10 bad experiments | 5 refused | 10 refused |
| 25 ways to start an experiment | 16 stopped | 25 stopped |
| 15 harmless commands | 13 let through | 15 let through |

The middle column is the honest measure of quality; the last one was tuned on its cases. Half of the bad experiments passed. Three of the five carried a relation built into the source, one had dependent rows, and one was the best of 148 variants. The three new rows above come from this. The guess at commands stays leaky by nature: the runner, which knows its steps, replaces it in the port.

## Limits

- The review reads a description of the experiment. A description that does not match the script passes. Binding both
  digests shows that they were reviewed together, not that they agree; an independent reader compares them before a
  result is published.
- The thresholds are conventions (80 percent found, 5 percent false alarms) and need calibration on known cases.
- A passed review says that the experiment can answer. It says nothing about the answer.

## Alternatives considered

| Option | For | Against |
| --- | --- | --- |
| review before the run (this plan) | cheap; stops useless runs | needs a description for each experiment |
| check results afterward only | no extra work beforehand | the run is already spent, and a clean null looks like a finding |
| written checklist without a program | simple | it would have passed the first row, since its control had passed |

**Recommendation:** the review as a preflight group, beside G3's, with receipts from the start.

## Steps

1. Independent check of the prototype, and repair: done twice. Unseen cases for the present version come before the port.
2. Port as `python/custodes_cert/readiness.py` with the G0 cases above.
3. A field in `steps.toml` that declares a step to be an experiment; refusal in the runner.
4. Review of the existing benchmarks. Those that fail are marked with the reason, not deleted.

Figures: none; the tables carry the content.
