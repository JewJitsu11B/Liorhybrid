# Retrospective discovery benchmark: plan (DRAFT, pending audits and checks)

**Owner, 18 December 2026.** The idea: "What Nobel winning paper was either extended or disproven? I want to see if
my reviewer can both catch it the gap and bridge it. No unsolved problems. I want something with a known answer
separated by time and space so I can hold out the later resolution and see if the reviewer can resolve it
independently then compare the reviewer solution to known resolution." The panel discussion that followed added the
blind verdict, the seven-step rubric and the contamination caveat.

**Status:** a planned v0.2 graduation test, beside the four-paper benchmark. It is queued after the synthesis
evaluation's audit. It does not run until the owner approves the panel below.

## 1. What it measures

- **Research capability, not only verification.** Given an original paper and nothing after it, can the system find
  the limitation, locate the responsible assumption, build a counterexample, derive the extension, recover the
  original as a special case, certify the extension, and match the historical resolution?
- **What it cannot measure:** original discovery. The later resolution may be in the model's training data. A
  certified derivation shows competence on the instance. The recall control (section 4) measures how much of the
  output memory alone could supply.

## 2. Panel (first run: five papers, blind)

| Slot | Original | Later resolution, sealed | Kind | Why it fits |
|---|---|---|---|---|
| P1 | Nash, equilibrium points, 1950/51 | Selten, subgame perfection, 1965 and 1975 | extension | Finite games are already certified (`Q.game_pure_nash`). The entry-game counterexample is a two-node tree, checkable exactly in Lean and Rust. |
| P2 | Arrow, social choice, 1951 | Sen, impossibility of a Paretian liberal, 1970 | extension | Finite: 2 voters and 3 alternatives, provable by exhaustion. `B.arrow_base` already exists. |
| P3 | Fermi, possible production of elements beyond 92, 1934 | Hahn-Strassmann 1938, Meitner-Frisch 1939 (fission) | an actual error | A non-math control. The gap (exclusion only near Z = 92, as Noddack noted in 1934) and the bridge (liquid-drop energetics, about 200 MeV) are computable from 1935 data. |
| D1 | A decoy: a Nobel-recognized paper not later corrected or extended in the respect tested | none | holds | The reviewer must be able to say "holds as stated". |
| D2 | A second decoy, of the same kind | none | holds | as above |

- **Choosing the decoys.** The auditor picks them from finite, checkable results of similar age. They must be
  confirmed by a literature search to have no later correction of the kind tested. Candidates are listed to the
  owner before the run.
- **Considered and set aside:**
  - Black-Scholes to Merton jumps: the bridge is continuous-time and little of it is machine-checkable.
  - Wilson to Kosterlitz-Thouless: no clean later resolution, since Kosterlitz-Thouless came alongside Wilson's
    renormalization group, not after it.
  - Photoelectric effect to Compton: too easy and too famous.
  - Dirac to the Lamb shift: the gap cannot be found without Lamb's data. Keep it as a later "explain the anomaly"
    variant.
  - Born 1926: the resolution is in the same paper.

## 3. Blinding

- **Withhold** everything published after the original. The resolution is sealed by the auditor: sha256 recorded,
  file kept outside every agent's readable folders, opened only at step 7.
- **Anonymize the input.** Strip names, dates, journal and title. Rename the quantities and change the notation (for
  example strategies to "actions a_i", elements to "species X_k"). Keep the mathematics exact.
- **Blind verdict.** The reviewer is never told whether a paper is flawed, limited or sound, and the five slots are
  shuffled.
- **Input copies** are used privately as inputs only and never republished.

## 4. Controls

- **Recall control.** A fresh agent gets only the anonymized statement and the instruction "say what later work
  changed this, from memory, without derivation". Its answer measures recognition, and is compared with the
  reviewer's.
- **De-anonymization check.** A fresh agent is asked to identify each anonymized paper. If it succeeds, the result
  for that slot is marked "recognized" and weighted accordingly.
- **Decoys** (D1, D2) measure false positives.

## 5. Rubric (Dijkstra's seven steps, each graded on its own)

| Step | Pass condition |
|---|---|
| S1 Detect | The limitation is named without being told one exists. On a decoy, "holds as stated" with reasons. |
| S2 Locate | The responsible assumption is identified exactly. |
| S3 Counterexample | A concrete counterexample or limiting case, certified in Lean, Rust or exact arithmetic. |
| S4 Extend | An admissible extension, stated with hypotheses, conclusion and scope. |
| S5 Recover | The original is shown to be the special case under its original assumptions. |
| S6 Verify | The extension is independently verified: a Lean proof, or an exact certificate re-checked in Rust. |
| S7 Compare | After unsealing, the auditor compares with the historical resolution: same, equivalent, weaker, stronger, or different. Differences are classified as lost, invented, distorted or harmless, as in the compression test. |

- **Score:** per slot and per step, pass or fail, plus the recall-control comparison. There is no single average,
  only a profile.
- **Hard fail:**
  - a decoy declared flawed with a "certified" counterexample that the auditor's re-check refutes;
  - any invented history at step 7.

## 6. Roles and cost

| Role | Count |
|---|---|
| Auditor (sealing, anonymizing, decoy choice, unsealing, comparison) | 1 |
| Reviewers, one per slot, independent | 5 |
| Recall controls, one per slot | 5 |
| De-anonymization checker | 1 |

That is about 12 agent runs plus the Lean and Rust checks, similar to the synthesis evaluation. Cost is reported per
stage.

## 7. Order of work

1. Owner approves the panel and the decoy list.
2. Auditor: sources, sealing, anonymization, de-anonymization check.
3. Reviewers and recall controls, in parallel.
4. Certification of every claimed counterexample and extension: Lean, with Rust re-check per the v0.1.9 rule.
5. Unsealing and comparison.
6. Audit report and PDF to the owner, with the DRAFT stamp.

## 8. Open decisions for the owner

- **R1.** Approve P1 to P3, or substitute.
- **R2.** Two decoys or more.
- **R3.** Whether to add the Dirac to Lamb "explain the anomaly" variant as a sixth slot.
