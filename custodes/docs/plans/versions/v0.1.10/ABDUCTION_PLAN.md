# v0.1.10 plan item: abduction as a certified step (draft 3, 23 December 2026)

DRAFT, pending audits and checks. Added at the owner's order of 23 December 2026: "Well, let's formalize it. Just because
people do it, doesn't mean [Custodiet] can't. Add it to the plan". Nothing here is in a release or on the main branch.

Draft 2 puts element matching at the center, as the owner corrected it on the same day: it is a joint constraint problem,
like the elements of murder. Guilt needs every element proven; the more elements are proven, the stronger the hypothesis or
the better the tool; and tools are combined so that one covers the gaps another leaves. Draft 1 had treated matching as a
table of separate findings and had said that the number of matched elements measures nothing. That was wrong.

Draft 3 adds the history of a case: withdrawn, late and translated findings, and findings that grow old. It also corrects one
statement of draft 2: when no explanation is left, the inputs contradict each other, and that alone does not say which is wrong.

## Purpose

Custodiet checks hypotheses; it has left finding them to people and programs. This item closes the part of that gap that is an
exact question. For a declared case it decides and certifies:

1. whether a hypothesis, or a tool, fits: all its elements hold, jointly, of one and the same case;
2. if not, why: a smallest set of elements that cannot hold together, or the elements that are still open;
3. how far the support has grown with the elements proven so far;
4. which smallest combinations leave no gap, and that none was missed;
5. which actions meet every explanation that is left, and when the case has to be reopened;
6. what a withdrawn finding changes: which conclusions stand, which are open again, and which are refuted by what remains.

The search is a program and stays untrusted. The certificate is checked.

## The framework it formalizes

S. L. Leizerman, "Framework for Identifying Potential Issues and Interventions" (capstone extract, section 1, 2025; extract
prepared August 2026): descriptive, diagnostic (to rules, then to the case), predictive and prescriptive analysis, with a
return to an earlier step when new information removes a conclusion.

| step of the framework | exact object | what is certified |
|:-|:-|:-|
| descriptive | records and findings, each with its source | nothing; they are inputs |
| diagnostic, to the rule | hypotheses (or tools), each with its elements | nothing; they are inputs, also when an AI proposes them |
| diagnostic, to the case | element matching: one joint choice of who, what and when that meets every element | matched, excluded or open; the list of explanations is complete |
| predictive | elements on which the remaining explanations differ | the observation that separates them |
| prescriptive | actions that meet every remaining explanation | no explanation is left untouched |
| return to an earlier step | no explanation is left, or a finding is withdrawn | a smallest conflict: at least one of its inputs is wrong, not which one |

## Definitions

- A **world** `w` is one complete choice: which hypothesis, which person, which event, which time.
- An **element** `i` is a condition `ok i w` on the whole choice.
- A **match** for the elements `S` is a world that meets all of them: `∃ w, ∀ i ∈ S, ok i w`.
- The **verdict** is *matched* (with the world), *excluded* (with a smallest set of elements that cannot hold together) or
  *open* (with the elements not yet proven). Open is never reported as excluded, nor as nearly matched.
- **Support** is the probability of the hypothesis given the elements proven. It is printed as a number only when the case
  declares weights; without them only its direction is stated.
- The **case file** is the ordered list of entries: a finding with its source and the steps by which it was translated, or the
  withdrawal of an earlier entry with its reason. Entries are added and never removed.
- A conclusion **stands** when findings that fit together show it, is **refuted** when they show its opposite, and is **open**
  otherwise.
- A **gap** of a tool or a cause is an element or finding it does not cover. A **combination** covers the union.

## Statements

Drafts: `JointMatchDraft.lean` (matching, support, synthesis) and `AbductionDraft.lean` (complete lists of combinations), in
`T:/tmp/claude/v0110/abduction/`. State: 37 theorems, no gap; Lean accepts both files, every theorem on propext, Classical.choice and Quot.sound only (checked
23 December 2026 against the Mathlib of commit 5c4410e3; a planted gap was caught). Not in the Library, no gate has run on them.

| theorem | says |
|:-|:-|
| `settled_iff` | a statement is settled by the case exactly when its denial has no match |
| `exists_core` | when there is no match, some elements already cannot hold together, and any fewer of these can |
| `parts_not_enough`, `triangle` | matching the elements one by one, or in any smaller groups, does not decide the joint match |
| `elements_not_joint` | two suspects, each with one element: every element on record, no match |
| `support_mono`, `support_lt` | every further element proven raises the support, unless it was already certain |
| `support_all`, `support_none` | all elements proven settle the hypothesis; one disproven excludes it |
| `shared_element` | an element two rivals share leaves their ratio as it was |
| `synthesis_iff`, `no_gap`, `gap_open` | tools used together establish the union of what they cover; a gap stays a gap |
| `two_glue_iff` | two partial matches combine exactly when they agree on what they share |
| `complete_iff`, `Complete.explains`, `Complete.none_iff` | when a list of combinations misses none, and when no explanation is left |
| `blocks_iff`, `Complete.blocks_iff`, `necessary_iff` | which actions meet every explanation; which cause is part of every one |
| `rules_as_causes` | candidate rules can be treated like candidate causes |
| `no_rule_decides`, `survivor_true_iff` | the limits: equal findings cannot be told apart; the last one standing is true exactly when the truth was on the list |

For the history of a case, from `canonicalization/lean/CalChecks/CausalRounds.lean` (54 theorems on the branch `strings-rounds`,
the draft of a paper; accepted by Lean on the same three axioms; an independent check refuted none; not in the Library). Six of its names
repeat theorems of the table above; the shared text goes into one module.

| theorem | says |
|:-|:-|
| `blame_not_which`, `core_blame`, `repair_iff` | an empty list does not say which input is wrong; some input of a smallest conflict is; of finitely many inputs, the rest fits when one input of each smallest conflict is taken back |
| `tolerant_iff`, `tolerant_truth` | tolerating r wrong findings is the same as withdrawing any r of them; the truth survives if no more than r are wrong |
| `three_ways`, `keeps_iff`, `no_new_refutation` | findings that fit show, refute or leave open; what a conclusion needs to stand after a withdrawal; losing support is no refutation |
| `shows_chain`, `provenance_needed` | supports that fit together add up along a chain of conclusions; the result does not say what it rests on |
| `forgets`, `file_minimal`, `late_finding` | the worlds left are not enough for later withdrawals, their present states are not enough for late findings, and nothing less than the file is enough for every withdrawal |
| `order_matters` | the order can matter when what a finding says depends on earlier ones |
| `carry_iff`, `route_iff`, `route_conflict` | when carrying findings loses nothing; when two routes agree; when one finding contradicts itself by its routes alone |
| `loops_fixed`, `counts_iff`, `loops_joint` | what every loop leaves alone; when the number of steps is enough and their order is not needed; loops that each spare something and together nothing |
| `fading_iff`, `forgiven` | when a running score can replace the file, if misfits can have any size; fading to zero can make a contradiction disappear without finding the error |

Two programs that share nothing with the Lean text tried every possibility on 14,000 small random cases: 733,166 checks, 0
wrong (`check_joint_3394.py`, `check_3390.py`, together 2 s). A third, `narrowing.py` of the paper draft, compared the
statements on the history of a case with 10,000 random finite cases: 323,775 checks, 0 wrong (about 6 s).

## Certificate kinds (three questions, each with a yes and a no)

| question | yes carries | no carries |
|:-|:-|:-|
| do all elements hold jointly | the world, checked element by element | a refutation of a smallest set of elements, checked step by step |
| is the list of smallest combinations complete | for each way of taking one part or more out of every member, the finding that stays open | a combination that contains no member of the list |
| do the chosen actions meet every explanation | a complete list, with an action that meets each member that is left | an explanation that no chosen action meets |

The history of a case needs no further kind. That a conclusion stands is shown by a world that fits a set of findings and by a
refutation of these findings together with the opposite of the conclusion; that it is refuted, in the same way with the
conclusion itself; that it is open, by two worlds, one on each side. After a withdrawal the certificates that did not use the
withdrawn entry stay valid, and only the others are made again. Whether two routes agree on a finding is decided by carrying it
along both, step by step.

Size: the number of smallest combinations can double with every finding (n findings with two causes each have 2^n), and the
general decision problems are hard [Eiter and Gottlob 1995]. The brief sets a limit from measurement. Above it the answer is a
named refusal; a part of the list is never called complete.

## What stays an input

- Hypotheses, elements, records and rules. A verdict holds for the case as declared; the report names each input and its source.
- New ideas. A person or an AI may propose further hypotheses, and Custodiet asks for them when none is left. A proposal is
  marked `proposed`. No certificate says that nobody could think of another.
- Weights, where a number for the support is wanted.
- The steps by which a record was translated, and their order. They count as inputs: a wrong or missing step can make right
  findings contradict each other.
- How much an old finding still bears on a question. That needs data; age alone does not make a finding less true.
- Whether "proven" is met for a record. In law and in medicine that is a judgment.

## Options

| option | for | against |
|:-|:-|:-|
| A. One hypothesis at a time: joint match, or why not | small, and already useful as a check of a tool's conditions of use | does not combine tools and cannot say that an explanation was missed |
| **B. A, plus combinations with a complete list (recommended)** | the whole round of the framework; every answer has a certificate | needs a size limit |
| C. B, plus certified numbers for the support | answers "how much stronger" | needs declared weights; a number can read as more than it is. Possible later on top of B, as bounds |
| D. General logic instead of finite cases | largest range | no complete search in general, so "none missed" is lost |

B includes the direction of the support (a stated theorem) and leaves the numbers to C.

How the history of a case is kept:

| option | for | against |
|:-|:-|:-|
| H1. Only the present result; a change means a new case | nothing to build | a withdrawal cannot be answered, and nothing shows that a finding ever counted |
| **H2. A case file that is only added to, verdicts computed again from it (recommended)** | answers every withdrawal; the past stays visible; certificates that do not use the entry are kept | the file grows; the order of entries and of translation steps has to be recorded |
| H3. H2, plus weights that fade with age | nearer to how old evidence is used | weights need data; a contradiction can fade away unexplained. Possible later, only beside the unweighted verdict and never to remove an entry |

## Steps and acceptance

1. **Lean modules** in `lean/Custodes/Abduction/`: matching, support, synthesis, complete lists, and the case file (the theorems
   on conflicts, withdrawals and routes; those on fading stay with the paper unless option H3 is chosen). `Shown` and `Closed` come
   from `Legal/Evidence.lean` if step LG of v0.1.9 has landed, and from a shared module otherwise. Standard axioms only.
2. **Search program**, untrusted. One planted case has the form on which the published method of 1987 missed solutions, as its
   correction of 1989 describes.
3. **Certificates, checkers, Rust re-check and Z3** for the six kinds, as for every other kind.
4. **Planted faults**, each refused by name: elements matched by two different persons; an element left out of the
   certificate; open reported as excluded; a set called smallest that is not; a combination missing from the list; two partial
   matches joined although they disagree; "none left" where one exists; a case over the size limit called complete; an entry deleted
   instead of withdrawn; a conclusion kept although its only support was withdrawn; a conclusion called refuted because its
   support is gone; a contradiction blamed on one input; two translation steps swapped.
5. **Corpus**: the six cases and the well of the paper draft, with a finding withdrawn; the record translated by two reforms;
   the two suspects; the team of the manual before and after the clinic's report; the two planets; n findings with
   two causes each up to the limit; one tool of Custodiet itself, matched by its conditions of use.
6. **Report**: inputs with sources, verdict, the open elements as the next things to look at, what the combination covers, and
   in plain words what the verdict does not say.
7. **Command**: `custodiet explain <case>`; a person or an agent writes the case file. `--without <entry>` shows what a withdrawal
   would change before it is made.
8. **Independent check** by a role that did not build it, with its own search over all possibilities on random cases.

Place in v0.1.10: its own family beside the certificate library; neither waits for the other. If it is not sound when v0.1.10
is assembled, it moves on and the release does not wait. No part of v0.1.9 depends on it.

## References (records or pages read on 23 December 2026)

- 18 U.S.C. 1111(a), Murder; In re Winship, 397 U.S. 358 (1970): every element, each proven.
- E. C. Freuder, Synthesizing constraint expressions, Commun. ACM 21 (1978) 958-966, 10.1145/359642.359654.
- H. R. Fischer, Abductive reasoning as a way of worldmaking, Found. Sci. 6 (2001) 361-383, 10.1023/A:1011671106610.
- P. A. Flach and A. C. Kakas, Abductive and inductive reasoning: background and issues, in Abduction and Induction, Springer
  2000, 1-27, 10.1007/978-94-017-0606-3_1.
- I. Douven, Abduction, Stanford Encyclopedia of Philosophy.
- R. Reiter, A theory of diagnosis from first principles, Artif. Intell. 32 (1987) 57-95, 10.1016/0004-3702(87)90062-2.
- R. Greiner, B. A. Smith and R. W. Wilkerson, A correction to the algorithm in Reiter's theory of diagnosis, Artif. Intell.
  41 (1989) 79-88, 10.1016/0004-3702(89)90079-9.
- T. Eiter and G. Gottlob, The complexity of logic-based abduction, J. ACM 42 (1995) 3-42, 10.1145/200836.200838.
- B. C. van Fraassen, Laws and Symmetry, Oxford University Press 1989 (as cited by Douven).
- R. Baum and W. Sheehan, In Search of Planet Vulcan, Plenum 1997, 10.1007/978-1-4899-6100-6.
- J. Doyle, A truth maintenance system, Artif. Intell. 12 (1979) 231-272, 10.1016/0004-3702(79)90008-0.
- J. de Kleer, An assumption-based TMS, Artif. Intell. 28 (1986) 127-162, 10.1016/0004-3702(86)90080-9.
- A. Nerode, Linear automaton transformations, Proc. AMS 9 (1958) 541-544, 10.1090/S0002-9939-1958-0135681-9.
- W. Ambrose and I. M. Singer, A theorem on holonomy, Trans. AMS 75 (1953) 428-443, 10.1090/S0002-9947-1953-0063739-1.
