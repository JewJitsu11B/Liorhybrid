# Custodiet Scientiam, explained simply

*Informal; no claims. This page explains the idea. The technical documents (`docs/PLAN.md`, the
explainer in `docs/explainer/`) are where every claim is stated and backed.*

*How these documents are written. The field manual, the novelty review and this page were compiled by an AI assistant (Claude, Anthropic) at the author's direction, from the project's code, run records and earlier editions. The prose is not the evidence: proofs are re-checked by Lean's kernel and an independent checker, computations are re-run by the gates, and quoted counts come from signed run records, which govern wherever the text disagrees with them.*

## The name

*Quis custodiet ipsos custodes?* is Latin for "who guards the guards?". *Custodiet scientiam* means "it will guard knowledge". Custodiet
Scientiam (formerly custodes) is a system for
checking that math and science results are right, and the name is the point: the checkers get
checked too.

## The problem

Computers can now check math proofs. A person writes a proof in a language called Lean, and a small,
carefully built program (the "kernel") reads every step. If one step is wrong, it refuses. That is
much stronger than a person reading the proof.

There is a catch. The checker only confirms the exact sentence it is handed. It has no idea what
the author *meant*. Three things can still go wrong:

1. **The wrong sentence got checked.** The paper says one thing and the checked statement says
   something slightly different, maybe weaker.
2. **The sentence is true for a silly reason.** "Every unicorn in this room is purple" is true,
   because there are no unicorns. A statement whose assumptions can never be met proves nothing.
3. **The important claim was never checked at all.** Think of the famous impossible staircase in
   Escher's drawing. Each flight of stairs, looked at alone, is perfectly normal. Only a walk all the
   way around shows that it ends back where it started, so the whole thing cannot
   exist. A checker shown one flight at a time never complains. The mistake lives in the sentence
   "so the staircase exists", and nobody handed that sentence to the checker.

AI systems are starting to write a lot of proofs and code. That makes checking cheap, so these
three gaps become the place where errors hide.

## What Custodiet Scientiam does

Think of it as airport security for results, with nine checkpoints (called gates, G0 to G8).
A result is only released if it passes every checkpoint the project turned on.

- **Untrusted helpers do the hard work.** Python programs do the heavy computing. Nobody has to
  trust them, because each answer comes with a *certificate*: a piece of evidence the Lean kernel
  can check by itself, with exact arithmetic and no rounding.
- **No cheating allowed.** Proofs may not contain "trust me" shortcuts (`sorry`, `admit`, extra
  axioms, or tricks that skip the kernel). A gate scans for them.
- **Checked twice, by strangers.** Every proof is re-checked by Lean's kernel in a fresh process,
  and again by a completely separate checker written by different people in a different language
  (nanoda, written in Rust). For one mistake to slip through, both would have to make the same one.
- **Every claim is pinned down.** Each claim in a paper points to one named, checked statement.
  Custodiet Scientiam records a fingerprint of that statement. If anyone later changes what it says, even a
  little, the fingerprint no longer matches and the change shows up for a person to review.
- **Silly truths are refused.** For each cited statement, Custodiet Scientiam asks for a small example showing
  the assumptions can actually be met. No unicorns.
- **Numbers are recomputed elsewhere.** Important numbers are recomputed with different tools, so
  one buggy program cannot fool everything.
- **When in doubt, block.** Every checkpoint answers accept, reject, or error. Anything other than
  accept stops the release. A confusing outcome is never treated as a pass. This is called
  *failing closed*.

## Guarding the guards

Here is the part that gives Custodiet Scientiam its motto. A security checkpoint that has never caught anything
might just be broken. So the first gate, G0, feeds the other gates known-bad inputs on purpose (a
fake proof, a hidden extra axiom, a quietly changed statement) and checks that each gate rejects
them. A gate that has never been seen failing does not count as tested.

## Signed, sealed, and attacked (version 0.1.8)

Version 0.1.8, released on 17 December 2026, added no new kinds of math. It made the guards themselves
harder to fool.

- **Signatures.** Every report the tool writes is now signed with a digital key, like a wax seal that
  cannot be copied. There are three keys, each allowed to seal only certain things: one for everyday
  test runs, one for official releases, and one for the person who owns the questions. A report with a
  missing, broken or wrong seal is thrown out, even if everything inside it looks fine.
- **The questions are locked before the answers arrive.** The owner of a project writes down each
  statement to be proved, as a fill-in-the-blank question, and seals the list with the owner key. When a
  proof shows up, the tool checks that it answers the sealed question word for word, and not an easier
  question that looks similar. Custodiet's own 83 statements are locked this way, and all 83 are proved
  exactly as written.
- **A locked room for the helpers.** The untrusted helper programs now run in a sandbox: they cannot
  reach the internet and cannot change the files that do the checking.
- **The attack list.** The public list of ways to fool the tool now has 31 entries: forged seals, a
  replayed old report, a swapped checker program, a statement quietly weakened, and more. Each one is
  tried on every release, and each must be refused for its own stated reason. All 31 are.
- **One clean final exam.** An official release is checked from scratch in one run, with nothing
  reused from earlier runs, and sealed with the release key. For 0.1.8 that run passed all 25 of its
  steps.

## More kinds of questions (version 0.1.9)

Version 0.1.9, released on 24 December 2026, added new kinds of questions and faster repeat checks.

- **Group decisions.** Who wins a vote under a stated rule, and when no rule can be fair in every way asked for.
- **Images.** How far a picture can drift from the original after a chain of processing steps, and whether
  overlapping tiles fit together.
- **Not grading the same page twice.** A proof that was already checked, and has not changed, can be accepted from
  its sealed record. The release run of 0.1.9 did this for the main proof library and said so in its report. All 32 of
  its required steps passed.
- **Known gap.** When a whole group of proofs is accepted that way, the tool does not notice if one of the stored record
  files is missing or altered. The repair belongs to the next version.

## The self-test

Anyone can watch the guards being guarded on their own computer. After installing, type:

```
custodiet selftest
```

It works like a teacher testing a new grader. It takes 53 answer sheets that are known to be perfect,
makes 3,585 copies with planted mistakes (a wrong number, a smudged digit, a missing row, a
page in the wrong order), and hands the whole pile to the tool without saying which is which. Most of
the copies even get a fresh, valid seal, so the tool cannot just check the seal; it has to read the
math.

A short report appears at the end: within seconds without Lean, and after five to twelve minutes with it. Its first line says whether everything behaved as
designed. Then it counts the two ways a checker can fail: letting a wrong answer through, and raising a
false alarm on a right one. If anything went wrong, it says where and why. The full explanation is in
[`docs/SELFTEST.md`](docs/SELFTEST.md).

## What has it actually checked?

Worked examples from several fields, including:

- **Shapes.** On a sphere, local mismatches can always be smoothed away. On a donut shape (a torus)
  some provably cannot. That is the staircase problem in real math.
- **Hidden defects.** Some flaws in a shape are invisible to ordinary counting and only show up with
  whole-number arithmetic. Custodiet Scientiam certifies one of these exactly.
- **Data from different studies.** Tables of data can agree on every shared column and still not
  come from any single real population. Custodiet Scientiam produces checkable proof either way.
- **Physics.** Force fields on a grid that wraps around (as in lattice simulations) can look
  identical around each loop taken separately and still be genuinely different. This is checked for
  the symmetry groups of the Standard Model of particle physics.
- **Drawing conclusions from data.** Given some measurements and one clearly stated rule, Custodiet Scientiam
  works out the range of answers that every model fitting the evidence agrees on. Then it says
  "yes", "no", or "can't tell". It never says yes or no when the evidence allows both.

## What it does *not* do

It cannot read minds. A person still has to decide whether the checked statement means what the
author intended. What Custodiet Scientiam does is shrink that human job to the smallest possible piece, write
down exactly what was checked and what is still trusted, and make sure nobody can quietly change it
later.

## What still has to be trusted

No system can check itself all the way down. Custodiet Scientiam lists everything still trusted in one place:
the Lean kernel (backed up by the second checker), three standard axioms that nearly all of modern
math uses, the wording of each statement (read by a person), and, for physics, the physical model
itself, because math cannot test a model against nature. Everything else is checked.

## Where it is going

Optimization problems and games can already be checked (version 0.1.6), and the tool already attacks
itself with a public list of tricks (version 0.1.8). Small fixes to the release process, voting and the
fairness of group decisions came with version 0.1.8.1, and images with version 0.1.9, the current one. Its biggest real-world test is the
math in its author's own research papers. Version 0.1.8 was run against all of it right after the release, and
0.1.8.1 inside its release run, without blocking it. Version 0.1.8.3 had no release run; when the test was run
for it three days later, two faults of the test itself made it fail, and they are repaired. Mistakes found there are fixed in the papers, and version 0.2 is declared only when that run finds none. Alongside that, it will
test claims about how people read signs and messages differently, without ever deciding what a message
"really" means. The full schedule is the Roadmap section of `README.md`.

## Where to go next

- `README.md`: how to run it.
- `docs/PLAN.md`: the full design, with the reasons behind each choice.
- `docs/plans/V0.2_PLAN.md`: the plan through version 0.2.
- `docs/explainer/gluing_obstructions.pdf`: the paper, with a longer plain-language opening.
