# Paper standards, regulator and auditor: plan for v0.2.1

DRAFT, pending audits and checks. 18 December 2026.

**Release: v0.2.1** (owner, 18 Dec: "I think these should be v0.2.1 but add them to the v19 draft which you are
going to write after this plan is done"). It follows v0.2's public alpha. It goes into the Field Manual rev 19 draft
as a planned release, written once this plan is done.

The owner asked for three things:
- "Can we formalize the scientific method and minimal standards for writing papers based on best practices of
  various fields and journals?"
- "And a regulator to decide which standards to apply and an auditor to sign off."

## Starting point

`docs/paper_standard/PAPER_STANDARD.md` (207 lines) already covers formal mathematics and mathematical physics:
- front matter and section order;
- definitions D1, notation D2, claim status and fidelity D3/D4, correctness D5;
- a verification protocol and a three-reviewer peer audit;
- a pre-release checklist.

It is prose for a writer or agent to follow; no tool checks it.

The benchmark review of 18 December (four papers, `~/paper-review-0181/SUMMARY.pdf`) is the first evidence of
where prose rules fail:
- a claim was labeled `lean` with only numeric evidence (C036, Matrix edition);
- simulated confirmations were not marked on the claims they affect;
- the re-check route for several certificate families was missing, so the evidence actually used differed from
  the evidence the claim's kind promised.

## Roles (separation of duties)

The model is the one used in regulated engineering: independent verification and validation (IV&V), and the
three lines of defense from audit practice. Each role is a separate agent or session, with its own inputs, its own
outputs, and its own signing key.

| Role | Decides | Inputs | Output | May not |
|---|---|---|---|---|
| **Regulator** | Which standards apply to this paper, and which rules are waived and why | The paper and its claims register (kinds only, before any verdict) | A signed, locked **applicability ruling** | See review results; change a ruling after review starts except by a new, visible version |
| **Reviewer** | Whether each claim holds; what must be corrected | The paper and the locked ruling | Claims, verdicts, corrections and evidence (the review already built on 18 Dec) | Choose or relax its own standards |
| **Auditor** | Whether the review followed the ruling and its evidence stands | The ruling and the review's artifacts only, not the reviewer's reasoning | A signed **sign-off**: accepted, accepted with findings, or refused | Fix anything; it reports, the reviewer fixes |
| **Author** | Final word on the paper | All of the above | Accepts or rejects each correction | Waive a rule after the fact without a new ruling |

**Why the regulator comes first.** It locks the standards before results exist. A reviewer who picks the standards
after seeing results can choose lenient ones, the same failure the challenge-statement lock already prevents for
Lean statements.

**Alternatives considered:**
- **The reviewer picks its own profile.** Pros: cheaper. Cons: the conflict of interest above.
- **A fixed profile per venue.** Pros: simple. Cons: papers mix fields. Strong CP is mathematics, plus theoretical
  physics, plus empirical input (A6, the PDG values), so one venue profile misses part of it.

## The regulator

**Classification:** deterministic where possible, judgment recorded where not.
- Triggers from the claims register:
  - any `numeric` claim from measurement, or any empirical axiom, applies the statistics and data rules;
  - any `lean` or `cert` claim applies the formal-evidence rules;
  - any computation applies the reproducibility rules.
- Each trigger is a rule with a test.
- Field and venue judgments (for example, "this is a theoretical-physics paper aimed at Phys. Rev. D") are recorded
  with a reason. They may add profiles but never remove a triggered one.

**Ruling:**
- Format `custodes.ruling/1`: paper sha256, profiles applied, each rule in force, each waiver with its reason,
  regulator identity.
- Signed with the regulator key and locked before review.
- A changed ruling is a new version with both kept, as the challenge lock does.

**Waivers:**
- Allowed only with a stated reason, for example "no experiment, so preregistration does not apply".
- Shown in the paper's review report.
- A waiver of a core rule is refused.

## The standard (rev 2 of PAPER_STANDARD)

**Core, applied to every paper:**
- a claims register: every claim has a kind and evidence of the matching kind, and a `lean` claim cites a theorem
  name that resolves;
- definitions before use, and one meaning per symbol;
- an explicit axioms and open-assumptions section;
- the paper stands on its own (owner rule, 18 Dec), with a citation of the author's other work allowed only for a
  direct follow-on;
- citations validated through the ledger;
- a limitations section;
- simulated or delegated confirmations marked on each affected claim;
- every number reproducible from a named script or dataset.

**Profiles,** each traced rule by rule to its source in the survey (step 1):

| Profile | Main sources |
|---|---|
| Mathematics | AMS author guidance, the existing PAPER_STANDARD D1 to D5, formal-proof conventions |
| Theoretical physics | APS/AIP author guidance, dimensional and convention checks, assumptions vs derivations, physical claims scoped |
| Experimental and statistical | CONSORT, ARRIVE, PRISMA (as applicable), preregistration, effect sizes with intervals, data availability (TOP guidelines, Nature reporting summaries, ICMJE where clinical) |
| Computational and ML | NeurIPS and ACM reproducibility checklists, FAIR data principles, seeds, versions, environment, code availability |

**Kinds of rule.** Each rule is marked:
- `mechanical`: the manuscript gate checks it;
- `judgment`: the reviewer answers it, and the auditor samples it.

A judgment rule is never reported as checked by the tool.

**The method itself.** Every empirical or physical claim names:
- the hypothesis;
- the prediction;
- what result would refute it;
- the test actually run.

A mathematical claim names its proof route. This is the operational part of "formalize the scientific method": a
claim with no refutation condition is flagged, not refuted.

## The auditor

**Independence:**
- a different agent or session from the reviewer;
- reads only artifacts: the ruling, the claims register, the evidence files, the Lean, the certificates;
- never reads the reviewer's transcript or notes.

The independence is recorded in the sign-off and checked.

**Work:**
1. Confirm the ruling was locked before the first review artifact.
2. Re-run every mechanical check.
3. Recheck all `lean` evidence (kernel), all certificates (`custodiet cert recheck` and validate), and all numeric
   evidence (scripts re-run).
4. Sample judgment answers, at a stated rate, all of them on a first paper.
5. Plant faults: mutate copies of the review artifacts (relabel a claim, swap evidence, drop a confirmation marker)
   and confirm that the manuscript gate refuses each. An audit that plants none is refused.

**Sign-off:** `custodes.audit/1`, signed with the auditor key, binding the paper sha256, the ruling digest and the
review artifacts' digest.
- **Accepted:** every rule in force passes or is waived by the ruling.
- **Accepted with findings:** judgment findings that do not change a verdict.
- **Refused:** any mechanical failure, any evidence that does not re-check, a broken lock order, or reviewer and
  auditor not independent.

**Keys:** the regulator and auditor keys are new and separate from the battery, release and challenge-owner keys.
Creating them is the owner's step, as with every real key.

## Design candidate: admissible scientific discretion (not yet planned work)

Added at the owner's request on 18 December 2026 ("Add it"), from the Kan-extension discussion during the
synthesis paper. It is a candidate design, to be decided before step 4. It is not part of the steps below until
approved.

**Idea.** For a quantity the evidence partly determines, the evidence defines a band:
- its lower edge is one Kan extension of the known data along the readout;
- its upper edge is the other;
- in the ordered setting these are pointwise suprema and infima, with values in a complete lattice or the extended
  reals.

Three outcomes follow:
- **Forced:** the edges coincide. The evidence determines the value, and no ruling may choose otherwise.
- **Permitted:** a gap remains. A ruling may choose a point inside the band, and the choice is recorded as
  discretion, with its reason and the width of the gap.
- **Excluded:** the data are inconsistent: the lower edge is not below or equal to the upper (Lan not <= Ran, which in
  a general lattice includes the edges being incomparable). No value is admissible, and the evidence itself must be
  revisited.

A monotone extension exists exactly when the compatibility condition holds (i(a) <= i(b) implies f(a) <= f(b)), and
then every admissible value lies in the band.

**Safeguards (owner, 18 December 2026, from the follow-up discussion).**
- **Global admissibility.** Choosing a point inside the band separately at each place does not make an admissible
  policy. Example: x < y with both bands [0, 1], and choices g(x) = 1, g(y) = 0, each pointwise admissible but
  together not monotone. A ruling is admissible only if the whole selection is a monotone extension satisfying every
  other governing constraint. The check runs on the complete ruling, never point by point.
- **Inviolable requirements.** A nonzero gap never authorizes waiving a core rule or a hard gate. Discretion exists
  only inside the admissible domain the core rules leave; the existing Lean rule "a waiver never removes a core rule"
  applies first.
- **Partial orders.** Inconsistency is Lan not <= Ran, which covers incomparable edges in a lattice that is not a
  total order.

**Evidence narrows authority (property to prove).** Adding consistent data points can only raise the lower edge and
lower the upper one, so the band shrinks:
- new evidence reduces discretion;
- evidence that closes the band removes it.

A ruling made under a wider band is re-checked when the band narrows.

**Corollary candidate: propagation of a decision (owner's follow-up, 18 December 2026; not implementation work).**
Assume compatible data, values in a complete lattice, and the current band L(x) <= g(x) <= R(x). A decision fixes
g(x0) = c with L(x0) <= c <= R(x0), and is added as a binding constraint. The updated edges are:
- L'(x) = L(x) join c when x0 <= x, and L'(x) = L(x) otherwise;
- R'(x) = R(x) meet c when x <= x0, and R'(x) = R(x) otherwise.

This follows from the pointwise sup and inf formulas. A decision at one place narrows discretion elsewhere, in both
directions.

Consequence:
- **Sequential choice is sound.** Each decision taken inside the current, updated band keeps the data compatible, so
  a monotone extension exists after every step. Deciding in sequence, with propagation after each decision, is
  always admissible.
- **Simultaneous choice is not.** Choosing against the original bands is not always admissible; that is the
  global-admissibility example above.
- **Rule for the regulator.** Decide in sequence and propagate.

**Provenance.** A decision narrows the band the way evidence does, but it is not evidence. Each constraint carries
one of three tags:
- `empirical`: data or a verified result;
- `constitutional`: a core rule or hard gate;
- `commitment`: a prior ruling.

A commitment is never cited as a finding. It can be revisited without reopening the evidence, and revisiting it
re-propagates only its own constraint.

To prove in Lean with the rest: the update formulas, soundness of sequential choice, and that removing a commitment
restores the band it narrowed (when no other constraint gives the same bound).

**How it would enter the roles.**
- **Regulator:** a waiver or a profile choice is a point inside a nonzero gap. A choice outside the band is refused,
  and a "choice" where the band has width 0 is not a choice at all.
- **Auditor:** reports the total discretion a ruling used, as the sum of the chosen gaps, so that two rulings can be
  compared on how much they rest on judgment rather than evidence.
- **Lean:** finite order-theoretic statements, provable on finite posets next to the decision rules below:
  - the classification;
  - "every monotone extension lies in the band";
  - global admissibility as monotonicity of the whole selection;
  - band narrowing under added consistent data.

**Open before adoption.**
- Which quantities in a ruling are ordered: profiles as sets of rules, ordered by inclusion, are a natural first
  case.
- Whether the readouts of a review (verdicts, kinds) carry enough order for the band to be nontrivial.
- How the synthesis paper's own treatment of the Kan pattern comes out, since it is being evaluated against the
  answer key in `~/v018-briefs/benchmark_papers/answer_key_kan.md`.

**Alternative.** Keep discretion as a free-text reason on each waiver, as step 4 now has it. It is simpler, but the
amount of discretion is not measured, and nothing stops a "choice" that the evidence already forced.

## What is proved in Lean (kept small)

In `lean/Custodes/Policy/Review.lean`, compiled into the decision, as the release policy is:
- A review edition is `accepted` only if:
  - the ruling was locked before review;
  - every core rule passed;
  - every non-core rule passed or was waived with a reason;
  - the auditor's signature is valid;
  - the auditor is not the reviewer.
- A claim is `verified` only with evidence of its kind. `lean` needs a resolving theorem; `numeric` cannot stand in
  for `lean`.
- A waiver never removes a core rule.
- A refused audit cannot be overridden by a reused result.

The epistemology of the method itself is not formalized; only these decision rules are.

## Steps

| # | Step | Depends on | Notes |
|---|---|---|---|
| 1 | Survey: field and journal guidelines, one source table, each rule traced to its origin and venue | none | The one step needing outside research; outside sources looked up directly (not in the cal-rag corpus) |
| 2 | PAPER_STANDARD rev 2: core plus four profiles, each rule marked mechanical or judgment | 1 | Builds on rev 1; rev 1 kept |
| 3 | Claims-register schema `custodes.claims/1` (kind, evidence, theorem name, confirmation status) | none | Already implicit in the review's `claims.json` |
| 4 | Regulator: trigger rules with tests, ruling schema, signing and locking, waiver rules | 2, 3 | |
| 5 | Manuscript gate: mechanical rules as checks, with planted faults and sabotage cases per rule | 2, 3 | Needs v0.1.9 step 0's gap rules, so each rule has a fixture |
| 6 | Auditor: independence check, re-run, sampling, planted-fault step, sign-off schema | 4, 5 | |
| 7 | Lean decision rules (Review.lean) and its policy executable | 4, 6 | Same pattern as the release policy |
| 8 | Acceptance on the four benchmark papers | 4 to 7 | Must flag C036 and the missing confirmation markers; must accept what passed review |

Steps 1 and 3 can start now and run in parallel. Step 5 waits for v0.1.9 step 0.

## Open decisions for the owner

- **D1:** create the regulator and auditor keys, or use one paper-review key for both. Separate keys are
  recommended: one key can sign the ruling and the sign-off, which defeats the separation.
- **D2:** the sampling rate for judgment answers after the first paper (all of them on the first).
- **D3:** whether a person can act as auditor. If so, the person's sign-off uses their own key, and the
  independence check names them.
