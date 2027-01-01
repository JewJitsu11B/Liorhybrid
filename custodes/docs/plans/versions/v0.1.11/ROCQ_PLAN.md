# Plan: a second proof system, Rocq (DRAFT, 1 January 2027)

Status: draft, pending independent review. Nothing is built and Rocq is not installed. Ordered by the owner on
1 January 2027. Belongs to v0.1.11, beside the semantic statement check; it does not delay v0.1.10.

## Purpose

Lean stays the primary system. Rocq (formerly Coq) proves a small set of foundational theorems a second time, from
the text of the paper and with its own definitions.

| Question | Answered today by | What Rocq adds |
|---|---|---|
| Validity: does a kernel accept the proof? | two kernels on the same Lean export (G3) | a proof in another type theory, with another kernel |
| Dependency: which axioms? | `#print axioms` | `Print Assumptions` on the second proof |
| Constructivity: is choice needed? | only what Lean lists; a Lean proof over the reals lists `Classical.choice` even where the idea needs none | a proof with no axioms, or the exact axiom that remains |
| Portability: does the result depend on the encoding? | nothing | a second encoding by another author |

Two kernels on one export cannot notice a statement that was translated wrongly into Lean. A second statement,
written without sight of the first, can.

## Theorems in scope

Information loss, marginalization, obstruction and minimal memory, in their finite form. Differential geometry,
functional analysis, Clifford algebras and category theory stay in Lean alone.

## Steps

### R0. Axioms first, in Lean alone
State each theorem in scope over finite types and rational numbers and list its axioms. Output: one table with
theorem, axioms of the present proof, axioms of the finite form. This needs no Rocq, and it selects the theorems
for R2. A finite form is its own claim with its own name; it never replaces the general theorem.

### R1. Installation, pinned
Rocq and the needed parts of Mathematical Components, versions and hashes pinned like the Lean toolchain, in an
environment of its own. Installing needs the owner's yes. The checker runs without network under a memory cap.

### R2. Second formalization, sealed
The author of the Rocq statement receives the text of the paper and not the Lean source. Statement first and locked,
then the proof. At most five theorems in the first round.

### R3. Check of the Rocq side
The separate checker of Rocq replays the compiled proof. Refused: `Admitted`, `Axiom`, `Parameter`, disabled guard or
universe checks, and every assumption not on the permitted list. The permitted list starts empty.

### R4. Comparison of the two statements
1. Hypotheses, quantifiers and conclusion are set side by side, and every difference is named.
2. Both systems evaluate their own definitions on the same finite cases, all cases up to a stated size. The tables
   must be identical.
3. A difference is a finding and is never averaged away. Equal tables support equal meaning on those cases; they are
   not a proof of equivalence, and the certificate says so.

### R5. Certificate
The existing certificate gains an optional part: hash of the Rocq statement, hash of the proof, checker version,
assumptions, result of R4. It states the four properties separately: validity, dependency, constructivity,
portability. No vote: a second proof never repairs a failed Lean gate, and a missing Rocq part is shown as missing,
never as a fault of the paper.

## Acceptance limits, fixed before any run

| Test | Limit |
|---|---|
| Comparison (R4) | at least 59 drawn changes of a statement (quantifier, hypothesis, strictness, index, domain), none missed; changes that leave the meaning alone are not reported as differences |
| Checker (R3) | at least 59 drawn faults in proof or settings, none accepted |
| Sound control | the unchanged pairs pass |
| Cost | time and memory per theorem recorded from the first one; the second round is decided on those numbers |

## Order

R0, then R1, R2, R3 and R4, then R5. R0 can start once v0.1.10 is out. The statement check of v0.1.11 comes first and supplies the
list of differences used in R4.

## Risks

- **Both authors make the same mistake.** The Lean source is withheld, and R4 evaluates definitions instead of reading names.
- **The second library costs more than it returns.** Five theorems first, then a decision on measured cost.
- **The finite form is mistaken for the theorem.** Separate names and separate certificates, linked in the library by type.
