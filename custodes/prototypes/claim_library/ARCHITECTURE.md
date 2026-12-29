# How the claim library reasons

DRAFT, 29 December 2026. `tools/links.py` implements this page; `tests/test_links.py` checks it; `proofs/Support.lean` proves the statements marked (Lean). The proofs compile with the three standard axioms. They have not been refereed.

## Links have types, and most paths prove nothing

A path in a graph is a hypothesis. It becomes a statement only if the types compose, the ends are the same statement, and the assumptions of both links can hold together.

Read every link as "first claim, type, second claim". The table is for a path from A to B to C; `gives` stands for implies, generalizes or equivalent.

| A to B | B to C | A to C |
|---|---|---|
| implies | implies, generalizes, equivalent | implies |
| generalizes | implies | implies |
| generalizes | generalizes, equivalent | generalizes |
| equivalent | implies, generalizes, equivalent | the second |
| gives | contradicts, refutes | contradicts, never refutes |
| contradicts, refutes | equivalent | contradicts |
| contradicts, refutes | implies, generalizes, contradicts, refutes | nothing |
| uses | uses | uses: a dependence, not a truth |
| uses | any other, and the reverse | nothing |
| bears on, limits, shares definition, mentions | anything, and the reverse | nothing |

- **Directions.** `A generalizes B` means that A gives B. `A uses B` means that A rests on B. `A refutes B` means that A is established and contradicts B; a composed link cannot know the first half, so it only contradicts. `A limits B` and `A bears on B` point from the remark to the claim.
- **Either end.** `equivalent` and `contradicts` can be read from both ends, and `A refutes B` says also that B contradicts A. So `A contradicts B` and `C implies B` give `A contradicts C`.
- **Joint premises stay together.** Only `implies` may have several sources, and it needs all of them. It is never split into pairs.
- **A link that holds for a part of a statement** (`"whole": false`) composes only as `uses`. It is not used for labels.
- **Several cards for one statement** are a joint `implies`, not one equivalence for each card.

Each composite gets one status:

| Status | Meaning |
|---|---|
| valid | both links certified, no assumption, and none of the claims that the links show carries a condition |
| conditional | both certified; the assumptions of both links are listed, and the condition of each claim that they show. An equivalence shows both of its ends |
| undetermined | one link is only a candidate |
| vacuous | the assumptions cannot hold together. That is a finding about the assumptions, not an invalid proof |
| invalid | one link is known to be wrong |
| inapplicable | the types or the ends do not fit |

The command `compose` follows one path through two links and reports one composite. Two links can say more together, for instance if they share two claims, or if a claim leads to its own contradiction. The command `label` uses all certified links that hold for whole statements. It finds what they say together about one claim, given the assumptions; it does not list relations between claims that are not shown.

## Assumptions are checked as whole sets

A conflict is a smallest set of assumptions that cannot hold together. Its order is its size. Three assumptions can be compatible in every pair and impossible together, so testing pairs is not enough.

An assumption is an axiom, an assumption of a link, the condition of a claim (`condition:<claim>`), or a check without recorded premises (`check:<derivation>`), because such a check can itself be withdrawn. An assumption that carries the name of a claim is that claim, so it counts only as far as the claim is shown. A link cannot name the condition of a claim among its own assumptions: the program adds it wherever the claim is shown.

When a derivation refutes claims, the condition of each of them whose recorded state is refuted is listed with it, and the derivation itself is an assumption too (`check:<derivation>`). When a link contradicts a claim, only the assumptions of the link are listed.

Every record has the form "these together give that" or "these cannot all hold". For records of this form the two searches below miss nothing: `tests/test_links.py` compares them, and the composites, with all truth assignments.

For each claim the program keeps the smallest sets of assumptions that show it, and the smallest that show it false (its labels).

| Operation | Rule | Proof |
|---|---|---|
| Another route to the same claim | join the lists | (Lean) `up_union` |
| Two joint premises | unions, one set from each; more premises one after the other | (Lean) `up_joint`, among consistent sets |
| Smallest sets only | a set that contains another one is dropped; the sets above the list stay the same | no proof of its own |
| A conflict | every set of assumptions from which a contradiction follows, recorded or derived; smallest ones are kept | no proof of its own |
| A refutation | what leads to a contradiction once the claim is assumed | no proof of its own |
| A claim shown and refuted | the two sets together contain a conflict that crosses both sides | (Lean) `contested_conflict` |
| Withdrawing assumptions | ends all recorded support exactly when it meets every recorded route | (Lean) `withdraw_iff_hits` |

A claim is **shown**, **refuted**, **contested** (both, from different sets of assumptions that cannot hold together) or **open** (neither).

**Resilience** is the smallest number of assumptions whose withdrawal ends every recorded route. Assumptions listed under `background` are never withdrawn. A claim that is no axiom cannot stand there; the assumptions it rests on can. If a route needs only those, the support cannot be ended, and the program says so.

Decisions stay yes or no; what is known need not be. "May this be released?" has one answer, while a claim can be contested or open.

## Floors

| Floor | Holds |
|---|---|
| 0 | definitions, claims, objects |
| 1 | links between claims: each stands one floor above its ends |
| 2 | comparisons of links |
| n | statements about entries of floor n - 1 and below |

- An entry stands one floor above the highest entry it is a statement about. Using a claim in a proof raises nothing.
- A link composed of links is again a statement about two claims, so it stays on their floor. The program does not store composed links.
- The floor is not the length of a path and not the order of a conflict.
- Certification is a state of an entry, not a floor.

## Limits

- Alternatives ("one of these holds") cannot be recorded, so nothing is concluded from them.
- Shown and refuted are relative to the records. A refutation nobody recorded is not seen.
- With too many sets of assumptions the program stops and says so; it never cuts a list.
- That evidence is named is checked, not that it is good.
- Labels and resilience speak of recorded routes. A route that was not found is not a route that does not exist.
- That two cards say the same thing is decided by a reader. The program checks types and assumptions, not meaning.
- Two routes with different premises are not shown to be independent evidence.
- A name that no claim, check or link uses is refused, because a misspelled conflict would do nothing. A wrongly recorded one is not noticed.
- `links.json` is written by hand or proposed by a search. A proposal stays a candidate until someone checks it.

## Known relatives

Assumption-based truth maintenance (de Kleer, 1986) and the semiring view of provenance (Green, Karvounarakis, Tannen, 2007) use the same algebra of assumption sets. Nothing here is claimed as new mathematics.
