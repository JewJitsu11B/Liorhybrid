# How the claim library reasons

DRAFT, 29 December 2026. `tools/links.py` implements this page; `tests/test_links.py` checks it; `proofs/Support.lean` proves the statements marked (Lean). The proofs compile with the three standard axioms. They have not been refereed.

## Links have types, and most paths prove nothing

A path in a graph is a hypothesis. It becomes a statement only if the types compose, the ends are the same statement, and the assumptions of both links can hold together.

| First link | Second link | Result |
|---|---|---|
| implies | implies | implies |
| implies | equivalent | implies |
| equivalent | any of implies, generalizes, contradicts | the second |
| generalizes | generalizes | generalizes |
| implies, generalizes (mixed) | | implies |
| implies, generalizes, equivalent | contradicts or refutes | contradicts, never refutes |
| contradicts, refutes | equivalent | contradicts |
| contradicts | contradicts, implies | nothing |
| uses | uses | uses: a dependence, not a truth |
| bears on, limits, shares definition, mentions | anything | nothing |

`A generalizes B` means that A gives B. `refutes` says that the source is established as well; a composed link cannot know that, so it only contradicts.

- **Joint premises stay together.** A link with several sources needs all of them. It is never split into pairs.
- **A link that holds for a part of a statement** (`"whole": false`) does not compose.
- **Several cards for one statement** are a joint `implies`, not one equivalence for each card.

Each composite gets one status:

| Status | Meaning |
|---|---|
| valid | both links certified, no assumption |
| conditional | both certified; the assumptions of both links are listed |
| undetermined | one link is only a candidate |
| vacuous | the assumptions cannot hold together. That is a finding about the assumptions, not an invalid proof |
| invalid | one link is known to be wrong |
| inapplicable | the types or the ends do not fit |

## Assumptions are checked as whole sets

A conflict is a smallest set of assumptions that cannot hold together. Its order is its size. Three assumptions can be compatible in every pair and impossible together, so testing pairs is not enough.

For each claim the program keeps the smallest admissible sets of assumptions that show it (its label).

| Operation | Rule | Proof |
|---|---|---|
| Another route to the same claim | join the lists, keep the smallest sets | (Lean) `up_union` |
| Joint premises | unions, one from each premise, keep the smallest admissible sets | (Lean) `up_joint` |
| A conflict | removes every set that contains it | `up_joint` states this for consistent sets |
| A claim shown and refuted | contains a smallest conflict that crosses both sides | (Lean) `contested_conflict` |
| Withdrawing assumptions | ends all support exactly when it meets every recorded route | (Lean) `withdraw_iff_hits` |

A claim is **shown**, **refuted**, **contested** (both, under different assumptions) or **open** (neither). **Resilience** is the smallest number of assumptions whose withdrawal ends every recorded route.

Decisions stay yes or no; what is known need not be. "May this be released?" has one answer, while a claim can be contested or open.

## Floors

| Floor | Holds |
|---|---|
| 0 | definitions, claims, objects |
| 1 | links, that is, statements about claims |
| 2 | comparisons of links |
| n | statements about entries of floor n - 1 and below |

- An entry stands one floor above the highest entry it is a statement about. Using a claim in a proof raises nothing.
- A link composed of links stays on their floor.
- The floor is not the length of a path and not the order of a conflict.
- Certification is a state of an entry, not a floor.

## Limits

- Labels and resilience speak of recorded routes. A route that was not found is not a route that does not exist.
- That two cards say the same thing is decided by a reader. The program checks types and assumptions, not meaning.
- Two routes with different premises are not shown to be independent evidence.
- A check whose premises were not recorded is shown as an assumption `check:<id>`.
- `links.json` is written by hand or proposed by a search. A proposal stays a candidate until someone checks it.

## Known relatives

Assumption-based truth maintenance (de Kleer, 1986) and the semiring view of provenance (Green, Karvounarakis, Tannen, 2007) use the same algebra of assumption sets. Nothing here is claimed as new mathematics.
