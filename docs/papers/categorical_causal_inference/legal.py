"""Legal causation as finite sums: ranges for the but-for question, tests for several acts, and joint proof of elements.

A pair law is (harm either way, harm only with the conduct, harm only without it, no harm either way).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from fractions import Fraction
from itertools import combinations

from beartype import beartype

ZERO, ONE = Fraction(0), Fraction(1)
Acts = frozenset[int]
Harm = Callable[[Acts], bool]


@beartype
def necessity_range(p1: Fraction, p0: Fraction) -> tuple[Fraction, Fraction]:
    """Smallest and largest share of but-for cases among those harmed with the conduct, given the two risks.

    pre: 0 < p1 <= 1 and 0 <= p0 <= 1
    post: 0 <= __return__[0] <= __return__[1] <= 1
    """
    return max(ZERO, 1 - p0 / p1), min(ONE, (1 - p0) / p1)


@beartype
def verdict(p1: Fraction, p0: Fraction, standard: Fraction) -> str:
    """'shown' if every law with these risks exceeds the standard, 'refuted' if none does, 'open' otherwise.

    pre: 0 < p1 <= 1 and 0 <= p0 <= 1 and 0 <= standard < 1
    post: __return__ in ('shown', 'refuted', 'open')
    """
    if p0 < (1 - standard) * p1:
        return "shown"
    return "refuted" if 1 - p0 <= standard * p1 else "open"


@beartype
def records_range(harmed: Fraction, unharmed: Fraction, harmed_without: Fraction, unharmed_without: Fraction,
                  trial_without: Fraction) -> tuple[Fraction, Fraction]:
    """The same range when records (four joint shares) and the trial's risk without the conduct are both known.

    pre: harmed > 0 and min(unharmed, harmed_without, unharmed_without) >= 0
    pre: harmed + unharmed + harmed_without + unharmed_without == 1
    pre: harmed_without <= trial_without <= 1 - unharmed_without
    post: 0 <= __return__[0] <= __return__[1] <= 1
    """
    low = max(ZERO, (harmed + harmed_without - trial_without) / harmed)
    return low, min(ONE, (1 - trial_without - unharmed_without) / harmed)


@beartype
def subsets(acts: Collection[int]) -> list[Acts]:
    return [frozenset(c) for n in range(len(acts) + 1) for c in combinations(sorted(acts), n)]


@beartype
def but_for(harm: Harm, acts: Acts) -> Acts:
    """Acts without which, the others staying as they were, the harm does not occur."""
    return frozenset(i for i in acts if harm(acts) and not harm(acts - {i}))


@beartype
def ness(harm: Harm, acts: Acts) -> Acts:
    """Acts that are a necessary element of some sufficient set of the acts done."""
    return frozenset(i for s in subsets(acts) for i in s if harm(s) and not harm(s - {i}))


@beartype
def minimal_sufficient(harm: Harm, acts: Acts) -> list[Acts]:
    """Sufficient sets of the acts done from which no single act can be removed."""
    return [s for s in subsets(acts) if harm(s) and not any(harm(s - {i}) for i in s)]


@beartype
def claim_range(elements: Sequence[Fraction]) -> tuple[Fraction, Fraction]:
    """Range of the probability that all elements hold, given the probability of each.

    pre: len(elements) > 0 and all(0 <= q <= 1 for q in elements)
    post: 0 <= __return__[0] <= __return__[1] <= 1
    """
    return max(ZERO, 1 - sum((1 - q for q in elements), ZERO)), min(elements)


@beartype
def enough_each(elements: int, standard: Fraction) -> Fraction:
    """Above this probability for each element, the whole claim is above the standard whatever the dependence.

    pre: elements > 0 and 0 <= standard <= 1
    post: standard <= __return__ <= 1
    """
    return 1 - (1 - standard) / elements


@beartype
def guaranteed(elements: int, standard: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    """What the claim is sure to exceed when each element exceeds the standard, for three meanings of "each".

    Nested: every element contains the earlier ones.  Step by step: each is judged given that the earlier ones hold.
    Separately: each is judged alone.  For separate elements the value itself is reached only when it is zero.

    pre: elements > 0 and 0 <= standard <= 1
    post: 0 <= __return__[2] <= __return__[1] <= __return__[0] <= 1
    """
    return standard, standard**elements, max(ZERO, 1 - elements * (1 - standard))
