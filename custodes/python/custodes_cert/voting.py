"""Collective decision (family F3): untrusted producer for the voting certificates.

Alternatives are 0..n-1; a ballot is a list of alternatives, best first; a profile is a list of ballots,
one per voter (the certificate may give multiplicities, `counts`, which `expand` turns into repeats). The
definitions follow lean/Custodes/Social/Voting.lean:

    prefers(b, x, y)   x occurs before y in b (an absent alternative sits at position len(b))
    margin(P, x, y)    #voters preferring x to y minus #voters preferring y to x
    plurality score    #ballots ranking the alternative first
    Borda score        sum over ballots of n - 1 - position (truncated at 0, as Nat subtraction is)
    Copeland score     #{y : margin(x, y) > 0} - #{y : margin(x, y) < 0}
    dictator j         1 for voter j's top choice, 0 otherwise (all 0 when voter j does not exist)
    outcome(r, t, P)   the first alternative of the tie-break order t that maximises r's score

Nothing here is trusted: every certificate it produces is checked by the Lean kernel and re-checked by
python/check_voting.py, which shares no code with this module.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence

MAX_ALTERNATIVES = 6      # the not-manipulable claim enumerates n! ballots in the kernel
MAX_VOTERS = 100          # voters after expanding counts; also the bound on voter and dictator indices

Ballot = list[int]
Rule = tuple[str, int]    # ("plurality" | "borda" | "copeland", 0) or ("dictator", j)


def expand(ballots: Sequence[Sequence[int]], counts: Sequence[int] | None = None) -> list[Ballot]:
    if counts is None:
        return [list(b) for b in ballots]
    if len(counts) != len(ballots):
        raise ValueError("counts must give one multiplicity per ballot")
    return [list(b) for b, c in zip(ballots, counts) for _ in range(c)]


def valid_ballot(b: Sequence[int], n: int) -> bool:
    return sorted(b) == list(range(n))


def pos(b: Sequence[int], x: int) -> int:
    return b.index(x) if x in b else len(b)


def prefers(b: Sequence[int], x: int, y: int) -> bool:
    return pos(b, x) < pos(b, y)


def margin(P: Sequence[Sequence[int]], x: int, y: int) -> int:
    return sum(1 for b in P if prefers(b, x, y)) - sum(1 for b in P if prefers(b, y, x))


def condorcet_winner(P: Sequence[Sequence[int]], n: int) -> int | None:
    for x in range(n):
        if all(margin(P, x, y) > 0 for y in range(n) if y != x):
            return x
    return None


def defeaters(P: Sequence[Sequence[int]], n: int) -> list[tuple[int, int]]:
    """For every x the first d != x with margin(x, d) <= 0; ValueError when some x has none (a winner)."""
    out: list[tuple[int, int]] = []
    for x in range(n):
        ds = [d for d in range(n) if d != x and margin(P, x, d) <= 0]
        if not ds:
            raise ValueError(f"alternative {x} is a Condorcet winner: it has no defeater")
        out.append((x, ds[0]))
    return out


def plurality(P: Sequence[Sequence[int]], n: int) -> list[int]:
    return [sum(1 for b in P if b and b[0] == x) for x in range(n)]


def borda(P: Sequence[Sequence[int]], n: int) -> list[int]:
    return [sum(max(0, n - 1 - pos(b, x)) for b in P) for x in range(n)]


def copeland(P: Sequence[Sequence[int]], n: int) -> list[int]:
    return [sum(1 for y in range(n) if margin(P, x, y) > 0) - sum(1 for y in range(n) if margin(P, x, y) < 0)
            for x in range(n)]


def scores(rule: Rule, P: Sequence[Sequence[int]], n: int) -> list[int]:
    name, j = rule
    if name == "plurality":
        return plurality(P, n)
    if name == "borda":
        return borda(P, n)
    if name == "copeland":
        return copeland(P, n)
    if name == "dictator":
        top = P[j][0] if j < len(P) and P[j] else None
        return [1 if x == top else 0 for x in range(n)]
    raise ValueError(f"unknown rule {name!r}")


def winners(s: Sequence[int]) -> list[int]:
    return [x for x, v in enumerate(s) if v == max(s)]


def outcome(rule: Rule, t: Sequence[int], P: Sequence[Sequence[int]], n: int) -> int | None:
    s = scores(rule, P, n)
    return next((x for x in t if s[x] == max(s)), None)


def gain(rule: Rule, t: Sequence[int], P: Sequence[Sequence[int]], n: int, i: int, b: Sequence[int]) -> bool:
    """Voter i's sincere ballot strictly prefers the outcome after reporting b to the sincere outcome."""
    Q = [list(x) for x in P]
    Q[i] = list(b)
    new, old = outcome(rule, t, Q, n), outcome(rule, t, P, n)
    return new is not None and old is not None and prefers(P[i], new, old)


def manipulation(rule: Rule, t: Sequence[int], P: Sequence[Sequence[int]], n: int, i: int) -> Ballot | None:
    """The first beneficial misreport in lexicographic order, or None (exhaustive over the n! ballots)."""
    if not 0 <= i < len(P):
        raise ValueError("voter out of range")
    for b in itertools.permutations(range(n)):
        if gain(rule, t, P, n, i, b):
            return list(b)
    return None
