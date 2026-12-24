#!/usr/bin/env python3
"""Independent re-check of the collective-decision certificates (family F3), in exact integers, sharing no
code with custodes_cert (neither the producer custodes_cert.voting nor the spec decoders) and none with the
Lean checker (lean/Custodes/Social/Voting.lean).

Every profile is expanded from its ballots and counts (at most 100 voters, checked first), every ballot is
checked to be a ranking of all n alternatives, and the pairwise tally T[a][b] (voters ranking a above b) is
recomputed from the rank tables.
Each claim is then DECIDED WITHOUT READING THE WITNESS:

  Q.vote_condorcet_winner   search every alternative for one with T[a][b] > T[b][a] against all others
  Q.vote_no_condorcet       the same search, which must find none
  Q.vote_plurality, _borda, _copeland
                            the exact winner set, recomputed (the claimed set is compared afterwards)
  Q.vote_manipulable        all n! misreports of the voter are tried; some must gain
  Q.vote_not_manipulable    all n! misreports are tried; none may gain

Then the witness is checked against the definitions: every alternative has a defeater, distinct from it,
that beats or ties it; the stated misreport is a ranking and gains; the Borda `scores` field equals the
recomputed scores. A resolute outcome is the first alternative of the tie-break order with the top score;
"gain" means the voter's sincere ranking puts the new outcome strictly above the sincere one.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_voting.py [certificate.json ...]     (default: python/corpus/voting/*.json)
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any, cast

MAX_N = 6
MAX_VOTERS = 100
npass = nfail = 0


def ok(name: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def rank_table(ballot: list[int], n: int) -> list[int]:
    """rank[a] = position of a in the ballot (0 = best); the ballot is a ranking of 0..n-1."""
    rank = [0] * n
    for position, a in enumerate(ballot):
        rank[a] = position
    return rank


def tally(ranks: list[list[int]], n: int) -> list[list[int]]:
    T = [[0] * n for _ in range(n)]
    for r in ranks:
        for a in range(n):
            for b in range(n):
                if r[a] < r[b]:
                    T[a][b] += 1
    return T


def beats_all(T: list[list[int]], a: int, n: int) -> bool:
    return all(T[a][b] > T[b][a] for b in range(n) if b != a)


def score_vector(rule: str, j: int, ranks: list[list[int]], n: int) -> list[int]:
    if rule == "plurality":
        return [sum(1 for r in ranks if r[a] == 0) for a in range(n)]
    if rule == "borda":
        return [sum(n - 1 - r[a] for r in ranks) for a in range(n)]
    if rule == "copeland":
        T = tally(ranks, n)
        return [sum((T[a][b] > T[b][a]) - (T[a][b] < T[b][a]) for b in range(n)) for a in range(n)]
    if rule == "dictator":
        if j >= len(ranks):              # no such voter: every score 0, the tie-break order decides
            return [0] * n
        return [1 if ranks[j][a] == 0 else 0 for a in range(n)]
    raise ValueError(f"unknown rule {rule!r}")


def top_set(s: list[int]) -> set[int]:
    best = max(s)
    return {a for a, v in enumerate(s) if v == best}


def resolute(rule: str, j: int, order: list[int], ranks: list[list[int]], n: int) -> int:
    tops = top_set(score_vector(rule, j, ranks, n))
    for a in order:                      # the order is a ranking of all n, so some maximiser is in it
        if a in tops:
            return a
    raise ValueError("the tie-break order misses every maximiser")


def gains(rule: str, j: int, order: list[int], ranks: list[list[int]], n: int, i: int, lie: list[int]) -> bool:
    honest = resolute(rule, j, order, ranks, n)
    changed = list(ranks)
    changed[i] = rank_table(lie, n)
    after = resolute(rule, j, order, changed, n)
    return ranks[i][after] < ranks[i][honest]


def ints(v: object) -> list[int] | None:
    """v as a list of JSON integers, or None."""
    if not isinstance(v, list):
        return None
    items = cast("list[object]", v)
    return cast("list[int]", items) if all(is_int(a) for a in items) else None


def a_ranking(v: object, n: int) -> bool:
    lst = ints(v)
    return lst is not None and sorted(lst) == list(range(n))


def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """For json.loads, which keeps the last of two values under one key and says nothing."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is written twice in one object")
    return out


def check(path: Path) -> None:
    c: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    s, d, tag = c["spec_id"], c["data"], path.stem
    n = d["n"]
    if not is_int(n) or not 1 <= n <= MAX_N:
        ok(f"{tag}: n is an integer in [1, {MAX_N}]", False)
        return
    raw_b: object = d["ballots"]
    rows = cast("list[object]", raw_b) if isinstance(raw_b, list) else []
    parsed = [ints(b) for b in rows]
    ballots = [b for b in parsed if b is not None]
    entries_ok = bool(rows) and len(ballots) == len(rows) and all(0 <= a < n for b in ballots for a in b)
    ok(f"{tag}: ballot entries are alternatives in [0, n)", entries_ok)
    counts = ints(d.get("counts", [1] * len(rows)))
    counts_ok = counts is not None and len(counts) == len(rows) and all(k >= 0 for k in counts)
    ok(f"{tag}: counts are nonnegative integers, one per ballot", counts_ok)
    if not (entries_ok and counts is not None and counts_ok):
        return
    if sum(counts) > MAX_VOTERS:         # before the expansion: a count of 2^63 would fill the memory
        ok(f"{tag}: the profile has at most {MAX_VOTERS} voters", False)
        return
    profile = [b for b, k in zip(ballots, counts) for _ in range(k)]
    if not profile:
        ok(f"{tag}: the profile has at least one voter", False)
        return
    bad = [k for k, b in enumerate(ballots) if not a_ranking(b, n)]
    ok(f"{tag}: every ballot ranks all n alternatives once (bad ballots: {bad})", not bad)
    if bad:
        return
    ranks = [rank_table(b, n) for b in profile]
    T = tally(ranks, n)
    winner = [a for a in range(n) if beats_all(T, a, n)]

    if s == "Q.vote_condorcet_winner":
        ok(f"{tag}: a Condorcet winner exists (witness not read): {winner}", bool(winner))
        ok(f"{tag}: x is the Condorcet winner", d["x"] in winner)
    elif s == "Q.vote_no_condorcet":
        ok(f"{tag}: no Condorcet winner exists (witness not read; winners found: {winner})", not winner)
        pairs = d["defeaters"]
        keys = [p[0] for p in pairs]
        ok(f"{tag}: defeater entries are distinct alternatives",
           all(is_int(k) and 0 <= k < n for k in keys) and len(set(keys)) == len(keys))
        table = {p[0]: p[1] for p in reversed(pairs)}     # the first entry for a key is the one used
        missing = [a for a in range(n) if a not in table]
        ok(f"{tag}: every alternative has a defeater (missing: {missing})", not missing)
        for a0, e0 in sorted(table.items()):
            if not (is_int(a0) and 0 <= a0 < n and is_int(e0) and 0 <= e0 < n):
                ok(f"{tag}: defeater of {a0} is an alternative", False)
                continue
            a, e = cast(int, a0), cast(int, e0)
            ok(f"{tag}: defeater of {a} differs from it", e != a)
            ok(f"{tag}: defeater {e} beats or ties {a}", T[e][a] >= T[a][e])
    elif s in ("Q.vote_plurality", "Q.vote_borda", "Q.vote_copeland"):
        rule = s.removeprefix("Q.vote_")
        sv = score_vector(rule, 0, ranks, n)
        exact = sorted(top_set(sv))
        claimed = d["winners"]
        ok(f"{tag}: the claimed winners equal the exact {rule} winner set {exact} (scores {sv})",
           sorted(claimed) == exact and len(set(claimed)) == len(claimed))
        if s == "Q.vote_borda" and "scores" in d:
            ok(f"{tag}: the scores field equals the recomputed Borda scores {sv}", d["scores"] == sv)
    elif s in ("Q.vote_manipulable", "Q.vote_not_manipulable"):
        rule, order, i = d["rule"], d["tiebreak"], d["voter"]
        ok(f"{tag}: the rule is plurality, borda, copeland or dictator", rule in ("plurality", "borda", "copeland",
                                                                                "dictator"))
        j = d.get("dictator", 0)
        ok(f"{tag}: a dictator index is given exactly for the dictator rule",
           (rule == "dictator") == ("dictator" in d) and is_int(j) and j >= 0)
        if is_int(j) and j >= len(profile):
            ok(f"{tag}: the dictator is an index of the profile ({len(profile)} voters)", False)
        ok(f"{tag}: the tie-break order is a ranking of all n alternatives", a_ranking(order, n))
        ok(f"{tag}: the voter is an index of the profile ({len(profile)} voters)", is_int(i) and 0 <= i < len(profile))
        if not (a_ranking(order, n) and is_int(i) and 0 <= i < len(profile) and rule in
                ("plurality", "borda", "copeland", "dictator")):
            return
        lies = [list(p) for p in itertools.permutations(range(n))]
        good = [lie for lie in lies if gains(rule, j, order, ranks, n, i, lie)]
        if s == "Q.vote_manipulable":
            ok(f"{tag}: the voter gains by some misreport (witness not read; {len(good)} of {len(lies)})", bool(good))
            m = d["misreport"]
            ok(f"{tag}: the misreport is a ranking of all n alternatives", a_ranking(m, n))
            ok(f"{tag}: the misreport gains", a_ranking(m, n) and gains(rule, j, order, ranks, n, i, m))
        else:
            ok(f"{tag}: no misreport gains (exhaustive over {len(lies)} ballots; gaining: {good[:3]})", not good)
    else:
        ok(f"{tag}: known voting spec {s}", False)


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted((Path(__file__).parent / "corpus" / "voting").glob("*.json"))
    for p in paths:
        try:
            check(p)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            ok(f"{p.stem}: well-formed ({type(e).__name__}: {e})", False)
    print(f"PASS={npass} FAIL={nfail}")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
