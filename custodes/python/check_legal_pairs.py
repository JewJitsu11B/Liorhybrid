#!/usr/bin/env python3
"""Independent exact re-check of lean/Custodes/Legal/*.lean, seven legal ideas and their counterparts: every statement is
decided on all small cases.

No code and no method is shared with the Lean proofs, which argue in general. Here both sides of a statement are computed from
their definitions in every case of a stated size and compared:

  Challenge   all tables of claims and questions, all sets of questions and of true claims; samples are listed and counted
  Evidence    all verdicts on all records; all sets of a few inferences, where what can be shown is found by forward steps and
              compared with the closed sets or with a backward search for a derivation
  Custody     all hash tables on two or three values, with and without collisions, and all short lists of records
  Testimony   all families of testimonies on a few worlds; all intervals between small whole numbers
  Causation   all harm functions on three acts, the monotone ones on four; the joint tables of two risks and the ways to split a
              harm over routes, in whole parts of a stated number, so that every value is exact
  Appeal      all tables of checkers and claims; weighted errors in exact rationals
  Burden      all evidence, claims and rules on three worlds; standards and probabilities as exact rationals

A finite list is no proof for all sizes: that is what the Lean modules are for. It shows that a statement is neither false nor
empty where it can be listed. So a comparison in which one side never occurs, or a premise never holds, is refused as well.
Where the module states an "if", an "exactly when" that holds it is compared here, so that a weaker statement does not agree.

A claim is a statement's name with sizes, decided by `recheck`, which returns None or a named reason. The true claims must pass,
and each false claim of PLANTED must be refused for its named reason.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_legal_pairs.py
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from itertools import combinations, product

Claim = tuple[str, tuple[int, ...]]
Inference = tuple[int, int]                 # (set of items it starts from, item it leads to); sets are bit masks throughout
Step = tuple[int, int]                      # (value before, record): a pair that is hashed
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- how a statement is compared

def same(name: str, cases: Iterable[tuple[bool, bool, object]]) -> str | None:
    """An "exactly when": both sides agree in every case, and each of the two answers occurs."""
    seen: set[bool] = set()
    for left, right, case in cases:
        if left != right:
            return f"{name}: the sides are {left} and {right} for {case}"
        seen.add(left)
    return None if len(seen) == 2 else f"one_sided: {name} was compared on {sorted(seen)} only"


def follows(name: str, cases: Iterable[tuple[bool, bool, object]]) -> str | None:
    """An "if": the conclusion holds in every case in which the premise does, and the premise does in some case. Only planted claims
    are decided by it. Of a true statement it would not notice a weaker conclusion, so each of those is compared by `same`."""
    met = False
    for premise, conclusion, case in cases:
        if premise and not conclusion:
            return f"{name}: {case}"
        met = met or premise
    return None if met else f"premise_never_holds: {name}"


def within(small: int, big: int) -> bool:
    return small & ~big == 0


def members(s: int) -> list[int]:
    return [i for i in range(s.bit_length()) if s >> i & 1]


def parts_of(s: int) -> list[int]:
    return [t for t in range(s + 1) if within(t, s)]


# ------------------------------------------------------------------------------------------- 1. questions

def tables(claims: int, questions: int) -> Iterator[tuple[int, ...]]:
    """For every claim the set of the questions it passes."""
    return product(range(1 << questions), repeat=claims)


def survives(table: tuple[int, ...], asked: int, c: int) -> bool:
    return all(table[c] >> q & 1 for q in members(asked))


def complete(table: tuple[int, ...], asked: int, true: int) -> bool:
    return all(any(not table[c] >> q & 1 for q in members(asked)) for c in range(len(table)) if not true >> c & 1)


def survives_sound_iff(claims: int, questions: int) -> str | None:
    return same("survives_sound_iff", (
        (all(true >> c & 1 == 1 for c in range(claims) if survives(t, asked, c)), complete(t, asked, true), (t, asked, true))
        for t in tables(claims, questions) for asked in range(1 << questions) for true in range(1 << claims)))


def complete_mono(claims: int, questions: int) -> str | None:
    """From one set of questions to another completeness passes, whatever the claims, exactly when the second holds the first."""
    worlds = [(t, true) for t in tables(claims, questions) for true in range(1 << claims)]
    return same("complete_mono", (
        (all(complete(t, more, true) for t, true in worlds if complete(t, asked, true)), within(asked, more), (asked, more))
        for asked in range(1 << questions) for more in range(1 << questions)))


def complete_without_iff(claims: int, questions: int) -> str | None:
    return same("complete_without_iff", (
        (complete(t, asked & ~(1 << q), true),
         not any(all(t[c] >> r & 1 for r in members(asked) if r != q) for c in range(claims) if not true >> c & 1), (t, asked, true, q))
        for t in tables(claims, questions) for asked in range(1 << questions) for true in range(1 << claims)
        for q in range(questions)))


def all_needed(questions: int) -> str | None:
    """A claim is a list of answers, one per question, and is true when all are right."""
    everything = (1 << questions) - 1
    return same("all_needed", ((complete(tuple(range(1 << questions)), asked, 1 << everything), asked == everything, asked)
                               for asked in range(1 << questions)))


def misses(passed: int, questions: int, n: int) -> int:
    """How many of the samples of n questions a claim survives that passes this set of them, by listing the samples."""
    return sum(all(passed >> q & 1 for q in s) for s in product(range(questions), repeat=n))


def sample_card(questions: int, longest: int) -> str | None:
    """The number is k ^ n and none of the others up to one more than there are samples."""
    return same("sample_card", ((found == x, x == len(members(p)) ** n, (p, n, x)) for p in range(1 << questions) for n in range(longest + 1)
                                for found in [misses(p, questions, n)] for x in range(questions ** n + 2)))


def sample_bound(most: int, longest: int) -> str | None:
    """For up to so many questions. One question or more is drawn: then the bound holds exactly when the claim fails at least the
    share d. It always holds for the empty sample. With a share above 1 the premise holds only when there are no questions."""
    shares = [Fraction(k, 6) for k in range(-3, 10)]
    return same("sample_bound", (
        (found <= (1 - d) ** n * q ** n, n == 0 or len(members(p)) <= (1 - d) * q, (q, p, n, d))
        for q in range(most + 1) for p in range(1 << q) for n in range(longest + 1) for found in [misses(p, q, n)]
        for d in shares if d <= 1 or q == 0))


def sample_never_proof(questions: int, longest: int) -> str | None:
    """Some sample is survived exactly when some question is passed or none is drawn."""
    return same("sample_never_proof", ((misses(p, questions, n) > 0, p != 0 or n == 0, (p, n))
                                       for p in range(1 << questions) for n in range(longest + 1)))


def complete_without_any_one(claims: int, questions: int) -> str | None:
    """False: a complete set stays complete without any one question."""
    return follows("question_needed", (
        (complete(t, asked, true), complete(t, asked & ~(1 << q), true), f"with {t} and the true claims {members(true)}, question {q} of "
         f"{members(asked)} cannot be left out")
        for t in tables(claims, questions) for asked in range(1 << questions) for true in range(1 << claims) for q in members(asked)))


def long_sample_is_proof(questions: int, longest: int) -> str | None:
    """False: a claim that fails some question fails it in every sample of the greatest length."""
    return follows("sample_misses", (
        (p != (1 << questions) - 1, misses(p, questions, longest) == 0, f"a claim that passes {members(p)} of {questions} questions "
         f"survives {misses(p, questions, longest)} of the samples of {longest}")
        for p in range(1 << questions)))


# ------------------------------------------------------------------------------------------- 2. admissible items

Records = list[tuple[int, ...]]


def verdicts(items: int, contents: int) -> tuple[Records, Iterator[tuple[int, ...]]]:
    """All records and all verdicts yes or no on them, a verdict as the tuple of its answers."""
    records = list(product(range(contents), repeat=items))
    return records, product((0, 1), repeat=len(records))


def agree_on(r: tuple[int, ...], s: tuple[int, ...], admissible: int) -> bool:
    return all(r[e] == s[e] for e in members(admissible))


def respects(records: Records, v: tuple[int, ...], admissible: int) -> bool:
    return all(v[i] == v[j] for i, r in enumerate(records) for j, s in enumerate(records) if agree_on(r, s, admissible))


def respects_iff(items: int, contents: int) -> str | None:
    """The right side lists every rule on the admissible part of a record and the verdict that it gives."""
    records, every = verdicts(items, contents)
    computed: list[set[tuple[int, ...]]] = []
    for a in range(1 << items):
        shown = [tuple(r[e] for e in members(a)) for r in records]
        kinds = sorted(set(shown))
        computed.append({tuple(g[kinds.index(x)] for x in shown) for g in product((0, 1), repeat=len(kinds))})
    return same("respects_iff", ((respects(records, v, a), v in computed[a], (v, a)) for v in every for a in range(1 << items)))


def respects_iff_update(items: int, contents: int) -> str | None:
    records, every = verdicts(items, contents)
    at = {r: i for i, r in enumerate(records)}
    changes = [[(at[r], at[r[:e] + (x,) + r[e + 1:]]) for r in records for x in range(contents)] for e in range(items)]
    return same("respects_iff_update", (
        (respects(records, v, a), all(v[i] == v[j] for e in range(items) if not a >> e & 1 for i, j in changes[e]), (v, a))
        for v in every for a in range(1 << items)))


def systems(items: int, most: int) -> Iterator[tuple[Inference, ...]]:
    """All sets of at most this many inferences between the items."""
    every = [(p, e) for p in range(1 << items) for e in range(items)]
    return (s for k in range(most + 1) for s in combinations(every, k))


def shown(rules: tuple[Inference, ...], items: int) -> int:
    """What can be shown from these items, by forward steps until nothing is added."""
    while True:
        more = items
        for premises, e in rules:
            if within(premises, more):
                more |= 1 << e
        if more == items:
            return items
        items = more


def derived(rules: tuple[Inference, ...], items: int, e: int, open_goals: int = 0) -> bool:
    """Whether a derivation of e is found by going back from it; a goal that waits for itself is given up."""
    if items >> e & 1:
        return True
    if open_goals >> e & 1:
        return False
    return any(all(derived(rules, items, p, open_goals | 1 << e) for p in members(premises)) for premises, f in rules if f == e)


def closed(rules: tuple[Inference, ...], s: int) -> bool:
    return all(s >> e & 1 for premises, e in rules if within(premises, s))


def fruit(rules: tuple[Inference, ...], items: int, t: int, e: int) -> bool:
    return bool(shown(rules, items) >> e & 1) and not shown(rules, items & ~(1 << t)) >> e & 1


def shown_mono(items: int, most: int) -> str | None:
    """Whatever the inferences, b shows at least what a shows, exactly when b holds a."""
    reach = [[shown(rs, a) for a in range(1 << items)] for rs in systems(items, most)]
    return same("shown_mono", ((all(within(r[a], r[b]) for r in reach), within(a, b), (a, b))
                               for a in range(1 << items) for b in range(1 << items)))


def not_shown_iff(items: int, most: int) -> str | None:
    return same("not_shown_iff", (
        (not shown(rs, a) >> e & 1, any(within(a, s) and not s >> e & 1 for s in sets), (rs, a, e))
        for rs in systems(items, most) for sets in [[s for s in range(1 << items) if closed(rs, s)]]
        for a in range(1 << items) for e in range(items)))


def independent_source_iff(items: int, most: int) -> str | None:
    return same("independent_source_iff", (
        (not fruit(rs, a, t, e), derived(rs, a & ~(1 << t), e), (rs, a, t, e))
        for rs in systems(items, most) for a in range(1 << items) for e in range(items) if derived(rs, a, e) for t in range(items)))


def fruit_of_fruit(items: int, most: int) -> str | None:
    """First what it means that e needs p, found in two ways: by forward steps without p and the inferences that lead to it, and by a
    search that gives p up. Then: p is lost without t exactly when everything that needs p is, p itself among it."""
    cases = [(rs, a, p, ~shown(tuple(r for r in rs if r[1] != p), a & ~(1 << p)))
             for rs in systems(items, most) for p in range(items) for a in range(1 << items)]
    return same("fruit_of_fruit", (
        (bool(needs_p >> e & 1), not derived(rs, a & ~(1 << p), e, 1 << p), (rs, a, p, e)) for rs, a, p, needs_p in cases for e in range(items))
    ) or same("fruit_of_fruit", (
        (not without_t >> p & 1, needs_p & without_t == 0, (rs, a, t, p))
        for rs, a, p, needs_p in cases for t in range(items) for without_t in [shown(rs, a & ~(1 << t))]))


SEARCH, TIP, PLACE, WEAPON = range(4)
SEARCH_ONLY: tuple[Inference, ...] = ((1 << SEARCH, PLACE), (1 << PLACE, WEAPON))
WITH_TIP: tuple[Inference, ...] = (*SEARCH_ONLY, (1 << TIP, PLACE))


def search_and_tip() -> str | None:
    items = 1 << SEARCH | 1 << TIP
    return same("search_and_tip", ((fruit(rs, items, SEARCH, WEAPON), want, rs) for rs, want in ((SEARCH_ONLY, True), (WITH_TIP, False))))


def tainted_item_is_lost(items: int, most: int) -> str | None:
    """False: what follows from a tainted item is lost with it, whatever else leads there."""
    return follows("independent_source", (
        (a >> t & 1 == 1 and e != t and derived(rs, 1 << t, e) and not derived(rs, 0, e), not derived(rs, a & ~(1 << t), e),
         f"by {rs} item {e} follows from item {t}, and from {members(a & ~(1 << t))} without it")
        for rs in systems(items, most) for a in range(1 << items) for t in range(items) for e in range(items)))


# ------------------------------------------------------------------------------------------- 3. chains

def hashes(values: int, records: int) -> Iterator[tuple[int, ...]]:
    """All tables of a hash; the entry of (value v, record r) is at v * records + r."""
    return product(range(values), repeat=values * records)


def lists(records: int, longest: int) -> list[tuple[int, ...]]:
    return [x for n in range(longest + 1) for x in product(range(records), repeat=n)]


def walk(h: tuple[int, ...], records: int, start: int, log: tuple[int, ...]) -> tuple[int, list[Step]]:
    """The last value and the pairs that were hashed on the way."""
    pairs: list[Step] = []
    for r in log:
        pairs.append((start, r))
        start = h[start * records + r]
    return start, pairs


def chained(values: int, records: int, longest: int) -> Iterator[tuple[bool, bool, bool, object]]:
    """All two logs with one start and one last value: do they agree, do the pairs hashed show a collision, or a way to the start."""
    logs = lists(records, longest)
    for h in hashes(values, records):
        for d in range(values):
            walks = [(log, *walk(h, records, d, log)) for log in logs]
            for (log, end, pairs), (other, other_end, others) in product(walks, walks):
                if end == other_end:
                    collision = any(p != q and h[p[0] * records + p[1]] == h[q[0] * records + q[1]] for p in pairs for q in others)
                    to_start = any(h[v * records + r] == d for v, r in pairs + others)
                    yield log == other, collision, to_start, (h, d, log, other)


def same_head(values: int, records: int, longest: int) -> str | None:
    """Of the three ways, 0 the same records, 1 a collision, 2 a way to the start value, all three together cover every case, and no
    smaller choice of them does."""
    kinds: dict[tuple[bool, bool, bool], object] = {}
    for alike, collision, to_start, case in chained(values, records, longest):
        kinds.setdefault((alike, collision, to_start), case)
    return same("same_head", ((all(any(kind[i] for i in members(k)) for kind in kinds), k == 0b111, f"the ways {members(k)} in {kinds}")
                              for k in range(1 << 3)))


def chain_append(values: int, records: int, longest: int) -> str | None:
    """One more record r: the last value is hashed with it, and that pair is added to the pairs that were hashed; with no other
    record s in its place is this so."""
    def cases() -> Iterator[tuple[bool, bool, object]]:
        for h in hashes(values, records):
            for d, log, r in product(range(values), lists(records, longest), range(records)):
                (end, pairs), longer = walk(h, records, d, log), walk(h, records, d, (*log, r))
                for s in range(records):
                    yield longer == (h[end * records + s], [*pairs, (end, s)]), r == s, (h, d, log, r, s)
    return same("chain_append", cases())


def first_loss(longest: int) -> str | None:
    """There is one first link at which the property is lost, exactly when it held at the start and not everywhere after."""
    return same("first_loss", (
        (sum(all(p[:i + 1]) and not p[i + 1] for i in range(n)) == 1, p[0] and not all(p), p)
        for n in range(longest + 1) for p in product((True, False), repeat=n + 1)))


def first_bad_link(values: int, records: int, length: int) -> str | None:
    """There is one first bad link exactly when some stored value, the last one or an earlier one, does not fit its records."""
    def cases() -> Iterator[tuple[bool, bool, object]]:
        for h in hashes(values, records):
            for log, stored in product(product(range(records), repeat=length), product(range(values), repeat=length + 1)):
                fits = [stored[j] == walk(h, records, stored[0], log[:j])[0] for j in range(length + 1)]
                bad = [i for i in range(length) if all(fits[:i + 1]) and stored[i + 1] != h[stored[i] * records + log[i]]]
                yield len(bad) == 1, not all(fits), (h, log, stored)
    return same("first_bad_link", cases())


def same_value_same_records(values: int, records: int, longest: int) -> str | None:
    """False: one start and one last value mean the same records, for a hash of which nothing is known."""
    return follows("collision_among_the_hashed", (
        (not to_start, alike, f"hash table, start and two logs {case}") for alike, _, to_start, case in chained(values, records, longest)))


# ------------------------------------------------------------------------------------------- 4. testimonies

def families(witnesses: int, worlds: int) -> Iterator[tuple[int, ...]]:
    """For every witness the set of the worlds in which the testimony is true."""
    return product(range(1 << worlds), repeat=witnesses)


def consistent(t: tuple[int, ...], group: int, worlds: int) -> bool:
    return any(all(t[i] >> w & 1 for i in members(group)) for w in range(worlds))


def conflicts(t: tuple[int, ...], group: int, worlds: int) -> list[int]:
    return [m for m in parts_of(group) if not consistent(t, m, worlds) and all(consistent(t, m & ~(1 << i), worlds) for i in members(m))]


def consistent_mono(witnesses: int, worlds: int) -> str | None:
    """From one group to another consistency passes, whatever they say, exactly when the second is a part of the first."""
    said = list(families(witnesses, worlds))
    return same("consistent_mono", ((all(consistent(t, m, worlds) for t in said if consistent(t, s, worlds)), within(m, s), (s, m))
                                    for s in range(1 << witnesses) for m in range(1 << witnesses)))


def consistent_iff(witnesses: int, worlds: int) -> str | None:
    """With `exists_conflict`, which is one half of it."""
    return same("consistent_iff", ((consistent(t, s, worlds), not conflicts(t, s, worlds), (t, s))
                                   for t in families(witnesses, worlds) for s in range(1 << witnesses)))


def repair_iff(witnesses: int, worlds: int) -> str | None:
    return same("repair_iff", (
        (consistent(t, s & ~d, worlds), all(m & d for m in found), (t, s, d))
        for t in families(witnesses, worlds) for s in range(1 << witnesses) for found in [conflicts(t, s, worlds)]
        for d in range(1 << witnesses)))


def nobody_singled_out(witnesses: int, worlds: int) -> str | None:
    """A group is a conflict exactly when it cannot agree and each of its members can be the only one who is wrong."""
    return same("nobody_singled_out", (
        (m in found, not consistent(t, m, worlds)
         and all(any(not t[i] >> w & 1 and all(t[j] >> w & 1 for j in members(m) if j != i) for w in range(worlds)) for i in members(m)), (t, m))
        for t in families(witnesses, worlds) for found in [conflicts(t, (1 << witnesses) - 1, worlds)] for m in range(1 << witnesses)))


def smaller_groups_not_enough(most: int) -> str | None:
    """n witnesses and n worlds; witness i says only that the world is not i. All of them are a conflict, and no smaller group is."""
    return same("smaller_groups_not_enough", (
        (m in found, m == everyone, (n, m)) for n in range(most + 1) for everyone in [(1 << n) - 1]
        for found in [conflicts(tuple(everyone - (1 << i) for i in range(n)), everyone, n)] for m in range(1 << n)))


def intervals_iff_pairs(witnesses: int, last: int) -> str | None:
    """Stretches of time from a to b, both ends in it and empty when b is before a; whole numbers suffice, since the latest
    beginning is the common moment if there is one."""
    ends = list(product(range(last + 1), range(last + 1)))
    moments = {(a, b): sum(1 << w for w in range(a, b + 1)) for a, b in ends}
    everyone = (1 << witnesses) - 1
    return same("intervals_iff_pairs", (
        (consistent(t, everyone, last + 1), all(consistent(t, 1 << i | 1 << j, last + 1) for i in range(witnesses) for j in range(witnesses)), x)
        for x in product(ends, repeat=witnesses) for t in [tuple(moments[y] for y in x)]))


def pairs_are_enough(witnesses: int, worlds: int) -> str | None:
    """False: testimonies that agree in pairs can all be true."""
    return follows("whole_does_not_agree", (
        (all(consistent(t, 1 << i | 1 << j, worlds) for i in range(witnesses) for j in range(witnesses)),
         consistent(t, (1 << witnesses) - 1, worlds), f"testimonies {[members(x) for x in t]} agree in pairs only")
        for t in families(witnesses, worlds)))


def conflict_names_the_wrong_one(witnesses: int, worlds: int) -> str | None:
    """False: in a conflict there is one witness who is wrong in every world in which only one is."""
    def wrong_alone(t: tuple[int, ...], m: int) -> set[int]:
        wrong = [[i for i in members(m) if not t[i] >> w & 1] for w in range(worlds)]
        return {x[0] for x in wrong if len(x) == 1}
    return follows("no_one_singled_out", (
        (m != 0, len(wrong_alone(t, m)) == 1, f"testimonies {[members(t[i]) for i in members(m)]}: each of {sorted(wrong_alone(t, m))} can be the only "
         "one who is wrong") for t in families(witnesses, worlds) for m in conflicts(t, (1 << witnesses) - 1, worlds)))


# ------------------------------------------------------------------------------------------- 5. causes

def monotone(harm: int, acts: int) -> bool:
    return all(not harm >> s & 1 or harm >> (s | 1 << i) & 1 for s in range(1 << acts) for i in range(acts))


def harms(acts: int, no_act_protects: bool) -> list[int]:
    """Harm functions as the set of the sets of acts that bring the harm about. The monotone ones are made of two for one act
    less, without and with the last act."""
    if not no_act_protects:
        return list(range(1 << (1 << acts)))
    if acts == 0:
        return [0, 1]
    fewer = harms(acts - 1, True)
    return [f | g << (1 << (acts - 1)) for f in fewer for g in fewer if within(f, g)]


def but_for(harm: int, done: int, i: int) -> bool:
    return bool(done >> i & 1 and harm >> done & 1 and not harm >> (done & ~(1 << i)) & 1)


def ness(harm: int, done: int, i: int) -> bool:
    return any(t >> i & 1 and harm >> t & 1 and not harm >> (t & ~(1 << i)) & 1 for t in parts_of(done))


def minimal(harm: int, done: int) -> list[int]:
    """The sufficient sets of the acts done from which no single act can be removed."""
    return [m for m in parts_of(done) if harm >> m & 1 and not any(harm >> (m & ~(1 << i)) & 1 for i in members(m))]


def acts_cases(acts: int, mono: bool) -> Iterator[tuple[int, int]]:
    return product(harms(acts, mono), range(1 << acts))


def exists_min_suff(acts: int) -> str | None:
    """A set t of acts done holds a smallest sufficient set exactly when it holds a sufficient one, which may be t itself."""
    return same("exists_min_suff", ((any(within(m, t) for m in minimal(h, a)), any(h >> s & 1 for s in parts_of(t)), (h, a, t))
                                    for h, a in acts_cases(acts, False) for t in parts_of(a)))


def harm_iff_branch(acts: int) -> str | None:
    return same("harm_iff_branch", ((bool(h >> s & 1), any(within(m, s) for m in minimal(h, a)), (h, a, s))
                                    for h, a in acts_cases(acts, True) for s in parts_of(a)))


def but_for_iff(acts: int) -> str | None:
    return same("but_for_iff", ((but_for(h, a, i), all(m >> i & 1 for m in minimal(h, a)), (h, a, i))
                                for h, a in acts_cases(acts, True) if h >> a & 1 for i in range(acts)))


def ness_iff(acts: int) -> str | None:
    return same("ness_iff", ((ness(h, a, i), any(m >> i & 1 for m in minimal(h, a)), (h, a, i))
                             for h, a in acts_cases(acts, True) for i in range(acts)))


def but_for_is_ness(acts: int) -> str | None:
    """Whatever the harm function, a but-for cause among the acts b, which holds act i, is a necessary element of a sufficient set
    among the acts a, exactly when a holds b. The module has the case in which they are the same."""
    every = harms(acts, False)
    return same("but_for_is_ness", ((all(ness(h, a, i) for h in every if but_for(h, b, i)), within(b, a), (a, b, i))
                                    for a in range(1 << acts) for b in range(1 << acts) for i in members(b)))


def exists_ness(acts: int) -> str | None:
    """Some act is a necessary element exactly when some set of acts done is sufficient and a part of it is not. In the module these
    are all the acts done and the empty set."""
    return same("exists_ness", ((any(ness(h, a, i) for i in range(acts)), any(h >> t & 1 and not h >> s & 1 for t in parts_of(a) for s in parts_of(t)), (h, a))
                                for h, a in acts_cases(acts, False)))


def alone_is_ness(acts: int) -> str | None:
    """An act that alone brings the harm about, which needed an act, is a necessary element whatever else holds, exactly when it was
    done."""
    alone = [[h for h in harms(acts, False) if h >> (1 << i) & 1 and not h & 1] for i in range(acts)]
    return same("alone_is_ness", ((all(ness(h, a, i) for h in alone[i]), bool(a >> i & 1), (a, i)) for a in range(1 << acts) for i in range(acts)))


def tests_agree_iff(acts: int) -> str | None:
    return same("tests_agree_iff", ((all(but_for(h, a, i) == ness(h, a, i) for i in range(acts)), len(minimal(h, a)) == 1, (h, a))
                                    for h, a in acts_cases(acts, True) if h >> a & 1))


TWO_FIRES, BOTH = 0b1110, 0b11              # the house burns when at least one of the two fires is lit


def two_fires() -> str | None:
    """Each fire is a necessary element and no but-for cause, and the house burns exactly when one of them is lit."""
    return same("two_fires", [*((ness(TWO_FIRES, BOTH, i), True, f"fire {i} as a necessary element") for i in (0, 1)),
                              *((but_for(TWO_FIRES, BOTH, i), False, f"fire {i} as a but-for cause") for i in (0, 1)),
                              *((bool(TWO_FIRES >> s & 1), s != 0, f"the harm with the fires {members(s)}") for s in parts_of(BOTH))])


def risks(parts: int) -> dict[tuple[int, int], set[int]]:
    """All joint tables in whole parts of a number: for the risk with the conduct and the risk without it, how much of the harm
    with the conduct would not have occurred without it."""
    out: dict[tuple[int, int], set[int]] = {}
    for always, only_with, only_without in product(range(parts + 1), repeat=3):
        if always + only_with + only_without <= parts:
            out.setdefault((always + only_with, always + only_without), set()).add(only_with)
    return out


def ends(p1: int, p0: int, parts: int) -> tuple[Fraction, Fraction]:
    """The two ends of the range as `necessity_iff` states them."""
    r1, r0 = Fraction(p1, parts), Fraction(p0, parts)
    return max(Fraction(0), 1 - r0 / r1), min(Fraction(1), (1 - r0) / r1)


def necessity_iff(parts: int) -> str | None:
    return same("necessity_iff", (
        (k in found, low <= Fraction(k, p1) <= high, (p1, p0, k)) for (p1, p0), found in risks(parts).items() if p1
        for low, high in [ends(p1, p0, parts)] for k in range(-1, p1 + 2)))


def necessity_ends(parts: int) -> str | None:
    """Every pair of risks from 0 to 1, the first above 0, has a joint table, and the smallest and the greatest amount in these tables
    are the two ends and no other amounts."""
    tables = risks(parts)
    return same("necessity_ends", (
        (len(found) > 0 and k == pick(found), Fraction(k, p1) == end, (p1, p0, k))
        for p1 in range(1, parts + 1) for p0 in range(parts + 1) for found in [tables.get((p1, p0), set())]
        for pick, end in zip((min, max), ends(p1, p0, parts)) for k in range(p1 + 1)))


def upper_eq_one_iff(parts: int) -> str | None:
    return same("upper_eq_one_iff", ((p1 in found, p1 + p0 <= parts, (p1, p0)) for (p1, p0), found in risks(parts).items() if p1))


def necessity_identified_iff(parts: int) -> str | None:
    return same("necessity_identified_iff", ((len(found) == 1, p0 in (0, parts) or p1 == parts, (p1, p0))
                                             for (p1, p0), found in risks(parts).items() if p1))


def splits(whole: int, routes: int) -> Iterator[tuple[int, ...]]:
    """All ways to split a harm of so many parts over the routes."""
    if routes == 1:
        yield (whole,)
        return
    for first in range(whole + 1):
        for rest in splits(whole - first, routes - 1):
            yield (first, *rest)


def carried(v: tuple[int, ...], scope: int) -> int:
    return sum(v[r] for r in members(scope))


def scope_le(routes: int, most: int) -> str | None:
    """What travels by the routes s is at most what travels by the routes r, however a harm is split, exactly when r holds s. In the
    module r has all the routes, which carry the whole."""
    return same("scope_le", ((all(carried(v, s) <= carried(v, r) for v in splits(whole, routes)), whole == 0 or within(s, r), (whole, s, r))
                             for whole in range(most + 1) for s in range(1 << routes) for r in range(1 << routes)))


def scope_eq_iff(routes: int, most: int) -> str | None:
    return same("scope_eq_iff", ((carried(v, s) == whole, not any(v[r] for r in range(routes) if not s >> r & 1), (v, s))
                                 for whole in range(most + 1) for v in splits(whole, routes) for s in range(1 << routes)))


def scope_range(routes: int, most: int) -> str | None:
    return same("scope_range", (
        (x in {carried(v, s) for v in splits(whole, routes)}, 0 <= x <= whole, (whole, s, x))
        for whole in range(most + 1) for s in range(1, (1 << routes) - 1) for x in range(-1, whole + 2)))


def in_scope_after_trial(routes: int, parts: int, scope: int) -> dict[tuple[int, int], set[int]]:
    """For every two risks, the possible amounts of but-for harm by a route in the scope."""
    return {risk: {carried(v, scope) for only_with in found for v in splits(only_with, routes)} for risk, found in risks(parts).items()}


def scope_trial(routes: int, parts: int) -> str | None:
    return same("scope_trial", (
        (x in found, 0 <= x <= min(p1, parts - p0), (p1, p0, s, x)) for s in range(1, (1 << routes) - 1)
        for (p1, p0), found in in_scope_after_trial(routes, parts, s).items() for x in range(-1, parts + 2)))


def left_open(answers: Iterable[tuple[int, bool]]) -> int:
    """For how many harm functions the answers differ."""
    seen: dict[int, set[bool]] = {}
    for harm, answer in answers:
        seen.setdefault(harm, set()).add(answer)
    return sum(len(x) > 1 for x in seen.values())


def cause_and_legal_cause(acts: int) -> str | None:
    """`cause_settled` and `legal_cause_not_settled`: given the acts done, the harm function leaves open for no act whether it is a
    but-for cause, and exactly for the acts done whether it is a legal cause."""
    models = list(product(harms(acts, False), range(1 << acts)))       # and the acts in whose scope the harm is

    def cases() -> Iterator[tuple[bool, bool, object]]:
        for done, i in product(range(1 << acts), range(acts)):
            yield left_open((h, but_for(h, done, i)) for h, _ in models) > 0, False, f"act {i} of {members(done)} as a but-for cause"
            yield (left_open((h, but_for(h, done, i) and bool(s >> i & 1)) for h, s in models) > 0, bool(done >> i & 1),
                   f"act {i} of {members(done)} as a legal cause")
    return same("cause_and_legal_cause", cases())


def two_questions() -> str | None:
    """Two acts and a harm that occurs: is act 1 a but-for cause, and is the harm within its scope? All four pairs of answers occur
    when act 1 was done, and when it was not, those two in which it is no but-for cause."""
    def cases() -> Iterator[tuple[bool, bool, object]]:
        for done in range(1 << 2):
            answers = {(but_for(h, done, 1), bool(s >> 1 & 1)) for h in harms(2, False) if h >> done & 1 for s in range(1 << 2)}
            for cause, inside in product((False, True), repeat=2):
                yield (cause, inside) in answers, not cause or bool(done >> 1 & 1), (members(done), cause, inside)
    return same("two_questions", cases())


def each_fire_but_for() -> str | None:
    """False: each of two fires, either of which is enough, is a but-for cause."""
    no = [i for i in (0, 1) if not but_for(TWO_FIRES, BOTH, i)]
    return f"harm_without_it_too: without fire {no[0]} the house burns all the same" if no else None


def risks_settle_scope(routes: int, parts: int) -> str | None:
    """False: the two risks fix how much of the harm is within the scope."""
    return follows("scope_left_open", (
        (True, len(found) == 1, f"risks {p1}/{parts} and {p0}/{parts} leave {sorted(found)} parts within the scope {members(s)}")
        for s in range(1, (1 << routes) - 1) for (p1, p0), found in in_scope_after_trial(routes, parts, s).items()))


def risks_settle_cause(parts: int) -> str | None:
    """False: the two risks fix the probability of a but-for cause."""
    return follows("cause_left_open", ((True, len(found) == 1, f"risks {p1}/{parts} and {p0}/{parts} leave {sorted(found)} of {p1} parts")
                                       for (p1, p0), found in sorted(risks(parts).items()) if p1))


# ------------------------------------------------------------------------------------------- 6. checkers

def upheld(table: tuple[int, ...], c: int) -> bool:
    """Every checker accepts the claim; the table has for every checker the set of the claims it accepts."""
    return all(row >> c & 1 for row in table)


def wrongly_upheld_iff(checkers: int, claims: int) -> str | None:
    return same("wrongly_upheld_iff", (
        (not true >> c & 1 and upheld(t, c), all(not true >> c & 1 and bool(row >> c & 1) for row in t), (t, true, c))
        for t in tables(checkers, claims) for true in range(1 << claims) for c in range(claims)))


def wrongly_refused_iff(checkers: int, claims: int) -> str | None:
    return same("wrongly_refused_iff", (
        (bool(true >> c & 1) and not upheld(t, c), any(true >> c & 1 and not row >> c & 1 for row in t), (t, true, c))
        for t in tables(checkers, claims) for true in range(1 << claims) for c in range(claims)))


def sound(accepted: int, true: int) -> bool:
    return within(accepted, true)


def sound_of_one(checkers: int, claims: int) -> str | None:
    """Every upheld claim is true, whoever the other checkers are, exactly when the one checker is sound."""
    return same("sound_of_one", (
        (all(true >> c & 1 == 1 for others in tables(checkers - 1, claims) for k in range(checkers) for c in range(claims)
             if upheld((*others[:k], one, *others[k:]), c)), sound(one, true), (one, true))
        for one in range(1 << claims) for true in range(1 << claims)))


def sound_iff(checkers: int, claims: int) -> str | None:
    return same("sound_iff", (
        (all(true >> c & 1 == 1 for c in range(claims) if upheld(t, c)),
         all(any(not row >> c & 1 for row in t) for c in range(claims) if not true >> c & 1), (t, true))
        for t in tables(checkers, claims) for true in range(1 << claims)))


def deference(claims: int) -> str | None:
    """A second look adds nothing to the first exactly when it accepts whatever the first accepted."""
    return same("deference", ((first & second == first, within(first, second), (first, second))
                              for first in range(1 << claims) for second in range(1 << claims)))


WEIGHTS = (Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1))


def weight(w: tuple[Fraction, ...], event: int) -> Fraction:
    return sum((w[x] for x in members(event)), Fraction(0))


def separate_sources(cases: int) -> str | None:
    """The weight of the pairs in which both looks err, by listing the pairs: it is the product of the two weights, and none of the
    two weights or their sum where that is another number."""
    sources = [(w, e) for w in product(WEIGHTS, repeat=cases) for e in range(1 << cases)]
    return same("separate_sources", (
        (both == x, x == weight(w, e) * weight(u, f), (w, e, u, f, x))
        for w, e in sources for u, f in sources for a, b in [(weight(w, e), weight(u, f))]
        for both in [sum((w[x] * u[y] for x in members(e) for y in members(f)), Fraction(0))] for x in (a * b, a, b, a + b)))


def shared_source(cases: int) -> str | None:
    """Whatever the weights, both looks err with the weight of the first exactly when the second errs wherever the first does."""
    every = list(product(WEIGHTS, repeat=cases))
    return same("shared_source", ((all(weight(w, e & f) == weight(w, e) for w in every), within(e, f), (e, f))
                                  for e in range(1 << cases) for f in range(1 << cases)))


def second_look_is_free(claims: int) -> str | None:
    """False: a second look never costs a true claim."""
    return follows("true_claim_refused", (
        (bool(true >> c & 1 and first >> c & 1), upheld((first, second), c), f"claim {c} is true and accepted by the first look, not by the second")
        for true in range(1 << claims) for first in range(1 << claims) for second in range(1 << claims) for c in range(claims)))


def errors_always_multiply(cases: int) -> str | None:
    """False: two looks at one case are both wrong with the product of the two probabilities."""
    each = Fraction(1, cases)
    return follows("shared_reason", (
        (True, len(members(e & f)) * each == len(members(e)) * each * len(members(f)) * each,
         f"of {cases} equal cases the looks err in {members(e)} and {members(f)}, both in {members(e & f)}")
        for e in range(1 << cases) for f in range(1 << cases)))


# ------------------------------------------------------------------------------------------- 7. the burden

def met(evidence: int, claim: int) -> bool:
    """Some world is left open, and the claim holds in all that are."""
    left = members(evidence)
    return len(left) > 0 and all(claim >> w & 1 for w in left)


def sides(worlds: int) -> Iterator[tuple[int, int, int]]:
    """Evidence, a claim and its denial."""
    return ((ev, c, (1 << worlds) - 1 - c) for ev in range(1 << worlds) for c in range(1 << worlds))


def both_iff(worlds: int) -> str | None:
    return same("both_iff", ((within(ev, c) and within(ev, no), ev == 0, (ev, c)) for ev, c, no in sides(worlds)))


def not_both(worlds: int) -> str | None:
    """No evidence meets the burden for two claims exactly when they exclude each other, as a claim and its denial do."""
    return same("not_both", ((not any(met(ev, c) and met(ev, d) for ev in range(1 << worlds)), c & d == 0, (c, d))
                             for c in range(1 << worlds) for d in range(1 << worlds)))


def safe_iff(worlds: int) -> str | None:
    """A rule is the set of the evidence on which it accepts."""
    return same("safe_iff", (
        (all(claim >> w & 1 for ev in members(rule) for w in members(ev)), all(met(ev, claim) for ev in members(rule) if ev), (rule, claim))
        for rule in range(1 << (1 << worlds)) for claim in range(1 << worlds)))


def allocation_matters_iff(worlds: int) -> str | None:
    """The claim succeeds with the burden on it when it meets it, with the burden on its denial when that does not."""
    return same("allocation_matters_iff", ((met(ev, c) != (not met(ev, no)), not met(ev, c) and not met(ev, no), (ev, c))
                                           for ev, c, no in sides(worlds)))


def silence(worlds: int) -> str | None:
    everything = (1 << worlds) - 1
    return same("silence", ((met(everything, c), c == everything, c) for c in range(1 << worlds)))


def met_mono(worlds: int) -> str | None:
    """From one evidence that leaves a world open to another the burden stays met, whatever the claim, exactly when the other leaves
    some of the same worlds open and no more."""
    return same("met_mono", ((all(met(more, c) for c in range(1 << worlds) if met(ev, c)), more != 0 and within(more, ev), (ev, more))
                             for ev in range(1, 1 << worlds) for more in range(1 << worlds)))


def met_at(open_: tuple[Fraction, ...], t: Fraction) -> bool:
    return len(open_) > 0 and all(x > t for x in open_)


def probabilities(parts: int) -> list[tuple[Fraction, ...]]:
    """All sets of probabilities in whole parts of a number."""
    return [tuple(Fraction(k, parts) for k in members(s)) for s in range(1 << (parts + 1))]


def standards(parts: int) -> list[Fraction]:
    """From below 0 to above 1, twice as fine as the probabilities."""
    return [Fraction(k, 2 * parts) for k in range(-1, 2 * parts + 2)]


def met_at_of_le(parts: int) -> str | None:
    """From the standard t to the standard s the burden stays met, whatever the probabilities, exactly when s is at most t. The
    standards run in the steps of the probabilities up to 1, so that some probability lies between any two."""
    grid = [Fraction(k, parts) for k in range(-1, parts + 1)]
    return same("met_at_of_le", ((all(met_at(p, s) for p in probabilities(parts) if met_at(p, t)), s <= t, (s, t)) for t in grid for s in grid))


def both_at(t: Fraction, parts: int) -> tuple[Fraction, ...] | None:
    """Probabilities left open with which the claim and its denial both succeed at the standard t."""
    return next((p for p in probabilities(parts) if met_at(p, t) and met_at(tuple(1 - x for x in p), t)), None)


def both_at_iff(parts: int) -> str | None:
    """The number of parts is even, so that one half is among the probabilities."""
    return same("both_at_iff", ((both_at(t, parts) is not None, t < Fraction(1, 2), t) for t in standards(parts)))


# a recorded verdict, None for a check that did not run, and what it leaves open: 1 the property holds, 0 it does not
LEAVES: dict[str | None, tuple[int, ...]] = {None: (0, 1), "PASS": (1,), "FAIL": (0,), "SKIP": (0, 1), "ERROR": (0, 1), "WAIVED": (0, 1),
                                             "REUSED": (0, 1)}
COLD, WARM = ("PASS",), ("PASS", "REUSED")  # the verdicts with which a gate lets a release run pass, by mode


def verdict_meets_burden(verdict: str | None) -> bool:
    return met(sum(1 << w for w in LEAVES[verdict]), 1 << 1)


def gate_is_burden() -> str | None:
    return same("gate_is_burden", ((v in COLD, verdict_meets_burden(v), v) for v in LEAVES))


def contradiction_meets_the_burden(worlds: int) -> str | None:
    """False: without a look at whether a world is left open, a claim and its denial are never both shown."""
    return follows("contradictory_evidence", (
        (within(ev, c), not within(ev, no), f"evidence that leaves {members(ev)} open speaks for the claim {members(c)} and for its denial")
        for ev, c, no in sides(worlds)))


def never_both_at_any_standard(parts: int) -> str | None:
    """False: a claim and its denial never both succeed, whatever the standard."""
    return follows("standard_below_one_half", ((t >= 0, both_at(t, parts) is None, f"at the standard {t} both succeed with the probabilities "
                                                f"{[str(x) for x in both_at(t, parts) or ()]} left open") for t in standards(parts)))


def warm_gate_is_burden() -> str | None:
    """False: a warm run accepts a verdict exactly when the burden is met. It accepts REUSED, which by itself rules out nothing."""
    return same("reused_leaves_it_open", ((v in WARM, verdict_meets_burden(v), v) for v in LEAVES))


# ------------------------------------------------------------------------------------------- claims

STATEMENTS: dict[str, Callable[..., str | None]] = {f.__name__: f for f in (
    survives_sound_iff, complete_mono, complete_without_iff, all_needed, sample_card, sample_bound, sample_never_proof,
    respects_iff, respects_iff_update, shown_mono, not_shown_iff, independent_source_iff, fruit_of_fruit, search_and_tip,
    same_head, chain_append, first_loss, first_bad_link,
    consistent_mono, consistent_iff, repair_iff, nobody_singled_out, smaller_groups_not_enough, intervals_iff_pairs,
    exists_min_suff, harm_iff_branch, but_for_iff, ness_iff, but_for_is_ness, exists_ness, alone_is_ness, tests_agree_iff, two_fires,
    necessity_iff, necessity_ends, upper_eq_one_iff, necessity_identified_iff, scope_le, scope_eq_iff, scope_range, scope_trial,
    cause_and_legal_cause, two_questions,
    wrongly_upheld_iff, wrongly_refused_iff, sound_of_one, sound_iff, deference, separate_sources, shared_source,
    both_iff, not_both, safe_iff, allocation_matters_iff, silence, met_mono, met_at_of_le, both_at_iff, gate_is_burden,
    complete_without_any_one, long_sample_is_proof, tainted_item_is_lost, same_value_same_records, pairs_are_enough,
    conflict_names_the_wrong_one, each_fire_but_for, risks_settle_scope, risks_settle_cause, second_look_is_free, errors_always_multiply,
    contradiction_meets_the_burden, never_both_at_any_standard, warm_gate_is_burden)}

CLAIMS: list[Claim] = [
    ("survives_sound_iff", (2, 3)), ("survives_sound_iff", (3, 2)), ("complete_mono", (2, 3)), ("complete_without_iff", (2, 3)),
    ("complete_without_iff", (3, 2)), ("all_needed", (1,)), ("all_needed", (2,)), ("all_needed", (3,)), ("all_needed", (4,)),
    ("sample_card", (0, 2)), ("sample_card", (4, 4)), ("sample_bound", (2, 3)), ("sample_bound", (4, 4)), ("sample_never_proof", (4, 4)),
    ("respects_iff", (3, 2)), ("respects_iff", (2, 3)), ("respects_iff_update", (3, 2)), ("respects_iff_update", (2, 3)),
    ("shown_mono", (3, 2)), ("not_shown_iff", (3, 3)), ("not_shown_iff", (4, 1)), ("independent_source_iff", (3, 2)),
    ("fruit_of_fruit", (3, 2)), ("fruit_of_fruit", (4, 1)), ("search_and_tip", ()),
    ("same_head", (2, 2, 3)), ("same_head", (3, 2, 2)), ("chain_append", (2, 2, 3)), ("first_loss", (6,)), ("first_bad_link", (2, 2, 3)),
    ("consistent_mono", (3, 3)), ("consistent_iff", (3, 3)), ("consistent_iff", (4, 2)), ("consistent_iff", (2, 1)), ("repair_iff", (3, 3)),
    ("repair_iff", (4, 2)), ("nobody_singled_out", (3, 3)), ("smaller_groups_not_enough", (6,)), ("intervals_iff_pairs", (1, 3)),
    ("intervals_iff_pairs", (3, 3)),
    ("exists_min_suff", (3,)), ("harm_iff_branch", (3,)), ("harm_iff_branch", (4,)), ("but_for_iff", (3,)), ("but_for_iff", (4,)),
    ("ness_iff", (3,)), ("ness_iff", (4,)), ("but_for_is_ness", (3,)), ("exists_ness", (3,)), ("alone_is_ness", (3,)), ("tests_agree_iff", (3,)),
    ("tests_agree_iff", (4,)), ("two_fires", ()), ("necessity_iff", (12,)), ("necessity_ends", (12,)), ("upper_eq_one_iff", (12,)),
    ("necessity_identified_iff", (12,)), ("scope_le", (3, 4)), ("scope_eq_iff", (3, 4)), ("scope_range", (2, 5)), ("scope_range", (3, 4)),
    ("scope_trial", (2, 6)), ("scope_trial", (3, 5)), ("cause_and_legal_cause", (2,)), ("two_questions", ()),
    ("wrongly_upheld_iff", (1, 2)), ("wrongly_upheld_iff", (3, 2)), ("wrongly_refused_iff", (3, 2)), ("sound_of_one", (3, 2)),
    ("sound_iff", (3, 2)), ("sound_iff", (0, 2)), ("deference", (3,)), ("separate_sources", (2,)), ("shared_source", (3,)),
    ("both_iff", (3,)), ("not_both", (3,)), ("safe_iff", (2,)), ("safe_iff", (3,)), ("allocation_matters_iff", (3,)), ("silence", (3,)),
    ("met_mono", (3,)), ("met_at_of_le", (6,)), ("both_at_iff", (6,)), ("gate_is_burden", ())]


def recheck(claim: Claim) -> str | None:
    """None when the statement holds in every case of its sizes, else its named reason."""
    name, sizes = claim
    if name not in STATEMENTS:
        return f"unknown_claim: {name}"
    return STATEMENTS[name](*sizes)


# The false claims, two for each pair: (name, what is wrong, named reason, the claim). The first three fields are read by
# tools/audit/feature_audit.py, which does not run this file, so the list is a literal.
PLANTED: list[tuple[str, str, str, Claim]] = [
    ("no_question_is_needed", "complete_set_called_complete_without_any_one_question", "question_needed", ("complete_without_any_one", (2, 2))),
    ("long_sample_as_proof", "sample_of_ten_called_proof", "sample_misses", ("long_sample_is_proof", (2, 10))),
    ("taint_despite_a_source", "independent_source_ignored", "independent_source", ("tainted_item_is_lost", (3, 2))),
    ("last_value_as_the_records", "collision_ignored", "collision_among_the_hashed", ("same_value_same_records", (3, 2, 2))),
    ("three_agree_in_pairs", "agreement_in_pairs_called_agreement_of_all", "whole_does_not_agree", ("pairs_are_enough", (3, 3))),
    ("conflict_as_an_accusation", "conflict_said_to_name_the_wrong_witness", "no_one_singled_out", ("conflict_names_the_wrong_one", (2, 2))),
    ("two_fires_but_for", "each_of_two_fires_called_a_but_for_cause", "harm_without_it_too", ("each_fire_but_for", ())),
    ("risks_as_scope", "two_risks_said_to_settle_the_scope", "scope_left_open", ("risks_settle_scope", (2, 4))),
    ("risks_as_cause", "two_risks_said_to_settle_the_cause", "cause_left_open", ("risks_settle_cause", (4,))),
    ("second_look_for_free", "cost_of_a_second_look_denied", "true_claim_refused", ("second_look_is_free", (1,))),
    ("errors_multiply", "shared_reason_of_two_errors_ignored", "shared_reason", ("errors_always_multiply", (2,))),
    ("burden_without_a_world", "contradictory_evidence_not_looked_for", "contradictory_evidence", ("contradiction_meets_the_burden", (2,))),
    ("one_side_at_any_standard", "standard_below_one_half_forgotten", "standard_below_one_half", ("never_both_at_any_standard", (4,))),
    ("reused_as_pass", "warm_run_called_a_burden_of_proof", "reused_leaves_it_open", ("warm_gate_is_burden", ()))]


def main() -> None:
    for claim in CLAIMS:
        why = recheck(claim)
        ok(why is None, f"{claim}: {why}")
    for name, how, want, bad in PLANTED:
        why = recheck(bad)
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
