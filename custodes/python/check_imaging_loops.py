#!/usr/bin/env python3
"""Independent exact re-check of the loops of registrations of lean/Custodes/Imaging/Loop.lean: do pairwise registrations of
images fit into one common frame, and by how much must they be off when they do not?

No code and no method is shared with the Lean proofs, which multiply matrices and use the group laws. Here:

  registration      of the pair (i, j): a map of the plane that takes coordinates of section j to coordinates of section i. It is
                    applied to points, never multiplied. Two such maps are equal when they agree on three points that are not on a
                    line; that decides it because every matrix is first checked to be affine. Only the stated inverse is
                    multiplied out, in both orders
  loop              a walk that uses every pair once and ends where it started. A point is carried from the end of the walk back
                    to its start, the last step first; a step against a pair uses the inverse
  common frames     one map for each section, with frame i = registration (i, j) after frame j for every pair. There are none
                    exactly when registration (0, 2) is not (0, 1) after (1, 2); this rule is itself checked by listing all
                    frames for all 216 triples of the permutations of three things
  shifts only       an offset for each pair; a placement gives every section a position, and the value of the pair (i, j) is
                    position j minus position i. A weight for each pair that cancels at every section makes the weighted sum of
                    the offsets 0 for every placement. A placement is also looked for by following the pairs
  best placement    the misclosure shared out evenly over the loop; no placement does better, by the weighted sum

A claim is a dictionary, decided by `recheck`, which returns None or a named reason. The true claims must pass, and each false
one of PLANTED must be refused for its named reason.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_imaging_loops.py
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from fractions import Fraction as F
from itertools import permutations, product
from typing import Any, cast

Matrix = tuple[tuple[F, ...], ...]
Point = tuple[F, F]
Move = Callable[[Point], Point]
Pair = tuple[int, int]
Both = tuple[Matrix, Matrix]                # a registration and its inverse, as stated
Claim = dict[str, Any]

POINTS: tuple[Point, ...] = ((F(0), F(0)), (F(1), F(0)), (F(0), F(1)))      # not on a line
KEYS = {"loop": {"kind", "registrations", "path", "loop", "frames"},
        "shifts": {"kind", "pairs", "offsets", "weights", "misclosure", "placement"},
        "best": {"kind", "pairs", "offsets", "weights", "bound", "placement"}}
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- registrations

def rows(*entries: object) -> Matrix:
    """Nine numbers, row by row."""
    v = [F(str(x)) for x in entries]
    return tuple(tuple(v[k:k + 3]) for k in (0, 3, 6))


ONE = rows(1, 0, 0, 0, 1, 0, 0, 0, 1)


def product_is_one(a: Matrix, b: Matrix) -> bool:
    return all(sum((a[i][k] * b[k][j] for k in range(3)), F(0)) == F(i == j) for i in range(3) for j in range(3))


def move(a: Matrix) -> Move:
    return lambda p: (a[0][0] * p[0] + a[0][1] * p[1] + a[0][2], a[1][0] * p[0] + a[1][1] * p[1] + a[1][2])


def after(f: Move, g: Move) -> Move:
    return lambda p: f(g(p))


def same(f: Move, g: Move) -> bool:
    return all(f(p) == g(p) for p in POINTS)


def flat(f: Move) -> bool:
    """Whether the map brings the whole plane onto a line or a point, so that it has no inverse."""
    (ax, ay), (bx, by), (cx, cy) = map(f, POINTS)
    return (bx - ax) * (cy - ay) == (by - ay) * (cx - ax)


def three(a: object) -> tuple[object, ...]:
    """The three entries of a tuple of three; any other thing is refused."""
    entries = cast("tuple[object, ...]", a) if isinstance(a, tuple) else ()
    if len(entries) != 3:
        raise ValueError("not a 3 x 3 matrix")
    return entries


def exact(a: object) -> bool:
    return all(type(x) is F for r in three(a) for x in three(r))


def walked(path: Sequence[int], pairs: Sequence[Pair]) -> list[tuple[Pair, bool]] | None:
    """The pair of each step and whether it is walked forward, when the path is a loop; None otherwise."""
    steps = [((i, j), True) if (i, j) in pairs else ((j, i), False) for i, j in zip(path, path[1:])]
    return steps if path[0] == path[-1] and sorted(p for p, _ in steps) == sorted(pairs) else None


def carried(registrations: dict[Pair, Both], steps: Sequence[tuple[Pair, bool]]) -> Move:
    """What a point at the end of the walk is at its start."""
    def back(p: Point) -> Point:
        for pair, forward in reversed(steps):
            p = move(registrations[pair][0 if forward else 1])(p)
        return p
    return back


def decide_loop(c: Claim) -> str | None:
    reg: dict[Pair, Both] = c["registrations"]
    frames: tuple[Matrix, ...] | None = c["frames"]
    if set(reg) != {(0, 1), (1, 2), (0, 2)} or any(len(both) != 2 for both in reg.values()):
        return f"malformed: the registered pairs {sorted(reg)}"
    matrices = [*(a for both in reg.values() for a in both), c["loop"], *(frames or ())]
    if not all(map(exact, matrices)) or (frames is not None and len(frames) != 3):
        return "malformed: a matrix with an entry that is no exact number, or not one frame for each section"
    if any(a[2] != (0, 0, 1) for a in matrices):
        return "not_affine: the last row of a matrix is not 0, 0, 1"
    for pair, (a, b) in reg.items():
        if not (product_is_one(a, b) and product_is_one(b, a)):
            return f"inverse_wrong: the stated inverse of the registration {pair} is not its inverse"
    steps = walked(c["path"], list(reg))
    if steps is None:
        return f"not_a_loop: the path {c['path']} does not walk every pair once and come back"
    around = carried(reg, steps)
    if not same(around, move(c["loop"])):
        return f"loop_mismatch: around the loop the origin comes back as {shown(around(POINTS[0]))}, not as stated for every point"
    x, y, z = (move(reg[p][0]) for p in ((0, 1), (1, 2), (0, 2)))
    closes = same(after(x, y), z)
    if closes != same(around, move(ONE)):
        raise ArithmeticError("the loop and the composed registration disagree")
    if frames is None:
        return "common_frames_exist: the registration (0, 2) is the composed one" if closes else None
    h = [move(a) for a in frames]
    for (i, j), (a, _) in reg.items():
        if not same(h[i], after(move(a), h[j])):
            return f"frames_miss_pair: the frames do not give the registration {(i, j)}"
    if any(map(flat, h)):
        return "frame_without_inverse: a frame brings the plane onto a line"
    if not closes:
        raise ArithmeticError("common frames for a loop that does not close")
    return None


# ------------------------------------------------------------------------------------------- shifts only

def shown(xs: Sequence[object]) -> str:
    return f"({', '.join(map(str, xs))})"


def weighted(weights: Sequence[F], xs: Sequence[F]) -> F:
    return sum((w * x for w, x in zip(weights, xs, strict=True)), F(0))


def cancels(weights: Sequence[F], pairs: Sequence[Pair], n: int) -> bool:
    """Whether every section gets as much from the pairs that end there as from those that start there."""
    return all(sum((w * ((j == v) - (i == v)) for w, (i, j) in zip(weights, pairs, strict=True)), F(0)) == 0 for v in range(n))


def values(pairs: Sequence[Pair], at: Sequence[F]) -> list[F]:
    return [at[j] - at[i] for i, j in pairs]


def follow(pairs: Sequence[Pair], offsets: Sequence[F], n: int) -> list[F] | None:
    """Positions found by following the pairs from section 0; None when they do not reach every section."""
    at: dict[int, F] = {0: F(0)}
    for _ in range(n):
        for (i, j), c in zip(pairs, offsets, strict=True):
            if i in at and j not in at:
                at[j] = at[i] + c
            elif j in at and i not in at:
                at[i] = at[j] - c
    return [at[v] for v in range(n)] if len(at) == n else None


def smallest_error(weights: Sequence[F], offsets: Sequence[F]) -> F:
    """No placement brings every pair nearer than this: the weighted sum of the errors is minus that of the offsets."""
    return abs(weighted(weights, offsets)) / sum((abs(w) for w in weights), F(0))


def shared_out(weights: Sequence[F], offsets: Sequence[F]) -> list[F]:
    """The offsets with the misclosure taken away in equal parts from the pairs of the loop."""
    part = weighted(weights, offsets) / sum((abs(w) for w in weights), F(0))
    return [c - part * ((w > 0) - (w < 0)) for w, c in zip(weights, offsets, strict=True)]


def largest(pairs: Sequence[Pair], offsets: Sequence[F], at: Sequence[F]) -> F:
    return max(abs(v - c) for v, c in zip(values(pairs, at), offsets, strict=True))


def decide_shifts(c: Claim) -> str | None:
    pairs, offsets, weights, at = c["pairs"], c["offsets"], c["weights"], c["placement"]
    n = 1 + max(max(p) for p in pairs)
    numbers = [*offsets, *weights, *(at or ()), c["misclosure" if c["kind"] == "shifts" else "bound"]]
    if any(type(x) is not F for x in numbers) or not len(pairs) == len(offsets) == len(weights) == n or len(set(pairs)) != n \
            or any(i == j or min(i, j) < 0 for i, j in pairs) or (at is not None and len(at) != n):
        return "malformed: one exact offset and one exact weight for each pair, one pair for each section"
    start = follow(pairs, offsets, n)
    if start is None:
        return "not_connected: the pairs do not reach every section"
    if not any(weights) or not cancels(weights, pairs, n):
        return f"dual_not_closed: the weights {shown(weights)} do not cancel at every section, or all are 0"
    around = weighted(weights, offsets)
    if (around == 0) != (values(pairs, start) == list(offsets)):
        raise ArithmeticError("the weighted sum and the placement disagree")
    least, best = smallest_error(weights, offsets), follow(pairs, shared_out(weights, offsets), n)
    if best is None or largest(pairs, offsets, best) != least:
        raise ArithmeticError("the shared misclosure does not reach the bound")
    if c["kind"] == "best":
        bound = c["bound"]
        if bound < least:
            return f"misclosure_above_bound: the offsets give {around}, so some pair is off by at least {least}, not {bound}"
        if at is None or largest(pairs, offsets, at) > bound:
            return f"placement_misses_pair: the placement is not within {bound} at every pair"
        return None if bound == least else f"bound_not_best: a placement within {least} exists, stated is {bound}"
    if around != c["misclosure"]:
        return f"misclosure: the offsets give {around} around the loop, not {c['misclosure']}"
    if at is None:
        return f"placement_exists: {shown(start)} fits every pair" if around == 0 else None
    return None if values(pairs, at) == list(offsets) else f"placement_misses_pair: the positions {shown(at)}"


# ------------------------------------------------------------------------------------------- claims

def recheck(claim: Claim) -> str | None:
    """None when the claim is decided true, else its named reason."""
    try:
        if claim["kind"] not in KEYS:
            return f"unknown_claim: {claim['kind']}"
        wrong = set(claim) ^ KEYS[claim["kind"]]
        if wrong:
            return f"malformed: the keys {sorted(wrong)}"
        return decide_loop(claim) if claim["kind"] == "loop" else decide_shifts(claim)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
        return f"malformed: {type(e).__name__}: {e}"


def fr(*xs: object) -> tuple[F, ...]:
    return tuple(F(str(x)) for x in xs)


# (cos, sin) = (3/5, 4/5), and a shift by one along the first axis
TURN: Both = (rows("3/5", "-4/5", 0, "4/5", "3/5", 0, 0, 0, 1), rows("3/5", "4/5", 0, "-4/5", "3/5", 0, 0, 0, 1))
SHIFT: Both = (rows(1, 0, 1, 0, 1, 0, 0, 0, 1), rows(1, 0, -1, 0, 1, 0, 0, 0, 1))
DIRECT: Both = (rows("3/5", "-4/5", "3/5", "4/5", "3/5", "4/5", 0, 0, 1), rows("3/5", "4/5", -1, "-4/5", "3/5", 0, 0, 0, 1))
SWAPPED: Both = (rows("3/5", "-4/5", 1, "4/5", "3/5", 0, 0, 0, 1), rows("3/5", "4/5", "-3/5", "-4/5", "3/5", "4/5", 0, 0, 1))
MIRROR: Both = (rows(1, 0, 0, 0, -1, 0, 0, 0, 1), rows(1, 0, 0, 0, -1, 0, 0, 0, 1))      # keeps every point of the first axis
OPEN = rows(1, 0, "-2/5", 0, 1, "4/5", 0, 0, 1)
SECTIONS = ((0, 1), (1, 2), (0, 2))
ROUTES = ((0, 1), (1, 2), (2, 3), (0, 3))

# The true claims, under the names of the theorems of the module that say the same.
CLAIMS: dict[str, Claim] = {
    "closing_loop": {"kind": "loop", "registrations": {(0, 1): TURN, (1, 2): SHIFT, (0, 2): DIRECT}, "path": (0, 1, 2, 0),
                     "loop": ONE, "frames": (ONE, TURN[1], DIRECT[1])},
    "open_loop": {"kind": "loop", "registrations": {(0, 1): TURN, (1, 2): SHIFT, (0, 2): SWAPPED}, "path": (0, 1, 2, 0),
                  "loop": OPEN, "frames": None},
    "serial_sections_do_not_close": {"kind": "shifts", "pairs": SECTIONS, "offsets": fr(1, "1/2", 0), "weights": fr(1, 1, -1),
                                     "misclosure": F(3, 2), "placement": None},
    "serial_sections_best": {"kind": "best", "pairs": SECTIONS, "offsets": fr(1, "1/2", 0), "weights": fr(1, 1, -1),
                             "bound": F(1, 2), "placement": fr(0, "1/2", "1/2")},
    "serial_sections_close": {"kind": "shifts", "pairs": SECTIONS, "offsets": fr(1, "1/2", "3/2"), "weights": fr(1, 1, -1),
                              "misclosure": F(0), "placement": fr(0, 1, "3/2")},
    "routes_disagree": {"kind": "shifts", "pairs": ROUTES, "offsets": fr(1, 1, 1, 2), "weights": fr(1, 1, 1, -1),
                        "misclosure": F(1), "placement": None},
    "routes_agree": {"kind": "shifts", "pairs": ROUTES, "offsets": fr(1, 1, 1, 3), "weights": fr(1, 1, 1, -1),
                     "misclosure": F(0), "placement": fr(0, 1, 2, 3)},
}


def altered(claim: Claim, changes: Claim) -> Claim:
    """A copy with other values; changed registrations are put in pair by pair."""
    out = {**claim, **changes}
    if "registrations" in changes:
        out["registrations"] = {**claim["registrations"], **changes["registrations"]}
    return out


# The false claims: (name, what is wrong, named reason, the true claim it is made from). tools/audit/feature_audit.py and
# gates/famscope_check.py read this list without running the script, so it holds texts only; what is changed stands in CHANGES.
PLANTED: list[tuple[str, str, str, str]] = [
    ("swapped_steps_as_closing", "open_loop_offered_as_closing", "loop_mismatch", "closing_loop"),
    ("open_loop_backward", "shift_of_the_loop_run_backward", "loop_mismatch", "open_loop"),
    ("mirror_as_closing", "loop_that_keeps_a_line_offered_as_closing", "loop_mismatch", "closing_loop"),
    ("turn_with_old_inverse", "entry_changed_and_inverse_kept", "inverse_wrong", "closing_loop"),
    ("path_as_a_loop", "path_0_1_2_offered_as_a_loop", "not_a_loop", "closing_loop"),
    ("frames_the_other_way", "inverses_of_the_frames_offered", "frames_miss_pair", "closing_loop"),
    ("sections_as_closing", "offsets_1_half_0_offered_as_closing", "misclosure", "serial_sections_close"),
    ("routes_as_agreeing", "routes_111_and_2_offered_as_agreeing", "misclosure", "routes_agree"),
    ("weights_without_a_sign", "weights_111_offered_as_a_loop", "dual_not_closed", "serial_sections_do_not_close"),
    ("quarter_pixel", "every_pair_within_a_quarter_offered", "misclosure_above_bound", "serial_sections_best")]
CHANGES: dict[str, Claim] = {
    "swapped_steps_as_closing": {"registrations": {(0, 2): SWAPPED}},
    "open_loop_backward": {"loop": rows(1, 0, "2/5", 0, 1, "-4/5", 0, 0, 1)},
    "mirror_as_closing": {"registrations": {(0, 1): MIRROR, (0, 2): SHIFT}},
    "turn_with_old_inverse": {"registrations": {(0, 1): (rows("3/5", "-4/5", 0, "4/5", "4/5", 0, 0, 0, 1), TURN[1])}},
    "path_as_a_loop": {"path": (0, 1, 2)},
    "frames_the_other_way": {"frames": (ONE, TURN[0], DIRECT[0])},
    "sections_as_closing": {"offsets": fr(1, "1/2", 0)},
    "routes_as_agreeing": {"offsets": fr(1, 1, 1, 2)},
    "weights_without_a_sign": {"weights": fr(1, 1, 1)},
    "quarter_pixel": {"bound": F(1, 4)}}


# ------------------------------------------------------------------------------------------- the general statements

Perm = tuple[int, ...]


def then(a: Perm, b: Perm) -> Perm:
    """a after b."""
    return tuple(a[x] for x in b)


def undone(a: Perm) -> Perm:
    return tuple(a.index(x) for x in range(len(a)))


def from_frames(n: int) -> set[tuple[Perm, Perm, Perm]]:
    """All (x, y, z) that come from common frames in the permutations of n things, by listing the frames."""
    every = list(permutations(range(n)))
    quotient = {(a, b): then(a, undone(b)) for a in every for b in every}
    return {(quotient[a, b], quotient[b, c], quotient[a, c]) for a, b, c in product(every, repeat=3)}


def check_general() -> None:
    small, large = from_frames(3), from_frames(4)
    rule = inside = image = True
    for x, y, z in product(permutations(range(3)), repeat=3):
        closes = z == then(x, y)
        rule &= ((x, y, z) in small) == closes
        a, b, c = ((*p, 3) for p in (x, y, z))                 # the same permutations, of four things
        inside &= ((a, b, c) in large) == closes
        image &= then(then(a, b), undone(c)) == (*then(then(x, y), undone(z)), 3)
    ok(rule, "closes_iff: common frames exist exactly when the direct permutation is the composed one, 216 triples")
    ok(inside, "no_common_frame: an open loop of three things has no common frames among the permutations of four either")
    ok(image, "hol_map: the loop of the images is the image of the loop")
    turned = CLAIMS["open_loop"]
    steps = walked(turned["path"], SECTIONS)
    grid = [(F(x, 2), F(y, 2)) for x in range(-3, 4) for y in range(-3, 4)]
    ok(steps is not None and all(carried(turned["registrations"], steps)(p) == (p[0] - F(2, 5), p[1] + F(4, 5)) for p in grid),
       "open_loop_moves_every_point: 2/5 to the left and 4/5 up, at 49 points")
    bounded = reached = True
    weights = fr(1, 1, -1)
    places = [(F(0), F(a, 4), F(b, 4)) for a in range(-4, 9) for b in range(-4, 9)]
    for offsets in product(fr(-1, 0, "1/2"), repeat=3):
        around = abs(offsets[0] + offsets[1] - offsets[2])
        bounded &= all(around <= 3 * largest(SECTIONS, offsets, at) for at in places)
        best = follow(SECTIONS, shared_out(weights, offsets), 3)
        reached &= best is not None and 3 * largest(SECTIONS, offsets, best) == around == 3 * smallest_error(weights, offsets)
    ok(bounded, "misclosure_bound: the misclosure is at most three times the largest error, 27 offsets at 169 placements")
    ok(reached, "misclosure_bound: for each of the 27 offsets some placement reaches the bound")


def main() -> None:
    for name, claim in CLAIMS.items():
        why = recheck(claim)
        ok(why is None, f"{name}: {why}")
    check_general()
    for name, how, want, base in PLANTED:
        why = recheck(altered(CLAIMS[base], CHANGES[name]))
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
