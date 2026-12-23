#!/usr/bin/env python3
"""Independent exact re-check of the image theorems of lean/Custodes/Dynamics/ImageDynamics.lean: equal images of the
curves (cos at, sin bt) for a, b in 1..5, their number, and the speed and acceleration of the diagonal curves.

No code and no method is shared with the Lean proof, which uses Chebyshev polynomials on rational points. Here:

  equal images      a' c = a and b' c = b for one rational c > 0: then t -> c t turns one curve into the other
  different images  the point of (a, b) at the time t0 with e^(i t0) = z = (3 + 4i)/5 is not on the other image. On the
                    image of (a', b') the point (x, y) comes from a time s with U = e^(i a' s) = x + i u and
                    V = e^(i b' s) = v + i y, so U^b' = V^a'. Here u = +-Im z^a and v = +-Re z^b, so four pairs (U, V)
                    are possible, and each is refuted in exact Gaussian rationals
  number of images  classes of the decided relation, which is first checked to be an equivalence
  speed, size of    x and y as Laurent polynomials in w = e^(it) over the Gaussian rationals; d/dt multiplies the
  acceleration      coefficient of w^k by ik, and x'^2 + y'^2 must be the constant polynomial n^2 (n^4 for the second
                    derivative, which must be -n^2 times the position)

A claim is a tuple, decided by `recheck`, which returns None or a named reason. The true claims must pass, and each
false claim of PLANTED must be refused for its named reason.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_image_dynamics.py
"""
from __future__ import annotations

import sys
from fractions import Fraction
from itertools import product

MAX = 5
Pair = tuple[int, int]
Gauss = tuple[Fraction, Fraction]           # re + i im
Laurent = dict[int, Gauss]                  # exponent of w = e^(it) -> coefficient
Claim = tuple[str, tuple[int, ...]]
Z0: Gauss = (Fraction(3, 5), Fraction(4, 5))
ZERO: Gauss = (Fraction(0), Fraction(0))
ONE: Gauss = (Fraction(1), Fraction(0))


def pairs_up_to(n: int) -> list[Pair]:
    return [(a, b) for a in range(1, n + 1) for b in range(1, n + 1)]


GRID = pairs_up_to(MAX)
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- images

def mul(p: Gauss, q: Gauss) -> Gauss:
    return p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]


def power(p: Gauss, n: int) -> Gauss:
    out = ONE
    for _ in range(n):
        out = mul(out, p)
    return out


def point(a: int, b: int) -> Gauss:
    """(cos a t0, sin b t0), exact."""
    return power(Z0, a)[0], power(Z0, b)[1]


def maybe_on_image(x: Fraction, y: Fraction, u: Fraction, v: Fraction, a: int, b: int) -> bool:
    """Whether the point (x, y), with x^2 + u^2 = 1 and v^2 + y^2 = 1, passes the condition U^b = V^a that every point
    of the image of (a, b) meets for one choice of the two signs."""
    return any(power((x, s * u), b) == power((r * v, y), a) for s in (1, -1) for r in (1, -1))


def time_scale(p: Pair, q: Pair) -> Fraction | None:
    """The c > 0 with p = c q, if there is one: the curve p at time t is the curve q at time c t."""
    c = Fraction(p[0], q[0])
    return c if c > 0 and q[1] * c == p[1] else None


def separated(p: Pair, q: Pair) -> bool:
    """Whether the rational point of p is proved to lie off the image of q."""
    x, y = point(*p)
    u, v = power(Z0, p[0])[1], power(Z0, p[1])[0]
    return not maybe_on_image(x, y, u, v, *q)


def same_image(p: Pair, q: Pair) -> bool:
    """Decided with a proof on either side; a pair with both proofs or with none is an error of this script."""
    eq, ne = time_scale(p, q) is not None, separated(p, q)
    if eq == ne:
        raise ArithmeticError(f"undecided: {p} against {q}")
    return eq


def classes(pairs: list[Pair]) -> list[list[Pair]]:
    """The classes of `same_image`; an error when it is no equivalence on `pairs`."""
    rel = {(p, q): same_image(p, q) for p in pairs for q in pairs}
    out: list[list[Pair]] = []
    for p in pairs:
        home = [c for c in out if rel[p, c[0]]]
        if home:
            home[0].append(p)
        else:
            out.append([p])
    where = {p: i for i, c in enumerate(out) for p in c}
    if any(rel[p, q] != (where[p] == where[q]) for p in pairs for q in pairs):
        raise ArithmeticError("the equality of images is not an equivalence")
    return out


# ------------------------------------------------------------------------------------------- dynamics

def clean(f: Laurent) -> Laurent:
    return {k: c for k, c in f.items() if c != ZERO}


def cos_(n: int) -> Laurent:
    """cos(nt) = (w^n + w^-n) / 2, for n > 0."""
    return {n: (Fraction(1, 2), Fraction(0)), -n: (Fraction(1, 2), Fraction(0))}


def sin_(n: int) -> Laurent:
    """sin(nt) = (w^n - w^-n) / (2i), for n > 0."""
    return {n: (Fraction(0), Fraction(-1, 2)), -n: (Fraction(0), Fraction(1, 2))}


def ddt(f: Laurent) -> Laurent:
    return clean({k: mul((Fraction(0), Fraction(k)), c) for k, c in f.items()})


def scale(r: Fraction, f: Laurent) -> Laurent:
    return clean({k: (r * c[0], r * c[1]) for k, c in f.items()})


def sum_of_squares(f: Laurent, g: Laurent) -> Laurent:
    out: Laurent = {}
    for h in (f, g):
        for (j, c), (k, d) in product(h.items(), h.items()):
            e, s = mul(c, d), out.get(j + k, ZERO)
            out[j + k] = (s[0] + e[0], s[1] + e[1])
    return clean(out)


def constant_size(f: Laurent, g: Laurent) -> int | None:
    """The natural number r with f^2 + g^2 = r^2 at every time, or None."""
    sq = sum_of_squares(f, g)
    if set(sq) - {0}:
        return None
    re, im = sq.get(0, ZERO)
    r = 0
    while r * r < re:
        r += 1
    return r if im == 0 and r * r == re else None


def speed(n: int) -> int | None:
    """The speed of (cos nt, sin nt), or None when it is not one number at every time."""
    return constant_size(ddt(cos_(n)), ddt(sin_(n)))


def acceleration(n: int) -> int | None:
    """The size of the second derivative of (cos nt, sin nt), which must be -n^2 times the position."""
    x, y = ddt(ddt(cos_(n))), ddt(ddt(sin_(n)))
    toward_center = x == scale(Fraction(-n * n), cos_(n)) and y == scale(Fraction(-n * n), sin_(n))
    return constant_size(x, y) if toward_center else None


# ------------------------------------------------------------------------------------------- claims

def recheck(claim: Claim) -> str | None:
    """None when the claim is decided true, else its named reason."""
    kind, v = claim
    if kind in ("images_equal", "images_differ"):
        p, q = (v[0], v[1]), (v[2], v[3])
        want, got = kind == "images_equal", same_image(p, q)
        return None if want == got else (f"image_mismatch: the images of {p} and {q} are "
                                         f"{'equal' if got else 'different'}")
    if kind == "image_count":
        n = len(classes(pairs_up_to(v[0])))
        return None if n == v[1] else f"count_mismatch: {n} images, not {v[1]}"
    if kind == "speed":
        s = speed(v[0])
        return None if s == v[1] else f"speed_mismatch: speed {s} at frequency {v[0]}, not {v[1]}"
    if kind == "acceleration":
        s = acceleration(v[0])
        return None if s == v[1] else f"acceleration_mismatch: acceleration {s} at frequency {v[0]}, not {v[1]}"
    return f"unknown_claim: {kind}"


# The false claims: (name, what is wrong, named reason, the claim). The first three fields are read by
# tools/audit/feature_audit.py; the Lean module refutes the same four (image_12_ne_21, image_count_ne_25,
# image_count_ne_5, speed_22_ne_4).
PLANTED: list[tuple[str, str, str, Claim]] = [
    ("image_12_21", "swapped_frequencies_called_equal", "image_mismatch", ("images_equal", (1, 2, 2, 1))),
    ("image_count_25", "every_pair_its_own_image", "count_mismatch", ("image_count", (5, 25))),
    ("image_count_5", "one_image_per_frequency", "count_mismatch", ("image_count", (5, 5))),
    ("speed_22", "acceleration_called_speed", "speed_mismatch", ("speed", (2, 4)))]


def main() -> None:
    for p, q in product(GRID, GRID):
        kind = "images_equal" if p[0] * q[1] == q[0] * p[1] else "images_differ"
        why = recheck((kind, (*p, *q)))
        ok(why is None, f"{kind} {p} {q}: {why}")
    why = recheck(("image_count", (MAX, 19)))
    ok(why is None, f"19 images: {why}")
    for n in range(1, MAX + 1):
        for claim in (("speed", (n, n)), ("acceleration", (n, n * n))):
            why = recheck(claim)
            ok(why is None, f"{claim}: {why}")
    for name, how, want, bad in PLANTED:
        why = recheck(bad)
        ok(why is not None and why.startswith(want + ":"), f"planted {name}/{how}: expected {want}, got {why}")
    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 and npass else 1)


if __name__ == "__main__":
    main()
