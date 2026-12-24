#!/usr/bin/env python3
"""Independent exact re-check of lean/Custodes/Algebra/BoostFlow.lean: motion under a boost generator in biquaternions.

No code and no method is shared with the Lean proof, which works with 2x2 matrices, real functions and Mathlib's exponential.
Here a biquaternion is four numbers w + x i + y j + z k multiplied by Hamilton's rules, and a function of the proper time tau is a
Laurent polynomial in E = e^(a tau / 2) with Gaussian rational coefficients: d/dtau multiplies the coefficient of E^n by n a / 2.
So a law of motion is compared as an identity in tau, and exactly. An exponential is recognized by its law F' = K F, F(0) = 1.
The square root in sqrt(1 + p^2) is exact because every p comes from a right triangle with whole sides.

  dagger          the coefficients conjugated and i, j, k reversed; it is the conjugate transpose of the matrix
  norm            w^2 + x^2 + y^2 + z^2, without conjugation; it is the determinant of the matrix
  four-velocity   equal to its dagger, norm 1, and w > 0

The generators, starts and rapidities are lists of rational values. That is no proof for all of them: the Lean module is. It shows
that a statement is neither false nor empty where it can be computed, so a comparison in which one side never occurs is refused.

A claim is the name of a statement, decided by `recheck`, which returns None or a named reason. The true claims must pass, and each
false claim of PLANTED must be refused for its named reason.

Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0 and at least one check ran.

    python python/check_boost_flow.py
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from fractions import Fraction
from itertools import product

Gauss = tuple[Fraction, Fraction]                       # re + h im, with the central h, h^2 = -1
Poly = dict[int, Gauss]                                 # exponent of E -> coefficient, never 0
Biq = tuple[Poly, Poly, Poly, Poly]                     # w + x i + y j + z k
Matrix = tuple[Poly, Poly, Poly, Poly]                  # the entries 00, 01, 10, 11
Vector = tuple[Fraction, Fraction, Fraction, Fraction]  # t, x, y, z
npass = nfail = 0


def ok(cond: bool, name: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


# ------------------------------------------------------------------------------------------- polynomials in E

def clean(p: Poly) -> Poly:
    return {n: c for n, c in p.items() if any(c)}


def num(re: Fraction | int, im: Fraction | int = 0, n: int = 0) -> Poly:
    """(re + h im) E^n."""
    return clean({n: (Fraction(re), Fraction(im))})


def plus(*ps: Poly) -> Poly:
    out: Poly = {}
    for p in ps:
        for n, (re, im) in p.items():
            old = out.get(n, (Fraction(0), Fraction(0)))
            out[n] = (old[0] + re, old[1] + im)
    return clean(out)


def times(p: Poly, q: Poly) -> Poly:
    return plus(*({m + n: (a * c - b * d, a * d + b * c)} for m, (a, b) in p.items() for n, (c, d) in q.items()))


def minus(p: Poly) -> Poly:
    return times(num(-1), p)


def bar(p: Poly) -> Poly:
    """The complex conjugate, for a real E."""
    return {n: (re, -im) for n, (re, im) in p.items()}


def at(p: Poly, e: Fraction) -> Poly:
    return plus(*(num(re * e ** n, im * e ** n) for n, (re, im) in p.items()))


def real(p: Poly) -> Fraction:
    """The real part of the term without E."""
    return p[0][0] if 0 in p else Fraction(0)


def cosh(n: int = 1) -> Poly:
    """cosh(n a tau / 2)."""
    return plus(num(Fraction(1, 2), 0, n), num(Fraction(1, 2), 0, -n))


def sinh(n: int = 1) -> Poly:
    return plus(num(Fraction(1, 2), 0, n), num(Fraction(-1, 2), 0, -n))


# ------------------------------------------------------------------------------------------- biquaternions

def biq(w: Poly, x: Poly, y: Poly, z: Poly) -> Biq:
    return w, x, y, z


ONE = biq(num(1), {}, {}, {})
UNITS = [biq({}, num(1), {}, {}), biq({}, {}, num(1), {}), biq({}, {}, {}, num(1))]
QI, QJ, QK = UNITS
H = biq(num(0, 1), {}, {}, {})


def add(*bs: Biq) -> Biq:
    return biq(*(plus(*(b[n] for b in bs)) for n in range(4)))


def scale(p: Poly, b: Biq) -> Biq:
    return biq(*(times(p, c) for c in b))


def mul(*bs: Biq) -> Biq:
    """Hamilton's product, i j = k, j k = i, k i = j."""
    out = ONE
    for b in bs:
        (w, x, y, z), (s, t, u, v) = out, b
        out = biq(plus(times(w, s), minus(times(x, t)), minus(times(y, u)), minus(times(z, v))),
                  plus(times(w, t), times(x, s), times(y, v), minus(times(z, u))),
                  plus(times(w, u), minus(times(x, v)), times(y, s), times(z, t)),
                  plus(times(w, v), times(x, u), minus(times(y, t)), times(z, s)))
    return out


def reverse(b: Biq) -> Biq:
    return biq(b[0], *(minus(c) for c in b[1:]))


def dagger(b: Biq) -> Biq:
    return biq(*(bar(c) for c in reverse(b)))


def norm(b: Biq) -> Poly:
    return plus(*(times(c, c) for c in b))


def ddt(b: Biq, a: Fraction, h_im: int = 0) -> Biq:
    """d/dtau for E = e^(a tau / 2); with h_im = 1 for E = e^(h a tau / 2), where E is no real number."""
    def one(p: Poly) -> Poly:
        return plus(*(times({n: c}, num(0, n * a / 2) if h_im else num(n * a / 2)) for n, c in p.items()))
    return biq(*(one(c) for c in b))


def value(b: Biq, e: Fraction) -> Biq:
    return biq(*(at(c, e) for c in b))


def pos(t: Poly, x: Poly, y: Poly, z: Poly) -> Biq:
    """The position t + h (x i + y j + z k)."""
    return biq(t, *(times(num(0, 1), c) for c in (x, y, z)))


def point(v: Vector) -> Biq:
    return pos(*(num(c) for c in v))


def matrix(b: Biq) -> Matrix:
    """i, j, k as -h times the three Pauli matrices."""
    w, x, y, z = b
    h = num(0, 1)
    return plus(w, minus(times(h, z))), plus(minus(times(h, x)), minus(y)), plus(minus(times(h, x)), y), plus(w, times(h, z))


def four_vector(b: Biq) -> bool:
    return dagger(b) == b


def four_velocity(b: Biq) -> bool:
    """For every tau. The positive sign is read at two values of E; w has no zero between them, since w^2 = 1 + x^2 + y^2 + z^2."""
    return four_vector(b) and norm(b) == num(1) and all(real(at(b[0], e)) > 0 for e in (Fraction(1), Fraction(3)))


def transport(left: Biq, b: Biq) -> Biq:
    return mul(left, b, dagger(left))


# ------------------------------------------------------------------------------------------- the cases

F = Fraction
RATES = [F(1), F(2, 3), F(-5, 2)]                                       # a, never 0
SPEEDS = [(F(0), F(1)), (F(3, 4), F(5, 4)), (F(-5, 12), F(13, 12)), (F(15, 8), F(17, 8))]        # p and sqrt(1 + p^2)
VALUES = [F(1), F(2), F(1, 3), F(7, 5)]                                 # E = e^(a tau / 2) at some times; 1 is tau = 0
AXES = [(F(0), F(0), F(1)), (F(1), F(0), F(0)), (F(0), F(3, 5), F(4, 5)), (F(2, 3), F(-2, 3), F(1, 3))]              # unit vectors
STARTS: list[Vector] = [(F(1), F(0), F(0), F(0)), (F(5, 4), F(3, 4), F(0), F(0)), (F(5, 4), F(0), F(0), F(-3, 4)),
                        (F(5, 4), F(0), F(9, 20), F(3, 5)), (F(3), F(2), F(-2), F(0)), (F(3, 2), F(1), F(0), F(1, 2))]


def direction(n: tuple[Fraction, Fraction, Fraction]) -> Biq:
    """h (n1 i + n2 j + n3 k); its square is 1 for a unit vector."""
    return point((F(0), *n))


def boost(s: Biq, n: int = 1) -> Biq:
    """cosh(n a tau / 2) + sinh(n a tau / 2) s."""
    return add(scale(cosh(n), ONE), scale(sinh(n), s))


def generator(a: Fraction) -> Biq:
    """K = -a h k."""
    return scale(num(-a), mul(H, QK))


def flow() -> Biq:
    """e^(K tau) = cosh(a tau) - sinh(a tau) h k."""
    return boost(scale(num(-1), mul(H, QK)), 2)


def half_flow() -> Biq:
    return boost(scale(num(-1), mul(H, QK)), 1)


def launch(p: Fraction, g: Fraction) -> Biq:
    return point((g, p, F(0), F(0)))


def path(height: Fraction, a: Fraction) -> Biq:
    """X(tau) = height h k + sinh(a tau) / a - h k (cosh(a tau) - 1) / a."""
    up = plus(num(height), times(num(-1 / a), plus(cosh(2), num(-1))))
    return pos(times(num(1 / a), sinh(2)), {}, {}, up)


# ------------------------------------------------------------------------------------------- statements

def holds(name: str, cases: Iterable[tuple[bool, object]]) -> str | None:
    n = 0
    for good, case in cases:
        if not good:
            return f"{name}: {case}"
        n += 1
    return None if n else f"no_case: {name}"


def same(name: str, cases: Iterable[tuple[bool, bool, object]]) -> str | None:
    """An "exactly when": both sides agree in every case, and each of the two answers occurs."""
    seen: set[bool] = set()
    for left, right, case in cases:
        if left != right:
            return f"{name}: the sides are {left} and {right} for {case}"
        seen.add(left)
    return None if len(seen) == 2 else f"one_sided: {name} was compared on {sorted(seen)} only"


def hamilton() -> str | None:
    least = scale(num(-1), ONE)
    return holds("hamilton", [(mul(u, u) == least, u) for u in UNITS] + [(mul(QI, QJ, QK) == least, "ijk"), (mul(H, H) == least, "h")]
                 + [(mul(H, u) == mul(u, H), u) for u in UNITS]
                 + [(mul(u, v) == w and mul(v, u) == scale(num(-1), w), w) for u, v, w in ((QI, QJ, QK), (QJ, QK, QI), (QK, QI, QJ))])


SMALL = [num(0), num(1), num(0, 1), num(2, -1)]
SOME = [biq(*c) for c in product(SMALL, repeat=4)]


def matrices() -> str | None:
    """The matrix of a product is the product of the matrices, the norm is the determinant, the dagger the conjugate transpose."""
    def product_of(m: Matrix, n: Matrix) -> Matrix:
        a, b, c, d = m
        e, f, g, h = n
        return (plus(times(a, e), times(b, g)), plus(times(a, f), times(b, h)),
                plus(times(c, e), times(d, g)), plus(times(c, f), times(d, h)))

    def cases() -> Iterable[tuple[bool, object]]:
        for b in SOME:
            m = matrix(b)
            yield plus(times(m[0], m[3]), minus(times(m[1], m[2]))) == norm(b), b
            yield matrix(dagger(b)) == (bar(m[0]), bar(m[2]), bar(m[1]), bar(m[3])), b
        for b, c in product(SOME[::7], SOME[::11]):
            yield matrix(mul(b, c)) == product_of(matrix(b), matrix(c)), (b, c)
    return holds("matrices", cases())


def position() -> str | None:
    """A position is its own dagger, has the invariant as its norm and these entries as its matrix."""
    def cases() -> Iterable[tuple[bool, object]]:
        for t, x, y, z in product([F(-2), F(0), F(1, 3), F(1)], repeat=4):
            v = (t, x, y, z)
            b = point(v)
            yield four_vector(b) and norm(b) == num(t * t - x * x - y * y - z * z), v
            yield matrix(b) == (num(t + z), num(x, -y), num(x, y), num(t - z)), v
    return holds("position", cases())


def position_iff() -> str | None:
    """Its own dagger exactly when it is t + h (x i + y j + z k) with real t, x, y, z."""
    def real_position(b: Biq) -> bool:
        return all(c[1] == 0 for c in b[0].values()) and all(c[0] == 0 for p in b[1:] for c in p.values())
    return same("position_iff", ((four_vector(b), real_position(b), b) for b in SOME))


def exponentials() -> str | None:
    """cosh + sinh S solves F' = S F with F(0) = 1 when S^2 = 1; cos + sin N does when N^2 = -1. In both E = e^(eta/2), e^(h theta/2)."""
    def cases() -> Iterable[tuple[bool, object]]:
        for n in AXES:
            s = direction(n)
            yield mul(s, s) == ONE, n
            yield ddt(boost(s, 2), F(1)) == mul(s, boost(s, 2)) and value(boost(s, 2), F(1)) == ONE, n
            c = mul(scale(num(-1), H), s)                               # n1 i + n2 j + n3 k
            circle = add(scale(cosh(2), ONE), scale(times(num(0, -1), sinh(2)), c))
            yield mul(c, c) == scale(num(-1), ONE), n
            yield ddt(circle, F(1), 1) == mul(c, circle) and value(circle, F(1)) == ONE, n
    return holds("exponentials", cases())


def flow_laws() -> str | None:
    """U' = K U, U(0) = 1, norm 1, a four-velocity, and the acceleration has size |a|."""
    def cases() -> Iterable[tuple[bool, object]]:
        u = flow()
        yield value(u, F(1)) == ONE and norm(u) == num(1) and four_velocity(u), "U"
        yield matrix(u) == (num(1, 0, -2), {}, {}, num(1, 0, 2)), "matrix"
        yield mul(half_flow(), half_flow()) == u, "halves"
        for a in RATES:
            yield ddt(u, a) == mul(generator(a), u), a
            yield norm(ddt(u, a)) == num(-a * a) == norm(generator(a)), a
    return holds("flow_laws", cases())


def path_laws() -> str | None:
    """For a other than 0: X' = U, X(0) = height h k, and X = X(0) + (h k / a)(1 - U)."""
    def cases() -> Iterable[tuple[bool, object]]:
        for a, height in product(RATES, [F(0), F(7, 2)]):
            x, start = path(height, a), scale(num(height), mul(H, QK))
            yield ddt(x, a) == flow() and value(x, F(1)) == start, (a, height)
            yield x == add(start, scale(num(1 / a), mul(H, QK, add(ONE, scale(num(-1), flow()))))), (a, height)
    return holds("path_laws", cases())


def height_and_time(height: Fraction, a: Fraction, e: Fraction) -> tuple[Fraction, Fraction]:
    x = value(path(height, a), e)
    return real(x[0]), real(times(num(0, -1), x[3]))


def newton() -> str | None:
    """Between the parabola and the parabola + a^3 t^4 / 8, for a > 0."""
    def cases() -> Iterable[tuple[bool, object]]:
        for a, e in product([a for a in RATES if a > 0], VALUES):
            t, z = height_and_time(F(9), a, e)
            low = 9 - a * t * t / 2
            yield low <= z <= low + a ** 3 * t ** 4 / 8 and (low < z) == (e != 1), (a, e)
    return holds("newton", cases())


def constant_generator() -> str | None:
    """U = L U0 L+ with L = e^(K tau / 2) is a four-velocity and solves 2 U' = K U + U K+, for every axis and start of norm 1."""
    def cases() -> Iterable[tuple[bool, object]]:
        for n, v, a in product(AXES, STARTS, RATES):
            k = scale(num(a), direction(n))
            left, u0 = boost(direction(n)), point(v)
            u = transport(left, u0)
            yield scale(num(2), ddt(left, a)) == mul(k, left) and value(u, F(1)) == u0, (n, v, a)
            yield scale(num(2), ddt(u, a)) == add(mul(k, u), mul(u, dagger(k))), (n, v, a)
            yield four_vector(u) and norm(u) == norm(u0) and four_velocity(u) == four_velocity(u0), (n, v, a)
    return holds("constant_generator", cases())


def varying(n: tuple[Fraction, Fraction, Fraction], m: tuple[Fraction, Fraction, Fraction], a: Fraction) -> tuple[Biq, Biq]:
    """L = (boost along n)(boost along m at twice the rate) and its generator K = 2 L' L^-1; the inverse is the reverse, norm 1."""
    left = mul(boost(direction(n)), boost(direction(m), 2))
    return left, scale(num(2), mul(ddt(left, a), reverse(left)))


def varying_generator() -> str | None:
    """The same law for a generator that varies and does not commute with its own values at other times."""
    def cases() -> Iterable[tuple[bool, object]]:
        for n, m, v, a in product(AXES[:3], AXES[:3], STARTS, RATES[:2]):
            if n != m:
                left, k = varying(n, m, a)
                u = transport(left, point(v))
                early, late = value(k, F(1)), value(k, F(2))
                yield mul(early, late) != mul(late, early) and k[0] == {}, (n, m, a)
                yield scale(num(2), ddt(left, a)) == mul(k, left) and value(left, F(1)) == ONE and norm(left) == num(1), (n, m, a)
                yield scale(num(2), ddt(u, a)) == add(mul(k, u), mul(u, dagger(k))), (n, m, v, a)
                yield four_vector(u) and norm(u) == norm(point(v)) and four_velocity(u) == four_velocity(point(v)), (n, m, v, a)
    return holds("varying_generator", cases())


def three_conditions() -> str | None:
    """None of the three marks of a four-velocity follows from the other two."""
    def marks(b: Biq) -> tuple[bool, bool, bool]:
        return four_vector(b), real(b[0]) > 0, norm(b) == num(1)
    shear = biq(num(1), num(0, Fraction(1, 2)), num(Fraction(-1, 2)), {})                    # the matrix 1, 1; 0, 1
    return holds("three_conditions", [
        (marks(scale(num(-1), ONE)) == (True, False, True), "-1"), (marks(scale(num(2), ONE)) == (True, True, False), "2"),
        (matrix(shear) == (num(1), num(1), {}, num(1)) and marks(shear) == (False, True, True), "shear")])


def closure(b: Biq) -> Biq:
    return mul(b, dagger(b))


def closures() -> str | None:
    """c(J) = J J+: c(L J) = L c(J) L+, its own dagger, w > 0 unless J = 0, and its norm is the norm of J times the conjugate."""
    def cases() -> Iterable[tuple[bool, object]]:
        for b in SOME:
            c = closure(b)
            yield four_vector(c) and (real(c[0]) > 0) == any(b) and norm(c) == times(norm(b), bar(norm(b))), b
        for left, b in product(SOME[::7], SOME[::11]):
            yield closure(mul(left, b)) == transport(left, closure(b)), (left, b)
    return holds("closures", cases())


def closure_iff() -> str | None:
    """c(J) is a four-velocity exactly when the norm of J has absolute value 1."""
    return same("closure_iff", ((four_velocity(closure(b)), times(norm(b), bar(norm(b))) == num(1), b) for b in SOME))


def closure_hides_iff() -> str | None:
    """With A = L J0 of norm 1, J has the closure of A exactly when J = A V with V V+ = 1."""
    turns = [scale(num(F(3, 5), F(4, 5)), ONE), biq(num(F(3, 5)), {}, num(F(4, 5)), {}), biq(num(0, 1), num(1), {}, {}), QK]
    def cases() -> Iterable[tuple[bool, bool, object]]:
        for n, v in product(AXES, STARTS[:4]):
            a = mul(value(boost(direction(n)), F(2)), value(boost(direction(AXES[1])), F(3)))
            for b in [mul(a, t) for t in turns] + [mul(t, a) for t in turns] + [point(v)]:
                yield closure(b) == closure(a), closure(mul(reverse(a), b)) == ONE, (n, v)
    return same("closure_hides_iff", cases())


def half_of(*bs: Biq) -> Biq:
    return scale(num(F(1, 2)), add(*bs))


def closure_law() -> str | None:
    """For J' = K J / 2 + J N with N+ = -N: U' = (K U + U K+) / 2, the same with the boost part B and the rotation part R of K, and
    the norm changes at the rate Re tr K. Values and derivatives at one time are free, so this holds for functions of tau."""
    def cases() -> Iterable[tuple[bool, object]]:
        for k, j, m in product(SOME[3::29], SOME[5::23], SOME[1::61]):
            n = add(m, scale(num(-1), dagger(m)))
            u, dj = closure(j), add(half_of(mul(k, j)), mul(j, n))
            du = add(mul(dj, dagger(j)), mul(j, dagger(dj)))
            yield du == half_of(mul(k, u), mul(u, dagger(k))), (k, j, m)
            b, r = half_of(k, dagger(k)), half_of(k, scale(num(-1), dagger(k)))
            yield du == add(half_of(mul(b, u), mul(u, b)), half_of(mul(r, u), scale(num(-1), mul(u, r)))), (k, j, m)
            yield plus(*(times(num(2), times(p, q)) for p, q in zip(u, du))) == times(num(2 * real(k[0])), norm(u)), (k, j, m)
    return holds("closure_law", cases())


def legs() -> tuple[Biq, Biq, Biq]:
    """The matrices diag(2, 1/2), diag(3, 1/3) and 2, 1; 1, 1."""
    return value(half_flow(), F(1, 2)), value(half_flow(), F(1, 3)), biq(num(F(3, 2)), num(0, 1), {}, num(0, F(1, 2)))


def two_legs() -> str | None:
    """One example of two factors moved by different matrices of norm 1: the norm is 1, and the product is not its own dagger. It is
    not so for every such pair."""
    first, second, j = legs()
    b = mul(first, j, dagger(mul(second, j)))
    return holds("two_legs", [(matrix(first) == (num(2), {}, {}, num(F(1, 2))), "first leg"),
                              (matrix(second) == (num(3), {}, {}, num(F(1, 3))), "second leg"),
                              (matrix(j) == (num(2), num(1), num(1), num(1)) and norm(b) == num(1) and not four_vector(b), "product"),
                              (four_velocity(closure(mul(first, j))), "one leg twice")])


def one_sided_iff() -> str | None:
    """For K and U0 that are their own daggers: e^(K tau) U0 is its own dagger for all tau exactly when K and U0 commute."""
    return same("one_sided_iff", ((four_vector(mul(boost(s, 2), u)), mul(s, u) == mul(u, s), (n, v))
                                  for n, v in product(AXES, STARTS) for s, u in [(direction(n), point(v))]))


def one_sided_is_two_sided_iff() -> str | None:
    return same("one_sided_is_two_sided_iff", ((mul(boost(s, 2), u) == transport(boost(s), u), mul(s, u) == mul(u, s), (n, v))
                                               for n, v in product(AXES, STARTS) for s, u in [(direction(n), point(v))]))


def one_sided_at_one_time() -> str | None:
    """For a other than 0, at one time other than 0 it is enough to ask for a start along the axis."""
    return same("one_sided_at_one_time", ((four_vector(value(mul(flow(), point(v)), e)), v[1] == 0 and v[2] == 0, (v, e))
                                          for v, e in product(STARTS, VALUES) if e != 1))


def one_sided_launch() -> str | None:
    """The real quaternion part of the one-sided form is p sinh(a tau) j; its norm is 1 all the same."""
    def cases() -> Iterable[tuple[bool, object]]:
        for p, g in SPEEDS:
            left = mul(flow(), launch(p, g))
            c, s = cosh(2), sinh(2)
            good = pos(times(num(g), c), times(num(p), c), {}, times(num(-g), s))
            yield left == add(good, scale(times(num(p), s), QJ)) and norm(left) == num(1), p
            yield four_vector(left) == (p == 0), p
    return holds("one_sided_launch", cases())


def sideways_size(p: Fraction, g: Fraction, a: Fraction) -> Poly:
    return minus(norm(ddt(transport(half_flow(), launch(p, g)), a)))


def sideways() -> str | None:
    """The four-velocity of the sideways launch in closed form, and the square of its acceleration, a^2 (1 + p^2)."""
    def cases() -> Iterable[tuple[bool, object]]:
        for (p, g), a in product(SPEEDS, RATES):
            u = transport(half_flow(), launch(p, g))
            yield four_velocity(u) and matrix(u) == (num(g, 0, -2), num(p), num(p), num(g, 0, 2)), p
            yield sideways_size(p, g, a) == num(a * a * (1 + p * p)), (p, a)
    return holds("sideways", cases())


def two(e: Fraction, f: Fraction) -> Biq:
    """A boost along x times a boost along z, with e^(xi/2) = e and e^(zeta/2) = f."""
    return mul(value(boost(mul(H, QI)), e), value(boost(mul(H, QK)), f))


def two_boosts_iff() -> str | None:
    return same("two_boosts_iff", ((four_vector(two(e, f)), e == 1 or f == 1, (e, f)) for e, f in product(VALUES, VALUES)))


def two_boosts_polar() -> str | None:
    """Boost times rotation. With r = cosh cosh + sinh sinh j, not divided by its size, L r^-1 is a four-vector of positive w, and
    sinh sinh = (tanh tanh)(cosh cosh) gives the tangent of half the angle."""
    def cases() -> Iterable[tuple[bool, object]]:
        for e, f in product(VALUES, VALUES):
            left = two(e, f)
            r = biq(left[0], {}, left[2], {})
            size = real(norm(r))
            b = scale(num(1 / size), mul(left, reverse(r)))
            yield four_vector(b) and norm(b) == num(1 / size) and real(b[0]) > 0 and mul(b, r) == left, (e, f)
            tanh = [(q * q - 1) / (q * q + 1) for q in (e, f)]
            yield r[2] == times(num(tanh[0] * tanh[1]), r[0]), (e, f)
    return holds("two_boosts_polar", cases())


# the statements that are false

def one_sided_fits_every_start() -> str | None:
    for v in STARTS:
        if four_velocity(point(v)) and not four_velocity(mul(flow(), point(v))):
            return f"no_four_velocity: from {v} the one-sided form is not its own dagger"
    return None


def norm_one_is_enough() -> str | None:
    for p, g in SPEEDS:
        b = mul(flow(), launch(p, g))
        if norm(b) == num(1) and not four_vector(b):
            return f"not_its_own_dagger: norm 1 at p = {p}, and a real quaternion part"
    return None


def sideways_size_is_a() -> str | None:
    for (p, g), a in product(SPEEDS, RATES):
        if sideways_size(p, g, a) != num(a * a):
            return f"acceleration_is_larger: its square is {sideways_size(p, g, a)} for a = {a}, p = {p}"
    return None


def boosts_form_a_group() -> str | None:
    for e, f in product(VALUES, VALUES):
        if not four_vector(two(e, f)):
            return f"rotation_left_over: the product is no boost for {e}, {f}"
    return None


def any_generator_keeps_the_norm() -> str | None:
    """K = a has the trace 2 a; L = e^(a tau / 2)."""
    left = scale(num(1, 0, 1), ONE)
    u = transport(left, ONE)
    if scale(num(2), ddt(left, F(1))) == left and four_vector(u) and norm(u) != num(1):
        return "norm_changes: a generator with a trace changes the norm"
    return None


def every_closure_is_a_four_velocity() -> str | None:
    for b in SOME:
        if any(b) and not four_velocity(closure(b)):
            return f"norm_not_one: the closure of {b} has the norm {norm(closure(b))}"
    return None


def legs_may_differ() -> str | None:
    first, second, j = legs()
    return None if four_vector(mul(first, j, dagger(mul(second, j)))) else "legs_differ: the product is not its own dagger"


def parabola_is_exact() -> str | None:
    for a, e in product(RATES, VALUES):
        t, z = height_and_time(F(9), a, e)
        if z != 9 - a * t * t / 2:
            return f"off_the_parabola: height {z} at t = {t}"
    return None


STATEMENTS: dict[str, Callable[[], str | None]] = {f.__name__: f for f in (
    hamilton, matrices, position, position_iff, exponentials, flow_laws, path_laws, newton, constant_generator, varying_generator,
    three_conditions, closures, closure_iff, closure_hides_iff, closure_law, two_legs, one_sided_iff, one_sided_is_two_sided_iff,
    one_sided_at_one_time, one_sided_launch, sideways, two_boosts_iff, two_boosts_polar,
    one_sided_fits_every_start, norm_one_is_enough, sideways_size_is_a, boosts_form_a_group, any_generator_keeps_the_norm,
    every_closure_is_a_four_velocity, legs_may_differ, parabola_is_exact)}

CLAIMS = ["hamilton", "matrices", "position", "position_iff", "exponentials", "flow_laws", "path_laws", "newton", "constant_generator",
          "varying_generator", "three_conditions", "closures", "closure_iff", "closure_hides_iff", "closure_law", "two_legs",
          "one_sided_iff", "one_sided_is_two_sided_iff", "one_sided_at_one_time", "one_sided_launch", "sideways",
          "two_boosts_iff", "two_boosts_polar"]


def recheck(claim: str) -> str | None:
    """None when the statement holds in every case, else its named reason."""
    return STATEMENTS[claim]() if claim in STATEMENTS else f"unknown_claim: {claim}"


# The false claims: (name, what is wrong, named reason, the claim). The first three fields are read by tools/audit/feature_audit.py,
# which does not run this file, so the list is a literal.
PLANTED: list[tuple[str, str, str, str]] = [
    ("one_factor", "one_factor_on_the_left_used_for_every_start", "no_four_velocity", "one_sided_fits_every_start"),
    ("norm_alone", "norm_one_called_a_four_velocity", "not_its_own_dagger", "norm_one_is_enough"),
    ("sideways_a", "acceleration_of_a_sideways_launch_called_a", "acceleration_is_larger", "sideways_size_is_a"),
    ("boost_group", "product_of_two_boosts_called_a_boost", "rotation_left_over", "boosts_form_a_group"),
    ("trace_forgotten", "generator_with_a_trace_allowed", "norm_changes", "any_generator_keeps_the_norm"),
    ("closure_unit", "every_closure_called_a_four_velocity", "norm_not_one", "every_closure_is_a_four_velocity"),
    ("two_transports", "legs_moved_by_different_matrices_called_a_closure", "legs_differ", "legs_may_differ"),
    ("parabola", "parabola_called_the_exact_path", "off_the_parabola", "parabola_is_exact")]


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
