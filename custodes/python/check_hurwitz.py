"""Independent exact check of the Hurwitz tower claims (Octonion.lean, Hurwitz.lean).

Builds the Cayley–Dickson algebras R, C, H, O, S over the integers with a single recursive rule
(a, b)(c, d) = (ac - d*b, da + bc*), where * is conjugation. Components are flat lists, with the
index convention of the Lean files (second half = second Cayley–Dickson coordinate). Checks which
property fails at each doubling. Prints PASS/FAIL counts.
"""
import itertools
import random

npass = nfail = 0


def ok(cond: bool, msg: str) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL:", msg)


def conj(x: list[int]) -> list[int]:
    return [x[0]] + [-v for v in x[1:]]


def mul(x: list[int], y: list[int]) -> list[int]:
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    p = [s - t for s, t in zip(mul(a, c), mul(conj(d), b))]
    q = [s + t for s, t in zip(mul(d, a), mul(b, conj(c)))]
    return p + q


def norm(x: list[int]) -> int:
    return sum(v * v for v in x)


def e(n: int, k: int, s: int = 1) -> list[int]:
    v = [0] * n
    v[k] = s
    return v


def vadd(x: list[int], y: list[int]) -> list[int]:
    return [s + t for s, t in zip(x, y)]


def main() -> None:
    rng = random.Random(0)

    def rand(n: int) -> list[int]:
        return [rng.randint(-5, 5) for _ in range(n)]

    # commutativity: holds for R, C; fails at H (Hurwitz.quat_not_comm: i j != j i)
    for n in (1, 2):
        for _ in range(200):
            x, y = rand(n), rand(n)
            ok(mul(x, y) == mul(y, x), f"dim {n} commutative")
    ok(mul(e(4, 1), e(4, 2)) != mul(e(4, 2), e(4, 1)), "quat_not_comm")
    # associativity: holds through H, fails at O (Octonion.not_associative); 7 associative triples of distinct
    # imaginary units up to order (Octonion.card_associative_triples = 7, the Fano lines)
    for n in (1, 2, 4):
        for _ in range(200):
            x, y, z = rand(n), rand(n), rand(n)
            ok(mul(mul(x, y), z) == mul(x, mul(y, z)), f"dim {n} associative")
    assoc = [t for t in itertools.combinations(range(1, 8), 3)
             if mul(mul(e(8, t[0]), e(8, t[1])), e(8, t[2])) == mul(e(8, t[0]), mul(e(8, t[1]), e(8, t[2])))]
    ok(len(assoc) == 7, f"octonion associative unit triples = {len(assoc)}")
    ok(all(len(set(s) & set(t)) == 1 for s, t in itertools.combinations(assoc, 2)), "the 7 triples form a Fano plane")
    # alternativity and multiplicative norm: hold through O (alt_left, alt_right, flexible, N_mul)
    for n in (1, 2, 4, 8):
        for _ in range(300):
            x, y = rand(n), rand(n)
            ok(mul(mul(x, x), y) == mul(x, mul(x, y)), f"dim {n} left alternative")
            ok(mul(mul(y, x), x) == mul(y, mul(x, x)), f"dim {n} right alternative")
            ok(mul(mul(x, y), x) == mul(x, mul(y, x)), f"dim {n} flexible")
            ok(norm(mul(x, y)) == norm(x) * norm(y), f"dim {n} N multiplicative")
    # sedenions: the Lean witnesses
    zdx = vadd(e(16, 1), e(16, 10))
    zdy = vadd(e(16, 4), e(16, 15, -1))
    ok(mul(zdx, zdy) == [0] * 16 and any(zdx) and any(zdy), "sed_zero_divisor")
    ok(norm(mul(zdx, zdy)) != norm(zdx) * norm(zdy) and norm(zdx) == 2 == norm(zdy), "sed_norm_not_mul")
    ok(mul(mul(zdx, zdx), e(16, 4)) != mul(zdx, mul(zdx, e(16, 4))), "sed_not_alternative")
    # sedenions remain flexible and power-associative (known; checked as a sanity control)
    for _ in range(200):
        x, y = rand(16), rand(16)
        ok(mul(mul(x, y), x) == mul(x, mul(y, x)), "sedenion flexible")
        ok(mul(mul(x, x), x) == mul(x, mul(x, x)), "sedenion power-associative (cube)")

    print(f"PASS={npass} FAIL={nfail}")
    raise SystemExit(1 if nfail else 0)


if __name__ == "__main__":
    main()
