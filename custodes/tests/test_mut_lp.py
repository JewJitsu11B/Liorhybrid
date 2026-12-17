"""Mutation-killing tests for custodes_cert/lp.py, the untrusted exact simplex behind the F1 certificates.

The producer is not trusted (the Lean kernel checks what it emits), but a producer that silently returns a
wrong certificate makes F1 refuse correct claims, so its behaviour is pinned: exact results on the corpus
programs, the defining conditions of every result kind on 300 seeded random programs, and agreement of the
optimal value with an independent brute-force vertex enumeration written here."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import lp  # noqa: E402

Vec = list[F]
GOLDEN = "0104ebe89cfaf90829c96818fb237843c5c49b7d159836209d0afbfdd4b87cc6"


def q(*v: object) -> Vec:
    return [F(str(x)) for x in v]


def dot(u: Sequence[F], w: Sequence[F]) -> F:
    return sum((a * b for a, b in zip(u, w, strict=True)), F(0))


def mv(A: Sequence[Sequence[F]], x: Sequence[F]) -> Vec:
    return [dot(r, x) for r in A]


def vm(y: Sequence[F], A: Sequence[Sequence[F]]) -> Vec:
    return [dot(y, [r[j] for r in A]) for j in range(len(A[0]))]


def feasible(A: Sequence[Sequence[F]], b: Sequence[F], x: Sequence[F]) -> bool:
    return len(x) == len(A[0]) and all(v >= 0 for v in x) and all(a <= c for a, c in zip(mv(A, x), b, strict=True))


def brute_max(A: list[Vec], b: Vec, c: Vec) -> F | None:
    """Best objective over the vertices of {x >= 0 : A x <= b}, or None when there is no vertex."""
    m, n = len(A), len(c)
    rows = A + [[F(-1) if i == j else F(0) for j in range(n)] for i in range(n)]
    rhs = b + [F(0)] * n
    best: F | None = None
    for S in itertools.combinations(range(m + n), n):
        M = [rows[i][:] + [rhs[i]] for i in S]
        for col in range(n):
            p = next((r for r in range(col, n) if M[r][col] != 0), None)
            if p is None:
                break
            M[col], M[p] = M[p], M[col]
            M[col] = [v / M[col][col] for v in M[col]]
            for r in range(n):
                if r != col and M[r][col] != 0:
                    f = M[r][col]
                    M[r] = [a - f * bb for a, bb in zip(M[r], M[col], strict=True)]
        else:
            x = [M[i][n] for i in range(n)]
            if feasible(A, b, x):
                best = dot(c, x) if best is None else max(best, dot(c, x))
    return best


def assert_valid(A: list[Vec], b: Vec, c: Vec, res: lp.Result) -> None:
    if res[0] == "optimal":
        _, x, y, v = res
        assert feasible(A, b, x)
        assert len(y) == len(A) and all(t >= 0 for t in y)
        assert all(a >= cc for a, cc in zip(vm(y, A), c, strict=True))
        assert dot(c, x) == v == dot(b, y)
        assert brute_max(A, b, c) == v
    elif res[0] == "infeasible":
        _, y = res
        assert len(y) == len(A) and all(t >= 0 for t in y)
        assert all(t >= 0 for t in vm(y, A)) and dot(b, y) < 0
        assert brute_max(A, b, c) is None
    else:
        _, x, r = res
        assert feasible(A, b, x)
        assert len(r) == len(c) and all(t >= 0 for t in r)
        assert all(t <= 0 for t in mv(A, r)) and dot(c, r) > 0


def test_textbook_exact() -> None:
    assert lp.solve([q(1, 2), q(3, 1)], q(4, 6), q(1, 1)) == \
        ("optimal", q("8/5", "6/5"), q("2/5", "1/5"), F(14, 5))


def test_klee_minty_and_beale() -> None:
    km = lp.solve([q(1, 0, 0), q(20, 1, 0), q(200, 20, 1)], q(1, 100, 10000), q(100, 10, 1))
    assert km[0] == "optimal" and km[3] == 10000 and km[1] == q(0, 0, 10000)
    A = [q("1/4", -60, "-1/25", 9), q("1/2", -90, "-1/50", 3), q(0, 0, 1, 0)]
    b, c = q(0, 0, 1), q("3/4", -150, "1/50", -6)
    be = lp.solve(A, b, c)          # degenerate: cycles without an anti-cycling rule
    assert be[0] == "optimal" and be[3] == F(1, 20)
    assert_valid(A, b, c, be)


def test_infeasible_and_unbounded_exact() -> None:
    A, b = [q(1, -1), q(-1, 1)], q(-2, 1)
    res = lp.solve(A, b, q(0, 0))
    assert res == ("infeasible", q("1/2", "1/2"))
    assert_valid(A, b, q(0, 0), res)
    A2, b2, c2 = [q(1, -1), q(1, -2)], q(1, 0), q(1, 1)
    res = lp.solve(A2, b2, c2)
    assert res[0] == "unbounded"
    assert_valid(A2, b2, c2, res)


def test_zero_rhs_and_zero_objective() -> None:
    assert lp.solve([q(1)], q(0), q(1)) == ("optimal", q(0), q(1), F(0))
    res = lp.solve([q(1, -1)], q(2), q(0, 0))
    assert res[0] == "optimal" and res[3] == 0


EMPTY_ROW: list[Vec] = [[]]
BAD_SHAPES: list[tuple[list[Vec], Vec, Vec]] = [([], [], [F(1)]), (EMPTY_ROW, q(1), []), ([q(1)], q(1), []),
                                               ([q(1, 2), q(1)], q(1, 1), q(1, 1)), ([q(1)], q(1, 2), q(1))]


@pytest.mark.parametrize("args", BAD_SHAPES)
def test_bad_shapes_refused(args: tuple[list[Vec], Vec, Vec]) -> None:
    with pytest.raises(ValueError, match=r"^A must be m x n with m, n >= 1, b of length m, c of length n$"):
        lp.solve(*args)


def test_seeded_programs() -> None:
    rng = random.Random(20261215)
    seen = {"optimal": 0, "infeasible": 0, "unbounded": 0}
    for _ in range(300):
        m, n = rng.randint(1, 3), rng.randint(1, 3)
        A = [[F(rng.randint(-4, 4), rng.choice([1, 1, 2, 3])) for _ in range(n)] for _ in range(m)]
        b = [F(rng.randint(-3, 6)) for _ in range(m)]
        c = [F(rng.randint(-3, 4)) for _ in range(n)]
        res = lp.solve(A, b, c)
        seen[res[0]] += 1
        assert_valid(A, b, c, res)
    assert min(seen.values()) >= 30, seen      # every kind exercised


def test_seeded_output_is_pinned() -> None:
    """The exact certificates for 200 seeded programs: the producer is deterministic, and a change of pivot
    path (a different vertex, Farkas vector or ray, each still valid) is a change of output."""
    rng = random.Random(7)
    out: list[object] = []
    for _ in range(200):
        m, n = rng.randint(1, 3), rng.randint(1, 3)
        A = [[F(rng.randint(-4, 4), rng.choice([1, 2])) for _ in range(n)] for _ in range(m)]
        b = [F(rng.randint(-3, 6)) for _ in range(m)]
        c = [F(rng.randint(-3, 4)) for _ in range(n)]
        res = lp.solve(A, b, c)
        out.append([res[0]] + [[str(v) for v in part] if isinstance(part, list) else str(part) for part in res[1:]])
    assert hashlib.sha256(json.dumps(out).encode()).hexdigest() == GOLDEN
