"""Mutation-killing tests for custodes_cert/gen.py.

G5's generated certificates are reproduced from fixed seeds, so the exact output of the generator for a
seed is observable behaviour: GOLDEN pins sha256 over 40 seeds x every kind x n in MIN_N[kind]..4 plus a
vector per seed. The remaining tests pin each kind's defining property, the refusals, and the local
determinant of their output (an independent Leibniz expansion)."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import gen  # noqa: E402

GOLDEN = "48ac2e4e7af312470322ab4192ae67de66445f2699d172b76c0fdab0665c9744"


def test_seeded_output_is_pinned() -> None:
    out: list[object] = []
    for seed in range(40):
        rng = random.Random(seed)
        for kind in gen.KINDS:
            for n in range(gen.MIN_N[kind], 5):
                out.append((kind, n, [[str(x) for x in r] for r in gen.rand_matrix(rng, n, kind)]))
        out.append(("vec", [str(x) for x in gen.rand_vector(rng, 3)]))
    assert hashlib.sha256(json.dumps(out).encode()).hexdigest() == GOLDEN


def test_tables() -> None:
    assert gen.KINDS == ("nonsingular", "nonsingular_pivot", "singular")
    assert gen.MIN_N == {"nonsingular": 1, "nonsingular_pivot": 2, "singular": 1}


def det(a: list[list[F]]) -> F:
    """Leibniz formula: an independent determinant (gen's own elimination is private)."""
    n, total = len(a), F(0)
    for p in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        term = F(-1 if inv % 2 else 1)
        for i in range(n):
            term *= a[i][p[i]]
        total += term
    return total


def test_kinds_have_their_property() -> None:
    rng = random.Random(7)
    for _ in range(30):
        for n in range(1, 5):
            a = gen.rand_matrix(rng, n, "nonsingular")
            assert len(a) == n and all(len(r) == n for r in a) and det(a) != 0
            s = gen.rand_matrix(rng, n, "singular")
            assert len(s) == n and all(len(r) == n for r in s) and det(s) == 0
        for n in range(2, 5):
            p = gen.rand_matrix(rng, n, "nonsingular_pivot")
            assert p[0][0] == 0 and det(p) != 0 and len(p) == n
    assert gen.rand_matrix(rng, 1, "singular") == [[F(0)]]


def test_entries_in_range() -> None:
    rng = random.Random(3)
    entries = [x for _ in range(50) for r in gen.rand_matrix(rng, 4, "nonsingular") for x in r]
    assert all(-9 <= e <= 9 and e.denominator in (1, 2, 3, 4) for e in entries)
    assert 0.25 < sum(1 for e in entries if e == 0) / len(entries) < 0.55
    v = gen.rand_vector(random.Random(1), 5)
    assert len(v) == 5 and all(-9 <= x <= 9 and x.denominator <= 4 for x in v)


def test_refusals() -> None:
    rng = random.Random(0)
    with pytest.raises(ValueError, match="^bogus$"):
        gen.rand_matrix(rng, 2, "bogus")
    with pytest.raises(ValueError, match=r"^no 1x1 matrix of kind nonsingular_pivot: needs n >= 2$"):
        gen.rand_matrix(rng, 1, "nonsingular_pivot")
    with pytest.raises(ValueError, match=r"^no 0x0 matrix of kind singular: needs n >= 1$"):
        gen.rand_matrix(rng, 0, "singular")


class EdgeRng:
    """random() exactly at the zero-entry threshold 0.4, randint at its upper bound, randrange 0."""

    def random(self, /) -> float:
        return 0.4

    def randint(self, a: int, b: int, /) -> int:
        return b

    def randrange(self, stop: int, /) -> int:
        return 0


def test_zero_threshold_is_strict() -> None:
    # random() == 0.4 is not below 0.4, so the entry is randint(-9, 9) / randint(1, 4) = 9/4, never 0
    assert gen.rand_matrix(EdgeRng(), 2, "singular") == [[F(9, 4), F(9, 4)], [F(9, 4), F(9, 4)]]
