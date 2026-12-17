"""Mutation-killing tests for custodes_cert/reduce.py.

reduce.py is an untrusted producer, but its exact output (which cells survive, their representatives) feeds
the certificates G5 regenerates, so it is pinned here on three small complexes whose (co)homology is known:
the circle (Z, Z), the 2-sphere (Z, 0, Z) and the 6-vertex RP2 (cohomology Z, 0, Z/2; the residual
differential 2 is the torsion)."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import reduce as R  # noqa: E402

CIRCLE = [[0, 1], [1, 2], [0, 2]]
S2 = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
RP2 = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1], [1, 2, 4], [2, 3, 5], [3, 4, 1], [4, 5, 2], [5, 1, 3]]


def test_faces() -> None:
    assert R.faces(CIRCLE) == [[(0,), (1,), (2,)], [(0, 1), (0, 2), (1, 2)]]
    assert R.faces([[2, 0, 1]]) == [[(0,), (1,), (2,)], [(0, 1), (0, 2), (1, 2)], [(0, 1, 2)]]
    assert [len(x) for x in R.faces(RP2)] == [6, 15, 10]


def test_coboundary_and_transpose() -> None:
    cob = R.coboundary(R.faces(CIRCLE))
    assert cob == {(0, (0,)): {(1, (0, 1)): -1, (1, (0, 2)): -1},
                   (0, (1,)): {(1, (0, 1)): 1, (1, (1, 2)): -1},
                   (0, (2,)): {(1, (0, 2)): 1, (1, (1, 2)): 1},
                   (1, (0, 1)): {}, (1, (0, 2)): {}, (1, (1, 2)): {}}
    assert R.transpose(cob) == {(0, (0,)): {}, (0, (1,)): {}, (0, (2,)): {},
                                (1, (0, 1)): {(0, (0,)): -1, (0, (1,)): 1},
                                (1, (0, 2)): {(0, (0,)): -1, (0, (2,)): 1},
                                (1, (1, 2)): {(0, (1,)): -1, (0, (2,)): 1}}
    tri = R.coboundary(R.faces([[0, 1, 2]]))
    assert tri[(1, (0, 1))] == {(2, (0, 1, 2)): 1}
    assert tri[(1, (0, 2))] == {(2, (0, 1, 2)): -1}
    assert tri[(1, (1, 2))] == {(2, (0, 1, 2)): 1}


def test_reduce_circle() -> None:
    alive, d, rep = R.reduce_complex(R.coboundary(R.faces(CIRCLE)))
    assert alive == {(0, (2,)), (1, (0, 2))}
    assert d == {(0, (2,)): {}, (1, (0, 2)): {}}
    assert rep == {(0, (0,)): {(0, (0,)): 1}, (0, (1,)): {(0, (1,)): 1, (0, (0,)): 1},
                   (0, (2,)): {(0, (2,)): 1, (0, (1,)): 1, (0, (0,)): 1},
                   (1, (0, 1)): {(1, (0, 1)): 1}, (1, (0, 2)): {(1, (0, 2)): 1}, (1, (1, 2)): {(1, (1, 2)): 1}}


def test_reduce_sphere() -> None:
    alive, d, rep = R.reduce_complex(R.coboundary(R.faces(S2)))
    assert alive == {(0, (3,)), (2, (0, 1, 3))}
    assert d == {(2, (0, 1, 3)): {}, (0, (3,)): {}}
    assert rep[(0, (3,))] == {(0, (3,)): 1, (0, (0,)): 1, (0, (1,)): 1, (0, (2,)): 1}
    assert rep[(2, (0, 1, 3))] == {(2, (0, 1, 3)): 1}


def test_reduce_rp2_cohomology_and_homology() -> None:
    cob = R.coboundary(R.faces(RP2))
    alive, d, rep = R.reduce_complex(cob)
    assert alive == {(0, (5,)), (1, (3, 5)), (2, (0, 1, 5))}
    assert d == {(2, (0, 1, 5)): {}, (1, (3, 5)): {(2, (0, 1, 5)): 2}, (0, (5,)): {}}
    assert rep[(0, (5,))] == {(0, (v,)): 1 for v in range(6)}
    assert rep[(1, (3, 5))] == {(1, (3, 5)): 1, (1, (1, 4)): -1, (1, (1, 2)): -1, (1, (0, 1)): 2,
                                (1, (1, 3)): -1, (1, (2, 3)): -1, (1, (0, 2)): 1}
    assert rep[(2, (0, 1, 5))] == {(2, (0, 1, 5)): 1}
    assert len(rep) == 31
    alive, d, _ = R.reduce_complex(R.transpose(cob))
    assert alive == {(0, (1,)), (1, (2, 4)), (2, (2, 4, 5))}
    assert d == {(2, (2, 4, 5)): {(1, (2, 4)): 2}, (1, (2, 4)): {}, (0, (1,)): {}}


def test_reduce_does_not_touch_input() -> None:
    cob = R.coboundary(R.faces(CIRCLE))
    before = {c: dict(r) for c, r in cob.items()}
    R.reduce_complex(cob)
    assert cob == before


def test_cup_on() -> None:
    assert R.cup_on({(0, 1): 2, (1, 2): 3}, {(0, 1, 2): 5, (0, 1, 3): 7}, 1) == 30
    assert R.cup_on({(0,): 2, (1,): 3}, {(0,): 1, (1,): 1}, 0) == 13
    assert R.cup_on({(0, 1): 2}, {(0, 1, 2): 5}, 1) == 0
    # the front face missing (the back one present) also gives 0: the front's default is 0 as well
    assert R.cup_on({(1, 2): 3}, {(0, 1, 2): 5}, 1) == 0


def test_faces_keep_the_first_facets_dimension() -> None:
    # the dimension comes from facets[0]; a larger later facet contributes only faces up to that dimension
    assert R.faces([[0, 1], [0, 1, 2]]) == [[(0,), (1,), (2,)], [(0, 1), (0, 2), (1, 2)]]


GOLDEN_RANDOM = "c8216a3054c06cdfb7899a8fe7c3756accc5b03a72d836daf4a519f4b38e9da6"


def _random_diff(rng: random.Random) -> R.Diff:
    """Any sparse integer matrix is a valid input ("the differential, any direction"): explicit zeros,
    self-loops, 2-cycles and non-unit entries included, so every branch of the elimination is reached."""
    n = rng.randint(2, 7)
    cells: list[R.Cell] = [(rng.randint(0, 2), (i,)) for i in range(n)]
    return {c: {d: rng.choice([-2, -1, -1, 0, 1, 1, 2, 3]) for d in cells if rng.random() < 0.4} for c in cells}


def _rows(m: R.Diff) -> list[tuple[str, list[tuple[str, int]]]]:
    return sorted((json.dumps(c), sorted((json.dumps(x), v) for x, v in row.items())) for c, row in m.items())


def test_reduce_random_matrices_pinned() -> None:
    out: list[object] = []
    for s in range(400):
        alive, d, rep = R.reduce_complex(_random_diff(random.Random(s)))
        out.append([sorted(json.dumps(c) for c in alive), _rows(d), _rows(rep)])
    assert hashlib.sha256(json.dumps(out).encode()).hexdigest() == GOLDEN_RANDOM
