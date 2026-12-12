"""Property-based tests (Hypothesis) of reversion_core. Mutmut mutates reversion_core against these."""
# pyright: strict, reportUnknownMemberType=false, reportUntypedFunctionDecorator=false
from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from jaxtyping import install_import_hook

with install_import_hook("reversion_core", "beartype.beartype"):
    import reversion_core as rc  # every function now runs under beartype + jaxtyping

ints = st.integers(-5, 5)
vec3 = st.lists(ints, min_size=3, max_size=3).map(lambda xs: np.array(xs, dtype=np.float64))
SQ: dict[str, rc.Signs] = {"cl30": (1, 1, 1), "cl12": (1, -1, -1)}
REV = {"cl30": rc.rev30, "cl12": rc.rev12}


def quad(kind: str, v: np.ndarray) -> float:
    return float(sum(s * x * x for s, x in zip(SQ[kind], v)))


@given(st.integers(0, 64))
def test_rev_sign_period_and_values(k: int) -> None:
    assert rc.rev_sign(k) == rc.rev_sign(k + 4)
    assert rc.rev_sign(k) == (1 if k % 4 in (0, 1) else -1)


@pytest.mark.parametrize("kind", ["cl30", "cl12"])
@given(vs=st.lists(vec3, min_size=1, max_size=5))
def test_blade_mul_reverse(kind: str, vs: list[np.ndarray]) -> None:
    g = rc.generators(kind)
    b = rc.blade_product(g, np.stack(vs))
    expected = float(np.prod([quad(kind, v) for v in vs]))
    assert np.allclose(rc.closure(b, REV[kind]), expected * np.eye(2), atol=1e-9)


@pytest.mark.parametrize("kind", ["cl30", "cl12"])
def test_reversion_is_antimultiplicative_and_fixes_vectors(kind: str) -> None:
    g = rc.generators(kind)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    r = REV[kind]
    assert np.allclose(r(a @ b), r(b) @ r(a))
    assert all(np.allclose(r(x), x) for x in g)


def test_cl30_reversion_positive_and_cl12_not() -> None:
    rng = np.random.default_rng(1)
    xs = rng.normal(size=(200, 2, 2)) + 1j * rng.normal(size=(200, 2, 2))
    assert all(np.trace(x @ rc.rev30(x)).real > 0 for x in xs)
    assert any(np.trace(x @ rc.rev12(x)).real < 0 for x in xs)
    e2 = rc.generators("cl12")[1]
    assert np.allclose(rc.closure(e2, rc.rev12), -np.eye(2))


@given(st.floats(-6, 6))
def test_boost_unitary_and_closure_invariant(t: float) -> None:
    b = rc.boost(t)
    assert np.allclose(rc.closure(b, rc.rev12), np.eye(2))
    j = np.array([[1 + 2j, 3 - 1j], [-2j, 4 + 0j]])
    assert np.allclose(rc.closure(j @ b, rc.rev12), rc.closure(j, rc.rev12))


def test_boost_is_unbounded_and_not_a_dagger_unitary() -> None:
    assert abs(rc.boost(10.0)[0, 0]) > 1e4
    assert not np.allclose(rc.boost(1.0) @ rc.dag(rc.boost(1.0)), np.eye(2))


@pytest.mark.parametrize("squares", list(itertools.product((1, -1), repeat=3)))
def test_positivity_iff_all_squares_positive(squares: rc.Signs) -> None:
    assert rc.reversion_positive(squares) == all(s == 1 for s in squares)
    assert rc.signature_counts(squares)[0] + rc.signature_counts(squares)[1] == 8


def test_signature_counts_known() -> None:
    assert rc.signature_counts((1, 1, 1)) == (8, 0)
    assert rc.signature_counts((1, -1, -1)) == (4, 4)
    assert rc.signature_counts((1, 1, -1)) == (4, 4)


@settings(max_examples=60)
@given(st.lists(st.floats(0.05, 3.0), min_size=4, max_size=4))
def test_paper_decay_branch_is_scalar_closure(zs: list[float]) -> None:
    j = rc.carrier(np.array(zs, dtype=np.complex128), rc.units_paper())
    assert np.allclose(j @ rc.dag(j), sum(z * z for z in zs) * np.eye(2))


def test_cl12_units_decay_branch_can_be_pure() -> None:
    z = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    j = rc.carrier(z, rc.units_cl12())
    assert abs(np.linalg.det(j)) < 1e-12 and np.linalg.matrix_rank(j) == 1
    zp = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.complex128)
    jp = rc.carrier(zp, rc.units_paper())
    assert abs(np.linalg.det(jp)) > 1.0


def test_generators_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="cl99"):
        rc.generators("cl99")


def test_empty_blade_product_is_complex_identity() -> None:
    out = rc.blade_product(rc.generators("cl12"), np.zeros((0, 3)))
    assert out.dtype == np.complex128 and np.array_equal(out, np.eye(2))


@given(st.floats(-4, 4))
def test_boost_exact_form(t: float) -> None:
    sy = np.array([[0, -1j], [1j, 0]])
    # e3 e1 = (i s3) s1 = -s2, so B_t = cosh t - sinh t s2
    assert np.allclose(rc.boost(t), np.cosh(t) * np.eye(2) - np.sinh(t) * sy)


def test_paper_units_are_the_quaternions() -> None:
    e = rc.units_paper()
    sx, sy, sz = rc.generators("cl30")
    assert np.array_equal(e[0], np.eye(2))
    assert np.allclose(e[1], -1j * sx) and np.allclose(e[2], -1j * sy) and np.allclose(e[3], -1j * sz)
    for j, k, lcomp in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):
        assert np.allclose(e[j] @ e[k], e[lcomp])  # e_j e_k = eps_jkl e_l
        assert np.allclose(e[j] @ e[j], -np.eye(2))


def test_cl12_units_have_signature_1_minus_minus() -> None:
    e = rc.units_cl12()
    assert np.array_equal(e[0], np.eye(2)) and np.allclose(e[1], rc.generators("cl12")[0])
    assert np.allclose(e[1] @ e[1], np.eye(2))
    assert np.allclose(e[2] @ e[2], -np.eye(2)) and np.allclose(e[3] @ e[3], -np.eye(2))
    assert np.allclose(e[2], 1j * rc.generators("cl30")[1]) and np.allclose(e[3], 1j * rc.generators("cl30")[2])
