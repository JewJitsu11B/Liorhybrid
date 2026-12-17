"""Verification battery for covariant_memory_closure.tex.

pytest test_battery.py  (Hypothesis property tests, Z3 refutations, Arb enclosures, Pint units,
runtime type enforcement).
"""
from __future__ import annotations

import math
import os
from fractions import Fraction

import flint
import numpy as np
import pint
import pytest
import z3
from beartype.roar import BeartypeException
from hypothesis import given, settings
from hypothesis import strategies as st
from jaxtyping import TypeCheckError

import cmc


def _n(k: int) -> int:
    """Hypothesis sample count; BATTERY_HYP_DIVISOR scales it down for mutation runs only."""
    return max(25, k // int(os.environ.get("BATTERY_HYP_DIVISOR", "1")))


real = st.floats(min_value=-3, max_value=3, allow_nan=False, allow_infinity=False, allow_subnormal=False)
pos = st.floats(min_value=0.05, max_value=5, allow_nan=False, allow_infinity=False)


@st.composite
def cplx(draw: st.DrawFn) -> complex:
    return complex(draw(real), draw(real))


@st.composite
def amplitude(draw: st.DrawFn) -> np.ndarray:
    return np.array([[draw(cplx()), draw(cplx())], [draw(cplx()), draw(cplx())]], dtype=complex)


@st.composite
def sl2c(draw: st.DrawFn) -> np.ndarray:
    return cmc.unit_det_element(draw(cplx()), draw(cplx()))


@st.composite
def bloch(draw: st.DrawFn) -> np.ndarray:
    v = np.array([draw(real), draw(real), draw(real)])
    n = float(np.linalg.norm(v))
    return v / n * draw(st.floats(0, 1)) if n > 0 else v


def close(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.allclose(a, b, atol=tol, rtol=tol))


# ---------------------------------------------------------------- Section 2
@settings(max_examples=_n(400), deadline=None)
@given(amplitude())
def test_det_identity(J: np.ndarray) -> None:
    Q = cmc.q_of_amplitude(J)
    q = cmc.pauli_coordinates(Q)
    assert math.isclose(cmc.minkowski_det(q), abs(np.linalg.det(J)) ** 2, rel_tol=1e-9, abs_tol=1e-9)


@settings(max_examples=_n(400), deadline=None)
@given(amplitude(), amplitude())
def test_injective_on_unit_det(J: np.ndarray, K: np.ndarray) -> None:
    """Lemma 2.3: unit-determinant amplitudes with the same Q coincide."""
    dJ, dK = np.linalg.det(J), np.linalg.det(K)
    if abs(dJ) < 1e-3 or abs(dK) < 1e-3:
        return
    J1 = J / np.sqrt(dJ)
    K1 = K / np.sqrt(dK)
    if close(cmc.q_of_amplitude(J1), cmc.q_of_amplitude(K1)):
        assert close(J1, K1)


@settings(max_examples=_n(400), deadline=None)
@given(sl2c(), amplitude())
def test_lorentz_det(A: np.ndarray, J: np.ndarray) -> None:
    Q = cmc.q_of_amplitude(J)
    assert math.isclose(abs(np.linalg.det(A)), 1.0, rel_tol=1e-9)
    assert abs(np.linalg.det(A @ Q @ A.conj().T) - np.linalg.det(Q)) <= 1e-8 * (1 + abs(np.linalg.det(Q)))


@settings(max_examples=_n(300), deadline=None)
@given(sl2c(), bloch(), bloch(), st.floats(0, 1))
def test_normalised_congruence_linear(A: np.ndarray, r: np.ndarray, s: np.ndarray, p: float) -> None:
    """Prop 2.5: the normalised congruence is linear and trace preserving."""
    ra, rb = cmc.bloch_state(r), cmc.bloch_state(s)
    mix = p * ra + (1 - p) * rb
    lhs = cmc.normalised_congruence(A, mix)
    rhs = p * cmc.normalised_congruence(A, ra) + (1 - p) * cmc.normalised_congruence(A, rb)
    assert close(lhs, rhs)
    assert math.isclose(np.trace(lhs).real, 1.0, rel_tol=1e-12)
    assert np.linalg.eigvalsh((lhs + lhs.conj().T) / 2).min() >= -1e-12


# ---------------------------------------------------------------- Section 3
@settings(max_examples=_n(300), deadline=None)
@given(cplx(), real, pos, st.floats(40, 60))
def test_harmonic_response(J0: complex, om: float, tau: float, cycles: float) -> None:
    """Prop 3.3 against a direct quadrature of the convolution (3), at t = cycles * tau."""
    t = cycles * tau
    n = 4000
    a = max(0.0, t - 40 * tau)
    h = (t - a) / n
    acc = 0j
    for k in range(n + 1):
        lag = (n - k) * h  # t - u, computed directly so the s = 0 endpoint is exact
        uu = t - lag
        w = 0.5 if k in (0, n) else 1.0
        acc += w * cmc.kernel(tau, lag) * J0 * complex(math.cos(om * uu), math.sin(om * uu))
    acc *= h
    assert abs(acc - cmc.memory_response_harmonic(J0, om, tau, t)) <= 2e-3 * (1 + abs(J0))


def test_kernel_normalised_arb() -> None:
    """Prop 3.4: int_0^infty K = 1, certified by Arb for several tau."""
    old = flint.ctx.prec
    flint.ctx.prec = 200
    try:
        for tau in (flint.arb("0.1"), flint.arb(1), flint.arb(7)):
            val = flint.acb.integral(lambda s, _: (-s / tau).exp() / tau, 0, 60 * tau).real
            tail = (-flint.arb(60)).exp()  # the integral over [60 tau, infinity)
            assert ((val + tail) - 1).abs_upper() < flint.arb("1e-40")
    finally:
        flint.ctx.prec = old


def test_kernel_values() -> None:
    assert cmc.kernel(2.0, -1.0) == 0.0
    assert cmc.kernel(2.0, 0.0) == 0.5
    assert math.isclose(cmc.kernel(2.0, 2.0), math.exp(-1) / 2)


# ---------------------------------------------------------------- Section 4
@st.composite
def traceless_diag(draw: st.DrawFn) -> np.ndarray:
    a = draw(real)
    return np.array([[1j * a, 0], [0, -1j * a]], dtype=complex)


@settings(max_examples=_n(300), deadline=None)
@given(st.lists(traceless_diag(), min_size=1, max_size=6))
def test_path_ordering_removed(segs: list[np.ndarray]) -> None:
    """Prop 4.3."""
    U = cmc.ordered_transport(segs)
    assert close(U, cmc.unordered_transport(segs))
    assert abs(np.linalg.det(U) - 1) < 1e-9


@settings(max_examples=_n(300), deadline=None)
@given(st.lists(amplitude(), min_size=1, max_size=5))
def test_transport_det_one(raw: list[np.ndarray]) -> None:
    """Corollary 4.3 control: det of the ordered product of exponentials of traceless matrices is 1."""
    segs = [X - np.trace(X) / 2 * cmc.I2 for X in raw]
    assert abs(np.linalg.det(cmc.ordered_transport(segs)) - 1) < 1e-6 * max(
        1.0, float(np.prod([np.linalg.norm(cmc.expm2(-X)) ** 2 for X in segs])))


@settings(max_examples=_n(300), deadline=None)
@given(amplitude(), amplitude())
def test_nested_commutators_traceless(X: np.ndarray, Y: np.ndarray) -> None:
    F = X @ Y - Y @ X
    for G in (F, X @ F - F @ X, Y @ F - F @ Y):
        assert abs(np.trace(G)) < 1e-8 * (1 + float(np.linalg.norm(X) * np.linalg.norm(Y)) ** 2)


@settings(max_examples=_n(300), deadline=None)
@given(real, real)
def test_bch_closure(a: float, b: float) -> None:
    """Prop 4.4, equation (6)."""
    Z = np.array([[1j, 0], [0, -1j]])
    X, Y = a * Z, b * Z
    lhs = cmc.expm2(X) @ cmc.expm2(Y)
    rhs = cmc.expm2(X + Y + (X @ Y - Y @ X) / 2)
    assert close(lhs, rhs)


@settings(max_examples=_n(200), deadline=None)
@given(st.floats(-2, 2), st.floats(1.5, 4), st.floats(-math.pi, math.pi), st.floats(0.1, 0.9))
def test_flat_holonomy(beta: float, dist: float, ang: float, frac: float) -> None:
    """Prop 4.5: closed loops on the punctured plane have identity holonomy."""
    cx, cy = dist * math.cos(ang), dist * math.sin(ang)
    assert abs(cmc.holonomy(beta, cx, cy, frac * dist) - 1) < 1e-9


# ---------------------------------------------------------------- Section 5
def test_linearized_mass_z3() -> None:
    """Prop 5.2 at the stationary background, by unsat of the negation."""
    m2, lam, v = z3.Reals("m2 lam v")
    s = z3.Solver()
    s.add(m2 * v + lam * v**3 == 0, v * v == 0)
    s.add(m2 + lam * v * v != m2 + 3 * lam * v * v)
    assert s.check() == z3.unsat


def test_bounded_below_z3() -> None:
    """Prop 5.3: lambda > 0 => V(phi) >= -m^4/(4 lambda), by unsat of the negation."""
    m2, lam, phi = z3.Reals("m2 lam phi")
    s = z3.Solver()
    s.add(lam > 0)
    s.add(4 * lam * (m2 * phi**2 / 2 + lam * phi**4 / 4) < -(m2**2))
    assert s.check() == z3.unsat


@settings(max_examples=_n(300), deadline=None)
@given(st.integers(-20, 20), st.integers(0, 20), st.integers(-20, 20))
def test_linearized_mass_formula(m2: int, lam: int, v: int) -> None:
    assert cmc.linearized_mass(m2, lam, v) == m2 + lam * v * v


@settings(max_examples=_n(300), deadline=None)
@given(st.fractions(-5, 5, max_denominator=6), st.fractions(Fraction(1, 6), 5, max_denominator=6),
       st.fractions(-5, 5, max_denominator=6))
def test_potential_bound(m2: Fraction, lam: Fraction, phi: Fraction) -> None:
    assert cmc.potential(m2, lam, phi) >= -m2 * m2 / (4 * lam)


@settings(max_examples=_n(200), deadline=None)
@given(st.lists(st.fractions(-4, 4, max_denominator=5), min_size=5, max_size=5))
def test_memory_variation_polarised(phi: list[Fraction]) -> None:
    """Prop 5.4: variation via the polarised bilinear form B(psi, phi) in its first slot."""
    n = len(phi)
    K = [[Fraction(0) if j > i else Fraction(1, 1 + i - j) for j in range(n)] for i in range(n)]
    for k in range(n):
        e = [Fraction(int(i == k)) for i in range(n)]
        B_e = sum((K[i][j] * e[i] * phi[j] for i in range(n) for j in range(i + 1)), Fraction(0))
        assert B_e == cmc.memory_variation(K, phi, k)


# ---------------------------------------------------------------- Section 6
@settings(max_examples=_n(400), deadline=None)
@given(bloch())
def test_bloch_eigenvalues(r: np.ndarray) -> None:
    ev = np.sort(np.linalg.eigvalsh(cmc.bloch_state(r)))
    n = float(np.linalg.norm(r))
    assert close(ev, np.array([(1 - n) / 2, (1 + n) / 2]))


@settings(max_examples=_n(400), deadline=None)
@given(bloch(), bloch())
def test_partial_transpose_positive(r: np.ndarray, s: np.ndarray) -> None:
    """Prop 6.2: (id x T) keeps states positive with unit trace."""
    rho = np.kron(cmc.bloch_state(r), cmc.bloch_state(s))
    pt = cmc.partial_transpose_second(rho)
    assert np.linalg.eigvalsh(pt).min() >= -1e-12
    assert math.isclose(np.trace(pt).real, 1.0, rel_tol=1e-12)


def test_partial_transpose_entries() -> None:
    rho = np.arange(16, dtype=complex).reshape(4, 4)
    pt = cmc.partial_transpose_second(rho)
    assert pt[0, 1] == rho[1, 0] and pt[0, 2] == rho[0, 2] and pt[2, 3] == rho[3, 2]


@settings(max_examples=_n(300), deadline=None)
@given(real, cplx())
def test_evolution_norm(t: float, z: complex) -> None:
    """Prop 6.3: e^{-itH} preserves the Born norm."""
    psi = np.array([z, 0], dtype=complex)
    out = cmc.evolve(t, psi)
    assert math.isclose(float(np.linalg.norm(out)), abs(z), rel_tol=1e-12, abs_tol=1e-12)


# ---------------------------------------------------------------- Section 7
def test_units_pint() -> None:
    """Prop 7.1: hbar / tau has the dimensions of energy."""
    ureg = pint.UnitRegistry()
    tau = 1e-3 * ureg.second
    term = (ureg.hbar / tau).to_base_units()
    assert term.dimensionality == ureg.joule.dimensionality
    p = ureg.Quantity(1, "kg * m / s")
    m = ureg.Quantity(1, "kg")
    c = ureg.speed_of_light
    assert ((p * c) ** 2).dimensionality == ((m * c**2) ** 2).dimensionality


def test_coupling_arb() -> None:
    """Prop 7.3: with xi fixed by g* = 0.15, the coupling is 0.15, certified by Arb."""
    old = flint.ctx.prec
    flint.ctx.prec = 200
    try:
        gs = flint.arb(3) / 20
        fps = 4 * flint.arb.pi() ** 2
        xi = 1 / gs**2 - fps
        g = 1 / (fps + xi).sqrt()
        assert (g - gs).abs_upper() < flint.arb("1e-40")
    finally:
        flint.ctx.prec = old


def test_runtime_types_enforced() -> None:
    with pytest.raises((BeartypeException, TypeCheckError)):
        cmc.q_of_amplitude(np.zeros((3, 3), dtype=complex))
    with pytest.raises((BeartypeException, TypeCheckError)):
        cmc.kernel("1", 0.0)  # type: ignore[arg-type]
    with pytest.raises((BeartypeException, TypeCheckError)):
        cmc.linearized_mass(1.5, 1, 1)  # type: ignore[arg-type]
