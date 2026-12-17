"""Reference implementation of the objects in covariant_memory_closure.tex.

Every function is type-enforced at runtime by beartype; array arguments carry jaxtyping shapes.
Exact (sympy / Fraction) versions are used wherever the paper states an exact identity.
"""
from __future__ import annotations

import cmath
import math
from fractions import Fraction

import numpy as np
from beartype import beartype
from jaxtyping import Complex, Float, jaxtyped

C2 = Complex[np.ndarray, "2 2"]
C4 = Complex[np.ndarray, "4 4"]
CV = Complex[np.ndarray, "2"]

SIGMA: tuple[C2, C2, C2] = (
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
)
I2: C2 = np.eye(2, dtype=complex)


# ---------------------------------------------------------------- Section 2: matrix state geometry
@jaxtyped(typechecker=beartype)
def q_of_amplitude(J: C2) -> C2:
    """Q = J J^dagger (Definition 2.1)."""
    res: np.ndarray = J @ J.conj().T
    return res


@jaxtyped(typechecker=beartype)
def pauli_coordinates(Q: C2) -> Float[np.ndarray, "4"]:
    """(q^0, q^1, q^2, q^3) with Q = q^0 I + q^i sigma_i; real for Hermitian Q."""
    q0 = np.trace(Q) / 2
    qs = [np.trace(Q @ s) / 2 for s in SIGMA]
    return np.real(np.array([q0, *qs]))


@jaxtyped(typechecker=beartype)
def minkowski_det(q: Float[np.ndarray, "4"]) -> float:
    """(q^0)^2 - sum_i (q^i)^2, the right-hand side of equation (1)."""
    return float(q[0] ** 2 - q[1] ** 2 - q[2] ** 2 - q[3] ** 2)


@jaxtyped(typechecker=beartype)
def unit_det_element(a: complex, b: complex) -> C2:
    """Unit-determinant element [[a, -conj b], [b, conj a]] / sqrt(|a|^2 + |b|^2) of SL(2, C)."""
    n = math.sqrt(abs(a) ** 2 + abs(b) ** 2)
    if n == 0.0:
        return I2.copy()
    a, b = a / n, b / n
    return np.array([[a, -b.conjugate()], [b, a.conjugate()]], dtype=complex)


@jaxtyped(typechecker=beartype)
def normalised_congruence(A: C2, rho: C2) -> C2:
    """rho -> A rho A^dagger / tr(A rho A^dagger), equation (2)."""
    out = A @ rho @ A.conj().T
    res: np.ndarray = out / np.trace(out)
    return res


# ---------------------------------------------------------------- Section 3: causal memory closure
@beartype
def memory_response_harmonic(J0: complex, omega: float, tau: float, t: float) -> complex:
    """Equation (4): M(t) = J0 e^{i omega t} / (1 + i omega tau)."""
    return J0 * cmath.exp(1j * omega * t) / (1 + 1j * omega * tau)


@beartype
def kernel(tau: float, s: float) -> float:
    """K(s) = tau^{-1} e^{-s/tau} for s >= 0, and 0 for s < 0."""
    return math.exp(-s / tau) / tau if s >= 0 else 0.0


# ---------------------------------------------------------------- Section 4: gauge transport
@jaxtyped(typechecker=beartype)
def expm2(X: C2) -> C2:
    """Matrix exponential of a 2 x 2 matrix (closed form via Cayley-Hamilton)."""
    t = np.trace(X) / 2
    Y = X - t * I2
    d = cmath.sqrt(-np.linalg.det(Y))
    c = cmath.cosh(d)
    s = cmath.sinh(d) / d if abs(d) > 1e-300 else 1.0
    res: np.ndarray = complex(cmath.exp(t)) * (c * I2 + s * Y)
    return res


@jaxtyped(typechecker=beartype)
def ordered_transport(segments: list[C2]) -> C2:
    """Path-ordered product prod_k exp(-X_k), later segments acting on the left (equation (5))."""
    U = I2.copy()
    for X in segments:
        U = expm2(-X) @ U
    return U


@jaxtyped(typechecker=beartype)
def unordered_transport(segments: list[C2]) -> C2:
    """exp(-sum_k X_k), the transport with path ordering removed."""
    S = np.zeros((2, 2), dtype=complex)
    for X in segments:
        S = S + X
    return expm2(-S)


@beartype
def winding_angle(cx: float, cy: float, r: float, steps: int) -> float:
    """Total change of the polar angle theta along the circle of radius r about (cx, cy)."""
    total = 0.0
    prev = math.atan2(cy, cx + r)
    for k in range(1, steps + 1):
        a = 2 * math.pi * k / steps
        cur = math.atan2(cy + r * math.sin(a), cx + r * math.cos(a))
        d = cur - prev
        d = (d + math.pi) % (2 * math.pi) - math.pi
        total += d
        prev = cur
    return total


@beartype
def holonomy(beta: float, cx: float, cy: float, r: float, steps: int = 4000) -> complex:
    """exp(-i beta * oint d theta) for A = i beta d theta along the given circle."""
    return complex(cmath.exp(-1j * beta * winding_angle(cx, cy, r, steps)))


# ---------------------------------------------------------------- Section 5: variational dynamics
@beartype
def linearized_mass(m2: int, lam: int, v: int) -> int:
    """Effective mass squared m^2 + lambda v^2 of the linearisation about v.

    post: _ == m2 + lam * v * v
    """
    return m2 + lam * v * v


@beartype
def potential(m2: Fraction, lam: Fraction, phi: Fraction) -> Fraction:
    """V(phi) = m^2 phi^2 / 2 + lambda phi^4 / 4."""
    return m2 * phi * phi / 2 + lam * phi**4 / 4


@beartype
def memory_variation(K: list[list[Fraction]], phi: list[Fraction], k: int) -> Fraction:
    """Discrete equation (10): the variation of the memory term at slot k, sum_{j<=k} K[k][j] phi[j]."""
    return sum((K[k][j] * phi[j] for j in range(k + 1)), Fraction(0))


# ---------------------------------------------------------------- Section 6: probability and spectrum
@jaxtyped(typechecker=beartype)
def bloch_state(r: Float[np.ndarray, "3"]) -> C2:
    """rho = (I + r . sigma) / 2."""
    res: np.ndarray = (I2 + r[0] * SIGMA[0] + r[1] * SIGMA[1] + r[2] * SIGMA[2]) / 2
    return res


@jaxtyped(typechecker=beartype)
def partial_transpose_second(rho: C4) -> C4:
    """(id tensor T)(rho) on C^2 tensor C^2."""
    R = rho.reshape(2, 2, 2, 2)
    return R.transpose(0, 3, 2, 1).reshape(4, 4)


H_EFF: C2 = np.array([[1, 1], [0, 1]], dtype=complex)


@jaxtyped(typechecker=beartype)
def evolve(t: float, psi: CV) -> CV:
    """e^{-itH} psi for H = H_EFF (closed form: e^{-it}(I - it N), N = H - I nilpotent)."""
    N = H_EFF - I2
    res: np.ndarray = complex(cmath.exp(-1j * t)) * ((I2 - 1j * t * N) @ psi)
    return res


# ---------------------------------------------------------------- Section 7: low-energy response
@beartype
def xi_from_reference(g_star: Fraction, four_pi_sq: Fraction) -> Fraction:
    """xi = g*^{-2} - 4 pi^2 (with 4 pi^2 supplied as an exact rational enclosure point)."""
    return 1 / (g_star * g_star) - four_pi_sq


@beartype
def coupling(xi: Fraction, four_pi_sq: Fraction) -> Fraction:
    """g^2 = 1 / (4 pi^2 + xi)."""
    return 1 / (four_pi_sq + xi)
