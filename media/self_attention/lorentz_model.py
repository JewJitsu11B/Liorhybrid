"""Numbers for chapters 4 and 5: Hermitian 2x2 spacetime, boosts, signatures, SU(2) transport.

Every array is annotated with jaxtyping shapes and checked at runtime by beartype. The exact
statements behind these numbers are checked in checks/check_lorentz.py and checks/check_holonomy.py.
"""
from __future__ import annotations

import numpy as np
from beartype import beartype
from jaxtyping import Complex, Float, jaxtyped

from attention_model import D_MODEL, projections

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


@jaxtyped(typechecker=beartype)
def herm(t: float, x: float, y: float, z: float) -> Complex[np.ndarray, "2 2"]:
    """X = t 1 + x sx + y sy + z sz, so det X = t^2 - x^2 - y^2 - z^2 and tr X = 2t."""
    return t * I2 + x * SX + y * SY + z * SZ


@jaxtyped(typechecker=beartype)
def coords(m: Complex[np.ndarray, "2 2"]) -> Float[np.ndarray, "4"]:
    """(t, x, y, z) of a Hermitian matrix."""
    return np.array([np.trace(m).real / 2, np.trace(m @ SX).real / 2,
                     np.trace(m @ SY).real / 2, np.trace(m @ SZ).real / 2])


@jaxtyped(typechecker=beartype)
def boost_x(rapidity: float) -> Complex[np.ndarray, "2 2"]:
    """G = exp(rapidity sx / 2) in SL(2,C); X -> G X G^dagger boosts along x."""
    return np.cosh(rapidity / 2) * I2 + np.sinh(rapidity / 2) * SX


@jaxtyped(typechecker=beartype)
def congruence(g: Complex[np.ndarray, "2 2"], m: Complex[np.ndarray, "2 2"]) -> Complex[np.ndarray, "2 2"]:
    return g @ m @ g.conj().T


@jaxtyped(typechecker=beartype)
def bilinear_signs(seed: int, d: int = D_MODEL) -> Float[np.ndarray, "d"]:
    """Eigenvalues of the symmetric part of W_Q W_K^T (the form q.k = x^T W_Q W_K^T x'), sorted."""
    wq, wk, _ = projections(d, seed=seed)
    b = wq @ wk.T
    return np.sort(np.linalg.eigvalsh((b + b.T) / 2))[::-1]


def inertia(ev: np.ndarray, tol: float = 1e-9) -> tuple[int, int, int]:
    return int((ev > tol).sum()), int((ev < -tol).sum()), int((np.abs(ev) <= tol).sum())


@jaxtyped(typechecker=beartype)
def su2(axis: Float[np.ndarray, "3"], angle: float) -> Complex[np.ndarray, "2 2"]:
    """exp(-i angle n.sigma / 2): rotates Bloch vectors by `angle` about n."""
    n = axis / np.linalg.norm(axis)
    return np.cos(angle / 2) * I2 - 1j * np.sin(angle / 2) * (n[0] * SX + n[1] * SY + n[2] * SZ)


@jaxtyped(typechecker=beartype)
def bloch(u: Complex[np.ndarray, "2 2"], v: Float[np.ndarray, "3"]) -> Float[np.ndarray, "3"]:
    """Bloch vector of U (1 + v.sigma)/2 U^dagger: the carrier transported by U."""
    m = u @ (I2 + v[0] * SX + v[1] * SY + v[2] * SZ) @ u.conj().T
    return coords(m)[1:]


@jaxtyped(typechecker=beartype)
def loop_holonomy(side: float) -> Complex[np.ndarray, "2 2"]:
    """Square loop of side `side` for the constant connection A = (-i sx/2) dx + (-i sz/2) dz."""
    ex, ez = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    return su2(ez, -side) @ su2(ex, -side) @ su2(ez, side) @ su2(ex, side)


def fringe(phi: float) -> float:
    """Two equal paths around a flux tube: |1 + e^{i phi}|^2 = 4 cos^2(phi/2)."""
    return float(abs(1 + np.exp(1j * phi)) ** 2)


if __name__ == "__main__":
    x = herm(1.0, 0.6, 0.0, 0.0)
    for r in (0.0, 0.5, 1.0):
        y = congruence(boost_x(r), x)
        assert np.isclose(np.linalg.det(y).real, np.linalg.det(x).real)
    for s in range(6):
        print(s, inertia(bilinear_signs(s)))
    print(np.round(bloch(loop_holonomy(0.6), np.array([1.0, 0, 0])), 4))
    print(round(fringe(np.pi / 2), 6))
