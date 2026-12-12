"""Pure, typed core of the reversion lemma, used by the Odysseus battery.

Cl(3,0) on (s1, s2, s3) and Cl(1,2) on (s1, i s2, i s3) inside M2(C). Contracts in the
PEP 316 docstring format are proved or refuted by CrossHair; the test suite in
`test_reversion_core.py` is what Hypothesis and Mutmut exercise.

Runtime type enforcement: no decorators here, because Mutmut does not mutate decorated functions.
Instead every function is wrapped by `jaxtyping.install_import_hook("reversion_core",
"beartype.beartype")` at import time (see the tests), which applies beartype and jaxtyping's
shape/dtype checks to all of them.
"""
# pyright: strict
from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from math import prod

import numpy as np
from jaxtyping import Complex128, Float64  # pyright: ignore[reportUnknownVariableType]  # jaxtyping dtype factories are unannotated

C22 = Complex128[np.ndarray, "2 2"]
Signs = tuple[int, int, int]

_SX: C22 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_SY: C22 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_SZ: C22 = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def rev_sign(k: int) -> int:
    """Sign of reversion on a grade-k blade, (-1)^(k(k-1)/2).

    pre: 0 <= k <= 64
    post: __return__ in (1, -1)
    post: (__return__ == 1) == (k % 4 in (0, 1))
    """
    return -1 if (k * (k - 1) // 2) % 2 else 1


def blade_norm(squares: Signs, blade: tuple[int, ...]) -> int:
    """<e_A rev e_A>_0 = product of the generator squares in A.

    pre: all(s in (1, -1) for s in squares)
    pre: all(0 <= i < 3 for i in blade)
    pre: len(set(blade)) == len(blade)
    post: __return__ in (1, -1)
    """
    return prod(squares[i] for i in blade)


def signature_counts(squares: Signs) -> tuple[int, int]:
    """(# positive, # negative) of <e_A rev e_A>_0 over the 8 basis blades.

    pre: all(s in (1, -1) for s in squares)
    post: __return__[0] + __return__[1] == 8
    """
    norms = [blade_norm(squares, b) for k in range(4) for b in combinations(range(3), k)]
    return sum(1 for n in norms if n > 0), sum(1 for n in norms if n < 0)


def reversion_positive(squares: Signs) -> bool:
    """Reversion is a positive involution iff every generator squares to +1.

    pre: all(s in (1, -1) for s in squares)
    post: __return__ == all(s == 1 for s in squares)
    """
    return signature_counts(squares)[1] == 0


def dag(m: Complex128[np.ndarray, "n n"]) -> Complex128[np.ndarray, "n n"]:
    out: Complex128[np.ndarray, "n n"] = m.conj().T
    return out


def rev30(m: C22) -> C22:
    """Reversion in Cl(3,0) is the conjugate transpose."""
    return dag(m)


def rev12(m: C22) -> C22:
    """Reversion in Cl(1,2) on (s1, i s2, i s3) is X -> s1 X^dag s1."""
    out: C22 = _SX @ dag(m) @ _SX
    return out


def generators(kind: str) -> Complex128[np.ndarray, "3 2 2"]:
    if kind == "cl30":
        return np.stack([_SX, _SY, _SZ])
    if kind == "cl12":
        return np.stack([_SX, 1j * _SY, 1j * _SZ])
    raise ValueError(kind)


def vec(gens: Complex128[np.ndarray, "3 2 2"], v: Float64[np.ndarray, "3"]) -> C22:
    out: C22 = np.tensordot(v.astype(np.complex128), gens, axes=1)
    return out


def blade_product(gens: Complex128[np.ndarray, "3 2 2"], vs: Float64[np.ndarray, "k 3"]) -> C22:
    out: C22 = np.eye(2, dtype=np.complex128)
    for v in vs:
        out = out @ vec(gens, v)
    return out


def closure(j: C22, rev: Callable[[C22], C22]) -> C22:
    """J -> J rev(J)."""
    out: C22 = j @ rev(j)
    return out


def boost(t: float) -> C22:
    """B_t = cosh t + sinh t e3 e1 in Cl(1,2); e3 e1 squares to +1."""
    b: C22 = (1j * _SZ) @ _SX
    out: C22 = np.cosh(t) * np.eye(2, dtype=np.complex128) + np.sinh(t) * b
    return out


def carrier(z: Complex128[np.ndarray, "4"], units: Complex128[np.ndarray, "4 2 2"]) -> C22:
    """J = sum_a Z_a e_a."""
    out: C22 = np.tensordot(z, units, axes=1)
    return out


def units_paper() -> Complex128[np.ndarray, "4 2 2"]:
    """The paper's channel units: 1, -i s1, -i s2, -i s3 (the quaternions)."""
    return np.stack([np.eye(2, dtype=np.complex128), -1j * _SX, -1j * _SY, -1j * _SZ])


def units_cl12() -> Complex128[np.ndarray, "4 2 2"]:
    """The dialogue's channel units: 1, s1, i s2, i s3."""
    return np.stack([np.eye(2, dtype=np.complex128), _SX, 1j * _SY, 1j * _SZ])
