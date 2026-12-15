"""Shared helpers for the Sage second-implementation scripts of the FTS paper (both editions).

SageObj: Sage ships no type stubs. For the static checkers (mypy, Pyright) SageObj is a Protocol that allows the
arithmetic and method calls the scripts use; at run time it is Sage's own base class SageObject, so beartype checks
that every annotated Sage value really is a Sage object (a Python int or float passed by mistake is rejected).
Tally: PASS/FAIL counter; every script ends with `PASS n / FAIL m` and exits 1 on any FAIL.
"""
import sys
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Protocol

from sage.all import QQ, QuadraticField, matrix  # pyright: ignore[reportMissingImports]  # sage ships no stubs

if TYPE_CHECKING:
    class SageObj(Protocol):
        def __getattr__(self, name: str, /) -> Callable[..., "SageObj"]: ...
        def __getitem__(self, key: object, /) -> "SageObj": ...
        def __add__(self, other: object, /) -> "SageObj": ...
        def __radd__(self, other: object, /) -> "SageObj": ...
        def __sub__(self, other: object, /) -> "SageObj": ...
        def __rsub__(self, other: object, /) -> "SageObj": ...
        def __mul__(self, other: object, /) -> "SageObj": ...
        def __rmul__(self, other: object, /) -> "SageObj": ...
        def __truediv__(self, other: object, /) -> "SageObj": ...
        def __neg__(self) -> "SageObj": ...
        def __pow__(self, other: object, /) -> "SageObj": ...
        def __lt__(self, other: object, /) -> bool: ...
        def __gt__(self, other: object, /) -> bool: ...
        def __le__(self, other: object, /) -> bool: ...
        def __ge__(self, other: object, /) -> bool: ...
        def __hash__(self) -> int: ...
        def __int__(self) -> int: ...
        def __iter__(self) -> Iterator["SageObj"]: ...
        def __len__(self) -> int: ...
        def __call__(self, *args: object, **kwargs: object) -> "SageObj": ...
        def __abs__(self) -> "SageObj": ...
else:
    from sage.structure.sage_object import SageObject as SageObj  # pyright: ignore[reportMissingImports]  # sage ships no stubs


class Tally:
    """PASS/FAIL counter for one script; `expected` is the pinned number of checks before finish()'s count check."""

    def __init__(self, expected: int) -> None:
        self.passed: int = 0
        self.failed: int = 0
        self.expected: int = expected

    def record(self, cond: bool, msg: str) -> str:
        """Count one claim; return the line to print ("" for a pass)."""
        if cond:
            self.passed += 1
            return ""
        self.failed += 1
        return "FAIL: " + msg

    def check(self, cond: bool, msg: str) -> None:
        line = self.record(cond, msg)
        if line:
            print(line)

    def control(self, cond: bool, msg: str) -> None:
        """Negative control: `cond` is the perturbed claim, which the check must reject (cond must be False)."""
        self.check(not cond, "negative control not rejected: " + msg)

    def finish(self) -> None:
        self.check(harness_selftest(), "harness self-test (counting, FAIL lines, exit codes)")
        self.check(self.passed + self.failed == self.expected, f"{self.expected} checks were run")
        print(f"PASS {self.passed} / FAIL {self.failed}")
        sys.exit(exit_code(self.failed))


def exit_code(failed: int) -> int:
    return 0 if failed == 0 else 1


def all_true(results: list[bool]) -> bool:
    """A non-empty list of per-case results, every one True."""
    return len(results) > 0 and all(results)


def harness_selftest() -> bool:
    s = Tally(0)
    lines = [s.record(c, m) for c, m in ((True, "a"), (False, "b"), (True, "c"), (False, "d"))]
    return ([s.passed, s.failed, lines, [exit_code(0), exit_code(1), exit_code(3)],
             [all_true([True, True]), all_true([True, False]), all_true([])]]
            == [2, 2, ["", "FAIL: b", "", "FAIL: d"], [0, 1, 1], [True, False, False]])


# Gaussian rationals QQ(i): every exact complex number the scripts need, with complex conjugation.
KI: SageObj = QuadraticField(-1, "i")
I_: SageObj = KI.gen()


def mat(rows: list[list[object]]) -> SageObj:
    """2x2 (or larger) matrix over QQ(i)."""
    return matrix(KI, rows)


def pauli() -> list[SageObj]:
    """sigma_x, sigma_y, sigma_z over QQ(i)."""
    return [mat([[0, 1], [1, 0]]), mat([[0, -I_], [I_, 0]]), mat([[1, 0], [0, -1]])]


def one2() -> SageObj:
    return matrix.identity(KI, 2)


def dag(m: SageObj) -> SageObj:
    return m.conjugate_transpose()


def adj2(m: SageObj) -> SageObj:
    """Adjugate (classical adjoint) of a square matrix over any ring, by Sage."""
    return m.adjugate()


def conj_scalar(z: SageObj) -> SageObj:
    """Complex conjugate of an element of QQ(i)."""
    return z.conjugate()


def conj_poly(p: SageObj) -> SageObj:
    """Conjugate the QQ(i) coefficients of a polynomial in real variables (= complex conjugate of its value)."""
    return p.map_coefficients(conj_scalar)


def re_poly(p: SageObj) -> SageObj:
    """Real part of a polynomial with QQ(i) coefficients in real variables."""
    return (p + conj_poly(p)) / 2


def re_(z: SageObj) -> SageObj:
    """Real part of an element of QQ(i), as a rational."""
    return QQ((z + z.conjugate()) / 2)


def im_(z: SageObj) -> SageObj:
    """Imaginary part of an element of QQ(i), as a rational."""
    return QQ((z - z.conjugate()) / (2 * I_))


def realify(m: SageObj) -> list[SageObj]:
    """Real coordinates (Re of all entries, then Im of all entries) of a matrix over QQ(i)."""
    ents = m.list()
    return [re_(z) for z in ents] + [im_(z) for z in ents]


def kernel_dim(rows: list[list[SageObj]], ncols: int) -> int:
    """Dimension of the solution space of the homogeneous rational linear system with the given rows."""
    if not rows:
        return ncols
    return int(ncols - matrix(QQ, rows).rank())


def kernel_basis(rows: list[list[SageObj]], ncols: int) -> list[list[SageObj]]:
    """A basis of the rational solution space of the homogeneous system."""
    m = matrix(QQ, rows) if rows else matrix(QQ, 0, ncols)
    return [list(v) for v in m.right_kernel().basis()]


def signature(gram: SageObj) -> tuple[int, int, int]:
    """(n_+, n_-, n_0) of a symmetric rational matrix, by Sylvester's law via Sage's QuadraticForm."""
    from sage.all import QuadraticForm  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    sv = QuadraticForm(QQ, 2 * gram).signature_vector()
    return (int(sv[0]), int(sv[1]), int(sv[2]))


def ssum(items: list[SageObj], start: SageObj) -> SageObj:
    """Sum of Sage objects starting from `start` (a typed replacement for builtins.sum)."""
    acc = start
    for x in items:
        acc = acc + x
    return acc
