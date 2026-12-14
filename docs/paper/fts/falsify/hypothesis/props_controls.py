"""Negative controls: perturbed versions of printed claims that the Hypothesis search must falsify.

Each control is a property that is FALSE; run_all.py counts it as PASS only if Hypothesis finds a falsifying example
(an AssertionError).  A control that is not falsified means the search (or the arithmetic) is too weak to see the
perturbation, and is reported as FAIL.
"""
from __future__ import annotations

from fractions import Fraction

from hypothesis import given

from fts_core import (
    Mat, Prop, c, cfg, closure, coords, dag, det, det2, eye, gl2, hermitian, killing_c, kron, mat2, mink, mmul, mprod,
    observer, sl2, smul, tr, transpose, I,
)

CONTROLS: list[Prop] = []
N = 100


@cfg(N)
@given(sl2(), mat2())
def ctl_closure_transpose(g: Mat, j: Mat) -> None:
    """Perturbed naturality square: c(GJ) = G c(J) G^T (transpose instead of dagger)."""
    assert closure(mmul(g, j)) == mprod(g, closure(j), transpose(g))


CONTROLS.append(Prop("ctl_closure_transpose", "perturbs M p.8 / C p.7", N, ctl_closure_transpose))


@cfg(N)
@given(hermitian())
def ctl_three_readouts_coeff(x: Mat) -> None:
    """Perturbed three-readout identity: det X = (1/4)(tr X)^2 + (1/4) kappa(iX, iX)."""
    assert det2(x) == c(Fraction(1, 4)) * tr(x) * tr(x) + c(Fraction(1, 4)) * killing_c(smul(I, x), smul(I, x))


CONTROLS.append(Prop("ctl_three_readouts_coeff", "perturbs M p.13 / C p.12", N, ctl_three_readouts_coeff))


@cfg(N)
@given(hermitian(), hermitian())
def ctl_det_kron_multiplicative(x: Mat, y: Mat) -> None:
    """Perturbed monoidal claim: det(X (x) Y) = det X det Y."""
    assert det(kron(x, y)) == det2(x) * det2(y)


CONTROLS.append(Prop("ctl_det_kron_multiplicative", "perturbs M p.12 / C p.11", N, ctl_det_kron_multiplicative))


@cfg(N)
@given(gl2(), hermitian())
def ctl_det_gl_invariant(g: Mat, x: Mat) -> None:
    """Perturbed: det(G X G^dag) = det X for all G in GL(2, C) (true only up to |det G|^2)."""
    assert det2(mprod(g, x, dag(g))) == det2(x)


CONTROLS.append(Prop("ctl_det_gl_invariant", "perturbs M p.9 / C p.9", N, ctl_det_gl_invariant))


@cfg(N)
@given(mat2(), observer())
def ctl_purity_literal_trace(j: Mat, u: Mat) -> None:
    """The printed row read literally for an arbitrary observer: 1 - tr rhohat^2 = det X / (2 <X, u>^2)."""
    x = closure(j)
    if det2(x).re == 0:
        return
    r = smul(tr(x).inv(), x)
    assert c(1) - tr(mmul(r, r)) == c(det2(x).re / (2 * Fraction(mink(x, u)) ** 2))


CONTROLS.append(Prop("ctl_purity_literal_trace", "finding F-H1, M p.10 / C p.9", N, ctl_purity_literal_trace))


@cfg(N)
@given(hermitian(), hermitian())
def ctl_w4_printed(u: Mat, v: Mat) -> None:
    """Printed W4 (previous edition): -det h >= 0 implies the plane contains a timelike vector, tested at (a, b) in a
    small grid (the null plane 1 + sigma_z, sigma_x is a counterexample for every (a, b))."""
    huu, huv, hvv = mink(u, u), mink(u, v), mink(v, v)
    if huv * huv - huu * hvv >= 0:
        grid = [Fraction(p, q) for p in range(-4, 5) for q in (1, 2, 3)]
        assert any(a * a * huu + 2 * a * b * huv + b * b * hvv > 0 for a in grid for b in grid)
    _ = coords(u)


CONTROLS.append(Prop("ctl_w4_printed", "printed W4, M p.13 / C p.12", N, ctl_w4_printed))
