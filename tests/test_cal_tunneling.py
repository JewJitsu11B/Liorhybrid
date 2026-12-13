"""
Rectangular-barrier benchmark for the flat-weight CAL edge.

Source: docs/paper/cal_schrodinger_collapse.tex, update law (eq:update) and Lemma lem:flat.
With flat weights w_j = 1 at k = 0 (hat g = 1), the update law

    J_{n+1} = alpha_n J_n - (1 - alpha_n) M_n,     M_n = sum_{j>=1} J_{n-j},

is the first-order system v_{n+1} = T(alpha_n) v_n on v = (J, M), with

    T(alpha) = [[alpha, -(1-alpha)], [1, 1]],   det T = 1,   tr T = 1 + alpha.

- alpha < 1: |tr| < 2, eigenvalues e^{+-i phi}, cos phi = (1+alpha)/2  (oscillatory)
- alpha > 1: tr > 2,   eigenvalues e^{+-s},     cosh s  = (1+alpha)/2  (evanescent/growing)

The same recurrence produces both sectors. The switch is alpha crossing 1, just as k -> i kappa
happens when E crosses V0. det T = 1 for every alpha, so T(alpha) is in SL(2, R), and the
symplectic form Im(conj(J) M) is conserved through any piecewise alpha profile. That is the
discrete analogue of conserved probability flux. Continuity of (J, M) across an interface is the
boundary matching; it follows from the update rule and is not imposed.

Exact result (derived and checked below) for an outer alpha_O < 1 with a window of N updates at alpha_B:

    1/T = 1 + (alpha_B - alpha_O)^2 sinh^2(N s) / (4 sin^2(phi) sinh^2(s)),

the rectangular-barrier formula 1/T = 1 + V0^2 sinh^2(kappa a) / (4 E (V0 - E)) under
V0 -> alpha_B - alpha_O, E -> sin^2 phi, V0 - E -> sinh^2 s, kappa a -> N s. The continuum
formula is recovered as 1 - alpha -> 0 with N sqrt(alpha_B - 1) fixed.

Scope (stated, not hidden):
- n counts updates, so the barrier is a window in update count. Read natively, a one-way
  (co-rotating) current passes through an alpha > 1 window and leaves with counter-rotating
  admixture |b|^2 = 1/T - 1, with |a|^2 - |b|^2 = 1. The spatial scattering reading
  (incident, reflected, transmitted) uses the same transfer matrix and is an interpretation.
- Flat weights are the alpha -> 1 limit of w_j (Lemma lem:flat), not the exact weights.
- At k != 0, det T = alpha + (1-alpha) hat g != 1, so the flux is not conserved there
  (checked below as a negative control).
"""
from __future__ import annotations

from typing import Any, cast

import mpmath as mp
import pytest
import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st

mp.mp.dps = 50


# ---------------------------------------------------------------------------
# Exact algebra
# ---------------------------------------------------------------------------

def test_transfer_matrix_is_sl2_for_every_alpha() -> None:
    a, z = sp.symbols("alpha z")
    T = sp.Matrix([[a, -(1 - a)], [1, 1]])
    Om = sp.Matrix([[0, 1], [-1, 0]])
    assert sp.simplify(cast(sp.Expr, T.det()) - 1) == 0
    assert sp.simplify(T.T * Om * T - Om) == sp.zeros(2)
    assert sp.expand(T.charpoly(z).as_expr() - (z**2 - (1 + a) * z + 1)) == 0
    # eigenvector (z-1, 1) whenever z + 1/z = 1 + alpha
    v = sp.Matrix([z - 1, 1])
    assert sp.simplify((T * v - z * v).subs(a, z + 1 / z - 1)) == sp.zeros(2, 1)


def test_k_nonzero_breaks_flux_negative_control() -> None:
    a, g = sp.symbols("alpha g")
    Tg = sp.Matrix([[a, -(1 - a) * g], [1, 1]])
    assert sp.expand(Tg.det() - (a + (1 - a) * g)) == 0
    assert cast(sp.Expr, Tg.det()).subs({a: sp.Rational(9, 10), g: sp.Rational(1, 2)}) != 1


def test_oscillatory_evanescent_switch_at_alpha_one() -> None:
    a = sp.symbols("alpha", real=True)
    disc = sp.expand((1 + a) ** 2 - 4)  # discriminant of z^2-(1+a)z+1
    assert sp.factor(disc) == (a - 1) * (a + 3)
    for av, kind in [(sp.Rational(1, 2), "osc"), (1, "double"), (sp.Rational(3, 2), "evan")]:
        roots = sp.Poly(sp.Symbol("z") ** 2 - (1 + av) * sp.Symbol("z") + 1).nroots(n=30)
        if kind == "osc":
            assert all(abs(abs(complex(r)) - 1) < 1e-25 and abs(complex(r).imag) > 0 for r in roots)
        elif kind == "evan":
            assert all(abs(complex(r).imag) < 1e-25 for r in roots)
            assert any(abs(complex(r)) > 1 for r in roots)
        else:
            assert all(abs(complex(r) - 1) < 1e-12 for r in roots)


def test_closed_form_bracket_identity() -> None:
    phi, s = sp.symbols("phi s", positive=True)
    lhs = sp.sinh(s) ** 2 - sp.sin(phi) ** 2 - 2 * sp.cos(phi) * sp.cosh(s) + 2
    assert sp.simplify((lhs - (sp.cosh(s) - sp.cos(phi)) ** 2).rewrite(sp.exp)) == 0


# ---------------------------------------------------------------------------
# Direct iteration of the update law
# ---------------------------------------------------------------------------

def _phi(alpha: Any) -> Any:
    return mp.acos((1 + alpha) / 2)


def run_window(alpha_o: Any, alpha_b: Any, n_win: int,
               pre: int = 7, post: int = 7) -> tuple[Any, Any, list[Any]]:
    """Iterate J_{n+1} = alpha_n J_n - (1-alpha_n) M_n, M_{n+1} = M_n + J_n.

    Starts from a one-way (co-rotating) past: J_0 = 1, M_0 = W(z) J_0 = 1/(z-1), the continued
    flat-weight memory sum of the history c e^{i phi n} (Lemma lem:flat, Lemma lem:modes(4)).
    Returns the outgoing co/counter amplitudes (a, b) and the flux Im(conj(J) M) at every step.
    """
    phi = _phi(alpha_o)
    z = mp.expj(phi)
    J: Any = mp.mpc(1)
    M: Any = 1 / (z - 1)
    flux = []
    alphas = [alpha_o] * pre + [alpha_b] * n_win + [alpha_o] * post
    for al in alphas:
        flux.append(mp.im(mp.conj(J) * M))
        J, M = al * J - (1 - al) * M, M + J
    flux.append(mp.im(mp.conj(J) * M))
    # decompose (J, M) = A (z-1, 1) + B (1/z - 1, 1)
    zi = 1 / z
    B = (J - (z - 1) * M) / ((zi - 1) - (z - 1))
    A = M - B
    n_tot = len(alphas)
    A0 = 1 / (z - 1)             # initial state (1, 1/(z-1)) = A0 * (z-1, 1)
    a = A / (A0 * z ** n_tot)    # amplitudes relative to the free co-rotating evolution
    b = B / (A0 * zi ** n_tot)
    return a, b, flux


def closed_form_inv_T(alpha_o: Any, alpha_b: Any, n_win: int) -> Any:
    phi = _phi(alpha_o)
    if alpha_b > 1:
        s = mp.acosh((1 + alpha_b) / 2)
        sh2 = mp.sinh(n_win * s) ** 2 / mp.sinh(s) ** 2
    elif alpha_b < 1:
        th = mp.acos((1 + alpha_b) / 2)            # s -> i theta: above-barrier continuation
        sh2 = mp.sin(n_win * th) ** 2 / mp.sin(th) ** 2
    else:
        sh2 = mp.mpf(n_win) ** 2
    return 1 + (alpha_b - alpha_o) ** 2 * sh2 / (4 * mp.sin(phi) ** 2)


CASES = [
    ("0.9", "1.2", 5), ("0.5", "1.9", 3), ("0.99", "1.01", 20),
    ("0.7", "0.95", 9), ("0.3", "1.0", 4), ("0.8", "-0.5", 6),
]


@pytest.mark.parametrize("ao,ab,n", CASES)
def test_iteration_matches_closed_form(ao: str, ab: str, n: int) -> None:
    alpha_o, alpha_b = mp.mpf(ao), mp.mpf(ab)
    a, b, flux = run_window(alpha_o, alpha_b, n)
    inv_T = closed_form_inv_T(alpha_o, alpha_b, n)
    tol = mp.mpf(10) ** -40
    assert abs(abs(a) ** 2 - inv_T) < tol * inv_T                 # |a|^2 = 1/T
    assert abs(abs(b) ** 2 - (inv_T - 1)) < tol * inv_T           # |b|^2 = R/T
    assert abs(abs(a) ** 2 - abs(b) ** 2 - 1) < tol * inv_T       # flux balance
    assert max(abs(f - flux[0]) for f in flux) < tol              # conserved every update


def test_continuum_limit_recovers_rectangular_barrier() -> None:
    """eps -> 0 with E : V0 fixed and kappa a = N sqrt(alpha_B - 1) fixed."""
    E_over_V0, kappa_a = mp.mpf("0.4"), mp.mpf(3)
    T_cont = 1 / (1 + mp.sinh(kappa_a) ** 2 / (4 * E_over_V0 * (1 - E_over_V0)))
    errs = []
    for N in (30, 300, 3000):
        eps_in = (kappa_a / N) ** 2                    # alpha_B - 1  <->  (V0 - E)
        eps_out = eps_in * E_over_V0 / (1 - E_over_V0)  # 1 - alpha_O  <->  E
        T_lat = 1 / closed_form_inv_T(1 - eps_out, 1 + eps_in, N)
        errs.append(abs(T_lat - T_cont))
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < mp.mpf("1e-5")
    assert errs[1] / errs[2] > 90                      # O(1/N^2) convergence


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.floats(min_value=-2.5, max_value=3.0, allow_nan=False), min_size=1, max_size=12),
    st.floats(min_value=-2.5, max_value=0.98),
)
def test_flux_conserved_for_any_alpha_profile(profile: list[float], ao: float) -> None:
    alpha_o = mp.mpf(ao)
    phi = _phi(alpha_o)
    z = mp.expj(phi)
    J: Any = mp.mpc(1)
    M: Any = 1 / (z - 1)
    f0 = mp.im(mp.conj(J) * M)
    for al in [mp.mpf(x) for x in profile]:
        J, M = al * J - (1 - al) * M, M + J
        scale = max(abs(J), abs(M), 1) ** 2
        assert abs(mp.im(mp.conj(J) * M) - f0) < mp.mpf(10) ** -35 * scale
