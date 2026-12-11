"""Exact SymPy checks for chapter 7 (transport, curvature and holonomy); exits non-zero on any failure.

Curvature as holonomy around contractible loops in general (Ambrose-Singer) is cited, not checked;
H3 checks the second-order loop expansion for one constant non-abelian connection.
"""
import sys

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


I = sp.I
sx = sp.Matrix([[0, 1], [1, 0]])
sy = sp.Matrix([[0, -I], [I, 0]])
sz = sp.Matrix([[1, 0], [0, -1]])
one = sp.eye(2)
al, be, eps, phi = sp.symbols("alpha beta epsilon Phi", real=True)


def U(s: sp.Matrix, angle: sp.Expr) -> sp.Matrix:
    """exp(-i angle s / 2) for a Pauli matrix s."""
    return sp.cos(angle / 2) * one - I * sp.sin(angle / 2) * s


def R(a: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(a), -sp.sin(a)], [sp.sin(a), sp.cos(a)]])


check("H1", "abelian (RoPE) steps commute, and a there-and-back loop on the line is the identity",
      sp.simplify(R(al) * R(be) - R(be) * R(al)) == sp.zeros(2)
      and sp.simplify(R(-al - be) * R(be) * R(al)) == one)

comm = sp.simplify(U(sx, al) * U(sz, be) - U(sz, be) * U(sx, al))
check("H2", "non-abelian steps do not commute: U_x U_z - U_z U_x = 2 sin(a/2) sin(b/2) i sy",
      sp.simplify(comm - (2 * sp.sin(al / 2) * sp.sin(be / 2) * I * sy)) == sp.zeros(2))

hol = U(sz, -eps) * U(sx, -eps) * U(sz, eps) * U(sx, eps)
ser = hol.applyfunc(lambda e: sp.series(e, eps, 0, 3).removeO())
check("H3", "small square loop of side e: holonomy = 1 - i (e^2/2) sy + O(e^3): a turn by the area about y",
      sp.simplify(ser - (one - I * eps**2 / 2 * sy)) == sp.zeros(2))

check("H4", "two equal paths around a flux tube: |1 + exp(i Phi)|^2 = 4 cos^2(Phi/2)",
      sp.simplify(sp.expand((1 + sp.exp(I * phi)) * (1 + sp.exp(-I * phi))) - 4 * sp.cos(phi / 2)**2) == 0)

px, py, th, rad = sp.symbols("x y theta rho", real=True)
Ax, Ay = -phi / (2 * sp.pi) * py / (px**2 + py**2), phi / (2 * sp.pi) * px / (px**2 + py**2)
curl = sp.simplify(sp.diff(Ay, px) - sp.diff(Ax, py))
on_circle = {px: rad * sp.cos(th), py: rad * sp.sin(th)}
line = sp.integrate(sp.simplify((Ax * sp.diff(rad * sp.cos(th), th) + Ay * sp.diff(rad * sp.sin(th), th))
                                .subs(on_circle)), (th, 0, 2 * sp.pi))
check("H5", "Aharonov-Bohm: field F = 0 off the tube, yet the loop integral of A is Phi",
      curl == 0 and sp.simplify(line - phi) == 0)

a1, a2, b1, b2 = sp.symbols("a1 a2 b1 b2")
Da, Db = sp.diag(a1, a2), sp.diag(b1, b2)
check("H6", "diagonal (Mamba-type) transitions commute; a generic non-diagonal pair does not",
      Da * Db - Db * Da == sp.zeros(2) and (sx * sz - sz * sx) != sp.zeros(2))

P = sp.Matrix(2, 2, sp.symbols("p1:5"))
J = sp.Matrix(2, 2, sp.symbols("j1:5"))
dag = lambda m: m.conjugate().T
lhs = (P * J) * dag(P * J)
check("H7", "transporting the carrier J -> P J transports its closure by congruence: P (J J^dagger) P^dagger",
      sp.expand(lhs - P * (J * dag(J)) * dag(P)) == sp.zeros(2) and sp.expand(lhs - dag(lhs)) == sp.zeros(2))
sys.exit(1 if bad else 0)
