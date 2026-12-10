"""Exact SymPy checks for chapter 4 (grades: what a multivector carries); exits non-zero on any failure.

Cl(3,0) in the Pauli representation: vectors sigma_j, bivectors sigma_j sigma_k, pseudoscalar
I = sigma_1 sigma_2 sigma_3. The carrier basis of the poster is e_0 = 1, e_j = -i sigma_j.
"""
import itertools
import sys

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


I = sp.I
one = sp.eye(2)
Z2 = sp.zeros(2)
s = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
e = [one] + [-I * m for m in s]
PS = s[0] * s[1] * s[2]
biv = [s[1] * s[2], s[2] * s[0], s[0] * s[1]]          # sigma_2 sigma_3, sigma_3 sigma_1, sigma_1 sigma_2
basis = [one] + s + biv + [PS]                          # grades 0, 1, 1, 1, 2, 2, 2, 3


def realvec(m: sp.Matrix) -> list[sp.Expr]:
    return [f(x) for x in m for f in (sp.re, sp.im)]


check("G1", "vectors: sigma_j^2 = 1 and sigma_j sigma_k = -sigma_k sigma_j for j != k",
      all(m * m == one for m in s)
      and all(s[j] * s[k] + s[k] * s[j] == Z2 for j, k in itertools.combinations(range(3), 2)))

check("G2", "pseudoscalar: I = sigma_1 sigma_2 sigma_3 = i 1, commutes with everything, I^2 = -1",
      PS == I * one and all(PS * m == m * PS for m in s) and PS * PS == -one)

check("G3", "bivectors square to -1: (sigma_j sigma_k)^2 = -1",
      all(b * b == -one for b in biv))

check("G4", "e_j = -i sigma_j are the bivectors with a sign: sigma_k sigma_l = -e_j (j, k, l cyclic)",
      all(biv[j] == -e[j + 1] for j in range(3)))

check("G5", "quaternion relations: e_j^2 = -1 and e_1 e_2 = e_3 (cyclic)",
      all(e[j] * e[j] == -one for j in (1, 2, 3))
      and e[1] * e[2] == e[3] and e[2] * e[3] == e[1] and e[3] * e[1] == e[2])

check("G6", "the 1 + 3 + 3 + 1 = 8 grade elements are a real basis of M2(C) (rank 8)",
      sp.Matrix([realvec(m) for m in basis]).rank() == 8)

check("G7", "Hermitian conjugation is reversion: + on grades 0, 1 and - on grades 2, 3",
      [m.H == m for m in [one] + s] == [True] * 4 and [m.H == -m for m in biv + [PS]] == [True] * 4)

x = sp.symbols("x0:4", real=True)
y = sp.symbols("y0:4", real=True)
Z = [x[a] + I * y[a] for a in range(4)]
J = sp.zeros(2)
for a in range(4):
    J += Z[a] * e[a]
grades = (x[0] * one, sum((y[j + 1] * s[j] for j in range(3)), Z2),
          sum((x[j + 1] * e[j + 1] for j in range(3)), Z2), y[0] * PS)
check("G8", "J = sum Z_a e_a splits by grade: Re Z_0 scalar, Im Z_j vectors, Re Z_j bivectors, Im Z_0 pseudoscalar",
      sp.expand(J - (grades[0] + grades[1] + grades[2] + grades[3])) == Z2)

C = sp.expand(J * J.H)
coef = [sp.simplify(sp.re((C * b.H).trace() / 2)) for b in basis]   # real coordinates on the grade basis
check("G9", "the closure J J^dagger is Hermitian with grades 0 and 1 only: 4 real components",
      sp.simplify(C - C.H) == Z2 and all(c == 0 for c in coef[4:])
      and sp.expand(C - sum((coef[k] * basis[k] for k in range(4)), Z2)) == Z2)

check("G10", "Born and Lorentz readouts: tr J J^dagger = 2 sum |Z_a|^2 and det J J^dagger = |det J|^2",
      sp.simplify(C.trace() - 2 * sum(x[a]**2 + y[a]**2 for a in range(4))) == 0
      and sp.simplify(C.det() - sp.expand(J.det() * sp.conjugate(J.det()))) == 0)

a = sp.symbols("a1:4", real=True)
b = sp.symbols("b1:4", real=True)
A = sum((a[j] * s[j] for j in range(3)), Z2)
B = sum((b[j] * s[j] for j in range(3)), Z2)
dot = sum(a[j] * b[j] for j in range(3))
cr = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
wedge = sum((cr[j] * biv[j] for j in range(3)), Z2)
check("G11", "two vectors: a b = a.b + a^b, scalar plus bivector; a dot product keeps only the scalar",
      sp.expand(A * B - (dot * one + wedge)) == Z2 and sp.expand(sp.Matrix(A * B).trace() / 2 - dot) == 0)

check("G12", "the discarded bivector is the rotation plane: a^b = i (a x b).sigma, zero iff a is parallel to b",
      sp.expand(wedge - I * sum((cr[j] * s[j] for j in range(3)), Z2)) == Z2)

print("ALL PASS" if bad == 0 else f"{bad} FAILED")
sys.exit(1 if bad else 0)
