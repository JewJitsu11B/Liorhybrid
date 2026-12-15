"""Entanglement of one carrier: Schmidt weights and concurrence.  Labels E1--E10, exact sympy.

The carrier J in M2(C) is read as a vector |J>> in C^2 (x) C^2: rows are one factor, columns the other.

E1  closure = partial trace:   Tr_right |J>><<J| = J J^dagger
E2  Schmidt weights:           the eigenvalues p+- of rho = J J^dagger / tr are (1 +- v)/2;
                               p+ + p- = 1 (trace, Born),  p+ p- = det X / (tr X)^2 (determinant, Lorentz)
E3  concurrence:               C = 2|det J| / tr(J J^dagger) = 2 sqrt(p+ p-) = sqrt(1 - v^2)
E4  purity:                    tr rho^2 = 1 - C^2/2
E5  local unitaries:           J -> U J and J -> J V leave C fixed
E6  SL(2,C):                   |det(G J)| = |det J| for det G = 1, closure moves by congruence, C = |det J| / t
E7  boosts:                    C = sech(eta), p+- = e^{+-eta}/(2 cosh eta); a boost along the axis adds rapidities;
                               at rest (J = 1) C = 1, at rank one C = 0
E8  composition:               (A (x) B)(A (x) B)^dagger = A A^dagger (x) B B^dagger, and product statistics
E9  Clifford form, no matrices: X = J rev(J) has grades 0, 1; N(X) = <X>_0^2 - |<X>_1|^2 = N(J) rev(N(J));
                               C^2 = N(X)/<X>_0^2 = 1 - v^2; 2<rho^2>_0 = 1 - C^2/2; rotors keep C

Identities with a denominator are checked cleared of it. Exit code 0 iff every check passes."""
import sys
import sympy as sp
from sympy.physics.quantum import TensorProduct as kron

RES = []


def check(label, ok, text):
    RES.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label + " :: " + text)


def zero(e):
    return sp.simplify(sp.expand(e)) == 0


def mzero(M):
    return all(zero(v) for v in M)


I = sp.I
one = sp.eye(2)
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -I], [I, 0]]), sp.Matrix([[1, 0], [0, -1]])]


def cmat(name):
    s = sp.symbols(name + '0:8', real=True)
    return sp.Matrix([[s[0] + I * s[1], s[2] + I * s[3]], [s[4] + I * s[5], s[6] + I * s[7]]])


J = cmat('j')
X = J * J.H
trX = sp.expand(X.trace())
detX = sp.expand(X.det())
detJ = J.det()
absdetJ2 = sp.expand(detJ * sp.conjugate(detJ))
t = trX / 2
xs = [sp.expand((X * sig[k]).trace() / 2) for k in range(3)]
r2 = sp.expand(sum(v ** 2 for v in xs))

# E1: |J>> has components J[i,j] at index 2i+j; trace out the second (column) factor
vec = sp.Matrix([J[i, j] for i in range(2) for j in range(2)])
big = vec * vec.H
ptr = sp.Matrix(2, 2, lambda i, k: sum(big[2 * i + j, 2 * k + j] for j in range(2)))
check("E1", mzero(ptr - X), "Tr_right |J>><<J| = J J^dagger")

# E2: characteristic polynomial of rho = X / tr X, cleared of (tr X)^2, and its roots (1 +- v)/2
lam, w = sp.symbols('lambda w', real=True)
charp = sp.expand((X - lam * trX * one).det())                    # = (tr X)^2 det(rho - lam)
target = sp.expand(trX ** 2 * (lam ** 2 - lam) + detX)
roots_ok = zero(sp.expand((lam - (1 + w) / 2) * (lam - (1 - w) / 2)) - (lam ** 2 - lam + (1 - w ** 2) / 4))
check("E2", zero(charp - target) and roots_ok and zero(4 * detX - (trX ** 2 - 4 * r2)) and zero(detX - absdetJ2),
      "det(rho - lam) = lam^2 - lam + det X/(tr X)^2, roots (1 +- v)/2 with v^2 = |x|^2/t^2 ; det X = |det J|^2")

# E3: C^2 = 4|det J|^2/(tr X)^2 = 4 p+ p- = 1 - v^2   (cleared: 4|det J|^2 = (tr X)^2 - 4|x|^2)
check("E3", zero(4 * absdetJ2 - (trX ** 2 - 4 * r2)) and zero(4 * absdetJ2 - 4 * detX),
      "C^2 (tr X)^2 = 4|det J|^2 = 4 det X = (tr X)^2 (1 - v^2)")

# E4: tr rho^2 = 1 - C^2/2   (cleared: tr X^2 = (tr X)^2 - 2|det J|^2)
check("E4", zero(sp.expand((X * X).trace()) - (trX ** 2 - 2 * absdetJ2)), "tr rho^2 = 1 - C^2/2")

# E5: local unitaries. U = e^{i phi} * (SU(2) element up to the real factor nU)
p, q, r, s, phi = sp.symbols('p q r s phi', real=True)
U0 = sp.Matrix([[p + I * q, -(r - I * s)], [r + I * s, p - I * q]])
nU = p ** 2 + q ** 2 + r ** 2 + s ** 2
U = sp.exp(I * phi) * U0
XL = (U * J) * (U * J).H
dL = sp.expand((U * J).det() * sp.conjugate((U * J).det()))
XR = (J * U) * (J * U).H
dR = sp.expand((J * U).det() * sp.conjugate((J * U).det()))
check("E5", zero(XL.trace() - nU * trX) and zero(dL - nU ** 2 * absdetJ2)
      and mzero(XR - nU * X) and zero(dR - nU ** 2 * absdetJ2),
      "U J: tr and |det| scale together, C fixed ; J V: the closure itself is unchanged")

# E6: SL(2,C). General complex G; det G = 1 is imposed by clearing with |det G|^2
G = cmat('g')
dG2 = sp.expand(G.det() * sp.conjugate(G.det()))
XG = (G * J) * (G * J).H
check("E6", mzero(XG - G * X * G.H) and zero(sp.expand((G * J).det() * sp.conjugate((G * J).det())) - dG2 * absdetJ2)
      and zero(sp.expand(XG.det()) - dG2 * detX),
      "closure of G J is G X G^dagger ; |det(G J)| = |det G||det J| ; so C = |det J|/t is invariant over frame density")

# E7: boosts
rho, eta, zeta = sp.symbols('rho eta zeta', real=True, positive=True)
Xb = rho * (sp.cosh(eta) * one + sp.sinh(eta) * sig[2])
Bst = sp.diag(sp.exp(zeta / 2), sp.exp(-zeta / 2))
Xb2 = Bst * Xb * Bst.H
want = rho * (sp.cosh(eta + zeta) * one + sp.sinh(eta + zeta) * sig[2])
ex = lambda M: M.applyfunc(lambda v: sp.simplify(sp.expand(v.rewrite(sp.exp))))
C2b = 4 * Xb.det() / Xb.trace() ** 2
pp = (1 + sp.tanh(eta)) / 2
pm = (1 - sp.tanh(eta)) / 2
Jrest = one
Jnull = sp.Matrix([[1, 0], [0, 0]])
conc2 = lambda M: sp.simplify(4 * (M.det() * sp.conjugate(M.det())) / ((M * M.H).trace()) ** 2)
check("E7", zero(Bst.det() - 1) and mzero(ex(Xb2 - want))
      and zero((C2b - 1 / sp.cosh(eta) ** 2).rewrite(sp.exp))
      and zero((pp - sp.exp(eta) / (2 * sp.cosh(eta))).rewrite(sp.exp))
      and zero((pm - sp.exp(-eta) / (2 * sp.cosh(eta))).rewrite(sp.exp))
      and zero((4 * pp * pm - 1 / sp.cosh(eta) ** 2).rewrite(sp.exp))
      and conc2(Jrest) == 1 and conc2(Jnull) == 0
      and zero((conc2(Bst * Jrest) - 1 / sp.cosh(zeta) ** 2).rewrite(sp.exp)),
      "C = sech eta ; p+- = e^{+-eta}/(2 cosh eta) ; boost adds rapidities ; rest: C = 1 ; rank one: C = 0")

# E8: composition
A, B = cmat('a'), cmat('b')
lhs = kron(A, B) * kron(A, B).H
rhs = kron(A * A.H, B * B.H)
P0, P1 = sp.diag(1, 0), sp.diag(0, 1)
XA, XB = A * A.H, B * B.H
stat = all(zero((kron(Pm, Pn) * rhs).trace() - (Pm * XA).trace() * (Pn * XB).trace())
           for Pm in (P0, P1) for Pn in (P0, P1))
check("E8", mzero(lhs - rhs) and stat,
      "(A (x) B)(A (x) B)^dagger = A A^dagger (x) B B^dagger ; product carriers give product statistics")

# ---------------------------------------------------------------- E9: Clifford side, no matrices
BLADES = [(), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)]


def blade_mul(u, v):
    wl = list(u) + list(v)
    sign = 1
    changed = True
    while changed:
        changed = False
        for i in range(len(wl) - 1):
            if wl[i] > wl[i + 1]:
                wl[i], wl[i + 1] = wl[i + 1], wl[i]
                sign = -sign
                changed = True
            elif wl[i] == wl[i + 1]:
                del wl[i:i + 2]
                changed = True
                break
    return sign, tuple(wl)


TABLE = {(u, v): blade_mul(u, v) for u in BLADES for v in BLADES}


class MV:
    def __init__(self, cdict=None):
        self.c = {k: sp.expand(v) for k, v in (cdict or {}).items() if sp.expand(v) != 0}

    def __add__(self, o):
        dd = dict(self.c)
        for k, v in o.c.items():
            dd[k] = dd.get(k, 0) + v
        return MV(dd)

    def scale(self, k):
        return MV({kk: k * v for kk, v in self.c.items()})

    def __mul__(self, o):
        dd = {}
        for u, vu in self.c.items():
            for v, vv in o.c.items():
                sg, wv = TABLE[(u, v)]
                dd[wv] = dd.get(wv, 0) + sg * vu * vv
        return MV(dd)

    def get(self, blade):
        return self.c.get(blade, sp.Integer(0))

    def rev(self):
        return MV({k: (-1) ** (len(k) * (len(k) - 1) // 2) * v for k, v in self.c.items()})

    def conj(self):
        return MV({k: (-1) ** (len(k) * (len(k) + 1) // 2) * v for k, v in self.c.items()})


m = sp.symbols('m0:8', real=True)
Jc = MV({b: m[i] for i, b in enumerate(BLADES)})
Xc = Jc * Jc.rev()
grades_ok = all(zero(Xc.get(b)) for b in [(1, 2), (1, 3), (2, 3), (1, 2, 3)])
x0 = Xc.get(())
xv2 = sp.expand(sum(Xc.get((k,)) ** 2 for k in (1, 2, 3)))
NX = Xc * Xc.conj()
NJ = Jc * Jc.conj()
NJNJ = NJ * NJ.rev()
nx = NX.get(())
norm_ok = (all(zero(NX.get(b)) for b in BLADES[1:]) and zero(nx - (x0 ** 2 - xv2))
           and zero(NJNJ.get(()) - nx) and zero(NJNJ.get((1, 2, 3)))
           and all(zero(NJ.get(b)) for b in BLADES[1:7]))
X2 = Xc * Xc
purity_ok = zero(2 * X2.get(()) - (4 * x0 ** 2 - 2 * nx))         # 2<rho^2>_0 = 1 - C^2/2, cleared by (2<X>_0)^2
ev = sp.symbols('r0:4', real=True)
R = MV({(): ev[0], (1, 2): ev[1], (1, 3): ev[2], (2, 3): ev[3]})
nR = sum(v ** 2 for v in ev)
Xr = (R * Jc) * (R * Jc).rev()
NXr = Xr * Xr.conj()
rotor_ok = zero(Xr.get(()) - nR * x0) and zero(NXr.get(()) - nR ** 2 * nx)
check("E9", grades_ok and norm_ok and purity_ok and rotor_ok,
      "Cl(3,0): X = J rev(J) in grades 0,1 ; N(X) = <X>_0^2 - |<X>_1|^2 = |N(J)|^2 ; "
      "C^2 = N(X)/<X>_0^2 = 1 - v^2 ; 2<rho^2>_0 = 1 - C^2/2 ; rotors keep C")

# E1 in Clifford form: the closure sums over the two minimal left ideals Cl P+ and Cl P-, P+- = (1 +- e3)/2
half = sp.Rational(1, 2)
Pp = MV({(): half, (3,): half})
Pm = MV({(): half, (3,): -half})
JP, JM = Jc * Pp, Jc * Pm
S = JP * JP.rev() + JM * JM.rev()
ideal_ok = (all(zero(S.get(bl) - Xc.get(bl)) for bl in BLADES)
            and all(zero((Pp * Pm).get(bl)) for bl in BLADES)
            and all(zero((JP + JM).get(bl) - Jc.get(bl)) for bl in BLADES))
check("E1 Clifford", ideal_ok, "J = J P+ + J P- ; J rev(J) = sum over +- of (J P+-) rev(J P+-)")

# ---------------------------------------------------------------- E10: the concurrence factors through the Bloch ball
tt = sp.symbols('t', positive=True)
bx, by, bz = sp.symbols('x y z', real=True)
sgx = sp.Matrix([[0, 1], [1, 0]]); sgy = sp.Matrix([[0, -sp.I], [sp.I, 0]]); sgz = sp.Matrix([[1, 0], [0, -1]])
XH = tt * sp.eye(2) + bx * sgx + by * sgy + bz * sgz
vx, vy, vz = bx / tt, by / tt, bz / tt
v2 = vx ** 2 + vy ** 2 + vz ** 2
rho = XH / XH.trace()
ball_ok = (mzero(rho - (sp.eye(2) + vx * sgx + vy * sgy + vz * sgz) / 2)       # X / tr X = (1 + v.sigma)/2
           and zero(rho.trace() - 1)
           and zero(rho.det() - (1 - v2) / 4)                                   # positive semidefinite iff |v| <= 1
           and zero(4 * XH.det() / XH.trace() ** 2 - (1 - v2))                  # (2 sqrt(det X)/tr X)^2 = 1 - |v|^2
           and zero(XH.det() / (XH.trace() ** 2 / 4) + v2 - 1))                 # C^2 + |v|^2 = 1
check("E10", ball_ok,
      "X / tr X = (1 + v.sigma)/2, v = x/t ; det = (1 - |v|^2)/4 ; gamma^{-1}(X)^2 = 1 - |v|^2 ; C^2 + |v|^2 = 1")

print(f"{sum(RES)} of {len(RES)} passed")
sys.exit(0 if all(RES) else 1)
