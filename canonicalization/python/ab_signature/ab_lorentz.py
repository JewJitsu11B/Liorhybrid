"""A/B carrier comparison: Lorentz / Killing / dictionary rows, arms A-E.
Exact sympy only.  Each check states an arm-specific claim (true or false);
PASS = the stated claim was verified as stated (a stated FAILURE verified by an
exact counterexample also counts as PASS)."""
import sympy as sp
from sympy import I, Matrix, eye, zeros, Rational, simplify, expand, re, im, conjugate

RES = []
def check(name, ok):
    ok = bool(ok)
    RES.append(ok)
    print(("PASS " if ok else "FAIL ") + name)

def Z0(M):  # exact zero test
    return all(sp.simplify(sp.expand(x)) == 0 for x in M)

s0 = eye(2)
s1 = Matrix([[0, 1], [1, 0]])
s2 = Matrix([[0, -I], [I, 0]])
s3 = Matrix([[1, 0], [0, -1]])
SIG = [s0, s1, s2, s3]
dag = lambda M: M.H
adj = lambda M: Matrix([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]])
eps = Matrix([[0, 1], [-1, 0]])
revC = lambda M: s1 * M.H * s1          # Cl(1,2) reversion = Ad(sigma1) o dagger
tr = lambda M: M.trace()

UNITS = {
    'A': [s0, -I*s1, -I*s2, -I*s3],
    'B': [s0, s1, I*s2, I*s3],
    'C': [s0, s1, I*s2, I*s3],
    'D': [s0, s1, s2, s3],
    'E': [s0, -s3, s2, -I*s1],
}
CLOS = {k: (lambda J: J*J.H) for k in 'ABDE'}
CLOS['C'] = lambda J: J*revC(J)
ARMS = 'ABCDE'

a = sp.symbols('a0:4', real=True); b = sp.symbols('b0:4', real=True)
Zs = [a[k] + I*b[k] for k in range(4)]
z = sp.symbols('z0:4')   # complex (generic) symbols for complex-bilinear identities
def carrier(arm, Z):
    return sum((Z[k]*UNITS[arm][k] for k in range(4)), zeros(2))

def herm_coords(X):  # X = t + x.sigma (X Hermitian) -> (t,x,y,z)
    return [sp.simplify(tr(X*S)/2) for S in SIG]

def real_sig(Q, vars_):
    H = sp.hessian(Q, vars_) / 2
    ev = H.eigenvals()
    p = sum(m for e, m in ev.items() if e > 0); n = sum(m for e, m in ev.items() if e < 0)
    return (p, n)

print("=== R0 carrier basics per arm ===")
for arm in ARMS:
    U = UNITS[arm]
    G = Matrix(4, 4, lambda i, j: tr(U[i]*U[j].H)/2)
    check(f"R0.{arm} units orthonormal for 1/2 tr(J K^dag) (complex span = M2(C))", G == eye(4))
# frame changes to arm A
JA = lambda W: carrier('A', W)
check("R0.B frame change: J_B(Z) = J_A(Z0, iZ1, -Z2, -Z3)", Z0(carrier('B', z) - JA([z[0], I*z[1], -z[2], -z[3]])))
check("R0.D frame change: J_D(Z) = J_A(Z0, iZ1, iZ2, iZ3)", Z0(carrier('D', z) - JA([z[0], I*z[1], I*z[2], I*z[3]])))
check("R0.E frame change: J_E(Z) = J_A(Z0, Z3, iZ2, -iZ1)", Z0(carrier('E', z) - JA([z[0], z[3], I*z[2], -I*z[1]])))

print("=== R1 det on the closure target: Minkowski form, signature (1,3) ===")
t, x, y, w = sp.symbols('t x y w', real=True)
Xg = t*s0 + x*s1 + y*s2 + w*s3
check("R1.basis-indep det(t+x.sigma) = t^2-x^2-y^2-z^2, signature (1,3) on Herm(2)",
      expand(Xg.det() - (t**2-x**2-y**2-w**2)) == 0 and real_sig(Xg.det(), [t, x, y, w]) == (1, 3))
for arm in 'ABDE':
    J = carrier(arm, Zs); X = CLOS[arm](J)
    okH = Z0(X - X.H)
    okdet = expand(X.det() - expand(J.det()*conjugate(J.det()))) == 0
    tX = herm_coords(X)[0]
    check(f"R1.{arm} closure JJ^dag Hermitian, det c(J)=|det J|^2>=0, tr c = 2 sum|Z|^2 >0 (lands in closed future cone)",
          okH and okdet and expand(tX - sum(a[k]**2+b[k]**2 for k in range(4))) == 0)
# arm C
J = carrier('C', Zs); X = CLOS['C'](J)
Jc = carrier('C', [1+I, 0, 0, 1])
check("R1.C closure J rev(J) NOT Hermitian (counterexample Z=(1+i,0,0,1))", not Z0(CLOS['C'](Jc) - CLOS['C'](Jc).H))
check("R1.C closure target = Herm(2).sigma1 (c sigma1 Hermitian), det c = |det J|^2",
      Z0(X*s1 - (X*s1).H) and expand(X.det() - expand(J.det()*conjugate(J.det()))) == 0)
XC = Xg*s1
check("R1.C det on target Herm(2).sigma1 has signature (3,1), not (1,3)", real_sig(sp.expand(XC.det()), [t, x, y, w]) == (3, 1))
c_iz2 = CLOS['C'](carrier('C', [0, 0, 1, 0]))
check("R1.C closure trace indefinite: c(i sigma2) = -1, tr = -2 < 0 (no positive cone)", c_iz2 == -eye(2))

print("=== R2 Minkowski pairing <X,Y> = 1/2 tr(X adj Y) ===")
P = Matrix(2, 2, sp.symbols('p0:4')); Q = Matrix(2, 2, sp.symbols('q0:4'))
mink = lambda X, Y: tr(X*adj(Y))/2
check("R2.basis-indep symmetric, <X,X>=det X, polarizes det on all M2(C)",
      expand(mink(P, Q)-mink(Q, P)) == 0 and expand(mink(P, P)-P.det()) == 0
      and expand(mink(P, Q) - ((P+Q).det()-P.det()-Q.det())/2) == 0)
Gm = Matrix([[1, 1+I], [0, 1]]); Gb = Matrix([[2, 0], [0, Rational(1, 2)]])
Xr = Matrix(2, 2, lambda i, j: 0);
Hx = Xg; Hy = sp.symbols('T X Y W', real=True); Hy = Hy[0]*s0+Hy[1]*s1+Hy[2]*s2+Hy[3]*s3
check("R2.basis-indep SL(2,C)-invariant on Herm: <GXG^dag,GYG^dag>=<X,Y> (G parabolic, G boost)",
      all(expand(mink(G*Hx*G.H, G*Hy*G.H) - mink(Hx, Hy)) == 0 for G in (Gm, Gb)))
for arm in ARMS:
    if arm == 'C':
        Y2 = Hy*s1; X2 = Xg*s1
        Rg = lambda G, M: G*M*revC(G)
        check("R2.C pairing restricted to target Herm.sigma1 invariant under X->G X rev(G), but form there is (3,1)",
              all(expand(mink(Rg(G, X2), Rg(G, Y2)) - mink(X2, Y2)) == 0 for G in (Gm, Gb)))
    else:
        J1 = carrier(arm, Zs); K = sp.symbols('k0:8', real=True)
        J2 = carrier(arm, [K[i]+I*K[i+4] for i in range(4)])
        check(f"R2.{arm} pairing on closure target: <c(J),c(J)> = det c(J)",
              expand(mink(CLOS[arm](J1), CLOS[arm](J1)) - CLOS[arm](J1).det()) == 0)

print("=== R3 Clifford conjugation = adj; eps J^T eps^-1 = adj J ===")
check("R3.basis-indep eps J^T eps^-1 = adj J and J adj J = det J 1 on all M2(C)",
      Z0(eps*P.T*eps.inv() - adj(P)) and Z0(P*adj(P) - P.det()*eye(2)))
def blades(g):
    g1, g2, g3 = g
    return [(eye(2), 0), (g1, 1), (g2, 1), (g3, 1), (g1*g2, 2), (g1*g3, 2), (g2*g3, 2), (g1*g2*g3, 3)]
GEN = {'A': [s1, s2, s3], 'D': [s1, s2, s3], 'B': [s1, I*s2, I*s3], 'C': [s1, I*s2, I*s3], 'E': [s1, I*s2, I*s3]}
for arm in ARMS:
    bl = blades(GEN[arm])
    ccsign = lambda k: 1 if k in (0, 3) else -1
    ok = all(Z0(adj(B) - ccsign(k)*B) for B, k in bl)
    sq = [sp.simplify((g*g)[0, 0]) for g in GEN[arm]]
    check(f"R3.{arm} Clifford conjugation (flip grades 1,2) of the arm's Clifford structure Cl{tuple(sq)} = adj on all 8 blades", ok)

print("=== R4 reversion <-> dagger ===")
for arm in ARMS:
    bl = blades(GEN[arm]); rsign = lambda k: 1 if k in (0, 1) else -1
    if arm in 'AD':
        check(f"R4.{arm} Cl(3,0) reversion (flip grades 2,3) = dagger on all 8 blades",
              all(Z0(B.H - rsign(k)*B) for B, k in bl))
    else:
        okrev = all(Z0(revC(B) - rsign(k)*B) for B, k in bl)
        okdag = not Z0((I*s2).H - I*s2)
        check(f"R4.{arm} Cl(1,2) reversion = sigma1 X^dag sigma1 on all 8 blades, and != dagger (rev(i sigma2)=i sigma2, dagger gives -i sigma2)",
              okrev and okdag)
# E: on its own real span reversion = adj
JE = carrier('E', list(a))
check("R4.E on E's real span (even subalgebra) reversion = adj, dagger differs ((-sigma3)^dag=-sigma3)",
      Z0(revC(JE) - adj(JE)) and not Z0(JE.H - adj(JE)))
JB = carrier('B', list(a))
check("R4.B on B's real span (grades 0+1) reversion = identity, so JJ^dag is not J rev J", Z0(revC(JB) - JB))

print("=== R5 H^3 observers; boosts change the trace, keep det ===")
u = eye(2); ub = Gb*u*Gb.H
check("R5.basis-indep u=1 in H^3; boost u->GuG^dag stays in H^3 (det 1, tr>0) with tr changed 2 -> 17/4",
      ub.det() == 1 and tr(ub) == Rational(17, 4))
for arm in 'ABDE':
    J1 = carrier(arm, [1, 0, 0, 0])  # Z=(1,0,0,0) is J=1 in every arm
    X1 = CLOS[arm](J1); X2 = CLOS[arm](Gb*J1)
    check(f"R5.{arm} Born weight 1/2 tr c changes under boost J->GJ (1 -> 17/8), det c invariant (=1)",
          tr(X1)/2 == 1 and tr(X2)/2 == Rational(17, 8) and X1.det() == X2.det() == 1)
# C: observer sheet and closure sheet incompatible
Jrot = carrier('C', [1, 0, 0, 0]) - I*s3   # J = 1 - i sigma3 written in C's units: Z=(1,0,0,-1)
Jrot = carrier('C', [1, 0, 0, -1])
Xr = CLOS['C'](Jrot)
check("R5.C closure takes values with det>=0 on the (3,1) target, the det>0 side of a (3,1) form (no future cone); e.g. c(1)=1 but c(i sigma2)=-1: both det=1, opposite tr -> no H^3/Klein structure",
      CLOS['C'](eye(2)).det() == 1 and c_iz2.det() == 1 and tr(CLOS['C'](eye(2)))*tr(c_iz2) < 0)

print("=== R6 SL(2,C) acts through SO+(1,3) ===")
eta = sp.diag(1, -1, -1, -1)
def Lam(G):
    return Matrix(4, 4, lambda m, n: sp.simplify(tr(SIG[m]*G*SIG[n]*G.H)/2))
for G in (Gm, Gb, Gm*Gb):
    L = Lam(G)
    check(f"R6.basis-indep Lambda(G) in SO+(1,3) for G={list(G)} (L^T eta L=eta, det 1, L00>=1); Lambda(-G)=Lambda(G)",
          sp.simplify(L.T*eta*L - eta) == zeros(4) and sp.simplify(L.det()) == 1 and L[0, 0] >= 1 and Lam(-G) == L)
check("R6.basis-indep det(GXG^dag) = |det G|^2 det X (generic G)",
      expand((P*Xg*P.H).det() - P.det()*conjugate(P.det())*Xg.det()) == 0)
for arm in 'ABDE':
    J1 = carrier(arm, Zs)
    check(f"R6.{arm} equivariance c(GJ) = G c(J) G^dag (left action on carrier -> congruence on closure)",
          Z0(CLOS[arm](Gm*J1) - Gm*CLOS[arm](J1)*Gm.H))
J1 = carrier('C', Zs)
check("R6.C c(GJ) = G c(J) rev(G) (twisted action, not congruence; on c.sigma1 it is congruence, image SO(3,1) of the (3,1) form)",
      Z0(CLOS['C'](Gm*J1) - Gm*CLOS['C'](J1)*revC(Gm)) and not Z0(CLOS['C'](Gm*J1) - Gm*CLOS['C'](J1)*Gm.H))

print("=== R7 carrier's own quadratic form det J in Z-coordinates (distinct from det on closure target) ===")
EXP = {'A': (z[0]**2+z[1]**2+z[2]**2+z[3]**2, (4, 0)),
       'B': (z[0]**2-z[1]**2+z[2]**2+z[3]**2, (3, 1)),
       'C': (z[0]**2-z[1]**2+z[2]**2+z[3]**2, (3, 1)),
       'D': (z[0]**2-z[1]**2-z[2]**2-z[3]**2, (1, 3)),
       'E': (z[0]**2-z[1]**2-z[2]**2+z[3]**2, (2, 2))}
for arm in ARMS:
    dJ = expand(carrier(arm, z).det()); want, sg = EXP[arm]
    check(f"R7.{arm} det J = {want}; real-Z signature {sg}", expand(dJ - want) == 0 and real_sig(dJ.subs(dict(zip(z, a))), list(a)) == sg)
for arm in ARMS:
    J1 = carrier(arm, Zs)
    check(f"R7.{arm} link: det(closure) = |det J|^2 (complex form -> its modulus squared; closure-target signature not inherited)",
          expand(CLOS[arm](J1).det() - expand(J1.det()*conjugate(J1.det()))) == 0)
# Boltzmann (real-Z) branch
for arm in 'ABDE':
    J1 = carrier(arm, list(a)); X = CLOS[arm](J1)
    lands_obs = Z0(X - J1.det()*eye(2))
    if arm == 'A':
        check("R7.A real Z (Boltzmann branch): JJ^dag = (sum Z^2) 1, state = observer, v=0; never pure (form definite)", lands_obs)
    else:
        null = {'B': [1, 1, 0, 0], 'D': [1, 1, 0, 0], 'E': [1, 1, 0, 0]}[arm]
        Jn = carrier(arm, null)
        check(f"R7.{arm} real Z does NOT force JJ^dag = det J 1; real Z={null} gives a rank-one (pure) closure",
              (not lands_obs) and Jn.det() == 0 and Jn != zeros(2) and CLOS[arm](Jn).det() == 0)

print("=== R8 det(iX) = -det X ===")
check("R8.basis-indep det(iX) = -det X on all M2(C); on iHerm: det(y0 i1 + y.(-i sigma)) = -(y0)^2+|y|^2",
      expand((I*P).det() + P.det()) == 0 and
      expand((I*(t*s0) + x*(-I*s1)+y*(-I*s2)+w*(-I*s3)).det() - (-t**2+x**2+y**2+w**2)) == 0)
for arm in ARMS:
    antiH = [k for k in range(1, 4) if Z0(UNITS[arm][k].H + UNITS[arm][k])]
    want = {'A': [1, 2, 3], 'B': [2, 3], 'C': [2, 3], 'D': [], 'E': [3]}[arm]
    check(f"R8.{arm} carrier units in su(2) (anti-Hermitian): indices {want} (paper's 'e_j span the generator slice' holds iff all of 1,2,3)",
          antiH == want)

print("=== R9 Killing form ===")
# gl(2) complex Killing via ad on basis E11,E12,E21,E22
Eb = [Matrix(2, 2, lambda i, j: 1 if (i, j) == (p, q) else 0) for p in range(2) for q in range(2)]
vec = lambda M: Matrix([M[0, 0], M[0, 1], M[1, 0], M[1, 1]])
def adm(A): return Matrix.hstack(*[vec(A*E - E*A) for E in Eb])
kap = lambda A, B: (adm(A)*adm(B)).trace()
prime = lambda A: A - tr(A)/2*eye(2)
check("R9.basis-indep kappa(A,B)=tr(ad A ad B) = 4 tr(A'B') on gl(2,C), centre in kernel",
      expand(kap(P, Q) - 4*tr(prime(P)*prime(Q))) == 0 and expand(kap(eye(2), Q)) == 0)
Xs = Matrix(2, 2, sp.symbols('r0:4'))
br = lambda A, B: A*B - B*A
check("R9.basis-indep ad-invariance kappa([X,A],B)+kappa(A,[X,B]) = 0",
      expand(kap(br(Xs, P), Q) + kap(P, br(Xs, Q))) == 0)
# real Killing form of sl(2,C)_R
RB = [s1, s2, s3, I*s1, I*s2, I*s3]
def rcoords(M):
    c = [tr(M*S)/2 for S in (s1, s2, s3)]
    return [re(sp.expand(ci)) for ci in c] + [im(sp.expand(ci)) for ci in c]
def adR(A): return Matrix.hstack(*[Matrix(rcoords(br(A, E))) for E in RB])
KR = Matrix(6, 6, lambda i, j: (adR(RB[i])*adR(RB[j])).trace())
K8 = Matrix(6, 6, lambda i, j: 8*re(tr(RB[i]*RB[j])))
ev = KR.eigenvals()
check("R9.basis-indep real Killing form of sl(2,C)_R = 8 Re tr(AB), signature (3,3): boosts sigma_j +16, rotations i sigma_j -16",
      KR == K8 and KR == sp.diag(16, 16, 16, -16, -16, -16))
for arm in ARMS:
    trl = [k for k in range(1, 4)]
    vals = [8*re(tr(UNITS[arm][k]*UNITS[arm][k])) for k in trl]
    want = {'A': [-16]*3, 'B': [16, -16, -16], 'C': [16, -16, -16], 'D': [16]*3, 'E': [16, 16, -16]}[arm]
    check(f"R9.{arm} real Killing on the arm's traceless units e1..e3: {want} (form itself unchanged; which units are rotations/boosts changes)",
          vals == want)

print("=== R10 three readouts on one line; Killing reads Bloch radius = Born at rank one ===")
check("R10.basis-indep det X = 1/4 (tr X)^2 + 1/8 kappa(iX,iX) holds identically on ALL of M2(C)",
      expand(P.det() - tr(P)**2/4 - kap(I*P, I*P)/8) == 0)
for arm in 'ABDE':
    J1 = carrier(arm, Zs); X = CLOS[arm](J1)
    hc = herm_coords(X)
    r2 = sum(c**2 for c in hc[1:])
    ok1 = expand(X.det() - tr(X)**2/4 - kap(I*X, I*X)/8) == 0
    ok2 = expand(-kap(I*X, I*X)/8 - r2) == 0
    nullZ = {'A': [1, I, 0, 0], 'B': [1, 1, 0, 0], 'D': [1, 1, 0, 0], 'E': [1, 1, 0, 0]}[arm]
    Xn = CLOS[arm](carrier(arm, nullZ))
    ok3 = Xn.det() == 0 and sp.simplify(-kap(I*Xn, I*Xn)/8 - tr(Xn)**2/4) == 0 and Xn != zeros(2)
    check(f"R10.{arm} closure: identity holds, -kappa/8 = |x|^2 >= 0 (sum of squares), rank one Z={nullZ}: |x|^2 = (tr/2)^2 (Bloch radius 1)",
          ok1 and ok2 and ok3)
# C
J1 = carrier('C', Zs); X = CLOS['C'](J1)
ok1 = expand(X.det() - tr(X)**2/4 - kap(I*X, I*X)/8) == 0
Xr = CLOS['C'](Jrot)
check("R10.C identity holds algebraically, but -kappa(iX,iX)/8 is not a squared radius: J=1-i sigma3 (Z=(1,0,0,-1)) gives c=diag(-2i,2i), -kappa/8 = -4 < 0",
      ok1 and sp.simplify(-kap(I*Xr, I*Xr)/8) < 0)
print("    R10.C detail: c(1 - i sigma3) =", list(Xr), " -kappa/8 =", sp.simplify(-kap(I*Xr, I*Xr)/8))

print("=== R11 positivity of reversion: <x rev x>_0 = sum_A (prod e_i^2) x_A^2 ===")
xs = sp.symbols('x0:8', real=True)
for arm in ARMS:
    bl = blades(GEN[arm]); X = sum((xs[k]*bl[k][0] for k in range(8)), zeros(2))
    rv = (lambda M: M.H) if arm in 'AD' else revC
    sq = [(g*g)[0, 0] for g in GEN[arm]]
    signs = [1, sq[0], sq[1], sq[2], sq[0]*sq[1], sq[0]*sq[2], sq[1]*sq[2], sq[0]*sq[1]*sq[2]]
    # sign rule for <x rev x>_0: rev(B)B = prod e_i^2 for blade e_{i1..ik}
    formula = sum(signs[k]*xs[k]**2 for k in range(8))
    lhs = expand(re(tr(X*rv(X))/2))
    sig = (signs.count(1), signs.count(-1))
    want = (8, 0) if arm in 'AD' else (4, 4)
    check(f"R11.{arm} 1/2 Re tr(x rev x) = sum (prod e_i^2) x_A^2, signature {want} ({'positive definite' if want==(8,0) else 'indefinite: rev not positive'})",
          expand(lhs - formula) == 0 and sig == want)
# real-span restriction: positivity form vs carrier det form
for arm in ARMS:
    J1 = carrier(arm, list(a)); rv = (lambda M: M.H) if arm in 'AD' else revC
    q = expand(re(tr(J1*rv(J1))/2))
    want = {'A': (4, 0), 'B': (2, 2), 'C': (2, 2), 'D': (4, 0), 'E': (2, 2)}[arm]
    check(f"R11.{arm} reversion norm on the arm's real-Z slice has signature {want} (compare carrier det form R7)", real_sig(q, list(a)) == want)
# B: closure JJ^dag positive though Cl(1,2) reversion is not
J1 = carrier('B', Zs)
check("R11.B positivity of JJ^dag (1/2 tr = sum|Z|^2) comes from dagger = Cl(3,0) reversion, not Cl(1,2) reversion",
      expand(tr(J1*J1.H)/2 - sum(a[k]**2+b[k]**2 for k in range(4))) == 0)
J1 = carrier('C', [0, 0, 1, 0])
check("R11.C 1/2 tr(J rev J) is not the channel sum: Z=(0,0,1,0) gives -1 while sum|Z|^2 = 1", tr(J1*revC(J1))/2 == -1)

n = sum(RES); m = len(RES) - n
print(f"\n{n} PASS / {m} FAIL")
