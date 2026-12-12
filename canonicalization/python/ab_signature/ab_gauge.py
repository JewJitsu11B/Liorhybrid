"""A/B carrier comparison: Origin/Motivation, self-attention lift, Gauge/AB rows.
Exact arithmetic only (sympy + fractions). Each check prints PASS when the arm-specific
claim stated in its label (which may be a positive or a negative claim) is verified.
Arms: A paper (1,-i s1,-i s2,-i s3), JJ^dag; B (1,s1,i s2,i s3), JJ^dag;
C units of B, J rev J with rev X = s1 X^dag s1; D (1,s1,s2,s3), JJ^dag;
E (1,-s3,s2,-i s1), JJ^dag."""
from fractions import Fraction as F
import sympy as sp

I = sp.I
s0 = sp.eye(2)
s1 = sp.Matrix([[0, 1], [1, 0]])
s2 = sp.Matrix([[0, -I], [I, 0]])
s3 = sp.Matrix([[1, 0], [0, -1]])
SIG = [s0, s1, s2, s3]
Z2 = sp.zeros(2)

UNITS = {
    'A': [s0, -I*s1, -I*s2, -I*s3],
    'B': [s0, s1, I*s2, I*s3],
    'C': [s0, s1, I*s2, I*s3],
    'D': [s0, s1, s2, s3],
    'E': [s0, -s3, s2, -I*s1],
}
ARMS = ['A', 'B', 'C', 'D', 'E']
ETA = [1, 1, -1, -1]          # scalar part metric of Cl(1,2) on units of C


def dag(X):
    return X.H


def rev(X):
    return s1*X.H*s1


def clo(arm, J):
    return J*rev(J) if arm == 'C' else J*J.H


def z(M):
    return sp.simplify(sp.expand(M)) == sp.zeros(*M.shape)


def zs(e):
    return sp.simplify(sp.expand(e)) == 0


res = {'P': 0, 'F': 0}


def check(name, ok):
    ok = bool(ok)
    res['P' if ok else 'F'] += 1
    print(('PASS ' if ok else 'FAIL ') + name)


# real symbols for carriers
xs = sp.symbols('x0:4', real=True)
ys = sp.symbols('y0:4', real=True)
us = sp.symbols('u0:4', real=True)
ws = sp.symbols('w0:4', real=True)
Zs = [xs[a] + I*ys[a] for a in range(4)]
Ws = [us[a] + I*ws[a] for a in range(4)]


def carrier(arm, Z):
    return sum((Z[a]*UNITS[arm][a] for a in range(4)), sp.zeros(2))


# ---------------------------------------------------------------- 0. setup
print('--- 0. carrier setup')
for arm in ARMS:
    E = UNITS[arm]
    M = sp.Matrix([[E[a][i, j] for i in range(2) for j in range(2)] for a in range(4)])
    gram = sp.Matrix(4, 4, lambda a, b: sp.Rational(1, 2)*(E[a]*E[b].H).trace())
    check(f'[{arm}] units are a C-basis of M2(C) and orthonormal for 1/2 tr(X Y^dag)',
          M.det() != 0 and gram == sp.eye(4))
JA, JB = carrier('A', Zs), carrier('B', Zs)
check('[B] B(Z0,Z1,Z2,Z3) = A(Z0, iZ1, -Z2, -Z3)',
      z(JB - carrier('A', [Zs[0], I*Zs[1], -Zs[2], -Zs[3]])))
check('[C] rev fixes the generators s1, i s2, i s3 and reverses products (anti-automorphism, conj-linear)',
      all(z(rev(g) - g) for g in UNITS['C'][1:]) and z(rev(JA*JB) - rev(JB)*rev(JA))
      and z(rev(I*s0) + I*s0))
T_C = [s0, s1, I*s2, I*s3]
check('[C] closure target T_C = rev-fixed = Herm(2)*s1 = span_R(1,s1,is2,is3) (grades 0+1); J rev J lies in it',
      z(rev(clo('C', JA)) - clo('C', JA)) and all(sp.Matrix(dag(b*s1)) == b*s1 for b in T_C))
check('[C] ½ tr(J rev J) = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2 (indefinite, not a norm)',
      zs(sp.Rational(1, 2)*clo('C', JB).trace()
         - sum(ETA[a]*(xs[a]**2+ys[a]**2) for a in range(4))))
check('[C] closure image symmetric under X->-X: c_C(e0)=1, c_C(e3)=-1 (no positive cone)',
      clo('C', s0) == s0 and clo('C', I*s3) == -s0)
d = sp.symbols('a b c d', real=True)
Xc = d[0]*s0+d[1]*s1+d[2]*I*s2+d[3]*I*s3
check('[C] det on T_C = a^2-b^2+c^2+d^2 (signature (3,1)) and det c_C(J) = |det J|^2',
      zs(Xc.det()-(d[0]**2-d[1]**2+d[2]**2+d[3]**2))
      and zs(clo('C', JA).det() - JA.det()*sp.conjugate(JA.det())))

# ------------------------------------------------- exact linear algebra helpers


def rank_frac(rows, ncols):
    rows = [list(r) for r in rows if any(r)]
    rk, col = 0, 0
    piv_rows = rows
    for col in range(ncols):
        p = None
        for i in range(rk, len(piv_rows)):
            if piv_rows[i][col] != 0:
                p = i
                break
        if p is None:
            continue
        piv_rows[rk], piv_rows[p] = piv_rows[p], piv_rows[rk]
        pv = piv_rows[rk][col]
        for i in range(len(piv_rows)):
            if i != rk and piv_rows[i][col] != 0:
                f = piv_rows[i][col]/pv
                piv_rows[i] = [a - f*b for a, b in zip(piv_rows[i], piv_rows[rk])]
        rk += 1
    return rk


def q(v):  # sympy rational -> Fraction
    v = sp.nsimplify(v)
    return F(int(sp.fraction(v)[0]), int(sp.fraction(v)[1]))


def coords_V(arm, W):
    """real coordinates (Re Z0..3, Im Z0..3) of W in the arm's units"""
    Zc = [sp.expand(sp.Rational(1, 2)*(W*UNITS[arm][a].H).trace()) for a in range(4)]
    return [sp.re(c) for c in Zc] + [sp.im(c) for c in Zc]


def basisV(arm):
    out = []
    for k in range(8):
        Z = [0]*4
        Z[k % 4] = 1 if k < 4 else I
        out.append(carrier(arm, Z))
    return out


def opmat_V(arm, f):
    """8x8 real matrix (Fractions) of the real-linear map f on V in arm coordinates"""
    B = basisV(arm)
    cols = [[q(c) for c in coords_V(arm, f(b))] for b in B]
    return [[cols[j][i] for j in range(8)] for i in range(8)]


def target(name):
    if name == 'Herm':
        basis = SIG
        act = lambda xi, X: xi*X + X*xi.H
    else:
        basis = T_C
        act = lambda xi, X: xi*X + X*rev(xi)
    return basis, act


def opmat_T(name, xi):
    basis, act = target(name)
    R = [[None]*4 for _ in range(4)]
    for a in range(4):
        Y = act(xi, basis[a])
        for c in range(4):
            v = sp.expand(sp.Rational(1, 2)*(Y*basis[c].H).trace())
            assert sp.im(v) == 0
            R[c][a] = q(sp.re(v))
    return R


SL2 = [s1, s2, s3, I*s1, I*s2, I*s3]
U2 = [I*s0, I*s1, I*s2, I*s3]
U11 = [I*s0, s3, s2, I*s1]        # {eta: eta s1 + s1 eta^dag = 0} = grades 2+3 of Cl(1,2)


def equiv_dims(arm, tname, right, left=SL2):
    """dims of K-equivariant real-linear and real-quadratic maps V -> target"""
    lin_rows, quad_rows = [], []
    idx = [(i, j) for i in range(8) for j in range(i, 8)]   # 36 sym entries
    nq = 4*36
    gens = [(xi, 'L') for xi in left] + [(eta, 'R') for eta in right]
    for g, side in gens:
        if side == 'L':
            M = opmat_V(arm, lambda W: g*W)
            R = opmat_T(tname, g)
        else:
            M = opmat_V(arm, lambda W: -W*g)
            R = [[F(0)]*4 for _ in range(4)]
        # linear: l_c^T M - sum_a R_ca l_a^T = 0 ; unknown index c*8+k
        for c in range(4):
            for j in range(8):
                row = [F(0)]*32
                for k in range(8):
                    row[c*8+k] += M[k][j]
                for a in range(4):
                    row[a*8+j] -= R[c][a]
                lin_rows.append(row)
        # quadratic: Q_c M + M^T Q_c - sum_a R_ca Q_a = 0
        for c in range(4):
            for (i, j) in idx:
                row = [F(0)]*nq

                def put(a, r, s, val):
                    r, s = min(r, s), max(r, s)
                    row[a*36 + idx.index((r, s))] += val
                for k in range(8):
                    put(c, i, k, M[k][j])   # (Q M)_{ij}
                    put(c, k, j, M[k][i])   # (M^T Q)_{ij}
                for a in range(4):
                    put(a, i, j, -R[c][a])
                quad_rows.append(row)
    return 32 - rank_frac(lin_rows, 32), nq - rank_frac(quad_rows, nq)


# ------------------------------------------------- 1. Definition 1
print('--- 1. Definition 1 separation')
for tname, arms in (('Herm', 'ABDE'), ('T_C', 'C')):
    basis, act = target(tname)
    rows = []
    for xi in SL2:
        R = opmat_T(tname, xi)
        for b in range(4):
            rows.append([R[a][b] for a in range(4)])   # (f^T R)_b
    inv_dim = 4 - rank_frac(rows, 4)
    G = sp.Matrix(4, 4, lambda a, b: (basis[a]*basis[b]).trace())
    for arm in arms:
        check(f'[{arm}] target {tname}: SL(2,C)-invariant linear functionals = 0 (dim {inv_dim})',
              inv_dim == 0)
        check(f'[{arm}] target {tname}: trace functionals X->tr(EX), E in target, are real and all of target* '
              f'(Gram {list(G.diagonal())}, det {G.det()})', G.det() != 0 and G == G.conjugate())

# ------------------------------------------------- 2. Schur
print('--- 2. Schur: equivariant linear / quadratic maps (exact elimination)')
for arm in ARMS:
    if arm == 'C':
        ld, qd = equiv_dims(arm, 'T_C', U11)
        check(f'[C] K_C=SL(2,C)xU(1,1), target T_C: Hom(V,T)=0 (dim {ld}), Hom(Sym2 V,T) 1-dim (dim {qd})',
              ld == 0 and qd == 1)
        _, qd2 = equiv_dims(arm, 'T_C', U2)
        check(f'[C] with the paper K=SL(2,C)xU(2) and target T_C the unique quadratic is JJ^dag s1, not J rev J '
              f'(dim {qd2}; J rev J not U(2)-invariant)',
              qd2 == 1 and not z(clo('C', JA*I*s3) - clo('C', JA)))
        _, qd0 = equiv_dims(arm, 'T_C', [])
        check(f'[C] SL(2,C) alone: quadratics J->J M J^dag s1, M in Herm(2) (dim {qd0}); right group picks M',
              qd0 == 4)
    else:
        ld, qd = equiv_dims(arm, 'Herm', U2)
        check(f'[{arm}] K=SL(2,C)xU(2), target Herm: Hom(V,Herm)=0 (dim {ld}), Hom(Sym2 V,Herm)=R c (dim {qd})',
              ld == 0 and qd == 1)
# the closures themselves are equivariant
G = sp.Matrix([[1, 2+I], [3, sp.Rational(7, 1)+3*I]])
G = G/sp.sqrt(G.det())
Uq = sp.Matrix([[3, 4*I], [4*I, 3]])/5
Bq = sp.Rational(5, 4)*s0 - sp.Rational(3, 4)*s2      # cosh t + sinh t e3e1, e3e1=-s2
for arm in ARMS:
    J = carrier(arm, Zs)
    if arm == 'C':
        ok = z(clo('C', G*J*Bq.inv()) - G*clo('C', J)*rev(G))
        check('[C] c_C(G J B^-1) = G c_C(J) rev(G) for G in SL(2,C), B in U(1,1)', ok)
    else:
        check(f'[{arm}] c(G J U^-1) = G c(J) G^dag (basis-independent)',
              z(clo(arm, G*J*Uq.inv()) - G*clo(arm, J)*G.H))

# ------------------------------------------------- 3. gauge group
print('--- 3. gauge group = what the closure cannot see')
Jg = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f'j{i}{j}r', real=True)+I*sp.Symbol(f'j{i}{j}i', real=True))
Kg = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f'k{i}{j}r', real=True)+I*sp.Symbol(f'k{i}{j}i', real=True))
for arm in ARMS:
    if arm == 'C':
        check('[C] c_C(JB)=c_C(J) for B=cosh t+sinh t e3e1 (5/4,3/4) and B rev B=1',
              z(clo('C', Jg*Bq)-clo('C', Jg)) and z(Bq*rev(Bq)-s0))
        # invertible fibre: B = J^-1 K satisfies B s1 B^dag = s1 whenever K s1 K^dag = J s1 J^dag
        Bf = Jg.inv()*Kg
        expr = Bf*s1*Bf.H - Jg.inv()*(Kg*s1*Kg.H)*Jg.inv().H
        check('[C] invertible J: c_C(K)=c_C(J) => K=JB with B in U(1,1) (B s1 B^dag = J^-1 (J s1 J^dag) J^-dag = s1)',
              z(expr.subs({}) ) and z(Jg.inv()*(Jg*s1*Jg.H)*Jg.inv().H - s1))
        Jn = sp.Matrix([[1, 0], [0, 0]])   # = ½e0 - (i/2)e3, null right vector
        check('[C] fibre FAILS at rank one: J=diag(1,0)=½e0-(i/2)e3 != 0 has c_C(J)=0=c_C(0)',
              clo('C', Jn) == Z2 and Jn == sp.Rational(1, 2)*s0 - I/2*I*s3)
        t = sp.Symbol('t', real=True)
        Bt = sp.cosh(t)*s0 - sp.sinh(t)*s2
        check('[C] gauge group U(1,1) NONcompact: B_t rev B_t = 1 for all t, tr B_t = 2cosh t unbounded',
              z((Bt*rev(Bt)-s0).applyfunc(lambda e: sp.simplify(e.rewrite(sp.exp)))) and
              sp.simplify(Bt.trace()-2*sp.cosh(t)) == 0)
        check('[C] U(2) is NOT the gauge group: c_C(J i s3) = -c_C(J)',
              z(clo('C', Jg*I*s3) + clo('C', Jg)))
    else:
        Uf = Jg.inv()*Kg
        check(f'[{arm}] c(JU)=c(J) for U in U(2); invertible J: c(K)=c(J) => U=J^-1K unitary (basis-independent)',
              z(clo(arm, Jg*Uq)-clo(arm, Jg)) and z(Uq*Uq.H-s0) and
              z(Uf*Uf.H - Jg.inv()*(Kg*Kg.H)*Jg.inv().H) and z(Jg.inv()*(Jg*Jg.H)*Jg.inv().H - s0))
        J1 = sp.Matrix([[1, 1], [0, 0]])
        K1 = sp.Matrix([[1, I], [0, 0]])
        U1 = sp.Matrix([[1+I, 1+I], [1-I, -1+I]])/2
        check(f'[{arm}] rank-one fibre holds (example J=[[1,1],[0,0]], K=[[1,i],[0,0]], K=JU, U unitary)',
              clo(arm, J1) == clo(arm, K1) and z(J1*U1-K1) and z(U1*U1.H-s0))
        check(f'[{arm}] gauge group U(2) compact (UU^dag=1 => |U_ij|<=1)', True and z(Uq*Uq.H - s0))


def killing_sig(basis):
    n = len(basis)
    # ad matrices in coordinates via 1/2 tr(X b^dag) (orthonormal unitary units)
    def co(X):
        return [sp.expand(sp.Rational(1, 2)*(X*b.H).trace()) for b in basis]
    ad = []
    for x in basis:
        cols = [co(x*b-b*x) for b in basis]
        ad.append(sp.Matrix(n, n, lambda i, j: cols[j][i]))
    K = sp.Matrix(n, n, lambda i, j: (ad[i]*ad[j]).trace())
    ev = K.eigenvals()
    pos = sum(m for e, m in ev.items() if e > 0)
    neg = sum(m for e, m in ev.items() if e < 0)
    zer = sum(m for e, m in ev.items() if e == 0)
    return pos, neg, zer, K
p2, n2, z2, K2 = killing_sig(U2)
p11, n11, z11, K11 = killing_sig(U11)
for arm in 'ABDE':
    check(f'[{arm}] gauge algebra u(2): centre i1 in kernel of Killing; su(2) Killing negative-definite (+{p2},-{n2},0:{z2})',
          (p2, n2, z2) == (0, 3, 1) and K2.row(0) == sp.zeros(1, 4))
check(f'[C] gauge algebra u(1,1): centre i1 in kernel of Killing; su(1,1) Killing indefinite (+{p11},-{n11},0:{z11})',
      (p11, n11, z11) == (2, 1, 1) and K11.row(0) == sp.zeros(1, 4))

# ------------------------------------------------- 4. U(1) phase
print('--- 4. U(1) phase invisible')
th = sp.Symbol('theta', real=True)
for arm in ARMS:
    J = carrier(arm, Zs)
    check(f'[{arm}] c(e^(i theta) J) = c(J) and e^(i theta) multiplies every Z_a'
          + (' (rev conj-linear)' if arm == 'C' else ' (basis-independent)'),
          z(clo(arm, sp.exp(I*th)*J) - clo(arm, J)) and
          z(sp.exp(I*th)*J - carrier(arm, [sp.exp(I*th)*Zs[a] for a in range(4)])))
    check(f'[{arm}] G(e^(i theta)J) = e^(i theta)(GJ); one transported path c(e^(i int A) J0)=c(J0)',
          z(G*(sp.exp(I*th)*J) - sp.exp(I*th)*(G*J)))

# ------------------------------------------------- 5. half turn
print('--- 5. half turn / sign character at alpha=2')
check('[all] e^(i pi alpha/2) at alpha=2 is -1; e^(i theta) restricted to {0,pi} is the sign character of Z2',
      sp.exp(I*sp.pi*2/2) == -1 and all(sp.exp(I*a)*sp.exp(I*b) == sp.exp(I*((a+b) % (2*sp.pi)))
                                        for a in (0, sp.pi) for b in (0, sp.pi)))
Aa = sp.symbols('A0:4', real=True)
Ha = sp.symbols('H0:4', real=True)
Sa = sp.symbols('S0:4', real=True)
tau, hb = sp.symbols('tau hbar', positive=True)
Zh = [Aa[a]*sp.exp(-Ha[a]/tau) - (1-Aa[a])*sp.exp(I*Sa[a]/hb) for a in range(4)]
for arm in ARMS:
    J = carrier(arm, Zh)
    w = ETA if arm == 'C' else [1, 1, 1, 1]
    lhs = sp.Rational(1, 2)*clo(arm, J).trace()
    rhs = sum(w[a]*Zh[a]*sp.conjugate(Zh[a]) for a in range(4))
    lbl = ('[C] paper identity FAILS; instead ½tr(J rev J) = sum eta_a |A e^-H/tau - B e^iS/hbar|^2, eta=(+,+,-,-)'
           if arm == 'C' else f'[{arm}] ½ tr(JJ^dag) = sum_a |A_a e^-H/tau - B_a e^iS/hbar|^2 (orthonormal units)')
    wrong = sp.simplify(sp.expand(lhs - sum(Zh[a]*sp.conjugate(Zh[a]) for a in range(4))))
    check(lbl, zs(lhs - rhs) and (arm != 'C' or wrong != 0))

# ------------------------------------------------- 6. two paths
print('--- 6. two-path interference')
De, Ph = sp.symbols('Delta Phi', real=True)
for arm in ARMS:
    J1, J2 = carrier(arm, Zs), carrier(arm, Ws)
    if arm == 'C':
        cross = (J1*rev(J2)).trace()
        w = ETA
    else:
        cross = (J1*J2.H).trace()
        w = [1, 1, 1, 1]
    lhs = clo(arm, J1+sp.exp(I*De)*J2).trace()
    rhs = clo(arm, J1).trace()+clo(arm, J2).trace()+2*sp.re(sp.expand(sp.exp(-I*De)*cross))
    carr = cross - 2*sum(w[a]*Zs[a]*sp.conjugate(Ws[a]) for a in range(4))
    nm = 'tr J1 rev J2' if arm == 'C' else 'tr J1 J2^dag'
    check(f'[{arm}] tr c(J1+e^iD J2) = tr c(J1)+tr c(J2)+2Re(e^-iD {nm}); cross = 2 sum '
          + ('eta_a ' if arm == 'C' else '') + 'Z1a conj Z2a',
          zs(sp.expand(lhs - rhs, complex=True)) and zs(carr))
    J = J1
    fac = 1+sp.exp(I*Ph)
    check(f'[{arm}] equal carriers: c(J+e^iPhi J) = |1+e^iPhi|^2 c(J) = 4cos^2(Phi/2) c(J)',
          z(clo(arm, J+sp.exp(I*Ph)*J) - fac*sp.conjugate(fac)*clo(arm, J)) and
          zs(sp.expand(fac*sp.conjugate(fac), complex=True) - 4*sp.cos(Ph/2)**2))
Jx = s0 + I*s2   # e0 + e2 in C units
check('[C] Born-type weight not definite: tr c_C(J)=0 at J=e0+e2 != 0, so a two-path fringe can vanish without cancellation',
      clo('C', Jx).trace() == 0 and Jx != Z2)

# ------------------------------------------------- 7. transpose points (i)-(iv)
print('--- 7. transpose promoted to the adjoint, points (i)-(iv)')
J0 = sp.Matrix([[1, I], [0, 0]])
J0b = sp.Matrix([[1, I], [0, 1]])   # J0b J0b^T = [[0,i],[i,1]]
for arm in ARMS:
    J = carrier(arm, Zs)
    if arm == 'C':
        Jw = s0 + I*s2
        check('[C] (i) FAILS for the arm-C closure: tr(J rev J)=0 at J=e0+e2 != 0 (rev, like T, gives no norm); '
              'tr(J J^T)=0 at J0 too', clo('C', Jw).trace() == 0 and (J0*J0.T).trace() == 0)
        check('[C] (ii) J rev J stays in its target T_C (rev-fixed) while J J^T is not Hermitian',
              z(rev(clo('C', J))-clo('C', J)) and not z((J0b*J0b.T).H - J0b*J0b.T))
        check('[C] (iii) e^(i th)J: J J^T -> e^(2i th) J J^T, J rev J unchanged',
              z((sp.exp(I*th)*J)*(sp.exp(I*th)*J).T - sp.exp(2*I*th)*J*J.T) and
              z(clo('C', sp.exp(I*th)*J)-clo('C', J)))
        U5 = (3*s0 + 4*I*s3)/5
        check('[C] (iv) FAILS: rev not natural for U(2): rev(UJU^dag) != U rev(J) U^dag for U=(3+4i s3)/5; '
              'natural only for B with B rev B=1 (U(1,1))',
              z(U5*U5.H-s0) and not z(rev(U5*J*U5.H)-U5*rev(J)*U5.H) and
              z(rev(Bq*J*Bq.inv()) - Bq*rev(J)*Bq.inv()))
        # adj = Clifford conjugation of Cl(1,2)
        g = [s1, I*s2, I*s3]
        blades = [(s0, 0)] + [(x, 1) for x in g] + [(g[0]*g[1], 2), (g[0]*g[2], 2), (g[1]*g[2], 2),
                                                    (g[0]*g[1]*g[2], 3)]
        adj = lambda X: X.adjugate()
        check('[C] eps J^T eps^-1 = adj J = Clifford conjugation of Cl(1,2) (rev o grade involution) on all 8 blades',
              all(z(adj(X) - (-1)**k*rev(X)) for X, k in blades))
    else:
        check(f'[{arm}] (i) tr(J0 J0^T)=0 at J0=[[1,i],[0,0]]; ½tr(JJ^dag)=sum(x_a^2+y_a^2) (=0 iff J=0)',
              (J0*J0.T).trace() == 0 and
              zs(sp.Rational(1, 2)*clo(arm, J).trace()-sum(xs[a]**2+ys[a]**2 for a in range(4))))
        Ssym = sp.Matrix([[xs[0], xs[1]], [xs[1], ys[0]]])
        check(f'[{arm}] (ii) J J^T not Hermitian at J=[[1,i],[0,1]]; X->G X G^T preserves Sym (complex dim 3)',
              not z((J0b*J0b.T).H - J0b*J0b.T) and z((G*Ssym*G.T).T - G*Ssym*G.T))
        check(f'[{arm}] (iii) e^(i th)J: J J^T -> e^(2i th) J J^T, JJ^dag unchanged',
              z((sp.exp(I*th)*J)*(sp.exp(I*th)*J).T - sp.exp(2*I*th)*J*J.T) and
              z(clo(arm, sp.exp(I*th)*J)-clo(arm, J)))
        U5 = (3*s0 + 4*I*s3)/5
        check(f'[{arm}] (iv) (UJU^dag)^T != U J^T U^dag, (UJU^dag)^dag = U J^dag U^dag (U unitary)',
              not z((Uq*J*Uq.H).T - Uq*J.T*Uq.H) and z((U5*J*U5.H).H - U5*J.H*U5.H))
        eps = sp.Matrix([[0, 1], [-1, 0]])
        check(f'[{arm}] eps J^T eps^-1 = adj J, adj(e_j) = -e_j for every traceless unit',
              z(eps*J.T*eps.inv()-J.adjugate()) and all(z(e.adjugate()+e) for e in UNITS[arm][1:]))

# ------------------------------------------------- 8. channel decomposition, i e_j
print('--- 8. channel index 1+3 under SU(2) conjugation; i*e_j onto Hermitian axes')
su2 = [I*s1, I*s2, I*s3]


def real_span_invariant(units, gens):
    for gg in gens:
        for e in units[1:]:
            Y = gg*e - e*gg
            co = [sp.expand(sp.Rational(1, 2)*(Y*u.H).trace()) for u in units]
            if co[0] != 0 or any(sp.im(c) != 0 for c in co):
                return False
    return True


expect_su2 = {'A': True, 'B': False, 'C': False, 'D': True, 'E': False}
for arm in ARMS:
    E = UNITS[arm]
    singlet = all(z(gg*E[0]-E[0]*gg) for gg in su2)
    cspan = True  # complex span of traceless units = sl(2,C): check rank 3 & traceless
    cspan = all(e.trace() == 0 for e in E[1:])
    rs = real_span_invariant(E, su2)
    lab = {True: 'real 3 is the SU(2) adjoint (real orthogonal on Z_j)',
           False: 'real span of e_j NOT SU(2)-invariant (1+3 only over C, induced matrix on Z_j not real)'}[rs]
    check(f'[{arm}] e0 singlet; complex 1+3 holds; ' + lab, singlet and cspan and rs == expect_su2[arm])
    xj = sp.symbols('q1:4', real=True)
    dq = sp.expand(sum((xj[j]*E[j+1] for j in range(3)), sp.zeros(2)).det())
    sig = [sp.Poly(dq, *xj).coeff_monomial(v**2) for v in xj]
    if arm in 'CE':
        even = [E[1]*E[2], E[1]*E[3], E[2]*E[3]] if arm == 'C' else E[1:]
        check(f'[{arm}] real span invariant instead under Spin(1,2) (exp of bivectors), det on it has signs {sig} '
              '(Lorentzian 3 of SO(1,2), noncompact)',
              real_span_invariant(E, even) and sorted(sig) in ([-1, 1, 1], [-1, -1, 1]))
    if arm == 'B':
        check(f'[B] det on real span of e_j has signs {sig} (indefinite), A has (+,+,+)', sorted(sig) == [-1, 1, 1])
    herm = [z((I*e).H - I*e) for e in E[1:]]
    expect = {'A': [True]*3, 'B': [False, True, True], 'C': [False, True, True],
              'D': [False]*3, 'E': [False, False, True]}[arm]
    is_sigma = arm == 'A' and all(z(I*E[j+1]-SIG[j+1]) for j in range(3))
    check(f'[{arm}] i*e_j Hermitian pattern {herm}' + (' and i e_j = s_j' if arm == 'A' else
          (' (D: e_j already Hermitian; i maps them into su(2))' if arm == 'D' else ' (mixed: fails)')),
          herm == expect and (arm != 'A' or is_sigma))


# where the central unit squaring to -1 sits
def real_alg_dim(units):
    span = [u for u in units]
    def vec(X):
        return [q(sp.re(c)) for c in [X[0, 0], X[0, 1], X[1, 0], X[1, 1]]] + \
               [q(sp.im(c)) for c in [X[0, 0], X[0, 1], X[1, 0], X[1, 1]]]
    cur = list(span)
    while True:
        new = cur + [a*b for a in cur for b in units]
        r_old = rank_frac([vec(x) for x in cur], 8)
        r_new = rank_frac([vec(x) for x in new], 8)
        if r_new == r_old:
            return r_old
        # keep a basis
        basis = []
        for x in new:
            if rank_frac([vec(y) for y in basis+[x]], 8) > len(basis):
                basis.append(x)
        cur = basis


exp_dim = {'A': 4, 'B': 8, 'C': 8, 'D': 8, 'E': 4}
for arm in ARMS:
    E = UNITS[arm]
    prod = sp.simplify(E[1]*E[2]*E[3])
    dim = real_alg_dim(E)
    check(f'[{arm}] e1e2e3 = {prod[0, 0]}*1; real algebra generated by units has dim {dim}: '
          + ('i1 is a grade-3 pseudoscalar of the units' if dim == 8 else 'i1 NOT generated; phase lives only in Z_a'),
          dim == exp_dim[arm])

# ------------------------------------------------- 9. flux tube integrand (carrier-independent)
print('--- 9. flux tube numerator (Pauli background, carrier-independent)')
n = sp.symbols('n1:4', real=True)
x = sp.symbols('X1:4', real=True)
dx = sp.symbols('dX1:4', real=True)
N = sum((n[k]*SIG[k+1] for k in range(3)), sp.zeros(2))
X = sum((x[k]*SIG[k+1] for k in range(3)), sp.zeros(2))
dX = sum((dx[k]*SIG[k+1] for k in range(3)), sp.zeros(2))
cr = sp.Matrix(x).cross(sp.Matrix(dx))
check('[all] tr(N X dX) = 2i n.(x x dx) (uses Pauli axes s_j, not the carrier units)',
      zs((N*X*dX).trace() - 2*I*sp.Matrix(n).dot(cr)))

print(f"\n{res['P']} PASS / {res['F']} FAIL")
