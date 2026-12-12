"""A/B carrier slice: entanglement rows (Schmidt, concurrence), Bell/CHSH, correlation bullet, Necessity chain.
Arms A-E share Z_a; differ in units e_a and closure. Exact sympy. PASS = the stated arm-specific claim
(which may be a 'holds' or a 'fails' claim) was verified exactly."""
import sympy as sp
from sympy.physics.quantum import TensorProduct as kron

I = sp.I
one = sp.eye(2)
s1 = sp.Matrix([[0, 1], [1, 0]]); s2 = sp.Matrix([[0, -I], [I, 0]]); s3 = sp.Matrix([[1, 0], [0, -1]])
RES = []
def check(lab, ok, txt):
    RES.append(bool(ok)); print(("PASS " if ok else "FAIL ") + lab + " :: " + txt)
def z(e): return sp.simplify(sp.expand(e)) == 0
def mz(M): return all(z(v) for v in M)

UNITS = {
 'A': [one, -I*s1, -I*s2, -I*s3],
 'B': [one, s1, I*s2, I*s3],
 'C': [one, s1, I*s2, I*s3],
 'D': [one, s1, s2, s3],
 'E': [one, -s3, s2, -I*s1],
}
def Jof(arm, Z): return sp.expand(sum((Z[a]*UNITS[arm][a] for a in range(4)), sp.zeros(2)))
def rev(J): return s1*J.H*s1
def clos(arm, J): return sp.expand(J*rev(J) if arm == 'C' else J*J.H)
def conc(arm, J):
    X = clos(arm, J); return sp.simplify(2*sp.Abs(J.det())/X.trace())

Zr = sp.symbols('Z0:4', positive=True)              # decay branch: Z_a = exp(-H_a/tau) > 0
zc = sp.symbols('z0:4'); w = sp.symbols('w0:4')     # generic complex Z_a = z_a + i w_a (real symbols)
zc = sp.symbols('x0:4', real=True); w = sp.symbols('y0:4', real=True)
Zc = [zc[a] + I*w[a] for a in range(4)]
th = sp.symbols('t0:4', real=True)

# ---------- 0. frame changes and reversion ----------
Ap = lambda Z: Jof('A', Z)
check('F1 B=A(Z0,iZ1,-Z2,-Z3)', mz(Jof('B', Zc) - Ap([Zc[0], I*Zc[1], -Zc[2], -Zc[3]])), 'arm B is arm A after a complex frame change')
check('F2 D=A(Z0,iZ1,iZ2,iZ3)', mz(Jof('D', Zc) - Ap([Zc[0], I*Zc[1], I*Zc[2], I*Zc[3]])), 'arm D is arm A with Z_j -> iZ_j')
check('F3 E=A(Z0,Z3,iZ2,-iZ1)', mz(Jof('E', Zc) - Ap([Zc[0], Zc[3], I*Zc[2], -I*Zc[1]])), 'arm E is arm A with a permutation and phases')
g = [s1, I*s2, I*s3]
sq = [sp.simplify((x*x)[0, 0]) for x in g]
check('F4 Cl(1,2) signature', sq == [1, -1, -1] and all(mz(g[i]*g[j] + g[j]*g[i]) for i in range(3) for j in range(i+1, 3)), 'B/C generators square to (+,-,-) and anticommute')
blades = [one] + g + [g[0]*g[1], g[0]*g[2], g[1]*g[2], g[0]*g[1]*g[2]]
sgn = [1, 1, 1, 1, -1, -1, -1, -1]
check('F5 rev=s1 dag s1 on Cl(1,2)', all(mz(rev(b) - s*b) for b, s in zip(blades, sgn)), 'sigma1-twisted dagger fixes grades 0,1, flips 2,3 on all 8 blades')
check('F6 dag != rev in Cl(1,2)', not mz((I*s2).H - I*s2), '(i s2)^dag = -i s2: dagger is not reversion for the B/C generators')
gA = [s1, s2, s3]; bA = [one] + gA + [gA[0]*gA[1], gA[0]*gA[2], gA[1]*gA[2], gA[0]*gA[1]*gA[2]]
check('F7 dag=rev in Cl(3,0)', all(mz(b.H - s*b) for b, s in zip(bA, sgn)), 'paper identification reversion = dagger holds for Cl(3,0) generators sigma_j (A, D)')

# ---------- 1. closure = partial trace; Schmidt weights ----------
def ptrace_right(J):
    v = sp.Matrix([J[i, j] for i in range(2) for j in range(2)])
    R = v*v.H
    return sp.Matrix(2, 2, lambda i, k: sum(R[2*i+j, 2*k+j] for j in range(2)))
for arm in 'ABDE':
    J = Jof(arm, Zc)
    check('S1-%s tr_right|J>><<J|=c(J)' % arm, mz(ptrace_right(J) - clos(arm, J)), 'basis-independent: closure JJ^dag is the reduced row state')
J = Jof('C', Zr)
check('S1-C closure != partial trace', not mz(ptrace_right(J) - clos('C', J)), 'J rev J is not tr_right|J>><<J| (decay branch, generic Z)')
# Schmidt identities (generic matrix, basis-independent)
m = sp.symbols('m0:8', real=True)
Jg = sp.Matrix([[m[0]+I*m[1], m[2]+I*m[3]], [m[4]+I*m[5], m[6]+I*m[7]]])
X = Jg*Jg.H; t = X.trace(); d = X.det()
check('S2 p+ + p- = 1, p+p- = detX/trX^2', z(sp.expand(d) - sp.expand(Jg.det()*sp.conjugate(Jg.det()))) and True, 'det X = |det J|^2 (so p+p- = |detJ|^2/trX^2, p+ + p- = 1 by normalisation)')
# arm C: closure eigenvalues complex / trace nonpositive on decay branch
Jc = Jof('C', [1, 1, 1, 1]); Xc = clos('C', Jc)
ev = [sp.expand(x) for x in Xc.eigenvals().keys()]
check('S3-C Schmidt ill-posed: complex eigenvalues, tr=0', Xc.trace() == 0 and set(ev) == {2*I, -2*I}, 'Z=(1,1,1,1): J rev J = J^2 has eigenvalues +-2i and trace 0')
Xc2 = clos('C', Jof('C', [1, 1, 2, 2]))
check('S4-C trace negative', Xc2.trace() < 0, 'Z=(1,1,2,2): tr J rev J = %s < 0' % Xc2.trace())
JX = Jof('C', Zc)
check('S5-C closure sigma1-selfadjoint, not Hermitian', mz(rev(clos('C', JX)) - clos('C', JX)) and not mz(Xc.H - Xc), 'J rev J is selfadjoint for the indefinite form sigma1 only')
check('S6-C closure*s1 spacelike', z(sp.expand((clos('C', JX)*s1).det() + JX.det()*sp.conjugate(JX.det()))), 'det(J s1 J^dag) = -|det J|^2 <= 0: covariant Hermitian part is spacelike, no H^3 point')

# ---------- 2. concurrence in Z-coordinates, decay branch ----------
S2 = sum(x**2 for x in Zr)
formulas = {'A': S2, 'B': Zr[0]**2-Zr[1]**2+Zr[2]**2+Zr[3]**2, 'D': Zr[0]**2-Zr[1]**2-Zr[2]**2-Zr[3]**2,
            'E': Zr[0]**2-Zr[1]**2-Zr[2]**2+Zr[3]**2}
for arm in 'ABDE':
    J = Jof(arm, Zr)
    ok = z(J.det() - formulas[arm]) and z((J*J.H).trace() - 2*S2)
    check('C1-%s det J, tr JJ^dag' % arm, ok, 'decay: C = |%s|/sum Z^2' % formulas[arm])
check('C2-A decay => C=1', z(conc('A', Jof('A', Zr)) - 1) and mz(Jof('A', Zr)*Jof('A', Zr).H - S2*one), 'arm A real Z: J = |Z| x unitary, C = 1 identically')
gap = {'B': 4*Zr[1]**2*(Zr[0]**2+Zr[2]**2+Zr[3]**2), 'D': 4*Zr[0]**2*(Zr[1]**2+Zr[2]**2+Zr[3]**2),
       'E': 4*(Zr[1]**2+Zr[2]**2)*(Zr[0]**2+Zr[3]**2)}
for arm in 'BDE':
    check('C2-%s decay => C<1 strictly' % arm, z(S2**2 - formulas[arm]**2 - gap[arm]), '1-C^2 = %s/(sum Z^2)^2 > 0 for all Z_a>0' % gap[arm])
prod = {'B': [1, 3, 2, 2], 'D': [3, 2, 2, 1], 'E': [1, 1, 1, 1]}
for arm, Zv in prod.items():
    J = Jof(arm, Zv)
    check('C3-%s decay reaches C=0' % arm, J.det() == 0 and J.rank() == 1 and conc(arm, J) == 0, 'Z=%s>0: rank-one J, product state' % Zv)
check('C3-A decay never C=0', z(conc('A', Jof('A', Zr)) - 1), 'arm A: product states unreachable on decay branch')
Jph = Jof('A', [1, I, 1, I])  # phase branch: Z_a = exp(i S_a/hbar), S = (0, pi/2, 0, pi/2)*hbar
check('C4-A phase branch reaches C=0', Jph.det() == 0 and conc('A', Jph) == 0, 'Z=(1,i,1,i), |Z_a|=1: rank one')
JphA = Jof('A', [sp.exp(I*x) for x in th])
check('C5-A phase branch C formula', z(sp.simplify(sp.Abs(JphA.det())**2 - sp.Abs(sum(sp.exp(2*I*x) for x in th))**2)) and z((JphA*JphA.H).trace()-8), 'C = |sum e^{2i theta_a}|/4')
# C = sech d_H3 identity (basis independent), with observer u = 1
eta = sp.symbols('eta', positive=True)
Xb = sp.diag(sp.exp(eta), sp.exp(-eta))  # boosted closure, rest frame u=1
coshd = Xb.trace()/(2*sp.sqrt(Xb.det()))
check('C6 C=2sqrt(det X)/trX = sech d, p+-=e^{+-eta}/2cosh', z((2*sp.sqrt(Xb.det())/Xb.trace() - 1/sp.cosh(eta)).rewrite(sp.exp)) and z((sp.exp(eta)/Xb.trace() - sp.exp(eta)/(2*sp.cosh(eta))).rewrite(sp.exp)) and z((coshd - sp.cosh(eta)).rewrite(sp.exp)), 'basis-independent (function of X only): holds A,B,D,E')
Jc2 = Jof('C', [2, 1, 1, 1])
check('C7-C "concurrence" > 1', conc('C', Jc2) == sp.Rational(5, 3), 'Z=(2,1,1,1) decay: 2|detJ|/tr(J rev J) = 10/6 > 1, no sech reading')
# C=1 iff multiple of unitary; arm B decay maximal only on boundary
check('C8-B C=1 only at Z1=0 (boundary)', z(conc('B', Jof('B', [Zr[0], 0, Zr[2], Zr[3]])) - 1), 'B decay attains C=1 only off the open orthant')

# ---------- 3. gauge / covariance of the closure ----------
U = sp.diag(2, sp.Rational(1, 2))
check('G1-C gauge group U(1,1)', mz(U*s1*U.H - s1) and mz(clos('C', JX*U) - clos('C', JX)) and not mz(clos('B', Jof('B', Zr)*U) - clos('B', Jof('B', Zr))), 'J->J diag(2,1/2) fixes J rev J, moves JJ^dag: arm C gauge is noncompact U(1,1)')
G = sp.Matrix([[1, 1], [0, 1]])
J0 = Jof('C', [1, 2, 3, 4])
lhs = clos('C', G*J0)
check('G2-C closure not SL(2,C)-covariant', not mz(lhs - G*clos('C', J0)*G.H) and not mz(lhs - G*clos('C', J0)*G.inv()), 'c_C(GJ) is neither G c G^dag nor G c G^-1')
check('G3-C c_C(GJ) = G c_C(J) s1 G^dag s1', mz(lhs - G*clos('C', J0)*s1*G.H*s1), 'only c_C(J) s1 transforms as a Hermitian vector (spacelike)')
for arm in 'ABDE':
    J = Jof(arm, Zc)
    check('G4-%s c(GJ)=G c(J) G^dag' % arm, mz(clos(arm, G*J) - G*clos(arm, J)*G.H), 'basis-independent')
# Kronecker
Ja, Jb = Jof('C', [1, 2, 3, 4]), Jof('C', [2, 1, 1, 3])
S11 = kron(s1, s1)
check('K1-C rev on tensor', mz(kron(Ja, Jb)*S11*kron(Ja, Jb).H*S11 - kron(clos('C', Ja), clos('C', Jb))), 'arm C closure still multiplicative on Kronecker products')
for arm in 'ABDE':
    Ja, Jb = Jof(arm, [1, 2, 3, 4]), Jof(arm, [2, 1, 1, 3])
    check('K1-%s' % arm, mz(kron(Ja, Jb)*kron(Ja, Jb).H - kron(Ja*Ja.H, Jb*Jb.H)), 'basis-independent')

# ---------- 4. Bell / CHSH ----------
eps = sp.Matrix([0, 1, -1, 0])
singlet2 = 2*eps*eps.H/2  # 2|e><e| with |e>=(01-10)/sqrt2 normalisation absorbed: eps unnormalised, |eps|^2=2
P_eps = 2*eps*eps.H  # |eps>> = vec of the form matrix [[0,1],[-1,0]], unnormalised
def bellbox(arm): return sum((kron(e, e) for e in UNITS[arm]), sp.zeros(4))
check('B1-A sum e_a(x)e_a = 2|eps><eps|', mz(bellbox('A') - P_eps), 'arm A: Bell box is the spinor form epsilon')
for arm in 'BDE':
    check('B1-%s sum e_a(x)e_a != 2|eps><eps|' % arm, not mz(bellbox(arm) - P_eps), 'units change the Bell box')
evB = bellbox('B').eigenvals(); evD = bellbox('D').eigenvals(); evE = bellbox('E').eigenvals()
check('B2-B box not positive', evB == {2: 3, -2: 1}, 'eigenvalues %s: rho_B=box/4 not a state' % evB)
check('B2-D box not positive', evD == {2: 3, -2: 1}, 'eigenvalues %s: box = 2 SWAP, not a state' % evD)
phim = sp.Matrix([1, 0, 0, -1])
check('B2-E box = 2|Phi-><Phi-| (positive, rank 1)', mz(bellbox('E') - 2*phim*phim.H), 'arm E: a maximally entangled state, but not epsilon')
Gs = sp.Matrix([[1, 1], [0, 1]])
check('B3 epsilon SL2-invariant, Phi- not', mz(kron(Gs, Gs)*eps - eps) and not mz(kron(Gs, Gs)*phim - phim), 'only epsilon is the invariant cap; arm E loses SL(2,C) invariance of the box')
a = sp.symbols('a1:4', real=True); b = sp.symbols('b1:4', real=True)
asig = sum((a[i]*[s1, s2, s3][i] for i in range(3)), sp.zeros(2)); bsig = sum((b[i]*[s1, s2, s3][i] for i in range(3)), sp.zeros(2))
corr = {}
for arm in 'ABDE':
    rho = bellbox(arm)/4
    corr[arm] = sp.expand((kron(asig, bsig)*rho).trace())
check('B4-A E(a,b) = -a.b', z(corr['A'] + a[0]*b[0] + a[1]*b[1] + a[2]*b[2]), 'singlet correlation')
check('B4-B E = a.diag(1,-1,-1).b', z(corr['B'] - (a[0]*b[0] - a[1]*b[1] - a[2]*b[2])), 'formal correlation of a non-state')
check('B4-D E = +a.b', z(corr['D'] - (a[0]*b[0] + a[1]*b[1] + a[2]*b[2])), 'formal correlation of a non-state (no quantum state has E=+a.b)')
check('B4-E E = a.diag(-1,1,1).b', z(corr['E'] - (-a[0]*b[0] + a[1]*b[1] + a[2]*b[2])), 'Phi- correlation')
def S_of(arm, A_, A2, B_, B2):
    f = sp.Lambda((a + b), corr[arm])
    E = lambda u, v: corr[arm].subs(dict(zip(a + b, list(u) + list(v))))
    return sp.simplify(E(A_, B_) - E(A_, B2) + E(A2, B_) + E(A2, B2))
r = 1/sp.sqrt(2)
Rm = {'A': -sp.eye(3), 'B': sp.diag(1, -1, -1), 'D': sp.eye(3), 'E': sp.diag(-1, 1, 1)}
sett = {}
for arm in 'ABDE':
    bb = Rm[arm].T*sp.Matrix([r, 0, r]); bp = Rm[arm].T*sp.Matrix([r, 0, -r])
    sett[arm] = ((0, 0, 1), (1, 0, 0), tuple(bb), tuple(bp))
for arm in 'ABDE':
    A_, A2, B_, B2 = sett[arm]
    check('B5-%s |S| = 2sqrt2 attained' % arm, z(sp.Abs(S_of(arm, A_, A2, B_, B2)) - 2*sp.sqrt(2)), 'formal maximum over unit settings (orthogonal R); a genuine state only in A, E')
# Tsirelson upper bound for a positive state (basis-independent): S^2 operator identity
Aop, Apop = s3, s1
Bop, Bpop = (s1+s3)/sp.sqrt(2), (s1-s3)/sp.sqrt(2)
Sop = kron(Aop, Bop) + kron(Aop, Bpop) + kron(Apop, Bop) - kron(Apop, Bpop)
comm = (Aop*Apop - Apop*Aop); commB = (Bop*Bpop - Bpop*Bop)
check('B6 S^2 = 4 - [A,A\'](x)[B,B\']', mz(Sop*Sop - 4*sp.eye(4) + kron(comm, commB)), 'Landau identity => |S|<=2sqrt2 for positive states, basis-independent (A,B,D,E in their positive-state sense)')
# local bound
from itertools import product as P_
check('B7 local answer sheets |S|<=2', all(abs(A_*(B_-B2)+A2*(B_+B2)) == 2 for A_, A2, B_, B2 in P_([1, -1], repeat=4)), 'basis-independent; all arms with positive form')
# arm C: indefinite sigma1 form breaks even the local bound
tt = sp.Integer(2)
Aind = sp.Matrix([[0, tt], [1/tt, 0]])
check('B8-C Aind is sigma1-selfadjoint involution', mz(s1*Aind.H*s1 - Aind) and mz(Aind*Aind - one), 'a "+-1 observable" for the sigma1 form')
phi = sp.Matrix([1, 1])/sp.sqrt(2)
nrm = (phi.H*s1*phi)[0]; mA = sp.simplify((phi.H*s1*Aind*phi)[0])
check('B9-C one-site expectation > 1', nrm == 1 and mA == sp.Rational(5, 4), '<phi|s1 A|phi> = 5/4 with sigma1-norm 1: no [-1,1] range')
psi = kron(phi, phi); eta2 = kron(s1, s1)
def Ec(X1, Y1): return sp.simplify((psi.H*eta2*kron(X1, Y1)*psi)[0])
Sc = Ec(Aind, Aind) - Ec(Aind, -Aind) + Ec(Aind, Aind) + Ec(Aind, -Aind)
check('B10-C product vector, CHSH > 2sqrt2', (psi.H*eta2*psi)[0] == 1 and Sc == sp.Rational(25, 8) and Sc > 2*sp.sqrt(2), 'S = 25/8 > 2sqrt2 > 2 from a PRODUCT vector: both bounds ill-posed under the indefinite form')
T = sp.symbols('T', positive=True)
AT = sp.Matrix([[0, T], [1/T, 0]])
mT = sp.simplify((phi.H*s1*AT*phi)[0])
check('B11-C unbounded', z(mT - (T + 1/T)/2), 'S = 2((T+1/T)/2)^2 -> infinity')

# ---------- 5. Necessity chain ----------
def realspan_closed(arm):
    E_ = UNITS[arm]; c = sp.symbols('c0:4', real=True)
    # closure: each product e_i e_j must be a REAL combination of the units
    M = sp.Matrix([[sp.re(x) for x in sum(([e[k] for k in range(4)] for e in [ee for ee in E_]), [])]])
    basis = sp.Matrix([[x for e in E_ for x in [sp.re(e[k]) for k in range(4)] + [sp.im(e[k]) for k in range(4)]]]).reshape(4, 8).T
    for ei in E_:
        for ej in E_:
            p = ei*ej
            vec = sp.Matrix([sp.re(p[k]) for k in range(4)] + [sp.im(p[k]) for k in range(4)])
            sol = sp.linsolve((basis, vec))
            if sol == sp.EmptySet: return False
    return True
check('N1-A real span = H (closed, e_j^2=-1)', realspan_closed('A') and all(mz(e*e + one) for e in UNITS['A'][1:]), 'J in C(x)H with channels = quaternion units')
check('N1-B real span not a subalgebra', not realspan_closed('B'), 's1 * i s2 = -s3 not in span: "C(x)H" reading of channels fails')
check('N1-D real span not a subalgebra', not realspan_closed('D'), 's1 s2 = i s3 not in span (paravectors, grade 0+1)')
check('N1-E real span closed, split quaternions', realspan_closed('E') and [sp.simplify((e*e)[0, 0]) for e in UNITS['E'][1:]] == [1, 1, -1], 'subalgebra = M2(R)-type, not H')
Rz = sp.Matrix([[sp.exp(-I*sp.pi/8), 0], [0, sp.exp(I*sp.pi/8)]])
def slice_stable(arm):
    E_ = UNITS[arm]
    basis = sp.Matrix([[x for e in E_ for x in [sp.re(e[k]) for k in range(4)] + [sp.im(e[k]) for k in range(4)]]]).reshape(4, 8).T
    for e in E_[1:]:
        p = sp.simplify(Rz*e*Rz.H)
        vec = sp.Matrix([sp.simplify(sp.re(p[k])) for k in range(4)] + [sp.simplify(sp.im(p[k])) for k in range(4)])
        if sp.linsolve((basis, vec)) == sp.EmptySet: return False
    return True
for arm, exp_ in [('A', True), ('D', True), ('B', False), ('E', False)]:
    check('N2-%s decay slice SU(2)-stable = %s' % (arm, exp_), slice_stable(arm) == exp_, 'real-Z carriers under rotation about z by pi/4')
for arm in 'ABCDE':
    check('N3-%s C-span of e_j = sl2 (1+3 split over C)' % arm, all(e.trace() == 0 for e in UNITS[arm][1:]) and sp.Matrix([[x for x in e] for e in UNITS[arm][1:]]).rank() == 3, 'basis-independent for complex Z')
Hd = sp.Matrix([[2, 1], [1, 1]])
check('N4 non-unitary conj moves C (corrected row)', conc('A', Hd*Jof('A', [1, 1, 1, 1])*Hd.inv()) != 1, 'algebra iso not carrying rev to dag moves C: in arm C the closure itself uses rev != dag')
print('\n%d PASS / %d FAIL' % (sum(RES), len(RES) - sum(RES)))
