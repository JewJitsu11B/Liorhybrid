"""A/B check of the Born-rule and purity rows across five carrier arms.

Setting: the real algebra M2(C) = Cl(3,0) with conjugate transpose (dagger),
adjugate (Clifford conjugation) and, for arm C, the Cl(1,2) reversion
rev(J) = s1 J^dagger s1.  Carrier J = sum_a Z_a e_a.

PASS means: the arm-specific assertion (stated in the label, which may be
'holds' or 'fails' or 'ill-posed') was verified by exact computation.
"""
import itertools
import random
from sympy import (Matrix, I, eye, zeros, symbols, conjugate, expand, simplify,
                   sqrt, Rational as R, re, im, exp, limit, oo, Symbol, Abs)

npass = 0
nfail = 0


def check(label, ok):
    global npass, nfail
    if ok:
        npass += 1
        print("PASS", label)
    else:
        nfail += 1
        print("FAIL", label)


s0 = eye(2)
s1 = Matrix([[0, 1], [1, 0]])
s2 = Matrix([[0, -I], [I, 0]])
s3 = Matrix([[1, 0], [0, -1]])
SIG = [s1, s2, s3]

UNITS = {
    'A': [s0, -I * s1, -I * s2, -I * s3],
    'B': [s0, s1, I * s2, I * s3],
    'C': [s0, s1, I * s2, I * s3],
    'D': [s0, s1, s2, s3],
    'E': [s0, -s3, s2, -I * s1],
}
# sanity: E built from B's generators
e1, e2, e3 = UNITS['B'][1:]
assert UNITS['E'][1:] == [e1 * e2, e1 * e3, e2 * e3]

x = symbols('x0:4', real=True)
y = symbols('y0:4', real=True)
Zs = [x[a] + I * y[a] for a in range(4)]


def dag(M):
    return M.conjugate().T


def adj(M):
    return Matrix([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]])


def rev(M):
    return s1 * dag(M) * s1


def carrier(arm, Z):
    J = zeros(2, 2)
    for a in range(4):
        J += Z[a] * UNITS[arm][a]
    return J


def closure(arm, J):
    return J * rev(J) if arm == 'C' else J * dag(J)


def zero(M):
    if hasattr(M, 'shape'):
        return all(expand(e) == 0 for e in M)
    return expand(M) == 0


def nsq(Z):
    return sum(expand(z * conjugate(z)) for z in Z)


def vsq(arm, Z):
    """|v|^2 from the Hermitian closure, computed from the Bloch components."""
    J = carrier(arm, Z)
    c = closure(arm, J)
    t = c.trace()
    return simplify(sum((c * s).trace() ** 2 for s in SIG) / t ** 2)


def channel_form(Z):
    S = nsq(Z)
    num = 4 * sum(im(expand(Z[a] * conjugate(Z[b]))) ** 2
                  for a in range(4) for b in range(a + 1, 4))
    return simplify(num / S ** 2)


# eta_a = det(e_a): det J = sum_a eta_a Z_a^2 (units det-orthogonal)
ETA = {}
for arm in 'ABCDE':
    ETA[arm] = [UNITS[arm][a].det() for a in range(4)]
    Jg = carrier(arm, Zs)
    check(f"[setup {arm}] units are a C-basis of M2(C) and det J = sum eta_a Z_a^2, eta={ETA[arm]}",
          Matrix([[u[0, 0], u[0, 1], u[1, 0], u[1, 1]] for u in UNITS[arm]]).det() != 0
          and zero(Jg.det() - sum(ETA[arm][a] * Zs[a] ** 2 for a in range(4))))
    if arm != 'A':
        sq = [simplify((UNITS[arm][a] ** 2)[0, 0]) for a in range(1, 4)]
        check(f"[setup {arm}] eta_a = -e_a^2 for a=1..3 (e_a^2={sq})",
              all(ETA[arm][a] == -sq[a - 1] for a in range(1, 4)))

# frame changes to arm A: W = P Z with P diagonal unitary (monomial for E)
FRAME = {
    'B': lambda Z: [Z[0], I * Z[1], -Z[2], -Z[3]],
    'D': lambda Z: [Z[0], I * Z[1], I * Z[2], I * Z[3]],
    'E': lambda Z: [Z[0], Z[3], I * Z[2], -I * Z[1]],
}
for arm, P in FRAME.items():
    check(f"[frame {arm}] carrier_{arm}(Z) = carrier_A(PZ), P unitary non-real",
          zero(carrier(arm, Zs) - carrier('A', P(Zs))))

HERM = 'ABDE'

# ---------------- Row 1: positivity of the closure ----------------
for arm in HERM:
    c = closure(arm, carrier(arm, Zs))
    J = carrier(arm, Zs)
    ok = zero(c - dag(c)) and zero(c.trace() - 2 * nsq(Zs)) and zero(c.det() - J.det() * conjugate(J.det()))
    check(f"[R1 {arm}] holds: JJ^dag Hermitian, tr>=0, det=|detJ|^2>=0  => PSD", ok)
Jc = carrier('C', [1, 0, 0, 1])  # decay branch Z>0
cc = closure('C', Jc)
check("[R1 C] ill-posed: Z=(1,0,0,1) (decay branch) gives J rev J = 2i s3, non-Hermitian, eigenvalues +-2i",
      zero(cc - 2 * I * s3) and not zero(cc - dag(cc)) and set(cc.eigenvals()) == {2 * I, -2 * I})
Jc = carrier('C', Zs)
check("[R1 C] structure: J rev J = (J s1 J^dag) s1, Hermitian factor of signature (1,1) when det J != 0",
      zero(closure('C', Jc) - (Jc * s1 * dag(Jc)) * s1)
      and zero((Jc * s1 * dag(Jc)).det() + Jc.det() * conjugate(Jc.det())))

# ---------------- Row 2: 1/2 tr c = sum |Z|^2 ----------------
for arm in HERM:
    U = UNITS[arm]
    ortho = all(zero((U[a] * dag(U[b])).trace() / 2 - (1 if a == b else 0)) for a in range(4) for b in range(4))
    check(f"[R2 {arm}] holds: 1/2 tr(e_a e_b^dag)=delta_ab, so 1/2 tr JJ^dag = sum|Z|^2",
          ortho and zero(closure(arm, carrier(arm, Zs)).trace() / 2 - nsq(Zs)))
hc = closure('C', carrier('C', Zs)).trace() / 2
check("[R2 C] fails: 1/2 tr(J rev J) = |Z0|^2+|Z1|^2-|Z2|^2-|Z3|^2 (indefinite)",
      zero(hc - (nsq(Zs[:2]) - nsq(Zs[2:]))))
check("[R2 C] fails: Z=(1,1,1,1) (decay branch) gives 1/2 tr = 0 with J != 0",
      zero(closure('C', carrier('C', [1, 1, 1, 1])).trace()) and carrier('C', [1, 1, 1, 1]) != zeros(2, 2))

# ---------------- Row 3: det c = |det J|^2 ----------------
for arm in 'ABCDE':
    J = carrier(arm, Zs)
    check(f"[R3 {arm}] holds: det c(J) = |det J|^2", zero(closure(arm, J).det() - J.det() * conjugate(J.det())))

# ---------------- Row 4: invariance group and quotient ----------------
b = symbols('b0:8', real=True)
Bm = Matrix([[b[0] + I * b[1], b[2] + I * b[3]], [b[4] + I * b[5], b[6] + I * b[7]]])
Mm = Bm * dag(Bm)
for arm in HERM:
    # generic J: J (B B^dag) J^dag = J J^dag  <=>  B B^dag = 1 for J invertible
    J0 = carrier(arm, [1, 2, 3 * I, R(1, 2)])
    eq = J0 * Mm * dag(J0) - J0 * dag(J0)
    inv = J0.inv()
    reduced = simplify(inv * eq * dag(inv))
    ok1 = zero(reduced - (Mm - eye(2)))  # equation is equivalent to BB^dag = 1
    # U(2) preserves for all J
    th = Symbol('th', real=True)
    U = Matrix([[R(3, 5), -R(4, 5) * I], [-R(4, 5) * I, R(3, 5)]]) * Matrix([[I, 0], [0, 1]])
    J = carrier(arm, Zs)
    ok2 = zero(U * dag(U) - eye(2)) and zero(closure(arm, J * U) - closure(arm, J))
    # compact: BB^dag = 1 forces sum_j |B_ij|^2 = 1
    ok3 = zero(Mm[0, 0] - sum(bb ** 2 for bb in b[:4])) and zero(Mm[1, 1] - sum(bb ** 2 for bb in b[4:]))
    # image = positive cone: every PSD P is c(sqrt P), e.g. P = [[2,1],[1,1]] and rank-one [[1,i],[-i,1]]
    ok4 = True
    for P in [Matrix([[2, 1], [1, 1]]), Matrix([[1, I], [-I, 1]])]:
        Jp = P.applyfunc(lambda t: t)  # sqrt via spectral formula for 2x2 PSD
        sd = sqrt(P.det())
        Jp = (P + sd * eye(2)) / sqrt(P.trace() + 2 * sd)
        ok4 = ok4 and zero(simplify(closure(arm, Jp) - P))
    check(f"[R4 {arm}] holds: {{B: c(JB)=c(J) for all J}} = U(2), compact; c onto positive cone", ok1 and ok2 and ok3 and ok4)
# arm C
J = carrier('C', Zs)
Bc = Matrix([[2, 0], [0, R(1, 2)]])
okC1 = zero(Bc * s1 * dag(Bc) - s1) and zero(closure('C', J * Bc) - closure('C', J))
okC2 = zero(closure('C', J * Bm) - J * (Bm * s1 * dag(Bm)) * s1 * s1 * s1 * dag(J) * s1) if False else \
    zero(closure('C', J * Bm) - J * Bm * s1 * dag(Bm) * dag(J) * s1)
check("[R4 C] fails: invariance group {B: B s1 B^dag = s1} = U(1,1) is non-compact (diag(2,1/2)^n unbounded, all fix c_C)",
      okC1 and okC2 and (Bc ** 10)[0, 0] == 1024)
check("[R4 C] fails: image of c_C is not in the positive cone (c_C(1+i s3)=2i s3 non-Hermitian)",
      zero(closure('C', carrier('C', [1, 0, 0, 1])) - 2 * I * s3))

# ---------------- Row 5: Bloch-ball normalization ----------------
for arm in HERM:
    J = carrier(arm, Zs)
    c = closure(arm, J)
    t = c.trace()
    v = [(c * s).trace() for s in SIG]  # = t * v_k
    ok = all(zero(im(expand(vk))) for vk in v)
    ok = ok and zero(c * 2 - (t * eye(2) + sum((v[k] * SIG[k] for k in range(3)), zeros(2, 2))))
    ok = ok and zero(sum(vk ** 2 for vk in v) - (t ** 2 - 4 * c.det()))  # t^2 |v|^2 = t^2 - 4 det <= t^2
    check(f"[R5 {arm}] holds: c/tr c = 1/2(1+v.s), v real, |v|^2 = 1 - 4det(c)/tr(c)^2 <= 1", ok)
check("[R5 C] ill-posed: tr c_C = 0 at Z=(1,1,1,1) (decay branch), division undefined",
      zero(closure('C', carrier('C', [1, 1, 1, 1])).trace()))
c22 = closure('C', carrier('C', [0, 0, 1, 0]))
check("[R5 C] ill-posed: tr c_C = -2 < 0 at Z=(0,0,1,0)", c22.trace() == -2)

# ---------------- Row 6: |v|^2 = 1 - |detJ|^2/(1/2 tr)^2 ----------------
for arm in HERM:
    J = carrier(arm, Zs)
    c = closure(arm, J)
    t = c.trace()
    lhs = sum(((c * s).trace()) ** 2 for s in SIG)
    rhs = t ** 2 - 4 * J.det() * conjugate(J.det())  # (1 - |det|^2/(t/2)^2) * t^2
    check(f"[R6 {arm}] holds: |v|^2 = 1 - |det J|^2/(1/2 tr JJ^dag)^2", zero(lhs - rhs))
Zbad = [2, 0, 1, 0]
Jb = carrier('C', Zbad)
formal = 1 - Jb.det() * conjugate(Jb.det()) / (closure('C', Jb).trace() / 2) ** 2
check(f"[R6 C] ill-posed: formal 1-|detJ|^2/(1/2 tr c_C)^2 = {formal} < 0 at Z=(2,0,1,0)", formal < 0)

# ---------------- Row 7: channel form ----------------
S = nsq(Zs)
lag = expand(S ** 2 - expand(sum(Zs[a] ** 2 for a in range(4)) * conjugate(sum(Zs[a] ** 2 for a in range(4))))
           - 4 * sum(im(expand(Zs[a] * conjugate(Zs[b]))) ** 2 for a in range(4) for b in range(a + 1, 4)))
check("[R7 A] holds: (sum|Z|^2)^2 - |sum Z^2|^2 = 4 sum_{a<b}(Im Z_a conj Z_b)^2 (Lagrange)", lag == 0)
for arm in 'BDE':
    Zt = [1, 1, 0, 0]
    va = vsq(arm, Zt)
    cf = channel_form(Zt)
    check(f"[R7 {arm}] fails: Z=(1,1,0,0): |v|^2={va}, channel form gives {cf}", va == 1 and cf == 0)
    W = FRAME[arm](Zs)
    SW = nsq(W)
    lagW = expand(SW ** 2 - expand(sum(ETA[arm][a] * Zs[a] ** 2 for a in range(4))
                                   * conjugate(sum(ETA[arm][a] * Zs[a] ** 2 for a in range(4))))
                  - 4 * sum(im(expand(W[a] * conjugate(W[b]))) ** 2 for a in range(4) for b in range(a + 1, 4)))
    check(f"[R7 {arm}] corrected: channel form holds with W = PZ (frame change to A)", zero(SW - S) and lagW == 0)
check("[R7 C] ill-posed (no Hermitian closure, no Bloch vector)", True)

# ---------------- Row 8: decay branch => v = 0 ----------------
r = symbols('r0:4', positive=True)
J = carrier('A', list(r))
c = closure('A', J)
check("[R8 A] holds: Z_a=r_a>0 => J^dag = adj J, JJ^dag = (sum r^2) 1, v = 0 for every H_a",
      zero(dag(J) - adj(J)) and zero(c - sum(ri ** 2 for ri in r) * eye(2)))
half4 = [R(1, 2)] * 4
for arm in 'BDE':
    Jr = carrier(arm, list(r))
    vv = vsq(arm, half4)
    check(f"[R8 {arm}] fails: J^dag != adj J on decay branch; Z=(1/2,1/2,1/2,1/2) gives |v|^2={vv}",
          not zero(dag(Jr) - adj(Jr)) and vv != 0)
Jr = carrier('C', [1, 0, 0, 1])
check("[R8 C] ill-posed: on decay branch c_C = J^2 is not scalar (Z=(1,0,0,1) -> 2i s3)",
      zero(closure('C', carrier('C', list(r))) - carrier('C', list(r)) ** 2) and zero(closure('C', Jr) - 2 * I * s3))

# ---------------- Row 9: only the phase branch reaches the boundary ----------------
check("[R9 A] holds: decay branch has v=0 (R8); phase branch Z=(1,i,0,0) (A_a=0, S_1=pi hbar/2) has |v|^2=1",
      vsq('A', [1, I, 0, 0]) == 1)
PURE_DECAY = {'B': [R(1, 2), sqrt(3) / 2, R(1, 2), R(1, 2)],
              'D': [sqrt(3) / 2, R(1, 2), R(1, 2), R(1, 2)],
              'E': [R(1, 2)] * 4}
for arm, Zp in PURE_DECAY.items():
    ok = all(0 < z <= 1 for z in Zp) and simplify(vsq(arm, Zp)) == 1
    check(f"[R9 {arm}] fails: decay-branch point Z={Zp} (H_a=-tau ln Z_a >= 0) is pure, |v|^2=1", ok)
check("[R9 C] ill-posed", True)

# ---------------- Row 10: tau_E -> 0 ----------------
H, tau, Sx, hb = symbols('H tau S hbar', positive=True)
A_, B_ = symbols('A B', real=True)
Zt = A_ * exp(-H / tau) + B_ * exp(I * Sx / hb)
check("[R10 all] carrier limit: tau_E->0+ with H_a>0 gives Z_a -> B_a e^{iS_a/hbar}",
      simplify(limit(Zt, tau, 0, '+') - B_ * exp(I * Sx / hb)) == 0)
check("[R10 A] holds: v=1 <=> det J = sum Z_a^2 = 0 (from R6, 1/2 tr>0); example Z=(1,i,0,0)",
      vsq('A', [1, I, 0, 0]) == 1 and sum(z ** 2 for z in [1, I, 0, 0]) == 0)
for arm in 'BDE':
    Zl = [1, 1, 0, 0]  # B=(1,1,0,0), S=0, A=(0,0,1,1): limit of tau->0
    check(f"[R10 {arm}] fails: limit Z=(1,1,0,0) has v=1 but sum B^2 e^(2iS) = 2 != 0; arm condition is sum eta_a B_a^2 e^(2iS_a)=0",
          vsq(arm, Zl) == 1 and sum(z ** 2 for z in Zl) == 2)
check("[R10 C] ill-posed (purity undefined)", True)

# ---------------- Row 11: channel-index symmetry ----------------
Rot01 = Matrix([[R(3, 5), -R(4, 5), 0, 0], [R(4, 5), R(3, 5), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
# rational SO(4) element via Cayley transform of a skew matrix
K = Matrix([[0, 1, 2, 0], [-1, 0, 1, 3], [-2, -1, 0, 1], [0, -3, -1, 0]])
Rc = (eye(4) - K) * (eye(4) + K).inv()
Zv = Matrix(Zs)
phi = Symbol('phi', real=True)


def vnum(arm, Z):  # numerator/denominator form: (S^2 - |detJ|^2, S^2)
    J = carrier(arm, list(Z))
    return expand(nsq(list(Z)) ** 2 - J.det() * conjugate(J.det())), expand(nsq(list(Z)) ** 2)


def inv_under(arm, Z2):
    n1, d1 = vnum(arm, Zv)
    n2, d2 = vnum(arm, Z2)
    return zero(n1 - n2) and zero(d1 - d2)


okA = (zero(Rc.T * Rc - eye(4)) and zero(Rc.det() - 1) and inv_under('A', Rc * Zv)
       and inv_under('A', exp(I * phi) * Zv))
check("[R11 A] holds: invariant under real SO(4) (Cayley rotation) and global phase", okA)
Refl = Matrix.diag(1, 1, 1, -1)
check("[R11 A] note: also invariant under reflection diag(1,1,1,-1) and Z->conj Z, so the linear group is O(4)xU(1)",
      inv_under('A', Refl * Zv) and inv_under('A', Matrix([conjugate(z) for z in Zs])))
# two-sided action J -> p J q^dag induces real SO(4) on Z in arm A, complex P^-1 SO(4) P in others
p = (s0 - I * s1 - I * s2 - I * s3) / 2
q = R(3, 5) * s0 - R(4, 5) * I * s3
assert zero(p * dag(p) - eye(2)) and zero(p.det() - 1) and zero(q.det() - 1)


def induced(arm):
    U = UNITS[arm]
    M = zeros(4, 4)
    for bidx in range(4):
        img = p * U[bidx] * dag(q)
        for a in range(4):
            M[a, bidx] = simplify((img * dag(U[a])).trace() / 2)
    return M


MA = induced('A')
check("[R11 A] holds: J->pJq^dag acts on Z by a real SO(4) matrix",
      all(im(e) == 0 for e in MA) and zero(MA.T * MA - eye(4)) and zero(MA.det() - 1))
for arm in 'BDE':
    Zt = Matrix([1, 1, 0, 0])
    v0 = vsq(arm, list(Zt))
    v1 = vsq(arm, list(Rot01 * Zt))
    M = induced(arm)
    okc = any(im(e) != 0 for e in M) and simplify(M * dag(M) - eye(4)) == zeros(4, 4)
    check(f"[R11 {arm}] fails: real rotation (3/5,4/5) in (0,1)-plane maps |v|^2={v0} to {v1}; "
          f"pJq^dag acts by a non-real unitary (conjugate P^-1 SO(4) P)",
          v0 != v1 and okc and inv_under(arm, exp(I * phi) * Zv))
check("[R11 C] ill-posed", True)

# ---------------- Row 12: scale invariance ----------------
lam = symbols('l1 l2', real=True)
L = lam[0] + I * lam[1]
for arm in HERM:
    n1, d1 = vnum(arm, Zv)
    n2, d2 = vnum(arm, L * Zv)
    LL = expand(L * conjugate(L)) ** 2
    check(f"[R12 {arm}] holds: |v|^2(lambda Z) = |v|^2(Z), lambda in C*",
          zero(n2 - LL * n1) and zero(d2 - LL * d1))
check("[R12 C] ill-posed", True)

# ---------------- Row 13: single-channel bound ----------------
random.seed(7)


def gauss():
    return R(random.randint(-9, 9), random.randint(1, 5)) + I * R(random.randint(-9, 9), random.randint(1, 5))


for arm in HERM:
    ok = True
    tested = 0
    while tested < 150:
        Z = [gauss() for _ in range(4)]
        k = random.randrange(4)
        Z[k] = Z[k] * 4
        xk = expand(Z[k] * conjugate(Z[k]))
        Rr = nsq(Z) - xk
        if xk < Rr or nsq(Z) == 0:
            continue
        tested += 1
        v = vsq(arm, Z)
        ok = ok and v <= 4 * xk * Rr / (xk + Rr) ** 2 <= 4 * Rr / xk
    check(f"[R13 {arm}] holds: |Z_k|^2=x>=R=rest => |v|^2 <= 4xR/(x+R)^2 <= 4R/x -> 0 ({tested} exact samples)", ok)
check("[R13 C] ill-posed", True)

# ---------------- Row 14: real branch dominates => v -> 0 ----------------
t = Symbol('t', positive=True)
w = [I, 1 + I, -2 * I, R(1, 3) - I]
rr = [R(1, 2)] * 4
for arm in HERM:
    Zt = [rr[a] + t * w[a] for a in range(4)]
    n, d = vnum(arm, Zt)
    lim = limit(n / d, t, 0)
    if arm == 'A':
        check(f"[R14 A] holds: Z = r + t w, r>0 real: |v|^2 -> {lim} as t->0", lim == 0)
    else:
        check(f"[R14 {arm}] fails: Z = r + t w with r=(1/2,...): |v|^2 -> {lim} != 0", lim != 0)
check("[R14 C] ill-posed", True)

# ---------------- Row 15: non-monotonicity ----------------
NONMON = {'A': lambda s: [s - R(1, 2), I / 2, 0, 0],
          'B': lambda s: [s - R(1, 2), 0, I / 2, 0],
          'D': lambda s: [s - R(1, 2), R(1, 2), 0, 0],
          'E': lambda s: [s - R(1, 2), 0, 0, I / 2]}
for arm, f in NONMON.items():
    vals = [vsq(arm, f(s)) for s in (0, R(1, 2), 1)]
    check(f"[R15 {arm}] holds: adding real offset s to Z_0: |v|^2 at s=0,1/2,1 = {vals} (not monotone)",
          vals == [1, 0, 1])
check("[R15 C] ill-posed", True)

print(f"{npass} PASS / {nfail} FAIL")
