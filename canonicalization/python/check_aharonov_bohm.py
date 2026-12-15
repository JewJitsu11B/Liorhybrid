"""The path from the closure to the Aharonov-Bohm phase.  Labels AB1--AB12, exact sympy.

Carrier J in M2(C), closure c(J) = J J^dagger.  The chain:
  AB1  the closure is blind to the right action of U(2); its fibre over an invertible closure is one U(2) orbit
  AB2  the centre U(1) = {e^{i theta} 1} commutes with the left (Lorentz) action; its generator i1 is
       invisible to the Killing form of u(2) and is the direction the trace reads
  AB3  local phase: D = d/ds - i a is covariant under J -> e^{i theta} J, a -> a + theta'
  AB4  parallel transport D J = 0 is multiplication by the central phase exp(i int a)
  AB5  one path: the closure, hence all three readouts, of a transported carrier are unchanged
  AB6  two paths: c(J1 + w J2) = c(J1) + c(J2) + conj(w) J1 J2^dagger + w J2 J1^dagger for |w| = 1;
       only the relative phase enters, and a gauge change with common endpoints drops out
  AB7  flux tube: A = (Phi/2 pi)(x dy - y dx)/(x^2+y^2) is closed off the axis, and its pullback to a
       circle of any radius is (Phi/2 pi) dt, so the loop integral is Phi times the winding number
  AB8  not exact: A = d((Phi/2 pi) atan2(y,x)) locally, and atan2 jumps by 2 pi across the cut
  AB9  readout: equal carriers give tr c = 4 cos^2(Phi/2) tr c(J), det c = 16 cos^4(Phi/2) det c(J),
       and the concurrence does not move
  AB10 the readouts have period 2 pi in Phi
  AB11 the same closure statements in Cl(3,0) with closure J J~ and phase e^{I theta}, no matrices
  AB12 the flux tube as a wedge and a dual: A(d) = (Phi/2 pi) *(n ^ x ^ d)/|n ^ x|^2, any axis n
"""
import sympy as sp

results = []


def check(label, ok, text):
    results.append((label, bool(ok)))
    print(("PASS " if ok else "FAIL ") + label + " :: " + text)


def zero(e):
    return sp.simplify(sp.expand(sp.expand_complex(e))) == 0


def mzero(M):
    return all(zero(e) for e in M)


def cmat(name):
    re = sp.symbols(name + "r0:4", real=True)
    im = sp.symbols(name + "i0:4", real=True)
    return sp.Matrix(2, 2, [re[k] + sp.I * im[k] for k in range(4)])


def dag(M):
    return M.conjugate().T


def c(M):
    return M * dag(M)


I2 = sp.eye(2)
sx = sp.Matrix([[0, 1], [1, 0]])
sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
sz = sp.Matrix([[1, 0], [0, -1]])
th, ph, Phi = sp.symbols("theta phi Phi", real=True)
J, J1, J2, G = cmat("j"), cmat("p"), cmat("q"), cmat("g")

# ---------------------------------------------------------------- AB1: the fibre of the closure
# a general element of U(2): e^{i chi} times an SU(2) element built from Euler angles
chi, al, be, ga = sp.symbols("chi alpha beta gamma", real=True)
U = sp.exp(sp.I * chi) * sp.Matrix([
    [sp.exp(sp.I * (al + ga) / 2) * sp.cos(be / 2), sp.exp(sp.I * (al - ga) / 2) * sp.sin(be / 2)],
    [-sp.exp(-sp.I * (al - ga) / 2) * sp.sin(be / 2), sp.exp(-sp.I * (al + ga) / 2) * sp.cos(be / 2)]])
unitary = mzero(U * dag(U) - I2)
V = cmat("v")                                   # any matrix: c(JV) = J (V V^dagger) J^dagger, so V V^dagger = 1 gives c(JV) = c(J)
blind = (c(J * V) - J * (V * dag(V)) * dag(J)).applyfunc(sp.expand) == sp.zeros(2, 2)
# converse on a concrete invertible pair: J' with the same closure gives U = J^{-1} J' unitary
Jn = sp.Matrix([[2, sp.I], [1 - sp.I, 3]])
Un = sp.Matrix([[sp.Rational(3, 5), sp.Rational(4, 5) * sp.I], [sp.Rational(4, 5) * sp.I, sp.Rational(3, 5)]])
Jp = Jn * Un
Ur = Jn.inv() * Jp
conv = mzero(c(Jp) - c(Jn)) and mzero(Ur * dag(Ur) - I2) and mzero(Jn * Ur - Jp)
# symbolic converse: if K K^dagger = J J^dagger and J invertible, then (J^{-1}K)(J^{-1}K)^dagger = J^{-1} c(J) J^{-dagger} = 1
Ja = J.adjugate()
conv_sym = mzero(Ja * c(J) * dag(Ja) - sp.Abs(J.det())**2 * I2) and mzero(Ja * J - J.det() * I2)
check("AB1", unitary and blind and conv and conv_sym,
      "c(JU) = c(J) for U in U(2); adj(J) c(J) adj(J)^dagger = |det J|^2, so for invertible J equal closures differ by a right unitary")

# ---------------------------------------------------------------- AB2: the centre
w = sp.exp(sp.I * th)
central = mzero(G * (w * J) - w * (G * J)) and mzero(c(w * J) - c(J))
# Killing form of u(2) in the basis i1, i sx, i sy, i sz: kappa(A,B) = tr(ad A ad B)
basis = [sp.I * I2, sp.I * sx, sp.I * sy, sp.I * sz]


def coords(M):
    # M = sum_k m_k basis_k with m_k real: m_k = tr(basis_k^dagger M)/2
    return [sp.simplify((dag(b) * M).trace() / 2) for b in basis]


def ad(A):
    return sp.Matrix(4, 4, lambda r, k: coords(A * basis[k] - basis[k] * A)[r])


kappa = sp.Matrix(4, 4, lambda r, k: sp.simplify((ad(basis[r]) * ad(basis[k])).trace()))
killing_ok = kappa == sp.diag(0, -8, -8, -8)
trace_reads = [sp.simplify((-sp.I * b).trace()) for b in basis] == [2, 0, 0, 0]
check("AB2", central and killing_ok and trace_reads,
      "e^{i theta} commutes with G. and fixes the closure; kappa on u(2) = diag(0,-8,-8,-8): the Killing form is blind to i1, the trace reads only i1")

# ---------------------------------------------------------------- AB3: covariance of D = d/ds - i a
s = sp.symbols("s", real=True)
a = sp.Function("a", real=True)(s)
tf = sp.Function("vartheta", real=True)(s)
fr = [sp.Function("u%d" % k, real=True)(s) for k in range(4)]
fi = [sp.Function("v%d" % k, real=True)(s) for k in range(4)]
Js = sp.Matrix(2, 2, [fr[k] + sp.I * fi[k] for k in range(4)])


def D(M, conn):
    return M.diff(s) - sp.I * conn * M


cov = (D(sp.exp(sp.I * tf) * Js, a + tf.diff(s)) - sp.exp(sp.I * tf) * D(Js, a)).applyfunc(sp.simplify)
check("AB3", cov == sp.zeros(2, 2),
      "D_{a+theta'}(e^{i theta} J) = e^{i theta} D_a J with D_a = d/ds - i a")

# ---------------------------------------------------------------- AB4: parallel transport
Th = sp.Function("Theta", real=True)(s)          # Theta' = a
J0 = cmat("z")
trans = sp.exp(sp.I * Th) * J0
pt = D(trans, Th.diff(s)).applyfunc(sp.simplify)
check("AB4", pt == sp.zeros(2, 2),
      "J(s) = exp(i Theta(s)) J(0) with Theta' = a solves D_a J = 0: transport is a central phase")

# ---------------------------------------------------------------- AB5: one path sees nothing
X = c(J)
Xp = c(sp.exp(sp.I * ph) * J)
one = mzero(Xp - X) and zero(Xp.trace() - X.trace()) and zero(Xp.det() - X.det())
check("AB5", one, "c(e^{i phi} J) = c(J): Born, Lorentz and Killing readouts of a single transported carrier are unchanged")

# ---------------------------------------------------------------- AB6: two paths
# a unit phase is c + i s with c^2 + s^2 = 1; identities are reduced exactly modulo the circle relations
def unit(name):
    cc, ss = sp.symbols(name + "c " + name + "s", real=True)
    return cc + sp.I * ss, cc**2 + ss**2 - 1


def zero_mod(e, rels):
    e = sp.expand(sp.expand_complex(e))
    for part in (sp.re(e), sp.im(e)):
        part = sp.expand(part)
        if part != 0 and sp.reduced(part, rels)[1] != 0:
            return False
    return True


def mzero_mod(M, rels):
    return all(zero_mod(e, rels) for e in M)


w, rw = unit("w")
lhs = c(J1 + w * J2)
rhs = c(J1) + c(J2) + sp.conjugate(w) * J1 * dag(J2) + w * J2 * dag(J1)
tr_ok = zero_mod(lhs.trace() - (c(J1).trace() + c(J2).trace() + 2 * sp.re(sp.expand_complex(sp.conjugate(w) * (J1 * dag(J2)).trace()))), [rw])
w1, r1 = unit("a")
w2, r2 = unit("b")
wl, rl = unit("l")
rel = mzero_mod(c(w1 * J1 + w2 * J2) - c(J1 + sp.conjugate(w1) * w2 * J2), [r1, r2])
gauge = mzero_mod(c(wl * w1 * J1 + wl * w2 * J2) - c(w1 * J1 + w2 * J2), [rl])
check("AB6", mzero_mod(lhs - rhs, [rw]) and tr_ok and rel and gauge,
      "c(J1 + w J2) = c(J1) + c(J2) + conj(w) J1 J2^dag + w J2 J1^dag; tr gains 2 Re(conj(w) tr J1 J2^dag); only conj(w1) w2 enters; a common gauge phase drops out")

# ---------------------------------------------------------------- AB7: the flux tube
x, y, t, R = sp.symbols("x y t R", real=True)
Rp = sp.symbols("R", positive=True)
ax = -Phi / (2 * sp.pi) * y / (x**2 + y**2)
ay = Phi / (2 * sp.pi) * x / (x**2 + y**2)
closed = sp.simplify(sp.diff(ay, x) - sp.diff(ax, y)) == 0
n = sp.symbols("n", integer=True, nonzero=True)
sub = {x: Rp * sp.cos(n * t), y: Rp * sp.sin(n * t)}
pull = sp.simplify(ax.subs(sub) * sp.diff(Rp * sp.cos(n * t), t) + ay.subs(sub) * sp.diff(Rp * sp.sin(n * t), t))
loop = sp.integrate(pull, (t, 0, 2 * sp.pi))
# an ellipse (not a circle) once around: same answer
a_, b_ = 3, 2
sube = {x: a_ * sp.cos(t), y: b_ * sp.sin(t)}
pulle = sp.simplify(ax.subs(sube) * sp.diff(a_ * sp.cos(t), t) + ay.subs(sube) * sp.diff(b_ * sp.sin(t), t))
# the integrand depends on t through sin(t)^2 only, so the loop is four times the quarter [0, pi/2],
# where it has the primitive (Phi/2pi) atan((b/a) tan t), running from 0 to (Phi/2pi)(pi/2)
prime = Phi / (2 * sp.pi) * sp.atan(sp.Rational(b_, a_) * sp.tan(t))
quarter_ok = sp.simplify(sp.diff(prime, t) - pulle) == 0 and pulle.subs(sp.sin(t), -sp.sin(t)) == pulle
loope = 4 * (sp.limit(prime, t, sp.pi / 2, "-") - prime.subs(t, 0)) if quarter_ok else sp.nan
# a loop that does not enclose the axis: circle of radius 1 about (3,0)
subo = {x: 3 + sp.cos(t), y: sp.sin(t)}
pullo = sp.simplify(ax.subs(subo) * sp.diff(3 + sp.cos(t), t) + ay.subs(subo) * sp.diff(sp.sin(t), t))
prim = Phi / (2 * sp.pi) * sp.atan2(sp.sin(t), 3 + sp.cos(t))      # single valued here: x > 0 on this loop
loopo_ok = sp.simplify(sp.diff(prim, t) - pullo) == 0 and sp.simplify(prim.subs(t, 2 * sp.pi) - prim.subs(t, 0)) == 0
# the same form as (Phi/2 pi) Im(dz/z)
z = x + sp.I * y
imdz = (sp.simplify(sp.im(1 / z)), sp.simplify(sp.re(1 / z)))      # Im(dz/z) = Im(1/z) dx + Re(1/z) dy
form_ok = zero(Phi / (2 * sp.pi) * imdz[0] - ax) and zero(Phi / (2 * sp.pi) * imdz[1] - ay)
check("AB7", closed and zero(pull - n * Phi / (2 * sp.pi)) and zero(loop - n * Phi) and zero(loope - Phi) and loopo_ok and form_ok,
      "A = (Phi/2pi)(x dy - y dx)/r^2 = (Phi/2pi) Im(dz/z): dA = 0 off the axis; n turns on a circle of any radius give n Phi; an ellipse gives Phi; a loop missing the axis gives 0")

# ---------------------------------------------------------------- AB8: locally exact, globally not
pot = Phi / (2 * sp.pi) * sp.atan2(y, x)
local = sp.simplify(sp.diff(pot, x) - ax) == 0 and sp.simplify(sp.diff(pot, y) - ay) == 0
e = sp.symbols("epsilon", positive=True)
jump = sp.limit(sp.atan2(e, -1), e, 0) - sp.limit(sp.atan2(-e, -1), e, 0)
check("AB8", local and jump == 2 * sp.pi,
      "A = d((Phi/2pi) atan2(y,x)) away from the cut; atan2 jumps by 2 pi across it, so no single-valued gauge function removes A unless the readouts cannot see Phi")

# ---------------------------------------------------------------- AB9: the readout for equal carriers
# half angle: ch = cos(Phi/2), sh = sin(Phi/2), e^{i Phi} = (ch + i sh)^2
h, rh = unit("h")
ch = sp.re(h)
half_ok = sp.simplify(sp.expand_complex(sp.exp(sp.I * Phi) - (sp.cos(Phi / 2) + sp.I * sp.sin(Phi / 2))**2)) == 0
Xs = c(J + h**2 * J)
born = zero_mod(Xs.trace() - 4 * ch**2 * X.trace(), [rh])
lor = zero_mod(Xs.det() - 16 * ch**4 * X.det(), [rh])
# concurrence squared C^2 = 4 det/tr^2 is unchanged (cross-multiplied, so no division by zero at Phi = pi)
conc = zero_mod(4 * Xs.det() * X.trace()**2 - 4 * X.det() * Xs.trace()**2, [rh])
check("AB9", half_ok and born and lor and conc,
      "equal carriers: tr c = 4 cos^2(Phi/2) tr c(J), det c = 16 cos^4(Phi/2) det c(J); 4 det/tr^2 unchanged: the flux moves the weight, not the Bloch vector")

# ---------------------------------------------------------------- AB10: period 2 pi
m = sp.symbols("m", integer=True)
per = sp.simplify(sp.exp(sp.I * (Phi + 2 * sp.pi * m)) - sp.exp(sp.I * Phi)) == 0
dark = zero(c(J + sp.exp(sp.I * sp.pi) * J).trace())
check("AB10", per and dark,
      "exp(i(Phi + 2 pi m)) = exp(i Phi): flux is read modulo 2 pi; at Phi = pi equal carriers cancel")

# ---------------------------------------------------------------- AB11: Clifford side, no matrices
# Cl(3,0) from s_j s_k = -s_k s_j, s_j^2 = 1; closure J J~ (reversion); the phase is cos + I sin, I = s1 s2 s3
BLADES = [(), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)]


def blade_mul(u, v):
    wl = list(u) + list(v)
    sign = 1
    changed = True
    while changed:
        changed = False
        for k in range(len(wl) - 1):
            if wl[k] > wl[k + 1]:
                wl[k], wl[k + 1] = wl[k + 1], wl[k]
                sign = -sign
                changed = True
            elif wl[k] == wl[k + 1]:
                del wl[k:k + 2]
                changed = True
                break
    return sign, tuple(wl)


TABLE = {(u, v): blade_mul(u, v) for u in BLADES for v in BLADES}


def mv(name):
    return {bl: sp.Symbol("%s%d" % (name, k), real=True) for k, bl in enumerate(BLADES)}


def mmul(p_, q_):
    out = {bl: 0 for bl in BLADES}
    for u, cu in p_.items():
        for v, cv in q_.items():
            sg, bl = TABLE[(u, v)]
            out[bl] += sg * cu * cv
    return out


def madd(*ms):
    return {bl: sum(m_.get(bl, 0) for m_ in ms) for bl in BLADES}


def mrev(p_):
    return {bl: (-1) ** (len(bl) * (len(bl) - 1) // 2) * cf for bl, cf in p_.items()}


def mscale(k, p_):
    return {bl: k * cf for bl, cf in p_.items()}


def mvzero(p_, rels=()):
    for cf in p_.values():
        cf = sp.expand(cf)
        if cf != 0 and (not rels or sp.reduced(cf, list(rels))[1] != 0):
            return False
    return True


def msub(p_, q_):
    return madd(p_, mscale(-1, q_))


def cl(p_):
    return mmul(p_, mrev(p_))


cc, ss = sp.symbols("cc ss", real=True)
circle = cc**2 + ss**2 - 1
PS = {(1, 2, 3): 1}
ph_ = {(): cc, (1, 2, 3): ss}                      # e^{I theta}
Q, Q1, Q2, V_ = mv("q"), mv("r"), mv("t"), mv("u")
central_cl = mvzero(msub(mmul(PS, Q), mmul(Q, PS))) and mvzero(madd(mmul(PS, PS), {(): 1}))
right_cl = mvzero(msub(cl(mmul(Q, V_)), mmul(mmul(Q, cl(V_)), mrev(Q))))        # c(JV) = J (V V~) J~
phase_cl = mvzero(msub(cl(mmul(ph_, Q)), cl(Q)), [circle])
two_cl = mvzero(msub(cl(madd(Q1, mmul(ph_, Q2))),
                     madd(cl(Q1), cl(Q2), mmul(mrev(ph_), mmul(Q1, mrev(Q2))), mmul(ph_, mmul(Q2, mrev(Q1))))), [circle])
equal_cl = mvzero(msub(cl(madd(Q, mmul(ph_, Q))), mscale(2 + 2 * cc, cl(Q))), [circle])
check("AB11", central_cl and right_cl and phase_cl and two_cl and equal_cl,
      "Cl(3,0), no matrices: I central, I^2 = -1; c(JV) = J (V V~) J~; c(e^{I theta} J) = c(J); two-path cross terms; equal carriers scale the closure by 2 + 2 cos")

# ---------------------------------------------------------------- AB12: the flux tube from a wedge and a dual
# axis n, position x, step d (vectors).  A(d) = (Phi/2pi) *(n ^ x ^ d) / |n ^ x|^2 with * = I^{-1} times.
def vec(name):
    cs = sp.symbols(name + "1:4", real=True)
    return {(1,): cs[0], (2,): cs[1], (3,): cs[2]}, sp.Matrix(cs)


def grade(p_, g):
    return {bl: cf for bl, cf in p_.items() if len(bl) == g}


nv, nm = vec("n")
xv, xm = vec("x")
dv, dm = vec("d")
PSinv = {(1, 2, 3): -1}                                   # I^{-1} = -I
tri = grade(mmul(mmul(nv, xv), dv), 3)                    # n ^ x ^ d
vol = sp.Matrix.hstack(nm, xm, dm).det()
star_tri = mmul(PSinv, tri)
wedge3 = mvzero(msub(star_tri, {(): vol}))                # *(n ^ x ^ d) = det[n, x, d]
biv = grade(mmul(nv, xv), 2)                              # n ^ x
cross = nm.cross(xm)
dual_biv = mvzero(msub(mmul(PSinv, biv), {(1,): cross[0], (2,): cross[1], (3,): cross[2]}))   # *(n ^ x) = n x x
norm2 = nm.dot(nm) * xm.dot(xm) - nm.dot(xm) ** 2
biv_norm = mvzero(msub(mmul(biv, mrev(biv)), {(): norm2}))          # |n ^ x|^2 = |n|^2 |x|^2 - (n.x)^2
# axis e3: the planar form of AB7
e3 = {nm[0]: 0, nm[1]: 0, nm[2]: 1}
planar = sp.expand(vol.subs(e3) - (xm[0] * dm[1] - xm[1] * dm[0])) == 0 and sp.expand(norm2.subs(e3) - (xm[0]**2 + xm[1]**2)) == 0
# matrix side: tr(N X D) = 2 i det[n, x, d] with N = n.sigma
def sig(m_):
    return m_[0] * sx + m_[1] * sy + m_[2] * sz


mat3 = sp.expand((sig(nm) * sig(xm) * sig(dm)).trace() - 2 * sp.I * vol) == 0
# closed off the axis for any axis: the vector field (n x x)/|n x x|^2 has zero curl
Avec = cross / norm2
curl = sp.Matrix([sp.diff(Avec[2], xm[1]) - sp.diff(Avec[1], xm[2]),
                  sp.diff(Avec[0], xm[2]) - sp.diff(Avec[2], xm[0]),
                  sp.diff(Avec[1], xm[0]) - sp.diff(Avec[0], xm[1])])
closed3 = all(sp.simplify(sp.together(e_)) == 0 for e_ in curl)
check("AB12", wedge3 and dual_biv and biv_norm and planar and mat3 and closed3,
      "*(n^x^d) = det[n,x,d], *(n^x) = n x x, |n^x|^2 = |n|^2|x|^2 - (n.x)^2 in Cl(3,0); axis e3 gives (x dy - y dx)/(x^2+y^2); tr(N X D) = 2i det; zero curl off any axis")

npass = sum(ok for _, ok in results)
print("%d of %d passed" % (npass, len(results)))
raise SystemExit(0 if npass == len(results) else 1)
