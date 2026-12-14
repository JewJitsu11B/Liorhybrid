"""Phase 1, tests T7.2-T7.4: is the component-law region gauge-, embedding- and basis-compatible?  Exact sympy.

Basis of M_n(C): e_0 = sqrt(2/n) 1, e_a = i lambda_a with lambda_a the generalized Gell-Mann matrices (nested
diagonal ones lambda_l = sqrt(2/(l(l+1))) diag(1,..,1,-l,0,..)), so tr(e_a^dag e_b) = 2 delta_ab and
Z_a(J) = tr(e_a^dag J)/2.  L_n = {J : |Z_a(J)| <= 1 for all a}, the set where every component obeys the law
with A_a in [0,1], H_a >= 0 (law_bound, law_unit_disk).

G1  basis: tr(e_a^dag e_b) = 2 delta_ab and J = sum Z_a(J) e_a                                  (n = 2..5)
G2  T7.2 gauge, FAILS for the law: J = 2W, W = (1 + i s_x + i s_y + i s_z)/2 unitary, Z(J) = (1,1,1,1) in L_2,
    J W^dag = 2*1 has Z_0 = 2.  n = 3: J = c S (S cyclic shift), c = 1/max|Z_a(S)|, J S^dag has Z_0 > 1
G3  right multiplication by a unitary acts on Z by a unitary of C^{n^2}: sum |Z_a|^2 is preserved (Born)
G4  T7.3 direct sum, HOLDS: for J in M_n, Z_a(J (+) 0_k) = Z_a(J) for every generator of M_n (nested), the
    e_0 coefficient becomes Z_0 sqrt(n/(n+k)), the new diagonal ones Z_0 sqrt(n/(l(l+1))) (l = n..n+k-1),
    and all other coefficients vanish.  Hence J in L_n => J (+) 0 in L_{n+k}.  (n,k) up to (4,2), symbolic Z
G5  T7.3 tensor, FAILS: J = e_0 in L_n, J (x) 1_m = sqrt(m) e_0' has Z_0 = sqrt(m) > 1
G6  T7.4 adjoint basis change, FAILS: n = 2, J = sum_{a=1..3} e_a (in L_2), a rational g in SU(2) with
    some |Z_a(g J g^dag)| > 1

G7  with H > 0, A < 0 reaches every |Z| > 1 (exact construction); with H = 0 and Re Z > 1, A > 1 is forced
Exit code 0 iff every check passes (a 'FAILS' item passes when the failure is exhibited exactly)."""
import itertools
import random
import sys

import sympy as sp

I = sp.I
RES = []
random.seed(7)


def check(label, ok, text):
    RES.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label + " :: " + text)


def ggm(n):
    """Generalized Gell-Mann matrices, tr(l_a l_b) = 2 delta, nested diagonal ones."""
    L = []
    for j in range(n):
        for k in range(j + 1, n):
            S = sp.zeros(n); S[j, k] = 1; S[k, j] = 1; L.append(S)
            A = sp.zeros(n); A[j, k] = -I; A[k, j] = I; L.append(A)
    for l in range(1, n):
        D = sp.zeros(n)
        for t in range(l):
            D[t, t] = 1
        D[l, l] = -l
        L.append(sp.sqrt(sp.Rational(2, l * (l + 1))) * D)
    return L


def basis(n):
    return [sp.sqrt(sp.Rational(2, n)) * sp.eye(n)] + [I * m for m in ggm(n)]


def coeffs(J, B):
    return [sp.nsimplify(sp.expand((b.H * J).trace() / 2)) if False else sp.expand((b.H * J).trace() / 2) for b in B]


def absq(z):
    return sp.simplify(sp.expand(z * sp.conjugate(z)))


# G1
ok = True
for n in range(2, 6):
    B = basis(n)
    G = sp.Matrix(len(B), len(B), lambda a, b: sp.simplify((B[a].H * B[b]).trace()))
    ok &= G == 2 * sp.eye(n * n)
    J = sp.Matrix(n, n, lambda i, j: sp.Rational(random.randint(-5, 5), 3) + I * random.randint(-5, 5))
    Z = coeffs(J, B)
    ok &= all(sp.simplify(v) == 0 for v in (J - sum((Z[a] * B[a] for a in range(len(B))), sp.zeros(n))))
check("G1", ok, "tr(e_a^dag e_b) = 2 delta and J = sum Z_a e_a, n = 2..5")

# G2 (n = 2)
B2 = basis(2)
W = (sp.eye(2) + sum(B2[1:], sp.zeros(2))) / 2
J = 2 * W
ZJ = coeffs(J, B2)
ZJW = coeffs(J * W.H, B2)
ok2 = (sp.simplify(W * W.H - sp.eye(2)) == sp.zeros(2) and all(absq(z) == 1 for z in ZJ)
       and sp.simplify(ZJW[0] - 2) == 0)
check("G2a", ok2, "n=2: J = 2W has |Z_a| = 1 for all a (J in L_2); J W^dag = 2*1 has Z_0 = 2 > 1")
# n = 3, cyclic shift
B3 = basis(3)
S = sp.Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
ZS = coeffs(S, B3)
mx = max(sp.sqrt(absq(z)) for z in ZS)
c = 1 / mx
ZcS = coeffs(c * S, B3)
Z0 = coeffs(c * S * S.H, B3)[0]
ok3 = all(absq(z) <= 1 for z in ZcS) and sp.simplify(absq(Z0) - 1) > 0
check("G2b", ok3, "n=3: J = c S with c = 1/max|Z_a(S)| = %s is in L_3; J S^dag has |Z_0| = %s > 1"
      % (sp.nsimplify(c), sp.simplify(sp.sqrt(absq(Z0)))))

# G3
ok = True
for n in (2, 3):
    B = basis(n)
    H = sp.Matrix(n, n, lambda i, j: 0)
    for i in range(n):
        for j in range(i, n):
            v = sp.Rational(random.randint(-4, 4), 3) + (I * random.randint(-3, 3) if i != j else 0)
            H[i, j] = v; H[j, i] = sp.conjugate(v)
    U = sp.simplify((sp.eye(n) - I * H) * (sp.eye(n) + I * H).inv())
    J = sp.Matrix(n, n, lambda i, j: sp.Rational(random.randint(-5, 5), 2) + I * random.randint(-3, 3))
    n1 = sum(absq(z) for z in coeffs(J, B))
    n2 = sum(absq(z) for z in coeffs(J * U, B))
    ok &= sp.simplify(n1 - n2) == 0
check("G3", ok, "J -> JU preserves sum |Z_a|^2 (n = 2, 3, Cayley unitaries)")

# G4 direct sum, symbolic
ok = True
for n, k in ((2, 1), (2, 2), (3, 1), (3, 2), (4, 1)):
    Bn, Bm = basis(n), basis(n + k)
    zs = sp.symbols("z0:%d" % (n * n))
    J = sum((zs[a] * Bn[a] for a in range(n * n)), sp.zeros(n))
    E = sp.diag(J, sp.zeros(k))
    Zm = coeffs(E, Bm)
    # generators of M_n sit inside M_{n+k}: off-diagonal pairs (j,k) with k < n, diagonal l < n
    gn, gm = ggm(n), ggm(n + k)
    idx = {}
    for a, m in enumerate(gn):
        mm = sp.diag(m, sp.zeros(k))
        hits = [b for b, q in enumerate(gm) if sp.simplify(q - mm) == sp.zeros(n + k)]
        ok &= len(hits) == 1
        idx[a + 1] = hits[0] + 1
    for a, b in idx.items():
        ok &= sp.simplify(Zm[b] - zs[a]) == 0
    ok &= sp.simplify(Zm[0] - zs[0] * sp.sqrt(sp.Rational(n, n + k))) == 0
    new_diag = []
    for l in range(n, n + k):
        b = [bb for bb, q in enumerate(gm) if q[l, l] != 0 and all(q[t, t] != 0 for t in range(l)) and
             all(q[i, j] == 0 for i in range(n + k) for j in range(n + k) if i != j)
             and all(q[t, t] == 0 for t in range(l + 1, n + k))][0] + 1
        new_diag.append(b)
        ok &= sp.simplify(sp.Abs(Zm[b]) - sp.Abs(zs[0]) * sp.sqrt(sp.Rational(n, l * (l + 1)))) == 0
    used = set(idx.values()) | {0} | set(new_diag)
    ok &= all(sp.simplify(Zm[b]) == 0 for b in range(len(Zm)) if b not in used)
    weights = sp.Rational(n, n + k) + sum(sp.Rational(n, l * (l + 1)) for l in range(n, n + k))
    ok &= weights == 1
check("G4", ok, "J (+) 0: M_n coefficients unchanged, Z_0 splits with weights n/(n+k) + sum n/(l(l+1)) = 1, "
      "rest 0; so L_n -> L_{n+k}  ((n,k) = (2,1),(2,2),(3,1),(3,2),(4,1), symbolic Z)")

# G5 tensor
ok = True
for n, m in ((2, 2), (2, 3), (3, 2)):
    Bn, Bnm = basis(n), basis(n * m)
    J = Bn[0]
    Zt = coeffs(sp.kronecker_product(J, sp.eye(m)), Bnm)
    ok &= coeffs(J, Bn)[0] == 1 and sp.simplify(Zt[0] - sp.sqrt(m)) == 0
check("G5", ok, "J = e_0 in L_n but J (x) 1_m has Z_0 = sqrt(m) > 1  ((n,m) = (2,2),(2,3),(3,2))")

# G6 adjoint basis change, rational SU(2): g = (a + b i s_x + c i s_y + d i s_z)/r with a^2+..+d^2 = r^2
J = sum(B2[1:], sp.zeros(2))
found = None
for a, b, c_, d in itertools.product(range(-3, 4), repeat=4):
    r2 = a * a + b * b + c_ * c_ + d * d
    r = sp.sqrt(r2)
    if r2 == 0 or not r.is_Integer:
        continue
    g = (a * sp.eye(2) + b * B2[1] + c_ * B2[2] + d * B2[3]) / r
    Zg = coeffs(g * J * g.H, B2)
    if any(absq(z) > 1 for z in Zg):
        found = (a, b, c_, d, [sp.simplify(z) for z in Zg])
        break
check("G6", found is not None and all(absq(z) <= 1 for z in coeffs(J, B2)),
      "J = e_1+e_2+e_3 in L_2; g = (%s) in SU(2) gives Z(gJg^dag) = %s" % (found[:4], found[4]) if found else "none")

# G7: with H > 0 allowed, A < 0 reaches every |Z| > 1 (exact construction); with H = 0, Re Z >= 1 is unreachable by A < 0
ok7 = True
for Z in [sp.Integer(2), 1 + sp.I, sp.Rational(3, 2) + sp.I / 3, sp.Integer(-2), 3 * sp.I, 1 + sp.I / 10,
          sp.Rational(11, 10), sp.Rational(-7, 5) + 2 * sp.I]:
    s_ = (sp.Abs(Z) - 1) / 4
    t = sp.Abs(Z + s_) - 1
    A = -t
    r = s_ / t
    w = (Z + s_) / (1 + t)
    ok7 &= bool(sp.simplify(t - s_) > 0) and bool(sp.simplify(r) > 0) and bool(sp.simplify(r - 1) < 0)
    ok7 &= sp.simplify(sp.Abs(w) - 1) == 0 and sp.simplify(sp.expand_complex(A * r + (1 - A) * w - Z)) == 0
    if sp.re(Z) >= 1 and Z != 1:  # H = 0 (r = 1): Z = A + (1 - A) w forces A = (1-|Z|^2)/(2(1-Re Z)) or no solution
        if sp.re(Z) == 1:
            ok7 &= True  # no real A at all on this line (P12)
        else:
            A0 = (1 - sp.Abs(Z) ** 2) / (2 * (1 - sp.re(Z)))
            ok7 &= bool(sp.simplify(A0 - 1) > 0)
check("G7", ok7, "A<0 with r=e^{-H/tau}<1 reaches |Z|>1 (8 exact points incl. Re Z>=1); with H=0 and Re Z>1 the forced A exceeds 1")

print("\nPASS %d / FAIL %d" % (sum(RES), len(RES) - sum(RES)))
sys.exit(0 if all(RES) else 1)
