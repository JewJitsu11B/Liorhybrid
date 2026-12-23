"""Second computer algebra system: the identities of the paper over the field of rational functions in Sage."""

from itertools import product

from sage.all import PolynomialRing, QQ, SymmetricGroup, TropicalSemiring, matrix, vector

ok = bad = 0


def check(name, cond):
    global ok, bad
    if cond:
        ok += 1
    else:
        bad += 1
        print("FAIL", name)


B = (0, 1)
R = PolynomialRing(QQ, "u,f0,f1,h0,h1,g00,g01,g10,g11")
u, f0, f1, h0, h1, g00, g01, g10, g11 = R.gens()
K = R.fraction_field()
pick = lambda q, v: K(q) if v else K(1 - q)
F, H, G = (f0, f1), (h0, h1), {(0, 0): g00, (0, 1): g01, (1, 0): g10, (1, 1): g11}
full = {(a, x, m, y): pick(u, a) * pick(F[a], x) * pick(H[x], m) * pick(G[m, a], y) for a, x, m, y in product(B, repeat=4)}
obs = {(x, m, y): full[0, x, m, y] + full[1, x, m, y] for x, m, y in product(B, repeat=3)}
S = lambda law, **k: sum(p for w, p in law.items() if all(w[int(i[1:])] == v for i, v in k.items()))
for x, y in product(B, B):
    truth = sum(pick(u, a) * pick(H[x], m) * pick(G[m, a], y) for a, m in product(B, B))
    front = sum(S(obs, i0=x, i1=m) / S(obs, i0=x) * sum(S(obs, i0=t) * obs[t, m, y] / S(obs, i0=t, i1=m) for t in B) for m in B)
    check("front-door as an identity of rational functions", truth == front)
    # U -> (X, Y) with an arrow X -> Y: adjust for the observed U
    back = sum(sum(full[a, s, m, t] for s, m, t in product(B, repeat=3)) *
               sum(full[a, s, x, y] for s in B) / sum(full[a, s, x, t] for s, t in product(B, B)) for a in B)
    check("back-door as an identity of rational functions", back == sum(pick(u, a) * pick(G[x, a], y) for a in B))

# published tables, exactly
for cells, want in (((50, 10, 1, 2, 10, 5, 2, 20), (QQ(8783) / 34650, QQ(4013) / 7400)),
                    ((14, 5, 16, 5, 10, 21, 10, 19), (QQ(449) / 899, QQ(599) / 1197)),
                    ((30, 5, 20, 5, 5, 5, 25, 5), (QQ(11) / 45, QQ(37) / 175))):
    p = {k: QQ(v) / 100 for k, v in zip(product(B, repeat=3), cells)}
    for x in B:
        front = sum(S(p, i0=x, i1=m) / S(p, i0=x) * sum(S(p, i0=t) * p[t, m, 1] / S(p, i0=t, i1=m) for t in B) for m in B)
        check("published table", front == want[x])

# linear models: the inverse of I - A is the sum over directed paths, for symbolic coefficients on five variables
P = PolynomialRing(QQ, "a", 10)
a = iter(P.gens())
A = matrix(P, 5, 5, lambda i, j: next(a) if j < i else 0)
T = sum(A**k for k in range(5))
I5 = matrix.identity(P, 5)
check("two-sided inverse", (I5 - A) * T == I5 and T * (I5 - A) == I5 and A**5 == 0)
for i in range(5):
    cut = matrix(P, 5, 5, lambda r, c: 0 if r == i else A[r, c])
    check("cutting a row keeps the effects of that variable", sum(cut**k for k in range(5)).column(i) == T.column(i))

# the memory kernel is the only correction when hidden variables are eliminated
Q = PolynomialRing(QQ, "m", 14)
q = Q.gens()
Avv, Avh, Ahv, Ahh = matrix(Q, 2, 2, q[0:4]), matrix(Q, 2, 1, q[4:6]), matrix(Q, 1, 2, q[6:8]), matrix(Q, 1, 1, q[8:9])
v, h = [vector(Q, q[9:11])], [vector(Q, [0])]
for t in range(5):
    v.append(Avv * v[t] + Avh * h[t])
    h.append(Ahv * v[t] + Ahh * h[t])
for t in range(5):
    past = sum((Avh * Ahh ** (t - 1 - s) * Ahv * v[s] for s in range(t)), vector(Q, [0, 0]))
    check("memory kernel", v[t + 1] == Avv * v[t] + past)

# min-plus arithmetic finds cheapest routes
Tr = TropicalSemiring(QQ, use_min=True)
C = [[3, 1, 4], [1, 5, 9], [2, 6, 5]]
for x, y in product(range(3), range(3)):
    best = sum((Tr(C[x][k]) * Tr(C[k][y]) for k in range(3)), Tr.zero())
    check("cheapest two-step route", best == Tr(min(C[x][k] + C[k][y] for k in range(3))))

# relabeling the hidden cause changes nothing that can be seen
for s in SymmetricGroup(2):
    r = lambda a: s(a + 1) - 1
    check("hidden labels", all(sum(full[r(a), x, m, y] for a in B) == obs[x, m, y] for x, m, y in product(B, repeat=3)))

print("PASS=%d FAIL=%d" % (ok, bad))
raise SystemExit(bad != 0)
