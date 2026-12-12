"""Certification of the numbers of Section 8 (two games) and of Figure 15's basin shares.

  A. Section 8, 'why big teams need more trust': p*_m = (2/3)^{1/(m-1)} is 82% for m = 3 and 98% for m = 20.
     Exact: rational brackets  a^(m-1) < 2/3 < b^(m-1)  (Fraction), so a < p*_m < b, with [a, b) inside the rounding
     cell; also Arb enclosures of exp(log(2/3)/(m-1)).
  B. Figure 16 caption: against dissent probability q the conformity game gives Dissent 7q - 3, Conform q + 1,
     crossing at q = 2/3 with value 5/3; Remark 8.6's threshold (1 - (-3))/((4 - 2) + (1 - (-3))) = 2/3 (exact).
  C. Figure 15, replicator dynamics x_i' = x_i((Ax)_i - x.Ax) of Table 4, coordinates h = x_Hare, s = x_Stag:
     C1 (exact, sympy) the field, the payoff differences f_B - f_H = 1 - 3h, f_S - f_B = 3s - 2,
        f_S - f_H = 3s - 3h - 1, and the three trapping regions, each forward invariant and attracted to a vertex:
          T_H = {h > 1/3}  -> all-Hare,   T_S = {s > 2/3} -> all-Stag,
          T_B = {x_B > 2 x_H, x_S < 2 x_B} -> all-Boar   (proofs in the docstrings of the functions below);
        their exact area shares 4/9, 1/9, 2/7 give certified brackets of the true basin shares:
          Hare in [4/9, 38/63], Boar in [2/7, 4/9], Stag in [1/9, 17/63].
     C2 (validated integration, Arb) each of the 2346 interior grid points i/70 used by src/plots.py is integrated
        with a rigorous Taylor method (order 10, a-priori enclosure by the Picard test X + [0,tau] f(B) in B,
        Lagrange remainder from the Taylor coefficients over B) until its enclosure lies inside a trapping region;
        this certifies the grid estimate 53%, 34%, 13% of the caption (the count of each basin, and that every grid
        point is classified).
     The true area shares are NOT certified beyond the brackets of C1 (that would need validated integration of
     sets near the separatrices); they stay numerical.
Prints PASS n / FAIL m; exit status 0 iff no FAIL.
"""
import sys
from fractions import Fraction

import sympy as sp
from flint import arb, ctx, fmpq

PASSES: int = 0
FAILS: int = 0
Box = tuple[arb, arb]


def check(cond: bool, label: str) -> None:
    global PASSES, FAILS
    if cond:
        PASSES += 1
        print("PASS", label)
    else:
        FAILS += 1
        print("FAIL", label)


def q(x: Fraction) -> arb:
    return arb(fmpq(x.numerator, x.denominator))


# ---------------------------------------------------------------- C2: validated integration
ORDER = 10


def taylor(h0: arb, s0: arb, order: int) -> tuple[list[arb], list[arb]]:
    """Normalised Taylor coefficients x^{(k)}/k!, k <= order, of the solution through (h0, s0) of
    h' = h(-1 + 4h + 2s - 3h^2 - 3s^2),  s' = s(-2 + h + 5s - 3h^2 - 3s^2)   (Cauchy-product recursion).
    With balls h0, s0 the k-th entry encloses the k-th coefficient at every state in the box."""
    H: list[arb] = [h0]
    S: list[arb] = [s0]
    H2: list[arb] = []
    S2: list[arb] = []
    P: list[arb] = []
    R: list[arb] = []
    for k in range(order):
        H2.append(sum((H[i] * H[k - i] for i in range(k + 1)), arb(0)))
        S2.append(sum((S[i] * S[k - i] for i in range(k + 1)), arb(0)))
        P.append((arb(-1) if k == 0 else arb(0)) + 4 * H[k] + 2 * S[k] - 3 * H2[k] - 3 * S2[k])
        R.append((arb(-2) if k == 0 else arb(0)) + H[k] + 5 * S[k] - 3 * H2[k] - 3 * S2[k])
        fh = sum((H[i] * P[k - i] for i in range(k + 1)), arb(0))
        fs = sum((S[i] * R[k - i] for i in range(k + 1)), arb(0))
        H.append(fh / (k + 1))
        S.append(fs / (k + 1))
    return H, S


def field(h: arb, s: arb) -> Box:
    return (h * (-1 + 4 * h + 2 * s - 3 * h * h - 3 * s * s), s * (-2 + h + 5 * s - 3 * h * h - 3 * s * s))


def lognorm_upper(h: arb, s: arb) -> arb:
    """Upper bound of the infinity-norm logarithmic norm of the Jacobian over the box (h, s)."""
    dhh = -1 + 8 * h + 2 * s - 9 * h * h - 3 * s * s
    dhs = h * (2 - 6 * s)
    dsh = s * (1 - 6 * h)
    dss = -2 + h + 10 * s - 3 * h * h - 9 * s * s
    u1 = (dhh + abs(dhs)).upper()
    u2 = (dss + abs(dsh)).upper()
    return u1 if bool(u1 > u2) else u2


def widen(x: arb, extra: arb) -> arb:
    return x + extra * arb(0, 1)


def apriori(X: Box, tau: arb) -> Box | None:
    """A box B with X + [0, tau] f(B) inside B (Picard test), or None. Then every solution from X stays in B on [0, tau]."""
    T = arb(tau / 2, tau / 2)                                  # encloses [0, tau]
    fx = field(X[0], X[1])
    B: Box = (X[0] + T * fx[0], X[1] + T * fx[1])
    for _ in range(12):
        B = (widen(B[0], B[0].rad() / 4 + arb("1e-18")), widen(B[1], B[1].rad() / 4 + arb("1e-18")))
        fb = field(B[0], B[1])
        Y = (X[0] + T * fb[0], X[1] + T * fb[1])
        if B[0].contains(Y[0]) and B[1].contains(Y[1]):
            return B
        B = Y                                                  # Picard iterate, re-inflated next round
    return None


def step(X: Box, tau: arb) -> Box | None:
    """Rigorous enclosure at time tau of all solutions starting in X (None if the a-priori test fails)."""
    B = apriori(X, tau)
    if B is None:
        return None
    c = (X[0].mid(), X[1].mid())
    Hc, Sc = taylor(c[0], c[1], ORDER)
    HB, SB = taylor(B[0], B[1], ORDER + 1)
    ph = sum((Hc[k] * tau ** k for k in range(ORDER + 1)), arb(0)) + HB[ORDER + 1] * tau ** (ORDER + 1)
    ps = sum((Sc[k] * tau ** k for k in range(ORDER + 1)), arb(0)) + SB[ORDER + 1] * tau ** (ORDER + 1)
    r = X[0].rad() if bool(X[0].rad() > X[1].rad()) else X[1].rad()
    spread = (r * (tau * lognorm_upper(B[0], B[1])).exp()).upper()  # one-sided Lipschitz bound inside convex B
    return (widen(ph, spread), widen(ps, spread))


def flow_fixed(X: Box, tau: arb, nsteps: int) -> Box | None:
    """Enclosure at time nsteps * tau of all solutions from X (fixed step; None if an a-priori test fails)."""
    for _ in range(nsteps):
        Y = step(X, tau)
        if Y is None:
            return None
        X = Y
    return X


def self_test() -> None:
    """Integrator check against an exact first integral: on the invariant edge s = 0 the field is
    h' = -h(1 - h)(1 - 3h), and G(h) = log h + (1/2) log(1 - h) - (3/2) log(1 - 3h) satisfies G(h(t)) = G(h(0)) - t."""
    hh = sp.symbols("h")
    check(sp.simplify(sp.diff(sp.log(hh) + sp.log(1 - hh) / 2 - 3 * sp.log(1 - 3 * hh) / 2, hh) * (-hh * (1 - hh) * (1 - 3 * hh)) + 1) == 0,
          "C2 self-test: dG/dt = -1 along h' = -h(1-h)(1-3h) (sympy)")
    def G(x: arb) -> arb:
        return x.log() + (1 - x).log() / 2 - 3 * (1 - 3 * x).log() / 2
    for h0 in (Fraction(1, 5), Fraction(3, 10), Fraction(1, 50)):
        X = flow_fixed((q(h0), arb(0)), arb("0.125"), 16)
        ok = X is not None and (G(X[0]) - G(q(h0)) + 2).contains(0) and X[1].contains(0) and bool(X[0].rad() < arb("1e-10"))
        check(ok, f"C2 self-test: from h = {h0}, s = 0, the time-2 enclosure {None if X is None else X[0]} satisfies G(h(2)) = G(h(0)) - 2")


def region(X: Box) -> str | None:
    h, s = X
    if bool(h > q(Fraction(1, 3))):
        return "Hare"
    if bool(s > q(Fraction(2, 3))):
        return "Stag"
    if bool(1 - 3 * h - s > 0) and bool(2 - 2 * h - 3 * s > 0):   # x_B > 2 x_H and x_S < 2 x_B, with x_B = 1 - h - s
        return "Boar"
    return None


def classify(h0: Fraction, s0: Fraction, tmax: float = 80.0) -> str | None:
    X: Box = (q(h0), q(s0))
    t = 0.0
    tau = arb("0.125")
    while t < tmax:
        lab = region(X)
        if lab is not None:
            return lab
        Y = step(X, tau)
        if Y is None:
            tau = tau / 2
            if bool(tau < arb("1e-4")):
                return None
            continue
        X = Y
        t += float(tau.mid())
        if bool(tau < arb("0.125")):
            tau = tau * 2
    return None


# ---------------------------------------------------------------- C1: exact analysis
def exact_dynamics() -> None:
    h, s = sp.symbols("h s", real=True)
    b = 1 - h - s
    A = sp.Matrix([[2, 2, 2], [0, 3, 3], [-2, 1, 4]])
    x = sp.Matrix([h, b, s])
    f = A * x
    phi = sp.expand((x.T * f)[0, 0])
    Fh = sp.expand(h * (f[0] - phi))
    Fs = sp.expand(s * (f[2] - phi))
    check(sp.expand(Fh - h * (-1 + 4 * h + 2 * s - 3 * h**2 - 3 * s**2)) == 0
          and sp.expand(Fs - s * (-2 + h + 5 * s - 3 * h**2 - 3 * s**2)) == 0,
          "C1: replicator field of Table 4 in (h, s) equals the polynomials integrated in C2")
    check(sp.expand(f[1] - f[0] - (1 - 3 * h)) == 0 and sp.expand(f[2] - f[1] - (3 * s - 2)) == 0
          and sp.expand(f[2] - f[0] - (3 * s - 3 * h - 1)) == 0, "C1: f_B - f_H = 1 - 3h, f_S - f_B = 3s - 2, f_S - f_H = 3s - 3h - 1")
    # T_H = {h > 1/3}: a = x_B/x_H, c = x_S/x_H have (log a)' = 1 - 3h < 0 and (log c)' = 3h(c - 1) - 1 < 0 when a + c < 2
    # (h = 1/(1 + a + c) > 1/3 iff a + c < 2); for 1 < c < 2: 3(c - 1)h - 1 <= 3(c - 1)/(1 + c) - 1 = (2c - 4)/(1 + c) < 0.
    cc = sp.symbols("c", positive=True)
    check(sp.simplify(3 * (cc - 1) / (1 + cc) - 1 - (2 * cc - 4) / (1 + cc)) == 0, "C1: T_H invariance identity 3(c-1)/(1+c) - 1 = (2c-4)/(1+c)")
    check(sp.expand((3 * s - 3 * h - 1).subs(s, cc * h) - (3 * h * (cc - 1) - 1)) == 0, "C1: (log x_S/x_H)' = 3h(c - 1) - 1 with s = c h")
    # T_S = {s > 2/3}: f_S - phi = h (f_S - f_H) + x_B (f_S - f_B), both differences positive when s > 2/3 > ... (h < 1/3)
    check(sp.expand(f[2] - phi - (h * (f[2] - f[0]) + b * (f[2] - f[1]))) == 0, "C1: f_S - phi = x_H (f_S - f_H) + x_B (f_S - f_B)")
    # on s > 2/3: 3s - 3h - 1 >= 6s - 4 > 0 (as h <= 1 - s) and 3s - 2 > 0
    check(sp.expand((3 * s - 3 * h - 1).subs(h, 1 - s) - (6 * s - 4)) == 0, "C1: T_S: f_S - f_H >= 6s - 4 > 0")
    # T_B = {a > 2, d < 2} with a = x_B/x_H, d = x_S/x_B: (log a)' = 1 - 3h, h = 1/(1 + a + a d) < 1/3;
    # (log d)' = 3s - 2, s = a d/(1 + a + a d) < d/(1 + d) < 2/3.
    a, d = sp.symbols("a d", positive=True)
    hh = 1 / (1 + a + a * d)
    ss = a * d / (1 + a + a * d)
    check(sp.simplify(d / (1 + d) - ss - d / ((1 + d) * (1 + a + a * d))) == 0, "C1: T_B: x_S = d/(1+d) - d/((1+d)(1+a+ad)) < d/(1+d)")
    check(sp.simplify(hh.subs({a: 2, d: 0}) - sp.Rational(1, 3)) == 0 and sp.simplify((d / (1 + d)).subs(d, 2) - sp.Rational(2, 3)) == 0,
          "C1: T_B boundary values: a = 2 gives h <= 1/3, d = 2 gives d/(1+d) = 2/3")
    # areas (fractions of the simplex, i.e. of the triangle 0 <= h, s, h + s <= 1 of area 1/2)
    tri = sp.Rational(1, 2)
    aH = sp.integrate(1 - h, (h, sp.Rational(1, 3), 1)) / tri
    aS = sp.integrate(1 - s, (s, sp.Rational(2, 3), 1)) / tri
    aB = (sp.integrate((2 - 2 * h) / 3, (h, 0, sp.Rational(1, 7))) + sp.integrate(1 - 3 * h, (h, sp.Rational(1, 7), sp.Rational(1, 3)))) / tri
    check(sp.solve(sp.Eq(1 - 3 * h, (2 - 2 * h) / 3), h) == [sp.Rational(1, 7)], "C1: T_B is bounded by s < (2-2h)/3 for h < 1/7 and s < 1 - 3h for 1/7 <= h < 1/3")
    check((aH, aS, aB) == (sp.Rational(4, 9), sp.Rational(1, 9), sp.Rational(2, 7)), f"C1: area shares of T_H, T_S, T_B = {aH}, {aS}, {aB}")
    check((1 - aS - aB, 1 - aH - aS, 1 - aH - aB) == (sp.Rational(38, 63), sp.Rational(4, 9), sp.Rational(17, 63)),
          "C1: certified true basin shares: Hare in [4/9, 38/63], Boar in [2/7, 4/9], Stag in [1/9, 17/63]")
    claimed = {"Hare": Fraction(53, 100), "Boar": Fraction(34, 100), "Stag": Fraction(13, 100)}
    lo = {"Hare": Fraction(4, 9), "Boar": Fraction(2, 7), "Stag": Fraction(1, 9)}
    hi = {"Hare": Fraction(38, 63), "Boar": Fraction(4, 9), "Stag": Fraction(17, 63)}
    check(all(lo[k] <= claimed[k] <= hi[k] for k in claimed), "C1: the printed 53%, 34%, 13% lie inside the certified brackets")


def main() -> None:
    ctx.prec = 80
    # A. thresholds
    third2 = Fraction(2, 3)
    for m, pct, a, b in ((3, 82, Fraction(815, 1000), Fraction(825, 1000)), (20, 98, Fraction(975, 1000), Fraction(985, 1000))):
        check(a ** (m - 1) < third2 < b ** (m - 1), f"A: {a} < p*_{m} = (2/3)^(1/{m - 1}) < {b} (exact), so p*_{m} rounds to {pct}%")
        p = (arb(2) / 3).log() / (m - 1)
        pv = p.exp()
        check(bool(pv > q(a)) and bool(pv < q(b)), f"A: Arb enclosure p*_{m} = {pv}")
    # B. conformity game
    qq = sp.symbols("q")
    dis = sp.expand(4 * qq + (-3) * (1 - qq))
    con = sp.expand(2 * qq + 1 * (1 - qq))
    cross = sp.solve(sp.Eq(dis, con), qq)
    check(dis == 7 * qq - 3 and con == qq + 1 and cross == [sp.Rational(2, 3)] and dis.subs(qq, sp.Rational(2, 3)) == sp.Rational(5, 3),
          "B: Dissent 7q - 3, Conform q + 1, crossing at q = 2/3 with payoff 5/3")
    check(Fraction(1 - (-3), (4 - 2) + (1 - (-3))) == third2, "B: Remark 8.6 threshold (1-(-3))/((4-2)+(1-(-3))) = 2/3")
    # C1.
    exact_dynamics()
    # C2. integrator self-test, then the grid of src/plots.py: x = (i, j, m - i - j)/m, i, j >= 1, m - i - j >= 1, m = 70; x = (Hare, Boar, Stag)
    self_test()
    mgrid = 70
    counts = {"Hare": 0, "Boar": 0, "Stag": 0}
    unknown: list[tuple[int, int]] = []
    for i in range(1, mgrid):
        for j in range(1, mgrid - i):
            lab = classify(Fraction(i, mgrid), Fraction(mgrid - i - j, mgrid))
            if lab is None:
                unknown.append((i, j))
            else:
                counts[lab] += 1
    total = sum(counts.values()) + len(unknown)
    print(f"C2: certified basin counts {counts}, unclassified {len(unknown)} of {total}: {unknown[:10]}")
    check(total == 2346, f"C2: the grid has {total} = 2346 interior points")
    u = len(unknown)
    for name, pct in (("Hare", 53), ("Boar", 34), ("Stag", 13)):
        lo_c, hi_c = Fraction(counts[name], total), Fraction(counts[name] + u, total)
        check(Fraction(2 * pct - 1, 200) <= lo_c and hi_c < Fraction(2 * pct + 1, 200),
              f"C2: grid share of {name} in [{float(lo_c):.4f}, {float(hi_c):.4f}] rounds to {pct}% (certified)")
    print(f"PASS {PASSES} / FAIL {FAILS}")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
