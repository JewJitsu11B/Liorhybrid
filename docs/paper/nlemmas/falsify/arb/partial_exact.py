"""Exact certification of Proposition 4.2(b) for M, (d) and (e) (Section 4, partial satisfaction).

Replaces the floating-point LP and the 1/20 grid of partial_check.py by exact rational arithmetic:
  * val(C) = 2/3, val(M) = 1/2: each LP optimum is certified by an exact primal point together with an exact
    dual certificate (nonnegative multipliers whose combination of the constraints reads  m <= value).
    The optima are recomputed independently with sympy's exact simplex (sympy.solvers.simplex.lpmax).
  * val(U) = 0: every z in U has min_i z_i = 0 by definition, and 0 is attained (z = 0).
  * maximal elements of M = {z in [0,1]^2 x {0,1} : z1 + z2 + z3 <= 2}: symbolic proof that the points of
    {z1 + z2 = 1, z3 = 1} and (1,1,0) are maximal, and an explicit strictly larger point of M for every other
    point (checked symbolically, and exhaustively on the 1/60 rational grid, both in Fraction arithmetic).
  * (e): (1,1,1) lies in none of C, U, M (exact).
Prints PASS n / FAIL m; exit status 0 iff no FAIL.
"""
import sys
from fractions import Fraction

import sympy as sp
from sympy.solvers.simplex import lpmax

Q = Fraction
Vec3 = tuple[Fraction, Fraction, Fraction]
Row = tuple[Fraction, ...]

PASSES: int = 0
FAILS: int = 0


def check(cond: bool, label: str) -> None:
    global PASSES, FAILS
    if cond:
        PASSES += 1
        print("PASS", label)
    else:
        FAILS += 1
        print("FAIL", label)


# Variables (z1, z2, z3, m).  Constraints a.x <= b, as rows (a1, a2, a3, a4, b).
def lp_rows(h_fixed: Fraction | None) -> list[Row]:
    rows: list[Row] = [(Q(1), Q(1), Q(1), Q(0), Q(2))]                         # z1 + z2 + z3 <= 2
    for i in range(3):
        a = [Q(0)] * 4
        a[i] = Q(-1)
        a[3] = Q(1)
        rows.append((a[0], a[1], a[2], a[3], Q(0)))                             # m - z_i <= 0
    for i in range(3):
        up = [Q(0)] * 4
        up[i] = Q(1)
        rows.append((up[0], up[1], up[2], up[3], Q(1)))                         # z_i <= 1
        lo = [Q(0)] * 4
        lo[i] = Q(-1)
        rows.append((lo[0], lo[1], lo[2], lo[3], Q(0)))                         # -z_i <= 0
    if h_fixed is not None:
        rows.append((Q(0), Q(0), Q(1), Q(0), h_fixed))                         # z3 <= h
        rows.append((Q(0), Q(0), Q(-1), Q(0), -h_fixed))                        # -z3 <= -h
    return rows


def primal_ok(rows: list[Row], x: tuple[Fraction, Fraction, Fraction, Fraction]) -> bool:
    return all(sum((r[k] * x[k] for k in range(4)), Q(0)) <= r[4] for r in rows)


def dual_bound(rows: list[Row], y: list[Fraction]) -> Fraction | None:
    """If y >= 0 and sum_j y_j a_j = (0,0,0,1), then m <= sum_j y_j b_j for every feasible point; return that bound."""
    if len(y) != len(rows) or any(v < 0 for v in y):
        return None
    comb = [sum((y[j] * rows[j][k] for j in range(len(rows))), Q(0)) for k in range(4)]
    if comb != [Q(0), Q(0), Q(0), Q(1)]:
        return None
    return sum((y[j] * rows[j][4] for j in range(len(rows))), Q(0))


def sympy_opt(h_fixed: int | None) -> sp.Expr:
    z1, z2, z3, m = sp.symbols("z1 z2 z3 m")
    zs = [z1, z2, z3]
    cons: list[sp.Basic] = [z1 + z2 + z3 <= 2]
    for z in zs:
        cons += [m <= z, z >= 0, z <= 1]
    if h_fixed is not None:
        cons.append(sp.Eq(z3, h_fixed))
    val, _ = lpmax(m, cons)
    assert isinstance(val, sp.Expr)
    return val


def in_C(z: Vec3) -> bool:
    return all(0 <= c <= 1 for c in z) and sum(z, Q(0)) <= 2


def in_U(z: Vec3) -> bool:
    return all(0 <= c <= 1 for c in z) and min(z) == 0


def in_M(z: Vec3) -> bool:
    return 0 <= z[0] <= 1 and 0 <= z[1] <= 1 and z[2] in (Q(0), Q(1)) and sum(z, Q(0)) <= 2


def leq(a: Vec3, b: Vec3) -> bool:
    return all(x <= y for x, y in zip(a, b))


def in_claimed_max(z: Vec3) -> bool:
    return (z[2] == 1 and z[0] + z[1] == 1) or z == (Q(1), Q(1), Q(0))


def dominator(z: Vec3) -> Vec3:
    """For z in M outside the claimed maximal set, a point of M that is >= z and != z (from the proof in the text)."""
    if z[2] == 1:
        return (1 - z[1], z[1], Q(1))       # z1 + z2 < 1: raise z1 to 1 - z2
    return (Q(1), Q(1), Q(0))               # z3 = 0


def main() -> None:
    # (d) val(C) = 2/3
    rows = lp_rows(None)
    third = Q(1, 3)
    check(primal_ok(rows, (Q(2, 3), Q(2, 3), Q(2, 3), Q(2, 3))), "val(C): (2/3,2/3,2/3) with m = 2/3 is feasible")
    yC = [third, third, third, third] + [Q(0)] * 6       # (1/3)(sum z <= 2) + (1/3) sum_i (m - z_i <= 0)
    check(dual_bound(rows, yC) == Q(2, 3), "val(C) <= 2/3: exact dual certificate y = (1/3, 1/3, 1/3, 1/3, 0, ...)")
    check(sp.nsimplify(sympy_opt(None)) == sp.Rational(2, 3), "val(C) = 2/3 by sympy exact simplex")
    # (d) val(M) = 1/2: slices z3 = 1 and z3 = 0
    r1 = lp_rows(Q(1))
    check(primal_ok(r1, (Q(1, 2), Q(1, 2), Q(1), Q(1, 2))), "val(M), z3 = 1: (1/2,1/2,1) with m = 1/2 is feasible")
    y1 = [Q(1, 2), Q(1, 2), Q(1, 2), Q(0)] + [Q(0)] * 6 + [Q(0), Q(1, 2)]   # (1/2)(sum<=2)+(1/2)(m-z1)+(1/2)(m-z2)+(1/2)(-z3<=-1)
    check(dual_bound(r1, y1) == Q(1, 2), "val(M | z3 = 1) <= 1/2: exact dual certificate")
    r0 = lp_rows(Q(0))
    check(primal_ok(r0, (Q(0), Q(0), Q(0), Q(0))), "val(M), z3 = 0: m = 0 is feasible")
    y0 = [Q(0), Q(0), Q(0), Q(1)] + [Q(0)] * 6 + [Q(1), Q(0)]               # (m - z3 <= 0) + (z3 <= 0)
    check(dual_bound(r0, y0) == Q(0), "val(M | z3 = 0) <= 0: exact dual certificate")
    check(max(Q(1, 2), Q(0)) == Q(1, 2), "val(M) = max(1/2, 0) = 1/2, attained at (1/2, 1/2, 1)")
    check(sp.nsimplify(sympy_opt(1)) == sp.Rational(1, 2) and sp.nsimplify(sympy_opt(0)) == 0, "val(M) slices by sympy exact simplex: 1/2 and 0")
    # (d) val(U) = 0
    s1, s2, s3 = sp.symbols("s1 s2 s3", nonnegative=True)
    check(sp.Min(0, s2, s3) == 0 and sp.Min(s1, 0, s3) == 0 and sp.Min(s1, s2, 0) == 0,
          "val(U) = 0: min_i z_i = 0 on U symbolically (each z in U has a zero coordinate, z >= 0), attained at 0")
    # (e)
    one: Vec3 = (Q(1), Q(1), Q(1))
    check(not in_C(one) and not in_U(one) and not in_M(one), "(e): (1,1,1) lies in none of C, U, M")
    # (b) maximal elements of M: symbolic part
    t, u1, u2 = sp.symbols("t u1 u2", real=True)
    # z = (t, 1-t, 1), 0<=t<=1; an upper bound w = (t+u1, 1-t+u2, 1) in M with u1,u2 >= 0 needs u1 + u2 <= 0.
    budget = sp.expand((t + u1) + (1 - t + u2) + 1 - 2)
    check(budget == u1 + u2, "maximal (s, 1-s, 1): an upper bound in M raises the budget by u1 + u2, so u1 = u2 = 0")
    ups = [w for w in [(Q(1), Q(1), Q(0)), (Q(1), Q(1), Q(1))] if in_M(w)]   # all w >= (1,1,0) with w in [0,1]^2 x {0,1}
    check(ups == [(Q(1), Q(1), Q(0))], "(1,1,0) is maximal: its only upper bounds in [0,1]^2 x {0,1} are itself and (1,1,1), not in M")
    # dominators, symbolic: z3 = 1 and z1 + z2 < 1  ->  (1 - z2, z2, 1)
    a, b = sp.symbols("a b", nonnegative=True)
    dom: tuple[sp.Expr, sp.Expr, sp.Expr] = (1 - b, b, sp.Integer(1))
    check(sp.expand(dom[0] - a - (1 - a - b)) == 0 and sp.expand(sp.Add(*dom) - 2) == 0,
          "z3 = 1, z1 + z2 < 1: (1 - z2, z2, 1) is in M and exceeds z1 by 1 - z1 - z2 > 0")
    # exhaustive exact check on the 1/60 grid
    N = 60
    grid = [Q(k, N) for k in range(N + 1)]
    pts: list[Vec3] = [(x, y, Q(h)) for x in grid for y in grid for h in (0, 1) if in_M((x, y, Q(h)))]
    bad = 0
    for z in pts:
        if in_claimed_max(z):
            # maximal in the continuum: the slice argument; on the grid, nothing strictly above
            if any(leq(z, w) and w != z for w in pts if w[2] >= z[2] and w[0] >= z[0] and w[1] >= z[1]):
                bad += 1
        else:
            w = dominator(z)
            if not (in_M(w) and leq(z, w) and w != z):
                bad += 1
    check(bad == 0, f"maximal elements of M on the exact 1/60 grid ({len(pts)} points): claimed set maximal, every other point dominated")
    print(f"PASS {PASSES} / FAIL {FAILS}")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
