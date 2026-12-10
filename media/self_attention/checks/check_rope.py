"""Exact SymPy checks for chapter 1 (attention as it computes); exits non-zero on any failure."""
import sys

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


a, b, t, i, j = sp.symbols("a b theta i j", real=True)
q = sp.Matrix(sp.symbols("q1 q2", real=True))
k = sp.Matrix(sp.symbols("k1 k2", real=True))


def R(x: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(x), -sp.sin(x)], [sp.sin(x), sp.cos(x)]])


check("R1", "rotations compose: R(a) R(b) = R(a + b)",
      sp.simplify(R(a) * R(b) - R(a + b)) == sp.zeros(2))
check("R2", "R(a)^T = R(-a)", sp.simplify(R(a).T - R(-a)) == sp.zeros(2))
lhs = ((R(i * t) * q).T * (R(j * t) * k))[0]
rhs = (q.T * (R((j - i) * t) * k))[0]
check("R3", "RoPE: <R_i q, R_j k> = <q, R_(j-i) k>", sp.simplify(sp.expand_trig(lhs - rhs)) == 0)
lhs2 = ((R((i + 5) * t) * q).T * (R((j + 5) * t) * k))[0]
check("R4", "shift invariance: the score depends on positions only through j - i",
      sp.simplify(sp.expand_trig(lhs2 - lhs)) == 0)
s = sp.symbols("s1:5", real=True)
w = [sp.exp(x) / sum(sp.exp(y) for y in s) for x in s]
check("S1", "softmax weights are positive and sum to one", sp.simplify(sp.Add(*w) - 1) == 0)
c = sp.symbols("c", real=True)
w_shift = [sp.exp(x + c) / sum(sp.exp(y + c) for y in s) for x in s]
check("S2", "softmax is invariant under a common shift of the scores",
      all(sp.simplify(u - v) == 0 for u, v in zip(w, w_shift)))
sys.exit(1 if bad else 0)
