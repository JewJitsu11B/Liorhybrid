"""Independent check (plain Fractions; no Lean, no sympy) of the U(1) hypercharge data and the
Standard-Model statements in physcheck/PhysCheck.lean.

Reads the torus nerve and loops from NonAbelianLieExamples / NonAbelianExamples and the tables
hyperA, hyperB from PhysCheck.lean, then checks:
  * every hyperA/hyperB entry is a unit complex number (|y|^2 = 1);
  * both are flat on every torus triangle: y(a,b) y(b,c) = y(a,c);
  * the holonomies stated in `hyper_hol` (around x and y at vertex 0);
  * `sm_hyper_inequiv`'s reason: U(1) is abelian, so a closed-loop holonomy is a gauge invariant,
    and the y-holonomies of hyperA and hyperB differ (while x agrees);
  * planted: a corrupted entry breaks flatness, and a wrong stated holonomy is rejected.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
import os
import re
import sys
from fractions import Fraction as F

ROOT = os.environ.get("CUSTODES_TARGET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
npass = nfail = 0


def ok(label, cond):
    global npass, nfail
    if cond:
        npass += 1
        print("PASS", label)
    else:
        nfail += 1
        print("FAIL", label)


def read(rel):
    return open(os.path.join(ROOT, rel), encoding="utf-8").read()


ex = read("lean/Custodes/Algebra/NonAbelianExamples.lean")
pc = read("physcheck/PhysCheck.lean")

m = re.search(r"def torus : Nerve 9 := ⟨\[(.*?)\], \[(.*?)\]⟩", ex)
edges = [tuple(map(int, e)) for e in re.findall(r"\((\d+), (\d+)\)", m.group(1))]
tris = [tuple(map(int, t)) for t in re.findall(r"\((\d+), (\d+), (\d+)\)", m.group(2))]
loops = {nm: [(int(b), f == "true") for b, f in re.findall(r"\((\d+), (true|false)\)", body)]
         for nm, body in re.findall(r"def (torus_[xy]) : List \(Fin 9 × Bool\) := \[(.*?)\]", ex)}

Q = r"⟨(-?\d+(?:/\d+)?), (-?\d+(?:/\d+)?)⟩"


def table(name):
    body = re.search(rf"def {name}_tbl : .*? := \[(.*?)\]\n", pc).group(1)
    return {(int(i), int(j)): (F(a), F(b)) for i, j, a, b in re.findall(rf"\(\((\d+), (\d+)\), {Q}\)", body)}


def mul(x, y):
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def conj(x):
    return (x[0], -x[1])


def hol(y, a, path):
    acc = (F(1), F(0))
    for b, f in path:
        acc = mul(acc, y[(a, b)] if f else conj(y[(b, a)]))
        a = b
    return acc, a


def flat(y):
    return all(mul(y[(a, b)], y[(b, c)]) == y[(a, c)] for a, b, c in tris)


A, B = table("hyperA"), table("hyperB")
ok("torus nerve parsed: 9 vertices, 27 edges, 18 triangles", len(edges) == 27 and len(tris) == 18)
ok("loops torus_x, torus_y parsed", set(loops) == {"torus_x", "torus_y"})
for nm, y in (("hyperA", A), ("hyperB", B)):
    ok(f"{nm}: one entry per torus edge", sorted(y) == sorted(edges))
    ok(f"{nm}: every entry has |y|^2 = 1", all(v[0] ** 2 + v[1] ** 2 == 1 for v in y.values()))
    ok(f"{nm}: flat on all 18 triangles", flat(y))
    for lp in ("torus_x", "torus_y"):
        ok(f"{nm}: {lp} is a closed loop at 0", hol(y, 0, loops[lp])[1] == 0)

stated = re.search(r"theorem hyper_hol : (.*?) := by", pc, re.S).group(1)
st = {(w, l): (F(a), F(b)) for w, l, a, b in re.findall(rf"holQ1 hyper([AB]) 0 torus_([xy]) = {Q}", stated)}
ok("hyper_hol states 4 values", len(st) == 4)
for (w, l), v in sorted(st.items()):
    ok(f"hol(hyper{w}, torus_{l}) = {v[0]} + {v[1]} i", hol(A if w == "A" else B, 0, loops[f"torus_{l}"])[0] == v)

hA_y, hB_y = hol(A, 0, loops["torus_y"])[0], hol(B, 0, loops["torus_y"])[0]
hA_x, hB_x = hol(A, 0, loops["torus_x"])[0], hol(B, 0, loops["torus_x"])[0]
ok("sm_hyper_inequiv: y-holonomies differ (abelian gauge invariant), x-holonomies agree",
   hA_y != hB_y and hA_x == hB_x)

# planted
bad = dict(A)
e = edges[5]
bad[e] = mul(bad[e], (F(3, 5), F(4, 5)))
ok("planted: corrupted hyperA entry breaks flatness", not flat(bad))
wrong = (st[("A", "y")][0], -st[("A", "y")][1])
ok("planted: wrong stated holonomy rejected", hol(A, 0, loops["torus_y"])[0] != wrong)

print(f"PASS={npass} FAIL={nfail}")
sys.exit(1 if nfail else 0)
