"""Independent check (plain Fractions, and sympy for the ℤ₆ invariances; no Lean) of the U(1) hypercharge data and the
Standard-Model statements in physcheck/PhysCheck.lean.

Reads the torus nerve and loops from NonAbelianLieExamples / NonAbelianExamples and the tables
hyperA, hyperB from PhysCheck.lean, then checks:
  * every hyperA/hyperB entry is a unit complex number (|y|^2 = 1);
  * both are flat on every torus triangle: y(a,b) y(b,c) = y(a,c);
  * the holonomies stated in `hyper_hol` (around x and y at vertex 0);
  * `sm_hyper_inequiv`'s reason: U(1) is abelian, so a closed-loop holonomy is a gauge invariant,
    and the y-holonomies of hyperA and hyperB differ (while x agrees);
  * the ℤ₆ quotient (smZ6_*): the generator (α² I₃, ᾱ³ I₂, α) multiplies the y-holonomy by α and the
    colour Wilson loop by α², so z⁶ and tr³ are ℤ₆ invariants (checked with sympy over all six α);
    z⁶ ≠ 1, z_A⁶ ≠ z_B⁶, the cubes of the two SU(3) Wilson loops (su3_wilson) differ, and (weak
    sector: ᾱ³ = ±1) the squares of the two SU(2) Wilson loops (su2_wilson) differ;
  * planted: a corrupted entry breaks flatness, and a wrong stated holonomy is rejected.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
import os
import re
import sys
from fractions import Fraction as F

ROOT = os.environ.get("CUSTODES_TARGET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
        print("PASS", label)
    else:
        nfail += 1
        print("FAIL", label)


def read(rel: str) -> str:
    return open(os.path.join(ROOT, rel), encoding="utf-8").read()


def found(m: re.Match[str] | None, what: str) -> re.Match[str]:
    if m is None:
        raise ValueError(f"{what} not found")
    return m


ex = read("lean/Custodes/Algebra/NonAbelianExamples.lean")
pc = read("physcheck/PhysCheck.lean")

m = found(re.search(r"def torus : Nerve 9 := ⟨\[(.*?)\], \[(.*?)\]⟩", ex), "torus nerve")
edges = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", m.group(1))]
tris = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"\((\d+), (\d+), (\d+)\)", m.group(2))]
loops = {nm: [(int(b), f == "true") for b, f in re.findall(r"\((\d+), (true|false)\)", body)]
         for nm, body in re.findall(r"def (torus_[xy]) : List \(Fin 9 × Bool\) := \[(.*?)\]", ex)}

Q = r"⟨(-?\d+(?:/\d+)?), (-?\d+(?:/\d+)?)⟩"
Gauss = tuple[F, F]                       # a Gaussian rational (re, im)
Table = dict[tuple[int, int], Gauss]


def table(name: str) -> Table:
    body = found(re.search(rf"def {name}_tbl : .*? := \[(.*?)\]\n", pc), f"{name}_tbl").group(1)
    return {(int(i), int(j)): (F(a), F(b)) for i, j, a, b in re.findall(rf"\(\((\d+), (\d+)\), {Q}\)", body)}


def mul(x: Gauss, y: Gauss) -> Gauss:
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def conj(x: Gauss) -> Gauss:
    return (x[0], -x[1])


def hol(y: Table, a: int, path: list[tuple[int, bool]]) -> tuple[Gauss, int]:
    acc = (F(1), F(0))
    for b, f in path:
        acc = mul(acc, y[(a, b)] if f else conj(y[(b, a)]))
        a = b
    return acc, a


def flat(y: Table) -> bool:
    return all(mul(y[(a, b)], y[(b, c)]) == y[(a, c)] for a, b, c in tris)

# ---- ℤ₆ quotient ----------------------------------------------------------------------------
import sympy  # noqa: E402


def pw(x: Gauss, k: int) -> Gauss:
    r = (F(1), F(0))
    for _ in range(k):
        r = mul(r, x)
    return r


def main() -> None:
    A, B = table("hyperA"), table("hyperB")
    ok("torus nerve parsed: 9 vertices, 27 edges, 18 triangles", len(edges) == 27 and len(tris) == 18)
    ok("loops torus_x, torus_y parsed", set(loops) == {"torus_x", "torus_y"})
    for nm, y in (("hyperA", A), ("hyperB", B)):
        ok(f"{nm}: one entry per torus edge", sorted(y) == sorted(edges))
        ok(f"{nm}: every entry has |y|^2 = 1", all(v[0] ** 2 + v[1] ** 2 == 1 for v in y.values()))
        ok(f"{nm}: flat on all 18 triangles", flat(y))
        for lp in ("torus_x", "torus_y"):
            ok(f"{nm}: {lp} is a closed loop at 0", hol(y, 0, loops[lp])[1] == 0)

    stated = found(re.search(r"theorem hyper_hol : (.*?) := by", pc, re.S), "hyper_hol").group(1)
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


    one = (F(1), F(0))
    ok("smZ6_obstructed: (hyperA y-holonomy)^6 != 1", pw(hA_y, 6) != one)
    ok("smZ6_hyper_inequiv: (hyperA y-hol)^6 != (hyperB y-hol)^6", pw(hA_y, 6) != pw(hB_y, 6))
    lie = read("lean/Custodes/Algebra/NonAbelianLieExamples.lean")
    wm = found(re.search(rf"theorem su3_wilson : \(holQ su3_g1 0 torus_xy\)\.trace = {Q} ∧\s*"
                    rf"\(holQ su3_g2 0 torus_xy\)\.trace = {Q}", lie), "su3_wilson")
    t1, t2 = (F(wm.group(1)), F(wm.group(2))), (F(wm.group(3)), F(wm.group(4)))
    ok("smZ6_colour_inequiv: (Wilson g1)^3 != (Wilson g2)^3", pw(t1, 3) != pw(t2, 3))
    w2 = found(re.search(rf"theorem su2_wilson : \(holQ su2_g1 0 torus_xy\)\.trace = {Q} ∧\s*"
                     rf"\(holQ su2_g2 0 torus_xy\)\.trace = {Q}", lie), "su2_wilson")
    u1, u2 = (F(w2.group(1)), F(w2.group(2))), (F(w2.group(3)), F(w2.group(4)))
    ok("smZ6_weak_inequiv: (SU(2) Wilson g1)^2 != (SU(2) Wilson g2)^2", pw(u1, 2) != pw(u2, 2))
    X, T = sympy.symbols("X T", seq=True)
    inv_ok = True
    for k in range(6):
        a = sympy.exp(2 * sympy.pi * sympy.I * k / 6)
        c3, c2, c1 = a ** 2, sympy.conjugate(a) ** 3, a      # Physlib's ℤ₆ element (α² I₃, ᾱ³ I₂, α)
        inv_ok &= sympy.simplify(c3 ** 3 - 1) == 0           # det(α² I₃) = 1: lies in SU(3)
        inv_ok &= sympy.simplify(c2 ** 2 - 1) == 0           # det(ᾱ³ I₂) = 1: lies in SU(2)
        inv_ok &= sympy.simplify(sympy.expand((c1 * X) ** 6) - X ** 6) == 0     # hypercharge z ↦ αz
        inv_ok &= sympy.simplify(sympy.expand((c3 * T) ** 3) - T ** 3) == 0     # Wilson tr ↦ α² tr
        inv_ok &= sympy.simplify(sympy.expand((c2 * T) ** 2) - T ** 2) == 0     # weak tr ↦ ᾱ³ tr = ±tr
    ok("ℤ₆: det conditions hold and z^6, tr_3^3, tr_2^2 are invariant under all six elements (sympy)", inv_ok)
    # planted: the invariant must NOT separate a Wilson loop from its centre-shifted copy ω·t1
    w3 = sympy.exp(2 * sympy.pi * sympy.I / 3)
    t1s = sympy.Rational(t1[0]) + sympy.I * sympy.Rational(t1[1])
    ok("planted: tr^3 cannot tell t1 from its centre shift ω·t1 (the invariant is blind to ℤ₃, as it must be)",
       sympy.simplify(sympy.expand((w3 * t1s) ** 3 - t1s ** 3)) == 0 and sympy.simplify(w3 * t1s - t1s) != 0)
    # planted: the weak invariant must not separate u1 from -u1, and the plain trace is not invariant
    u1s = sympy.Rational(u1[0]) + sympy.I * sympy.Rational(u1[1])
    c2m = sympy.conjugate(sympy.exp(2 * sympy.pi * sympy.I / 6)) ** 3                 # = -1
    ok("planted: tr_2^2 cannot tell u1 from -u1, while tr_2 itself is not ℤ₆ invariant",
       sympy.simplify((c2m * u1s) ** 2 - u1s ** 2) == 0 and sympy.simplify(c2m * u1s - u1s) != 0)
    # planted: a non-invariant (z^5) is NOT preserved by the generator
    a = sympy.exp(2 * sympy.pi * sympy.I / 6)
    ok("planted: z^5 is not a ℤ₆ invariant", sympy.simplify((a * X) ** 5 - X ** 5) != 0)

    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
