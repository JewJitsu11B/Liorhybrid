"""Cadabra checks of the exterior-algebra sign rules of the n-lemmas paper (Proposition 3.4, Definition 7.1, Prop. 7.5).

Paper locations (docs/paper/nlemmas/src/paper.py):
  Definition 7.1      e_i ^ e_Z = sgn(i, Z) e_{Z u {i}} if i not in Z (else 0), sgn(i, Z) = (-1)^#{j in Z : j < i};
                      checked with Cadabra's wedge product of 1-forms for |K| = 3 and |K| = 4 (all i, Z).
  Proposition 3.4     S_3 acts on Lambda C^3 by e_j -> e_tau(j): on Lambda^3 by sgn tau; on Lambda^2 by signed permutations,
                      e.g. (123) sends e1^e3 to -e1^e2; the proof's (12): e1^e2 -> -e1^e2 and the other two swapped (trace -1);
                      character of Lambda^2 is (3, -1, 0), so Lambda^2 C^3 = std + sgn and Lambda^3 C^3 = sgn.
  Proposition 3.4     complementation Z -> K \\ Z is the Hodge star up to sign: e_Z ^ e_{K\\Z} = s_Z e_K with s_Z = +-1,
                      e_Z ^ e_W = 0 for every other W of complementary degree, and the eps-contraction Hodge star
                      (*w)_{b..} = (1/k!) w_{a..} eps_{a..b..} equals s_Z e_{K\\Z} on components.
  Proposition 7.5     the wedge pairing Lambda^2 R^4 x Lambda^2 R^4 -> Lambda^4 R^4 = R has signature (3, 3), agrees with
                      (1/4) eps_{abcd} w_{ab} w'_{cd}, and is preserved by an SL(4, Z) matrix (scaled by det A otherwise).
Negative controls: the opposite sign convention (it must disagree with the wedge exactly when |Z| is odd), a non-multiple
e1 vs e2, the opposite sign in (123)e1^e3 and in the Hodge star, the N = 2 layer of V (triv + std, not the character of
Lambda^2), a vector of negative square for the Klein pairing, and a det-2 matrix (pairing scaled by exactly 2).
Harness: cdbcommon.harness (Tally self-test, exit status of a failing run in a child process); the number of passing
checks is pinned (EXPECTED_PASSES), and the case counts of the Def. 7.1 and Hodge loops are checked.
Run: python3 cadabra_exterior.py (or through tools/bt_run.py).
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

import sympy

import cadabra2 as cdb
from cdbcommon import Tally, components, exit_with, harness, is_zero_form, scalar

__cdbkernel__: cdb.Kernel = cdb.create_scope()

Blade = tuple[int, ...]
EXPECTED_PASSES: int = 340   # passing checks of a correct run; any other count is one more FAIL


def new_forms_scope(n: int) -> None:
    """Fresh kernel with 1-forms e1..en (Cadabra's wedge product ^ is graded-commutative on them)."""
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    cdb.DifferentialForm(cdb.Ex("{" + ",".join(f"e{i}" for i in range(1, n + 1)) + "}"), cdb.Ex("degree=1"))


def new_index_scope(n: int) -> None:
    """Fresh kernel with indices 1..n. No EpsilonTensor property: with it, `evaluate` generates the epsilon components
    itself and ignores the explicit rules, so the rules passed below would go untested."""
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    names = "{a,b,c,d,f,g,h,k}"
    cdb.Indices(cdb.Ex(names), cdb.Ex("name=vector, position=independent"))
    cdb.Integer(cdb.Ex(names), cdb.Ex(f"1..{n}"))


def wedge(vs: Blade) -> str:
    """e_{v1} ^ ... ^ e_{vk} in the given order (k >= 1: every product checked here is nonempty)."""
    assert vs, "empty wedge product"
    return " ^ ".join(f"e{v}" for v in vs)


def wedge_equal(lhs: Blade, coeff: int, rhs: Blade) -> bool:
    """Cadabra: does e_lhs (in the given order) equal coeff * e_rhs?"""
    ex = cdb.Ex(f"{wedge(lhs)} - ({coeff}) {wedge(rhs)}")
    cdb.sort_product(ex)
    cdb.collect_terms(ex)
    return is_zero_form(ex)


def wedge_residual(lhs: Blade, coeff: int, rhs: Blade) -> str:
    """Cadabra's simplified e_lhs - coeff * e_rhs, as input text."""
    ex = cdb.Ex(f"{wedge(lhs)} - ({coeff}) {wedge(rhs)}")
    cdb.sort_product(ex)
    cdb.collect_terms(ex)
    return ex.input_form().strip()


def wedge_coeff(lhs: Blade, rhs: Blade) -> int | None:
    """The unique c in {1, -1, 0} with e_lhs = c e_rhs, or None if there is none or more than one."""
    hits = [c for c in (1, -1, 0) if wedge_equal(lhs, c, rhs)]
    return hits[0] if len(hits) == 1 else None


def sgn_paper(i: int, z: Blade) -> int:
    return (-1) ** sum(1 for j in z if j < i)


def sgn_wrong(i: int, z: Blade) -> int:
    return (-1) ** sum(1 for j in z if j > i)


def subsets(n: int) -> list[Blade]:
    return [c for k in range(n + 1) for c in itertools.combinations(range(1, n + 1), k)]


# ---------------------------------------------------------------- Definition 7.1 sign rule
def check_def71(t: Tally) -> None:
    new_forms_scope(2)
    t.check(wedge_coeff((1,), (2,)) is None, "negative control: e1 is no multiple c e2 with c in {1, -1, 0}")
    for n in (3, 4):
        new_forms_scope(n)
        inside, outside, disagree = 0, 0, 0
        for i in range(1, n + 1):
            for z in subsets(n):
                if i in z:
                    inside += 1
                    t.check(wedge_coeff((i,) + z, z) == 0, f"Def. 7.1: e{i} ^ e_{z} = 0 (n = {n})")
                    continue
                outside += 1
                target = tuple(sorted(z + (i,)))
                c = wedge_coeff((i,) + z, target)
                t.check(c == sgn_paper(i, z), f"Def. 7.1: e{i} ^ e_{z} = sgn(i, Z) e_(Z+i), Cadabra {c}, paper {sgn_paper(i, z)} (n = {n})")
                # #{j < i} + #{j > i} = |Z|, so the opposite convention differs from the wedge exactly when |Z| is odd
                differs = c != sgn_wrong(i, z)
                t.check(differs == (len(z) % 2 == 1),
                        f"negative control: (-1)^#{{j > i}} differs from the wedge for i = {i}, Z = {z} iff |Z| is odd (n = {n})")
                disagree += differs
        half = n * 2 ** (n - 1)
        t.check(inside == half, f"Def. 7.1: {half} pairs (i, Z) with i in Z checked (n = {n}); got {inside}")
        t.check(outside == half, f"Def. 7.1: {half} pairs (i, Z) with i not in Z checked (n = {n}); got {outside}")
        t.check(disagree == half // 2, f"negative control: (-1)^#{{j > i}} is wrong on half of the {half} pairs (n = {n}); got {disagree}")


# ---------------------------------------------------------------- Proposition 3.4: S_3 on Lambda C^3
def act(p: Blade, z: Blade) -> Blade:
    """tau . (e_{z1} ^ ...) = e_{tau(z1)} ^ ... with tau(j) = p[j-1]."""
    return tuple(p[v - 1] for v in z)


def perm_sign(p: Blade) -> int:
    return (-1) ** sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])


def check_prop34(t: Tally) -> None:
    new_forms_scope(3)
    perms: list[Blade] = list(itertools.permutations((1, 2, 3)))
    lam2: list[Blade] = [(1, 2), (1, 3), (2, 3)]
    c123: Blade = (2, 3, 1)  # (123): 1 -> 2 -> 3 -> 1
    t.check([act(c123, (v,)) for v in (1, 2, 3)] == [(2,), (3,), (1,)], "(123) is the cycle 1 -> 2 -> 3 -> 1")
    want = -1
    t.check(wedge_coeff(act(c123, (1, 3)), (1, 2)) == want, "Prop. 3.4: (123) sends e1^e3 to -e1^e2")
    res = wedge_residual(act(c123, (1, 3)), -want, (1, 2))
    t.check(res == "-2e1 ^ e2", f"negative control: (123) e1^e3 = +e1^e2 fails with residual -2 e1^e2; got {res}")
    t12: Blade = (2, 1, 3)
    t.check([act(t12, (v,)) for v in (1, 2, 3)] == [(2,), (1,), (3,)], "(12) is the transposition 1 <-> 2")
    t.check(wedge_coeff(act(t12, (1, 2)), (1, 2)) == -1, "Prop. 3.4 proof: (12) e1^e2 = -e1^e2")
    t.check(wedge_coeff(act(t12, (1, 3)), (2, 3)) == 1, "Prop. 3.4 proof: (12) sends e1^e3 to e2^e3")
    t.check(wedge_coeff(act(t12, (2, 3)), (1, 3)) == 1, "Prop. 3.4 proof: (12) sends e2^e3 to e1^e3")
    chars: dict[Blade, int] = {}
    for p in perms:
        # Lambda^3: tau acts by sgn tau
        t.check(wedge_coeff(act(p, (1, 2, 3)), (1, 2, 3)) == perm_sign(p), f"Prop. 3.4: tau = {p} acts on Lambda^3 by sgn tau")
        # Lambda^2: a signed permutation matrix in the basis e12, e13, e23
        mat = sympy.zeros(3, 3)
        for col, z in enumerate(lam2):
            image = act(p, z)
            target = tuple(sorted(image))
            c = wedge_coeff(image, target)
            t.check(c in (1, -1), f"Prop. 3.4: tau e_{z} = +-e_{target} (tau = {p}); got {c}")
            mat[lam2.index(target), col] = c if c is not None else 0
        t.check(all(sum(1 for r in range(3) if mat[r, k] != 0) == 1 for k in range(3)),
                f"Prop. 3.4: tau = {p} acts on Lambda^2 by a signed permutation matrix (one entry per column)")
        t.check(all(sum(1 for k in range(3) if mat[r, k] != 0) == 1 for r in range(3)),
                f"Prop. 3.4: tau = {p} acts on Lambda^2 by a signed permutation matrix (one entry per row)")
        chars[p] = int(mat.trace())
    expected = {p: (3 if p == (1, 2, 3) else (-1 if perm_sign(p) == -1 else 0)) for p in perms}
    t.check(chars == expected, f"Prop. 3.4 proof: character of Lambda^2 C^3 is (3, -1, 0); got {chars}")
    triv: dict[Blade, int] = {p: 1 for p in perms}
    sgn: dict[Blade, int] = {p: perm_sign(p) for p in perms}
    std: dict[Blade, int] = {p: (2 if p == (1, 2, 3) else (0 if perm_sign(p) == -1 else -1)) for p in perms}

    def mult(chi: dict[Blade, int], psi: dict[Blade, int]) -> Fraction:
        return Fraction(sum(chi[p] * psi[p] for p in perms), len(perms))

    t.check(len(perms) == 6, "S_3 has 6 elements")
    irreps: dict[str, dict[Blade, int]] = {"triv": triv, "sgn": sgn, "std": std}
    for a, chi in irreps.items():
        for b, psi in irreps.items():
            t.check(mult(chi, psi) == (1 if a == b else 0), f"S_3 character table: <{a}, {b}> = [{a} = {b}]")
    t.check((mult(chars, triv), mult(chars, sgn), mult(chars, std)) == (0, 1, 1), "Prop. 3.4: Lambda^2 C^3 = std + sgn as S_3-modules")
    # the N = 2 layer of V permutes the three 2-subsets: its character counts the fixed ones
    layer2: dict[Blade, int] = {p: sum(1 for z in lam2 if tuple(sorted(act(p, z))) == z) for p in perms}
    t.check(layer2 == {p: triv[p] + std[p] for p in perms}, f"Prop. 3.4: the N = 2 layer of V is triv + std; got {layer2}")
    t.check(layer2 != chars, "negative control: the N = 2 layer of V and Lambda^2 C^3 have different characters")


# ---------------------------------------------------------------- Proposition 3.4: Hodge star = complementation
def blade_components(z: Blade, scale: int) -> dict[Blade, int]:
    return {tuple(z[v] for v in q): scale * perm_sign(q) for q in itertools.permutations(range(len(z)))}


def check_hodge(t: Tally) -> None:
    n = 3
    full: Blade = (1, 2, 3)
    new_forms_scope(n)
    s_of: dict[Blade, int] = {}
    others = 0
    for z in subsets(n):
        comp = tuple(v for v in full if v not in z)
        s = wedge_coeff(z + comp, full)
        t.check(s in (1, -1), f"Prop. 3.4: e_{z} ^ e_(K-Z) = +-e_K; got {s}")
        s_of[z] = s if s is not None else 0
        for w in itertools.combinations(full, n - len(z)):
            if w != comp:
                others += 1
                t.check(wedge_coeff(z + w, full) == 0, f"Prop. 3.4: e_{z} ^ e_{w} = 0 for W != K - Z")
    # sum over k of C(3, k) (C(3, 3 - k) - 1) = 0 + 6 + 6 + 0
    t.check(others == 12, f"Prop. 3.4: 12 pairs (Z, W) with |W| = 3 - |Z|, W != K - Z checked; got {others}")
    t.check(len(s_of) == 8, f"Prop. 3.4: all 8 subsets Z of K checked; got {len(s_of)}")
    # eps-contraction Hodge star, evaluated on components
    new_index_scope(n)
    lo, up = ["a", "b", "c"], ["d", "f", "g"]
    eps = [rf"\epsilon_{{{p[0]} {p[1]} {p[2]}}} = {perm_sign(p)}" for p in itertools.permutations(full)]
    for z in subsets(n):
        k = len(z)
        comp = tuple(v for v in full if v not in z)
        wr = [f"W_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(z, 1).items()] if k else []
        wterm = f"W_{{{' '.join(lo[:k])}}} " if k else ""
        expr = f"1/{math.factorial(k)} {wterm}" + rf"\epsilon_{{{' '.join(lo[:k] + up[:n - k])}}}"
        ex = cdb.Ex(expr)
        cdb.evaluate(ex, cdb.Ex("{" + ", ".join(eps + wr) + "}"), simplify=False)
        got = components(ex)
        for sign, should in ((s_of[z], True), (-s_of[z], False)):
            want: dict[Blade, int] = blade_components(comp, sign)  # {(): sign} for the empty complement
            same = set(got) == set(want) and all(sympy.expand(got[key] - want[key]) == 0 for key in want)
            if should:
                t.check(same, f"Prop. 3.4: *e_{z} = s_Z e_(K-Z) with s_Z = {s_of[z]}; got {got}")
            else:
                t.check(not same, f"negative control: *e_{z} = -s_Z e_(K-Z) must fail")


# ---------------------------------------------------------------- Proposition 7.5: the Klein pairing on Lambda^2 R^4
def unimodular(rng: random.Random) -> sympy.Matrix:
    """A random integer matrix of determinant 1: a product of elementary shears."""
    a = sympy.eye(4)
    for _ in range(12):
        i, j = rng.sample(range(4), 2)
        e = sympy.eye(4)
        e[i, j] = rng.randint(-2, 2)
        a = a * e
    return a


def lambda2_matrix(a: sympy.Matrix, basis: list[Blade]) -> sympy.Matrix:
    """Lambda^2 A on the basis e_ij (i < j), from Cadabra: (Lambda^2 A w)_{ab} = A_{ac} A_{bd} w_{cd}."""
    n = a.rows
    arules = [f"A_{{{i + 1} {j + 1}}} = {a[i, j]}" for i in range(n) for j in range(n)]
    cols: list[sympy.Matrix] = []
    for z in basis:
        rules = arules + [f"W_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(z, 1).items()]
        ex = cdb.Ex(r"A_{a c} A_{b d} W_{c d}")
        cdb.evaluate(ex, cdb.Ex("{" + ", ".join(rules) + "}"), simplify=False)
        comps = components(ex)
        cols.append(sympy.Matrix([comps.get(w, sympy.Integer(0)) for w in basis]))
    return sympy.Matrix.hstack(*cols)


def check_klein(t: Tally) -> None:
    n = 4
    basis: list[Blade] = list(itertools.combinations(range(1, n + 1), 2))
    t.check(basis == [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], "Prop. 7.5: the basis e_ij (i < j) of Lambda^2 R^4")
    new_forms_scope(n)
    gram = sympy.zeros(6, 6)
    for r, z in enumerate(basis):
        for c, w in enumerate(basis):
            v = wedge_coeff(z + w, (1, 2, 3, 4))
            t.check(v is not None, f"Prop. 7.5: e_{z} ^ e_{w} is a multiple of e_1234")
            gram[r, c] = v if v is not None else 0
    t.check(gram == gram.T, "Prop. 7.5: the wedge pairing on Lambda^2 R^4 is symmetric")
    t.check(all(gram[r, r] == 0 for r in range(6)), "Prop. 7.5: every basis 2-blade is isotropic (e_Z ^ e_Z = 0)")
    ev = gram.eigenvals()
    t.check(ev == {1: 3, -1: 3}, f"Prop. 7.5: the wedge pairing has eigenvalues +1, -1 (three each), so signature (3, 3); got {ev}")
    xs = sympy.symbols("x12 x13 x14 x23 x24 x34")
    quad = sympy.expand((sympy.Matrix(xs).T * gram * sympy.Matrix(xs))[0, 0])
    x12, x13, x14, x23, x24, x34 = xs
    t.check(quad == 2 * (x12 * x34 - x13 * x24 + x14 * x23),
            f"Prop. 7.5: w ^ w = 2 (w12 w34 - w13 w24 + w14 w23) e1234 (the Pluecker quadric); got {quad}")
    x = sympy.Matrix([1, 0, 0, 0, 0, -1])  # e12 - e34
    t.check((x.T * gram * x)[0, 0] == -2, "negative control: the pairing is not definite, (e12 - e34)^2 = -2 e1234")
    # the same pairing as (1/4) eps_{abcd} w_{ab} w'_{cd}, evaluated by Cadabra on components
    new_index_scope(n)
    eps = [rf"\epsilon_{{{' '.join(map(str, p))}}} = {perm_sign(p)}" for p in itertools.permutations(range(1, n + 1))]
    t.check(len(eps) == 24, f"Prop. 7.5: 24 nonzero components of eps_abcd; got {len(eps)}")
    for r, z in enumerate(basis):
        for c, w in enumerate(basis):
            rules = eps + [f"W_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(z, 1).items()]
            rules += [f"V_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(w, 1).items()]
            ex = cdb.Ex(r"1/4 \epsilon_{a b c d} W_{a b} V_{c d}")
            cdb.evaluate(ex, cdb.Ex("{" + ", ".join(rules) + "}"), simplify=False)
            val = scalar(components(ex))
            t.check(val == gram[r, c], f"Prop. 7.5: (1/4) eps w w' = wedge pairing on ({z}, {w}); {val} vs {gram[r, c]}")
    # SL(4) preserves the pairing: Lambda^2 A^T G Lambda^2 A = det A . G, with Lambda^2 A from Cadabra
    rng = random.Random(20261213)
    a1 = unimodular(rng)
    t.check(a1.det() == 1, "Prop. 7.5: the shear product has determinant 1")
    t.check(a1 != sympy.eye(a1.rows), "Prop. 7.5: the shear product is not the identity")
    l1 = lambda2_matrix(a1, basis)
    t.check(l1.T * gram * l1 == gram, "Prop. 7.5: an SL(4, Z) matrix preserves the wedge pairing")
    a2 = a1 * sympy.diag(2, 1, 1, 1)
    t.check(a2.det() == 2, "negative control: a1 diag(2, 1, 1, 1) has determinant 2")
    l2 = lambda2_matrix(a2, basis)
    t.check(l2.T * gram * l2 == 2 * gram, "negative control: a det-2 matrix scales the pairing by exactly 2")
    t.check(l2.T * gram * l2 != gram, "negative control: a det-2 matrix does not preserve the pairing")


def main() -> None:
    t = Tally("cadabra_exterior", EXPECTED_PASSES)
    harness(t)
    check_def71(t)
    check_prop34(t)
    check_hodge(t)
    check_klein(t)
    exit_with(t.report())


if __name__ == "__main__":
    main()
