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
Negative controls: the opposite sign convention, the opposite sign in (123)e1^e3 and in the Hodge star, and a det-2 matrix.
Run: python3 cadabra_exterior.py (or through tools/bt_run.py).
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

import sympy

import cadabra2 as cdb
from cdbcommon import Tally, components, exit_with, is_zero_form

__cdbkernel__: cdb.Kernel = cdb.create_scope()

Blade = tuple[int, ...]


def new_forms_scope(n: int) -> None:
    """Fresh kernel with 1-forms e1..en (Cadabra's wedge product ^ is graded-commutative on them)."""
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    cdb.DifferentialForm(cdb.Ex("{" + ",".join(f"e{i}" for i in range(1, n + 1)) + "}"), cdb.Ex("degree=1"))


def new_index_scope(n: int) -> None:
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    names = "{a,b,c,d,f,g,h,k}"
    cdb.Indices(cdb.Ex(names), cdb.Ex("name=vector, position=independent"))
    cdb.Integer(cdb.Ex(names), cdb.Ex(f"1..{n}"))
    cdb.KroneckerDelta(cdb.Ex(r"\delta{#}"), cdb.Ex(""))
    cdb.EpsilonTensor(cdb.Ex(r"\epsilon{#}"), cdb.Ex(r"delta=\delta"))


def wedge(vs: Blade) -> str:
    """e_{v1} ^ ... ^ e_{vk} in the given order ("1" for the empty product)."""
    return " ^ ".join(f"e{v}" for v in vs) if vs else "1"


def wedge_equal(lhs: Blade, coeff: int, rhs: Blade) -> bool:
    """Cadabra: does e_lhs (in the given order) equal coeff * e_rhs?"""
    ex = cdb.Ex(f"{wedge(lhs)} - ({coeff}) {wedge(rhs)}")
    cdb.sort_product(ex)
    cdb.collect_terms(ex)
    return is_zero_form(ex)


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
    for n in (3, 4):
        new_forms_scope(n)
        wrong_agrees = True
        for i in range(1, n + 1):
            for z in subsets(n):
                if i in z:
                    t.check(wedge_coeff((i,) + z, z) == 0, f"Def. 7.1: e{i} ^ e_{z} = 0 (n = {n})")
                    continue
                target = tuple(sorted(z + (i,)))
                c = wedge_coeff((i,) + z, target)
                t.check(c == sgn_paper(i, z), f"Def. 7.1: e{i} ^ e_{z} = sgn(i, Z) e_(Z+i), Cadabra {c}, paper {sgn_paper(i, z)} (n = {n})")
                wrong_agrees = wrong_agrees and (c == sgn_wrong(i, z))
        t.check(not wrong_agrees, f"negative control: the convention (-1)^#{{j > i}} disagrees with the wedge (n = {n})")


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
    t.check(wedge_equal(act(c123, (1, 3)), -1, (1, 2)), "Prop. 3.4: (123) sends e1^e3 to -e1^e2")
    t.check(not wedge_equal(act(c123, (1, 3)), 1, (1, 2)), "negative control: (123) e1^e3 = +e1^e2 must fail")
    t12: Blade = (2, 1, 3)
    t.check(wedge_equal(act(t12, (1, 2)), -1, (1, 2)), "Prop. 3.4 proof: (12) e1^e2 = -e1^e2")
    t.check(wedge_equal(act(t12, (1, 3)), 1, (2, 3)) and wedge_equal(act(t12, (2, 3)), 1, (1, 3)),
            "Prop. 3.4 proof: (12) swaps e1^e3 and e2^e3")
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
        signed_perm = all(sum(1 for r in range(3) if mat[r, k] != 0) == 1 for k in range(3)) and all(
            sum(1 for k in range(3) if mat[r, k] != 0) == 1 for r in range(3))
        t.check(signed_perm, f"Prop. 3.4: tau = {p} acts on Lambda^2 by a signed permutation matrix")
        chars[p] = int(mat.trace())
    expected = {p: (3 if p == (1, 2, 3) else (-1 if perm_sign(p) < 0 else 0)) for p in perms}
    t.check(chars == expected, f"Prop. 3.4 proof: character of Lambda^2 C^3 is (3, -1, 0); got {chars}")
    triv: dict[Blade, int] = {p: 1 for p in perms}
    sgn: dict[Blade, int] = {p: perm_sign(p) for p in perms}
    std: dict[Blade, int] = {p: (2 if p == (1, 2, 3) else (0 if perm_sign(p) < 0 else -1)) for p in perms}

    def mult(chi: dict[Blade, int], psi: dict[Blade, int]) -> Fraction:
        return Fraction(sum(chi[p] * psi[p] for p in perms), 6)

    t.check((mult(chars, triv), mult(chars, sgn), mult(chars, std)) == (0, 1, 1), "Prop. 3.4: Lambda^2 C^3 = std + sgn as S_3-modules")
    t.check(mult(chars, triv) != 1, "negative control: Lambda^2 C^3 contains no trivial summand (triv + std would)")


# ---------------------------------------------------------------- Proposition 3.4: Hodge star = complementation
def blade_components(z: Blade, scale: int) -> dict[Blade, int]:
    return {tuple(z[v] for v in q): scale * perm_sign(q) for q in itertools.permutations(range(len(z)))}


def check_hodge(t: Tally) -> None:
    n = 3
    full: Blade = (1, 2, 3)
    new_forms_scope(n)
    s_of: dict[Blade, int] = {}
    for z in subsets(n):
        comp = tuple(v for v in full if v not in z)
        s = wedge_coeff(z + comp, full)
        t.check(s in (1, -1), f"Prop. 3.4: e_{z} ^ e_(K-Z) = +-e_K; got {s}")
        s_of[z] = s if s is not None else 0
        for w in itertools.combinations(full, n - len(z)):
            if w != comp:
                t.check(wedge_coeff(z + w, full) == 0, f"Prop. 3.4: e_{z} ^ e_{w} = 0 for W != K - Z")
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
            want: dict[Blade, int] = blade_components(comp, sign) if comp else {(): sign}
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


def check_klein(t: Tally) -> None:
    n = 4
    basis: list[Blade] = list(itertools.combinations(range(1, n + 1), 2))
    new_forms_scope(n)
    gram = sympy.zeros(6, 6)
    for r, z in enumerate(basis):
        for c, w in enumerate(basis):
            v = wedge_coeff(z + w, (1, 2, 3, 4))
            t.check(v is not None, f"Prop. 7.5: e_{z} ^ e_{w} is a multiple of e_1234")
            gram[r, c] = v if v is not None else 0
    t.check(gram == gram.T, "Prop. 7.5: the wedge pairing on Lambda^2 R^4 is symmetric")
    ev = gram.eigenvals()
    pos = sum(m for e, m in ev.items() if e > 0)
    neg = sum(m for e, m in ev.items() if e < 0)
    t.check((pos, neg) == (3, 3), f"Prop. 7.5: the wedge pairing has signature (3, 3); got {(pos, neg)}")
    t.check((pos, neg) != (6, 0), "negative control: the wedge pairing is not definite")
    # the same pairing as (1/4) eps_{abcd} w_{ab} w'_{cd}, evaluated by Cadabra on components
    new_index_scope(n)
    eps = [rf"\epsilon_{{{' '.join(map(str, p))}}} = {perm_sign(p)}" for p in itertools.permutations(range(1, n + 1))]
    rng = random.Random(20261213)
    for r, z in enumerate(basis):
        for c, w in enumerate(basis):
            rules = eps + [f"W_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(z, 1).items()]
            rules += [f"V_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(w, 1).items()]
            ex = cdb.Ex(r"1/4 \epsilon_{a b c d} W_{a b} V_{c d}")
            cdb.evaluate(ex, cdb.Ex("{" + ", ".join(rules) + "}"), simplify=False)
            val = components(ex).get((), sympy.Integer(0))
            t.check(val == gram[r, c], f"Prop. 7.5: (1/4) eps w w' = wedge pairing on ({z}, {w}); {val} vs {gram[r, c]}")
    # SL(4) preserves the pairing: Lambda^2 A^T G Lambda^2 A = det A . G, with Lambda^2 A from Cadabra
    a1 = unimodular(rng)
    a2 = a1 * sympy.diag(2, 1, 1, 1)
    for a, should in ((a1, True), (a2, False)):
        arules = [f"A_{{{i + 1} {j + 1}}} = {a[i, j]}" for i in range(n) for j in range(n)]
        cols: list[sympy.Matrix] = []
        for z in basis:
            rules = arules + [f"W_{{{' '.join(map(str, key))}}} = {val}" for key, val in blade_components(z, 1).items()]
            ex = cdb.Ex(r"A_{a c} A_{b d} W_{c d}")
            cdb.evaluate(ex, cdb.Ex("{" + ", ".join(rules) + "}"), simplify=False)
            comps = components(ex)
            cols.append(sympy.Matrix([comps.get(w, sympy.Integer(0)) for w in basis]))
        l2 = sympy.Matrix.hstack(*cols)
        preserved = l2.T * gram * l2 == gram
        scaled = l2.T * gram * l2 == a.det() * gram
        if should:
            t.check(a.det() == 1 and preserved, "Prop. 7.5: an SL(4, Z) matrix preserves the wedge pairing")
        else:
            t.check(scaled and not preserved, "negative control: a det-2 matrix scales the pairing by 2, not preserved")


def main() -> None:
    t = Tally("cadabra_exterior")
    check_def71(t)
    check_prop34(t)
    check_hodge(t)
    check_klein(t)
    exit_with(t.report())


if __name__ == "__main__":
    main()
