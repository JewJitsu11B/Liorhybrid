"""Cadabra checks of the Levi-Civita identities of Appendix C (Propositions C.2, C.4, C.5).

Paper locations (docs/paper/nlemmas/src/paper.py):
  Prop. C.2(c) and proof   for k+ = N_c the SU(N_c)-invariants of N_c^{(x)N_c} are the line spanned by eps:
                           (i)   eps_{a..} eps^{a..} = N!, eps^{a c..} eps_{b c..} = (N-1)! delta^a_b (abstract, N = 2, 3, 4);
                           (ii)  an antisymmetric N-tensor satisfies T_{pi(a)} = sgn(pi) T_{a} (canonicaliser, all pi in S_N);
                           (iii) an antisymmetric N-tensor in dimension N equals (1/N!) eps eps.T, so the space is a line;
                           (iv)  component level: the tensors of N^{(x)N} invariant under the diagonal torus of SU(N) and under
                                 the signed permutation matrices form the line spanned by eps (N = 2, 3, 4);
  Prop. C.2(b) proof       eps_{d..} M_{d a} ... = det M eps_{a..}, i.e. det(gM) = det g det M (N = 2, 3, 4, generic M);
  Prop. C.5(b), (c)        det Psi = sum eps_{ijk} Psi_{i1} Psi_{j2} Psi_{k3}; <eps^|Psi.1 (x) Psi.2 (x) Psi.3> = det Psi / sqrt 6
                           with <eps^|eps^> = 1; Cauchy-Binet in index form (1/6) eps eps (Psi B)^3 = sum_C det Psi_C det B_C;
  Prop. C.4(c) and the     on N_c^{(x)3}: exchange constraints on two distinct transpositions are compatible iff both are
  paragraph after it       symmetric, or both antisymmetric and N_c >= 3; (12)- and (23)-antisymmetry force total antisymmetry.
Negative controls: wrong constants and wrong signs must be reported as not holding.
The component checks (det, C.5) run in scopes without the EpsilonTensor property, so the explicit eps component rules are
what Cadabra uses (with the property declared, `evaluate` generates the components itself and ignores the rules).
Harness: cdbcommon.harness (Tally self-test, exit status of a failing run in a child process); the number of passing
checks is pinned (EXPECTED_PASSES).
Run: python3 cadabra_epsilon.py (or through tools/bt_run.py).
"""
from __future__ import annotations

import itertools
import math

import sympy

import cadabra2 as cdb
from cdbcommon import Tally, components, det, exit_with, harness, is_zero_form, scalar

__cdbkernel__: cdb.Kernel = cdb.create_scope()

EXPECTED_PASSES: int = 183   # passing checks of a correct run; any other count is one more FAIL
LETTERS: list[str] = ["a", "b", "c", "d", "e", "f", "g", "h", "p", "q", "r", "s"]


def new_scope(dim: int, position: str, eps_property: bool = True) -> None:
    """Fresh Cadabra kernel with index names a..s ranging over 1..dim; delta and (if `eps_property`) eps declared."""
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    idx = cdb.Ex("{" + ",".join(LETTERS) + "}")
    cdb.Indices(idx, cdb.Ex(f"name=colour, position={position}"))
    cdb.Integer(cdb.Ex("{" + ",".join(LETTERS) + "}"), cdb.Ex(f"1..{dim}"))
    cdb.KroneckerDelta(cdb.Ex(r"\delta{#}"), cdb.Ex(""))
    if eps_property:
        cdb.EpsilonTensor(cdb.Ex(r"\epsilon{#}"), cdb.Ex(r"delta=\delta"))


def eps_pipeline(s: str) -> cdb.Ex:
    ex = cdb.Ex(s)
    cdb.epsilon_to_delta(ex)
    cdb.expand_delta(ex)
    cdb.distribute(ex)
    cdb.eliminate_kronecker(ex)
    cdb.canonicalise(ex)
    cdb.collect_terms(ex)
    return ex


def canon(s: str) -> cdb.Ex:
    ex = cdb.Ex(s)
    cdb.canonicalise(ex)
    cdb.collect_terms(ex)
    return ex


def evaluated(s: str, rules: str) -> dict[tuple[int, ...], sympy.Expr]:
    ex = cdb.Ex(s)
    cdb.evaluate(ex, cdb.Ex(rules), simplify=False)
    return components(ex)


def perm_sign(p: tuple[int, ...]) -> int:
    sgn = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                sgn = -sgn
    return sgn


def idx(names: list[str]) -> str:
    return " ".join(names)


def eps_rules(n: int) -> list[str]:
    return [rf"\epsilon_{{{idx([str(v + 1) for v in p])}}} = {perm_sign(p)}" for p in itertools.permutations(range(n))]


def matrix_rules(name: str, sym: str, n: int, m: int) -> list[str]:
    return [f"{name}_{{{i + 1} {j + 1}}} = {sym}{i + 1}{j + 1}" for i in range(n) for j in range(m)]


def rule_set(rules: list[str]) -> str:
    return "{" + ", ".join(rules) + "}"


def sym_matrix(sym: str, n: int, m: int) -> sympy.Matrix:
    return sympy.Matrix(n, m, lambda i, j: sympy.Symbol(f"{sym}{i + 1}{j + 1}"))


def cadabra_str(e: sympy.Expr) -> str:
    """A polynomial with integer coefficients in Cadabra input syntax."""
    return str(sympy.expand(e)).replace("**", "^")


# ---------------------------------------------------------------- (i)-(iii) abstract epsilon identities
def check_abstract(t: Tally) -> None:
    for n in (2, 3, 4):
        new_scope(n, "fixed")
        cdb.AntiSymmetric(cdb.Ex(r"T{#}"), cdb.Ex(""))
        cdb.Symmetric(cdb.Ex(r"S{#}"), cdb.Ex(""))
        lo, up = LETTERS[:n], LETTERS[n:2 * n]
        nf = math.factorial(n)
        # (i) full and partial contraction
        full = eps_pipeline(rf"\epsilon^{{{idx(lo)}}} \epsilon_{{{idx(lo)}}} - {nf}")
        t.check(is_zero_form(full), f"C.2: eps.eps = {n}! (N = {n}); got {full.input_form()}")
        bad = eps_pipeline(rf"\epsilon^{{{idx(lo)}}} \epsilon_{{{idx(lo)}}} - {nf + 1}")
        t.check(bad.input_form() == "-1", f"negative control: eps.eps = {n}! + 1 must fail, residual -1 (N = {n}); got {bad.input_form()}")
        part = eps_pipeline(rf"\epsilon^{{{idx(lo)}}} \epsilon_{{{up[0]} {idx(lo[1:])}}} - {math.factorial(n - 1)} \delta^{{{lo[0]}}}_{{{up[0]}}}")
        t.check(is_zero_form(part), f"eps^(a c..) eps_(b c..) = (N-1)! delta (N = {n}); got {part.input_form()}")
        # (ii) antisymmetry under every permutation, via the canonicaliser
        base = idx(lo)
        for p in itertools.permutations(range(n)):
            permuted = idx([lo[v] for v in p])
            s = perm_sign(p)
            ok = canon(f"T_{{{permuted}}} - ({s}) T_{{{base}}}")
            t.check(is_zero_form(ok), f"C.2 proof: T_(pi a) = sgn(pi) T_a for pi = {p}; got {ok.input_form()}")
        swapped = idx([lo[1], lo[0]] + lo[2:])
        wrong = canon(f"T_{{{swapped}}} - T_{{{base}}}")
        t.check(not is_zero_form(wrong), f"negative control: T symmetric under (12) must fail (N = {n})")
        # (iii) every antisymmetric N-tensor in dimension N is (1/N!) eps (eps.T): the space is a line spanned by eps
        proj = eps_pipeline(rf"T_{{{base}}} - 1/{nf} \epsilon_{{{base}}} \epsilon^{{{idx(up)}}} T_{{{idx(up)}}}")
        t.check(is_zero_form(proj), f"C.2(c): antisymmetric T = (1/N!) eps (eps.T) (N = {n}); got {proj.input_form()}")
        projs = eps_pipeline(rf"S_{{{base}}} - 1/{nf} \epsilon_{{{base}}} \epsilon^{{{idx(up)}}} S_{{{idx(up)}}}")
        t.check(not is_zero_form(projs), f"negative control: a symmetric S is not a multiple of eps (N = {n})")


# ---------------------------------------------------------------- (iv) component-level invariants
def signed_perm_rules(p: tuple[int, ...], signed: bool) -> list[str]:
    """g e_j = s_j e_{p(j)}, with s_1 = -1 when p is odd (det g = 1) if `signed`."""
    rules: list[str] = []
    odd = perm_sign(p) < 0
    for j in range(len(p)):
        s = -1 if (signed and odd and j == 0) else 1
        rules.append(f"g_{{{p[j] + 1} {j + 1}}} = {s}")
    return rules


def torus_rules(n: int, i: int) -> list[str]:
    """diag(1, .., z, .., 1, w) with z at position i (< n-1) and w = 1/z at position n-1: an SU(N) torus element."""
    rules: list[str] = []
    for j in range(n):
        val = "z" if j == i else ("w" if j == n - 1 else "1")
        rules.append(f"g_{{{j + 1} {j + 1}}} = {val}")
    return rules


def invariant_space(n: int, signed: bool) -> list[sympy.Matrix]:
    """Nullspace of {g.T - T = 0} over the torus generators and all (signed) permutation matrices."""
    new_scope(n, "independent")
    lo, up = LETTERS[:n], LETTERS[n:2 * n]
    keys = list(itertools.product(range(1, n + 1), repeat=n))
    tsyms = [sympy.Symbol("t" + "".join(str(k) for k in key)) for key in keys]
    trules = [f"T_{{{idx([str(k) for k in key])}}} = {sym}" for key, sym in zip(keys, tsyms)]
    action = " ".join(f"g_{{{lo[k]} {up[k]}}}" for k in range(n)) + f" T_{{{idx(up)}}} - T_{{{idx(lo)}}}"
    z, w = sympy.symbols("z w")
    eqs: list[sympy.Expr] = []
    gens = [torus_rules(n, i) for i in range(n - 1)] + [signed_perm_rules(p, signed) for p in itertools.permutations(range(n))]
    for g in gens:
        for val in evaluated(action, rule_set(g + trules)).values():
            num = sympy.numer(sympy.together(val.subs(w, 1 / z)))
            eqs.extend(sympy.Poly(num, z).coeffs())
    a = sympy.Matrix([[sympy.diff(e, s) for s in tsyms] for e in eqs]) if eqs else sympy.zeros(0, len(tsyms))
    return a.nullspace()


def check_invariants(t: Tally) -> None:
    for n in (2, 3, 4):
        keys = list(itertools.product(range(n), repeat=n))
        eps_vec = sympy.Matrix([perm_sign(k) if len(set(k)) == n else 0 for k in keys])
        ns = invariant_space(n, signed=True)
        t.check(len(ns) == 1, f"C.2(c): invariants of torus + signed permutations have dimension 1 (N = {n}); got {len(ns)}")
        if len(ns) == 1:
            v = ns[0]
            k0 = keys.index(tuple(range(n)))  # eps_{1 2 .. N} = 1
            t.check(v[k0] != 0, f"C.2(c): the invariant vector has a nonzero eps_(1..N) component (N = {n})")
            t.check(v == v[k0] * eps_vec, f"C.2(c): the invariant line is spanned by eps (N = {n})")
        # negative control: with unsigned permutation matrices (det = -1 for odd pi, not in SU(N)) eps is not invariant
        ns_u = invariant_space(n, signed=False)
        spanned = len(ns_u) > 0 and sympy.Matrix.hstack(*ns_u, eps_vec).rank() == len(ns_u)
        t.check(not spanned, f"negative control: eps is not invariant under unsigned odd permutation matrices (N = {n})")


# ---------------------------------------------------------------- eps M^N = det M eps
def check_det(t: Tally) -> None:
    for n in (2, 3, 4):
        new_scope(n, "independent", eps_property=False)
        lo, up = LETTERS[:n], LETTERS[n:2 * n]
        m = sym_matrix("m", n, n)
        det_m = cadabra_str(det(m))
        rules = rule_set(eps_rules(n) + matrix_rules("M", "m", n, n))
        lhs = rf"\epsilon_{{{idx(up)}}} " + " ".join(f"M_{{{up[k]} {lo[k]}}}" for k in range(n))
        for delta, expect_zero in (("0", True), ("1", False)):
            comps = evaluated(f"{lhs} - ({det_m} + {delta}) " + rf"\epsilon_{{{idx(lo)}}}", rules)
            if expect_zero:
                t.check(not comps, f"C.2(b): eps.M^(x){n} = det M eps (N = {n}); residual {list(comps.items())[:2]}")
            else:
                t.check(bool(comps), f"negative control: eps.M^(x){n} = (det M + 1) eps must fail (N = {n})")


# ---------------------------------------------------------------- Proposition C.5(b), (c)
def check_c5(t: Tally) -> None:
    new_scope(3, "independent", eps_property=False)
    psi = sym_matrix("x", 3, 3)
    rules = rule_set(eps_rules(3) + matrix_rules("P", "x", 3, 3))
    leib = evaluated(r"\epsilon_{a b c} P_{a 1} P_{b 2} P_{c 3}", rules)
    t.check(sympy.expand(scalar(leib) - det(psi)) == 0, "C.5(b): Leibniz det Psi = eps_ijk Psi_i1 Psi_j2 Psi_k3")
    t.check(sympy.expand(scalar(leib) + det(psi)) == sympy.expand(2 * det(psi)),
            "negative control: det Psi = -eps.Psi^3 must fail (residual 2 det Psi)")
    # the normalised singlet: <eps^|eps^> = 1 and <eps^|Psi.1 Psi.2 Psi.3> = det Psi / sqrt 6 (eps^ = eps/sqrt 6 is real)
    norm = evaluated(r"1/6 \epsilon_{a b c} \epsilon_{a b c}", rules)
    t.check(scalar(norm) == 1, f"C.5(b) / after C.2: <eps^|eps^> = 1; got {norm}")
    amp = scalar(leib) / sympy.sqrt(6)
    t.check(sympy.expand(6 * amp**2 - det(psi) ** 2) == 0, "C.5(b): 6 <eps^|Psi..>^2 = (det Psi)^2 (real Psi; |.|^2 analogue)")
    # (c) Cauchy-Binet in index form, ell = 4 and 5: (1/6) eps eps (Psi B)(Psi B)(Psi B) = sum_C det Psi_C det B_C
    for ell in (4, 5):
        new_scope(3, "independent", eps_property=False)
        cdb.Indices(cdb.Ex("{i,j,k}"), cdb.Ex("name=column, position=independent"))
        cdb.Integer(cdb.Ex("{i,j,k}"), cdb.Ex(f"1..{ell}"))
        ps, bs = sym_matrix("x", 3, ell), sym_matrix("y", ell, 3)
        rules = rule_set(eps_rules(3) + matrix_rules("P", "x", 3, ell) + matrix_rules("B", "y", ell, 3))
        cb = evaluated(r"1/6 \epsilon_{a b c} \epsilon_{d e f} P_{a i} B_{i d} P_{b j} B_{j e} P_{c k} B_{k f}", rules)
        val = scalar(cb)
        minors = sum((det(ps.extract([0, 1, 2], list(cs))) * det(bs.extract(list(cs), [0, 1, 2])) for cs in itertools.combinations(range(ell), 3)), sympy.Integer(0))
        t.check(sympy.expand(val - minors) == 0, f"C.5(c): Cauchy-Binet in eps form (ell = {ell})")
        t.check(sympy.expand(val - det(ps * bs)) == 0, f"C.5(c): (1/6) eps eps (Psi B)^3 = det(Psi B) (ell = {ell})")
        t.check(sympy.expand(val - minors - 1) == -1, f"negative control: Cauchy-Binet + 1 must fail, residual -1 (ell = {ell})")


# ---------------------------------------------------------------- Proposition C.4(c)
def slot_constraint(perm: tuple[int, int, int], sign: int) -> str:
    """T with slots permuted by the transposition `perm` minus sign * T."""
    names = ["a", "b", "c"]
    return f"T_{{{idx([names[k] for k in perm])}}} - ({sign}) T_{{a b c}}"


def common_dim(nc: int, cons: list[tuple[tuple[int, int, int], int]]) -> int:
    new_scope(nc, "independent")
    keys = list(itertools.product(range(1, nc + 1), repeat=3))
    tsyms = [sympy.Symbol("t" + "".join(str(k) for k in key)) for key in keys]
    rules = rule_set([f"T_{{{idx([str(k) for k in key])}}} = {sym}" for key, sym in zip(keys, tsyms)])
    eqs: list[sympy.Expr] = []
    for perm, sign in cons:
        eqs.extend(evaluated(slot_constraint(perm, sign), rules).values())
    if not eqs:
        return len(tsyms)
    a = sympy.Matrix([[sympy.diff(e, s) for s in tsyms] for e in eqs])
    return len(tsyms) - a.rank()


def check_c4(t: Tally) -> None:
    # Cadabra's canonicaliser closes the symmetry group: (12)- and (23)-antisymmetry give total antisymmetry
    new_scope(3, "free")
    cdb.TableauSymmetry(cdb.Ex(r"T_{a b c}"), cdb.Ex(r"shape={1,1}, indices={0,1}, shape={1,1}, indices={1,2}"))
    names = ["a", "b", "c"]
    for p in itertools.permutations(range(3)):
        ex = canon(f"T_{{{idx([names[v] for v in p])}}} - ({perm_sign(p)}) T_{{a b c}}")
        t.check(is_zero_form(ex), f"after C.4: c12 and c23 antisymmetric force T_(pi) = sgn(pi) T for pi = {p}")
    t.check(not is_zero_form(canon(r"T_{c b a} - T_{a b c}")), "negative control: c12, c23 antisymmetric do not give (13)-symmetric")
    t12, t23, t13 = (1, 0, 2), (0, 2, 1), (2, 1, 0)
    pairs = [(t12, t23), (t12, t13), (t23, t13)]
    for nc in (2, 3, 4):
        for ta, tb in pairs:
            for sa, sb in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                d = common_dim(nc, [(ta, sa), (tb, sb)])
                expect = math.comb(nc + 2, 3) if sa == sb == 1 else (math.comb(nc, 3) if sa == sb == -1 else 0)
                compatible = sa == sb and (sa == 1 or nc >= 3)
                t.check(d == expect,
                        f"C.4(c): N_c = {nc}, transpositions {ta},{tb}, signs {sa},{sb}: common space dim {d}, expected {expect}")
                t.check((d > 0) == compatible,
                        f"C.4(c): N_c = {nc}, transpositions {ta},{tb}, signs {sa},{sb} compatible iff equal signs, and N_c >= 3 if both -1")
    # the example after C.4 on 3 (x) 3 (x) 3: c12, c23 antisymmetric, c13 symmetric
    t.check(common_dim(3, [(t12, -1), (t23, -1)]) == 1, "after C.4: {c12, c23} achievable (the singlet line)")
    t.check(common_dim(3, [(t12, -1), (t23, -1), (t13, 1)]) == 0, "after C.4: {c12, c23, c13} not achievable")
    t.check(common_dim(3, [(t12, -1), (t13, 1)]) == 0, "after C.4: c12 and c13 conflict")
    t.check(common_dim(3, [(t23, -1), (t13, 1)]) == 0, "after C.4: c23 and c13 conflict")
    t.check(common_dim(3, [(t12, -1), (t13, -1)]) == 1, "negative control: c12, c13 both antisymmetric are compatible on 3^(x)3 (the singlet line)")


def main() -> None:
    t = Tally("cadabra_epsilon", EXPECTED_PASSES)
    harness(t)
    check_abstract(t)
    check_invariants(t)
    check_det(t)
    check_c5(t)
    check_c4(t)
    exit_with(t.report())


if __name__ == "__main__":
    main()
