"""Cadabra checks of the Clifford structure of Section 7 (Propositions 7.2, 7.3, 7.5) and of the Cl(3,0) Physlib bridge.

Paper locations (docs/paper/nlemmas/src/paper.py):
  Prop. 7.3 (abstract)  Cadabra GammaMatrix algebra: Gamma_i Gamma_j + Gamma_j Gamma_i = 2 eta_ij; in dimension 3 with
                        eta = diag(1, 1, 1) (Cl(3,0)) the pseudoscalar Gamma_123 squares to -1 and commutes with every Gamma_l
                        (7.3(c)); in dimension 4 it does not commute (negative control: centrality needs odd dimension 3).
  Def. 7.1, Prop. 7.2   c_i^dag = e_i ^ (.), c_i = e_i _| (.) on Lambda(R^3) as 8 x 8 component tensors with the sgn(i, Z) rule;
                        (a) CAR {c_i, c_j} = {c_i^dag, c_j^dag} = 0, {c_i, c_j^dag} = [i = j], c_i^dag = c_i^T;
                        (b) e^_i^2 = 1, support of e^_i is the bit flip Z -> Z /\\ {i}; (d) nu_i idempotent, sum nu_i = N.
  Prop. 7.3             (a) {e^_i, e^_j} = 2[i = j], {e-_i, e-_j} = -2[i = j], {e^_i, e-_j} = 0 (Cl(3,3), eta = diag(+,+,+,-,-,-));
                        (b) c_i = (e^_i - e-_i)/2; left multiplication by Cl(3,0) spans 8 dimensions containing no c_i, c_i^dag;
                        (c) e^_K = e^_1 e^_2 e^_3: e^_K^2 = -1, central in Cl(3,0), support Z -> K \\ Z; the paragraph after 7.3:
                            e^_K anticommutes with every e-_j.
  Prop. 7.5             1/2 {T, T'} is scalar-valued on span(c_i, c_i^dag); the six are linearly independent; Gram matrix and
                        signature (3, 3); the e^_i, e-_i are an orthogonal basis with squares +1 and -1.
  Physlib cross-check   (BridgeClifford.lean) the Pauli matrices sigma_1, sigma_2, sigma_3 satisfy the Cl(3,0) relations
                        {sigma_i, sigma_j} = 2 delta_ij, sigma_1 sigma_2 sigma_3 = i 1 (cl30Hom_pseudo), and the 8 Clifford
                        monomials are R-linearly independent in M_2(C) (Cl(3,0) = M_2(C), dimension 8).
Negative controls: wrong signs (Lawson-Michelsohn convention, e-^2 = +1, e^_K commuting with e-_j, sigma_123 = -i),
missing CAR term, and centrality in dimension 4; each one checks the exact nonzero residual of the wrong claim.
Harness: cdbcommon.harness (Tally self-test, exit status of a failing run in a child process); the number of passing
checks is pinned (EXPECTED_PASSES).
Run: python3 cadabra_clifford.py (or through tools/bt_run.py).
"""
from __future__ import annotations

import itertools

import sympy

import cadabra2 as cdb
from cdbcommon import Tally, components, entry, exit_with, harness, is_zero_form, scalar

__cdbkernel__: cdb.Kernel = cdb.create_scope()

K: tuple[int, ...] = (1, 2, 3)
Blade = tuple[int, ...]
EXPECTED_PASSES: int = 194   # passing checks of a correct run; any other count is one more FAIL


# ---------------------------------------------------------------- abstract gamma-matrix algebra
def new_gamma_scope(dim: int) -> None:
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    names = "{i,j,k,l,m,n}"
    cdb.Indices(cdb.Ex(names), cdb.Ex("name=vector, position=independent"))
    cdb.Integer(cdb.Ex(names), cdb.Ex(f"1..{dim}"))
    cdb.Metric(cdb.Ex(r"\eta_{i j}"), cdb.Ex(""))
    cdb.GammaMatrix(cdb.Ex(r"\Gamma{#}"), cdb.Ex(r"metric=\eta"))


def gamma_reduce(s: str) -> cdb.Ex:
    ex = cdb.Ex(s)
    cdb.join_gamma(ex)
    cdb.distribute(ex)
    cdb.canonicalise(ex)
    cdb.collect_terms(ex)
    return ex


def check_abstract_gamma(t: Tally) -> None:
    for dim in (3, 6):
        new_gamma_scope(dim)
        ac = gamma_reduce(r"\Gamma_{i} \Gamma_{j} + \Gamma_{j} \Gamma_{i} - 2 \eta_{i j}")
        t.check(is_zero_form(ac), f"7.3(a): Gamma_i Gamma_j + Gamma_j Gamma_i = 2 eta_ij (dim {dim}); got {ac.input_form()}")
        bad = gamma_reduce(r"\Gamma_{i} \Gamma_{j} + \Gamma_{j} \Gamma_{i} + 2 \eta_{i j}")
        t.check(bad.input_form() == r"4\eta_{i j}", f"negative control: the opposite sign -2 eta_ij leaves 4 eta_ij (dim {dim}); got {bad.input_form()}")
    new_gamma_scope(3)
    sq = gamma_reduce(r"\Gamma_{i j k} \Gamma_{i j k}")
    cdb.evaluate(sq, cdb.Ex(r"{\eta_{1 1} = 1, \eta_{2 2} = 1, \eta_{3 3} = 1}"), simplify=False)
    val = scalar(components(sq))
    # Gamma_{ijk} Gamma_{ijk} = 3! Gamma_123 Gamma_123 for orthonormal eta, so the value -6 means Gamma_123^2 = -1
    want = -6
    t.check(val == want, f"7.3(c): in Cl(3,0), Gamma_ijk Gamma_ijk = -6, i.e. e^_K^2 = -1; got {val}")
    t.check(val != -want, "negative control: e^_K^2 = +1 must fail")
    cen = gamma_reduce(r"\Gamma_{i j k} \Gamma_{l} - \Gamma_{l} \Gamma_{i j k}")
    t.check(is_zero_form(cen), f"7.3(c): Gamma_ijk commutes with Gamma_l in dimension 3 (central); got {cen.input_form()}")
    new_gamma_scope(4)
    cen4 = gamma_reduce(r"\Gamma_{i j k} \Gamma_{l} - \Gamma_{l} \Gamma_{i j k}")
    t.check(cen4.input_form() == r"2\Gamma_{i j k l}",
            f"negative control: in dimension 4, [Gamma_ijk, Gamma_l] = 2 Gamma_ijkl is not zero; got {cen4.input_form()}")


# ---------------------------------------------------------------- explicit 8 x 8 operators of Definition 7.1
def new_blade_scope() -> None:
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    names = "{A,B,C,D,E,F,G,H}"
    cdb.Indices(cdb.Ex(names), cdb.Ex("name=blade, position=independent"))
    cdb.Integer(cdb.Ex(names), cdb.Ex("1..8"))
    cdb.KroneckerDelta(cdb.Ex(r"\delta{#}"), cdb.Ex(""))


BLADES: list[Blade] = [c for k in range(4) for c in itertools.combinations(K, k)]


def bidx(z: Blade) -> int:
    return BLADES.index(z) + 1


def sgn(i: int, z: Blade) -> int:
    return (-1) ** sum(1 for j in z if j < i)


def operator_rules() -> list[str]:
    """Components of c_i^dag (Cd{i}) and c_i (Ca{i}) from the blade formulas of Definition 7.1."""
    rules: list[str] = []
    for i in K:
        for z in BLADES:
            if i not in z:
                rules.append(f"Cd{i}_{{{bidx(tuple(sorted(z + (i,))))} {bidx(z)}}} = {sgn(i, z)}")
            else:
                rules.append(f"Ca{i}_{{{bidx(tuple(v for v in z if v != i))} {bidx(z)}}} = {sgn(i, z)}")
    for z in BLADES:
        rules.append(f"Nop_{{{bidx(z)} {bidx(z)}}} = {len(z)}")
    return rules


RULES: str = ""


def op(name: str, i: int, a: str, b: str) -> str:
    """Operator symbol with blade indices: cd (c^dag), ca (c), eh (e^ = c^dag + c), eb (e- = c^dag - c)."""
    if name == "cd":
        return f"Cd{i}_{{{a} {b}}}"
    if name == "ca":
        return f"Ca{i}_{{{a} {b}}}"
    if name == "eh":
        return f"(Cd{i}_{{{a} {b}}} + Ca{i}_{{{a} {b}}})"
    if name == "eb":
        return f"(Cd{i}_{{{a} {b}}} - Ca{i}_{{{a} {b}}})"
    raise ValueError(name)


def prod(ops: list[tuple[str, int]], first: str = "A", last: str = "H") -> str:
    """Matrix product of the listed operators with outer indices first, last and summed inner indices."""
    inner = ["B", "C", "D", "E", "F", "G"]
    chain = [first] + inner[: len(ops) - 1] + [last]
    return " ".join(op(name, i, chain[k], chain[k + 1]) for k, (name, i) in enumerate(ops))


def ev(s: str) -> dict[tuple[int, ...], sympy.Expr]:
    ex = cdb.Ex(s)
    cdb.evaluate(ex, cdb.Ex(RULES), simplify=False)
    return components(ex)


def matrix_of(s: str) -> sympy.Matrix:
    comps = ev(s)
    m = sympy.zeros(8, 8)
    for key, val in comps.items():
        m[key[0] - 1, key[1] - 1] = val
    return m


def anticomm(x: tuple[str, int], y: tuple[str, int]) -> str:
    return f"{prod([x, y])} + {prod([y, x])}"


def check_explicit(t: Tally) -> None:
    global RULES
    new_blade_scope()
    RULES = "{" + ", ".join(operator_rules()) + "}"
    ident = r"\delta_{A H}"
    for i in K:
        t.check(not ev(f"Cd{i}_{{A H}} - Ca{i}_{{H A}}"), f"7.2(a): c_{i}^dag is the transpose of c_{i}")
    # (a) CAR
    for i, j in itertools.product(K, K):
        d = 1 if i == j else 0
        t.check(not ev(anticomm(("ca", i), ("ca", j))), f"7.2(a): {{c_{i}, c_{j}}} = 0")
        t.check(not ev(anticomm(("cd", i), ("cd", j))), f"7.2(a): {{c_{i}^dag, c_{j}^dag}} = 0")
        t.check(not ev(f"{anticomm(('ca', i), ('cd', j))} - {d} {ident}"), f"7.2(a): {{c_{i}, c_{j}^dag}} = [i = j]")
    diag8 = {(k, k): sympy.Integer(1) for k in range(1, 9)}
    t.check(ev(anticomm(("ca", 1), ("cd", 1))) == diag8, "negative control: {c_1, c_1^dag} = 0 must fail (it is the identity)")
    # 7.3(a): Cl(3,3) relations
    for i, j in itertools.product(K, K):
        d = 1 if i == j else 0
        t.check(not ev(f"{anticomm(('eh', i), ('eh', j))} - {2 * d} {ident}"), f"7.3(a): {{e^_{i}, e^_{j}}} = 2[i = j]")
        t.check(not ev(f"{anticomm(('eb', i), ('eb', j))} + {2 * d} {ident}"), f"7.3(a): {{e-_{i}, e-_{j}}} = -2[i = j]")
        t.check(not ev(anticomm(("eh", i), ("eb", j))), f"7.3(a): {{e^_{i}, e-_{j}}} = 0")
    t.check(ev(f"{prod([('eb', 1), ('eb', 1)])} - {ident}") == {(k, k): sympy.Integer(-2) for k in range(1, 9)},
            "negative control: e-_1^2 = +1 must fail (residual -2)")
    # 7.2(b): support of e^_i is the bit flip
    for i in K:
        m = matrix_of(op("eh", i, "A", "H"))
        t.check(all((entry(m, r, c) != 0) == (set(BLADES[r]) == set(BLADES[c]) ^ {i}) for r in range(8) for c in range(8)),
                f"7.2(b): the support of e^_{i} is Z -> Z /\\ {{{i}}}")
        t.check(all(entry(m, r, c) in (0, 1, -1) for r in range(8) for c in range(8)), f"7.2(b): the entries of e^_{i} are 0, +-1")
    # 7.2(d): nu_i = c_i^dag c_i idempotent and sum nu_i = N
    for i in K:
        nu = prod([("cd", i), ("ca", i)])
        t.check(not ev(f"{prod([('cd', i), ('ca', i), ('cd', i), ('ca', i)])} - {nu}"), f"7.2(d): nu_{i} is idempotent")
        t.check(ev(f"{nu} - {ident}") == {(bidx(z), bidx(z)): -1 for z in BLADES if i not in z},
                f"negative control: nu_{i} is not the identity (it misses the e_Z with {i} not in Z)")
    total = " + ".join(prod([("cd", i), ("ca", i)]) for i in K)
    t.check(not ev(f"{total} - Nop_{{A H}}"), "7.2(d): sum_i nu_i acts on e_Z as |Z| = N")
    # 7.3(b): c_i = (e^_i - e-_i)/2 ; span of left multiplication by Cl(3,0)
    for i in K:
        t.check(not ev(f"Ca{i}_{{A H}} - 1/2 {op('eh', i, 'A', 'H')} + 1/2 {op('eb', i, 'A', 'H')}"), f"7.3(b): c_{i} = (e^_{i} - e-_{i})/2")
    monos: list[sympy.Matrix] = []
    for k in range(4):
        for s in itertools.combinations(K, k):
            mono = prod([("eh", i) for i in s]) if s else ident
            monos.append(matrix_of(mono).reshape(64, 1))
    span = sympy.Matrix.hstack(*monos)
    t.check(span.rank() == 8, f"7.3(b): left multiplication by Cl(3,0) spans 8 dimensions; got {span.rank()}")
    for name in ("ca", "cd"):
        for i in K:
            extra = sympy.Matrix.hstack(span, matrix_of(op(name, i, "A", "H")).reshape(64, 1))
            t.check(extra.rank() == 9, f"7.3(b): {'c' if name == 'ca' else 'c^dag'}_{i} is not in the Cl(3,0) span")
    with_eh1 = sympy.Matrix.hstack(span, matrix_of(op("eh", 1, "A", "H")).reshape(64, 1))
    t.check(with_eh1.shape == (64, 9), "negative control: e^_1 appended as a ninth column")
    t.check(with_eh1.rank() == 8, "negative control: e^_1 does lie in the Cl(3,0) span")
    # 7.3(c) and the paragraph after it: the pseudoscalar e^_K
    ek = [("eh", 1), ("eh", 2), ("eh", 3)]
    t.check(not ev(f"{prod(ek + ek)} + {ident}"), "7.3(c): e^_K^2 = -1")
    for j in K:
        t.check(not ev(f"{prod(ek + [('eh', j)])} - {prod([('eh', j)] + ek)}"), f"7.3(c): e^_K commutes with e^_{j}")
        t.check(not ev(f"{prod(ek + [('eb', j)])} + {prod([('eb', j)] + ek)}"), f"after 7.3: e^_K anticommutes with e-_{j}")
    t.check(matrix_of(f"{prod(ek + [('eb', 1)])} - {prod([('eb', 1)] + ek)}") == 2 * matrix_of(prod(ek + [('eb', 1)])),
            "negative control: e^_K commutes with e-_1 must fail ([e^_K, e-_1] = 2 e^_K e-_1)")
    mk = matrix_of(prod(ek))
    t.check(all((entry(mk, r, c) != 0) == (set(BLADES[r]) == set(K) - set(BLADES[c])) for r in range(8) for c in range(8)),
            "7.3(c): the support of e^_K is the complement Z -> K \\ Z")
    t.check(all(entry(mk, r, c) in (0, 1, -1) for r in range(8) for c in range(8)), "7.3(c): the entries of e^_K are 0, +-1")
    # 7.5: the form 1/2{T, T'} on span(c_i, c_i^dag)
    basis = [("ca", i) for i in K] + [("cd", i) for i in K]
    vecs = sympy.Matrix.hstack(*[matrix_of(op(n, i, "A", "H")).reshape(64, 1) for n, i in basis])
    t.check(vecs.rank() == 6, "7.5: the six operators c_i, c_i^dag are linearly independent")
    gram = sympy.zeros(6, 6)
    for r, x in enumerate(basis):
        for c, y in enumerate(basis):
            m = matrix_of(f"1/2 {prod([x, y])} + 1/2 {prod([y, x])}")
            scalar = m[0, 0]
            t.check(m == scalar * sympy.eye(8), f"7.5: 1/2{{T, T'}} is scalar for T = {x}, T' = {y}")
            gram[r, c] = scalar
    half = sympy.Rational(1, 2)
    expected = sympy.Matrix(sympy.BlockMatrix([[sympy.zeros(3), half * sympy.eye(3)], [half * sympy.eye(3), sympy.zeros(3)]]))
    t.check(gram == expected, f"7.5: Gram matrix of 1/2{{,}} on (c, c^dag) is [[0, I/2], [I/2, 0]]; got {gram.tolist()}")
    ev_ = gram.eigenvals()
    t.check(ev_ == {half: 3, -half: 3}, f"7.5: the form has eigenvalues +-1/2 (three each), so signature (3, 3); got {ev_}")
    t.check(gram.det() == -sympy.Rational(1, 64), f"7.5: the form is nondegenerate, det = -1/64; got {gram.det()}")
    eb_basis = [("eh", i) for i in K] + [("eb", i) for i in K]
    gram2 = sympy.zeros(6, 6)
    for r, x in enumerate(eb_basis):
        for c, y in enumerate(eb_basis):
            gram2[r, c] = matrix_of(f"1/2 {prod([x, y])} + 1/2 {prod([y, x])}")[0, 0]
    t.check(gram2 == sympy.diag(1, 1, 1, -1, -1, -1), "7.5: e^_i, e-_i are orthogonal with squares +1, -1")
    t.check(gram2.trace() == 0, "negative control: the form is not positive definite (trace 0 in an orthogonal basis)")


# ---------------------------------------------------------------- Pauli matrices: the Physlib Cl(3,0) bridge
PAULI: str = "{" + ", ".join([
    "S1_{1 2} = 1", "S1_{2 1} = 1",
    "S2_{1 2} = -I", "S2_{2 1} = I",
    "S3_{1 1} = 1", "S3_{2 2} = -1",
]) + "}"


# the same matrices, as sympy matrices, for the independent product check
SIGMA: list[sympy.Matrix] = [sympy.Matrix([[0, 1], [1, 0]]), sympy.Matrix([[0, -sympy.I], [sympy.I, 0]]),
                             sympy.Matrix([[1, 0], [0, -1]])]


def new_pauli_scope() -> None:
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    names = "{A,B,C,D,E,F,G}"
    cdb.Indices(cdb.Ex(names), cdb.Ex("name=spinor, position=independent"))
    cdb.Integer(cdb.Ex(names), cdb.Ex("1..2"))
    cdb.KroneckerDelta(cdb.Ex(r"\delta{#}"), cdb.Ex(""))
    # no ImaginaryI property: with simplify=False Cadabra keeps I symbolic, and components() reads it as sympy.I


def pev(s: str) -> dict[tuple[int, ...], sympy.Expr]:
    ex = cdb.Ex(s)
    cdb.evaluate(ex, cdb.Ex(PAULI), simplify=False)
    return components(ex)


def check_pauli(t: Tally) -> None:
    new_pauli_scope()
    for i, j in itertools.product(K, K):
        d = 2 if i == j else 0
        res: dict[tuple[int, ...], sympy.Expr] = pev(rf"S{i}_{{A B}} S{j}_{{B C}} + S{j}_{{A B}} S{i}_{{B C}} - {d} \delta_{{A C}}")
        t.check(res == {}, f"Physlib Cl(3,0): {{sigma_{i}, sigma_{j}}} = 2 delta_ij; residual {res}")
    two, two_i = sympy.Integer(2), 2 * sympy.I
    t.check(pev(r"S1_{A B} S1_{B C} + \delta_{A C}") == {(1, 1): two, (2, 2): two},
            "negative control: sigma_1^2 = -1 (Lawson-Michelsohn sign) must fail (residual 2)")
    triple = r"S1_{A B} S2_{B C} S3_{C D}"
    t.check(pev(rf"{triple} - I \delta_{{A D}}") == {}, "Physlib Cl(3,0): sigma_1 sigma_2 sigma_3 = i 1 (cl30Hom_pseudo)")
    t.check(pev(rf"{triple} + I \delta_{{A D}}") == {(1, 1): two_i, (2, 2): two_i},
            "negative control: sigma_1 sigma_2 sigma_3 = -i 1 must fail (residual 2i)")
    t.check(not pev(r"S1_{A B} S2_{B C} S3_{C D} S1_{D E} S2_{E F} S3_{F G} + \delta_{A G}"),
            "Physlib Cl(3,0): (sigma_1 sigma_2 sigma_3)^2 = -1")
    for j in K:
        t.check(not pev(rf"{triple} S{j}_{{D E}} - S{j}_{{A B}} S1_{{B C}} S2_{{C D}} S3_{{D E}}"),
                f"Physlib Cl(3,0): sigma_1 sigma_2 sigma_3 commutes with sigma_{j} (central)")
    # Cl(3,0) = M_2(C): the 8 monomials sigma_S are R-linearly independent in M_2(C) (real dimension 8)
    cols: list[sympy.Matrix] = []
    names = ["A", "B", "C", "D"]
    for k in range(4):
        for sub in itertools.combinations(K, k):
            # sigma_S as a matrix with outer indices A and names[len(sub)]
            expr = " ".join(f"S{v}_{{{names[q]} {names[q + 1]}}}" for q, v in enumerate(sub)) if sub else r"\delta_{A B}"
            comps = pev(expr)
            entries = [comps.get((r, c), sympy.Integer(0)) for r in (1, 2) for c in (1, 2)]
            direct = sympy.eye(2)
            for v in sub:
                direct = direct * SIGMA[v - 1]
            t.check(entries == [entry(direct, r, c) for r in range(2) for c in range(2)],
                    f"sigma_{sub} from Cadabra equals the product of the Pauli matrices; got {entries}")
            cols.append(sympy.Matrix([part for e in entries for part in (sympy.re(e), sympy.im(e))]))
    t.check(len(cols) == 8, f"Physlib Cl(3,0): 8 monomials sigma_S, S a subset of K; got {len(cols)}")
    real_span = sympy.Matrix.hstack(*cols)
    t.check(real_span.rank() == 8, f"Physlib Cl(3,0): the 8 monomials span M_2(C) over R (rank {real_span.rank()})")
    first4 = sympy.Matrix.hstack(*cols[:4])
    t.check(first4.rank() == 4, "Physlib Cl(3,0): 1, sigma_1, sigma_2, sigma_3 are R-independent")
    repeated = sympy.Matrix.hstack(*cols[:4], cols[0] * 2)
    t.check(repeated.shape == (8, 5), "negative control: a fifth column, twice the monomial 1")
    t.check(repeated.rank() == 4, "negative control: a repeated monomial adds no dimension")


def main() -> None:
    t = Tally("cadabra_clifford", EXPECTED_PASSES)
    harness(t)
    check_abstract_gamma(t)
    check_explicit(t)
    check_pauli(t)
    exit_with(t.report())


if __name__ == "__main__":
    main()
