"""Cadabra checks of the tensor-index identities of the FTS paper (Matrix_5.pdf "M p.N", Category_3.pdf "C p.N").

Every identity is written as an index expression `lhs - rhs` and evaluated by Cadabra's `evaluate` from explicit
component rules (Pauli matrices, eps, delta, eta); the identity holds iff no component survives.  Each identity has a
negative control (a wrong sign or constant) that must leave nonzero components.  Abstract (component-free) checks use
Cadabra's EpsilonTensor/KroneckerDelta algebra.

Index conventions of this script:
  space indices i, j, k, l, m, n in 1..3; spinor indices a, b, c, d, e, f in 1..2;
  spacetime indices p, q, r, s, u, v in 1..4 with 4 the TIME direction: \\s_{p a b} = (sigma_1, sigma_2, sigma_3, 1),
  \\sb_{p a b} = (-sigma_1, -sigma_2, -sigma_3, 1) (the adjugates), \\eta = diag(-1, -1, -1, +1) (signature of det);
  channel indices p.. also label e_a with e_4 := e_0 = 1 and e_j = -i sigma_j (j = 1..3);
  gl(2) basis T_p = (sigma_1, sigma_2, sigma_3, 1) with structure constants [T_p, T_q] = \\f_{p q r} T_r.
Identities (paper rows):
  P1  sigma_j sigma_k + sigma_k sigma_j = 2 delta_jk 1                                   (M p.1, C p.3)
  P2  sigma_j sigma_k = delta_jk 1 + i eps_jkl sigma_l;  eps_jkl sigma_j sigma_k sigma_l = 6 i 1 (I = sigma_x sigma_y sigma_z = i 1)
  P3  e_j e_k = -delta_jk + eps_jkl e_l                                                    (M p.7, 12; C p.7, 11)
  P4  tr(sigma_a sigma_b sigma_c) = 2 i eps_abc  (so tr(N X dX) = 2 i n.(x cross dx))     (M p.14; C p.13)
  P5  (v.sigma)^2 = |v|^2 1                                                                (M p.10; C p.9)
  E1  eps_ijk eps_ilm = delta_jl delta_km - delta_jm delta_kl; eps_ijk eps_ijl = 2 delta_kl; eps eps = 6 (abstract)
  L1  (1/2) tr(sigma_p adj sigma_q) = eta_pq, i.e. <X, Y> = (1/2) tr(X adj Y) = eta x y       (M p.9; C p.9)
  L2  det X = (1/2) eps_ac eps_bd X_ab X_cd = eta_pq x^p x^q;  adj sigma_p = eps sigma_p^T eps^(-1) = sbar_p (M p.5, 9)
  L3  G eps G^T = (det G) eps (symbolic G)                                                 (M p.17; C p.16)
  L4  Lambda^p_q = (1/2) tr(sbar^p G s_q G^dag): eta_pq Lambda^p_r Lambda^q_s = |det G|^2 eta_rs (symbolic G, conj
      entries as independent symbols)                                                       (M p.9; C p.9)
  C1  (1/2) eps_ac eps_bd (e_p)_ab (e_q)_cd = delta_pq, hence det J = sum Z_a^2; (1/2) tr(e_p e_q^dag) = delta_pq
                                                                                           (M p.7; C p.7)
  C2  2 |eps><eps| = sum_a e_a (x) e_a: sum_p (e_p)_ac (e_p)_bd = 2 eps_ab eps_cd            (M p.17; C p.16)
  B1  E(a, b) = tr((a.sigma (x) b.sigma) rho) = -a.b, rho = (1/4)(1 (x) 1 + sum_j e_j (x) e_j); marginals 0 (M p.17)
  K1  kappa_pq = f_{p r s} f_{q s r} (= tr ad_T_p ad_T_q) equals 4 tr(T'_p T'_q); kappa(1, .) = 0 (M p.12; C p.12)
  K2  det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX); det A = -(1/2) tr A^2 = -(1/8) kappa(A, A) on su(2) (M p.12-13)
  K3  real Killing form 8 Re tr(AB) on sl(2,C)_R: Gram matrix on (i sigma_j, sigma_j) has inertia (3, 3)  (M p.6, 13)
  W1  W = (1/4)(U adj V - V adj U): -det h = (1/4) 8 Re tr(W W), h the Minkowski Gram matrix of U, V (M p.13; C p.12)
Harness: cdbcommon.harness; the number of passing checks is pinned (EXPECTED_PASSES).
No numpy arrays are used (component values are sympy expressions), so jaxtyping does not apply.
Run: python3 cadabra_fts.py (or through tools/bt_run.py).
"""
from __future__ import annotations

import itertools

import sympy
from sympy.printing.str import StrPrinter

import cadabra2 as cdb
from cdbcommon import Tally, components, exit_with, harness, is_zero_form

__cdbkernel__: cdb.Kernel = cdb.create_scope()

EXPECTED_PASSES: int = 86   # passing checks of a correct run; any other count is one more FAIL

SPACE = "i,j,k,l,m,n"
SPIN = "a,b,c,d,e,f"
TIME4 = "p,q,r,s,u,v"
I_ = sympy.I

# Pauli matrices as sympy matrices (row a, column b, 0-based), the fourth is the identity
PAULI: list[sympy.Matrix] = [sympy.Matrix([[0, 1], [1, 0]]), sympy.Matrix([[0, -I_], [I_, 0]]), sympy.Matrix([[1, 0], [0, -1]])]
ID2: sympy.Matrix = sympy.eye(2)
EPS2: sympy.Matrix = sympy.Matrix([[0, 1], [-1, 0]])


def new_scope() -> None:
    """Fresh kernel with the three index types and the imaginary unit."""
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    for names, label, rng in ((SPACE, "space", "1..3"), (SPIN, "spinor", "1..2"), (TIME4, "spacetime", "1..4")):
        cdb.Indices(cdb.Ex("{" + names + "}"), cdb.Ex(f"name={label}, position=independent"))
        cdb.Integer(cdb.Ex("{" + names + "}"), cdb.Ex(rng))
    cdb.ImaginaryI(cdb.Ex("I"), cdb.Ex(""))


class _CdbPrinter(StrPrinter):
    """sympy printer for Cadabra input: integer powers are written as repeated products (in Cadabra `^` is a
    superscript index, not a power)."""

    def _print_Pow(self, expr: sympy.Pow, rational: bool = False) -> str:
        base, ex = expr.args
        if isinstance(ex, sympy.Integer) and int(ex) > 0:
            return "*".join([self.parenthesize(base, 100)] * int(ex))
        raise ValueError(f"unsupported power in Cadabra output: {expr}")


def cstr(v: sympy.Expr) -> str:
    """A sympy value (polynomial with Gaussian-rational coefficients) in Cadabra input syntax."""
    return "(" + _CdbPrinter().doprint(sympy.expand(v)) + ")"


def realify(e: sympy.Expr, syms: tuple[sympy.Symbol, ...]) -> sympy.Expr:
    """Replace the plain symbols that Cadabra's sympy bridge creates by the real symbols of the same names."""
    return sympy.expand(e.subs({sympy.Symbol(x.name): x for x in syms}))


def mat_rules(name: str, mats: list[sympy.Matrix]) -> list[str]:
    """Rules name_{t a b} = mats[t-1][a-1, b-1] (zero entries omitted)."""
    out: list[str] = []
    for t_, m in enumerate(mats):
        for a, b in itertools.product(range(2), range(2)):
            v = sympy.expand(m[a, b])
            if v != 0:
                out.append(f"{name}_{{{t_ + 1} {a + 1} {b + 1}}} = {cstr(v)}")
    return out


def two_rules(name: str, m: sympy.Matrix) -> list[str]:
    out: list[str] = []
    for a, b in itertools.product(range(m.rows), range(m.cols)):
        v = sympy.expand(m[a, b])
        if v != 0:
            out.append(f"{name}_{{{a + 1} {b + 1}}} = {cstr(v)}")
    return out


def eps3_rules() -> list[str]:
    out: list[str] = []
    for p in itertools.permutations(range(3)):
        sgn = sympy.Matrix(3, 3, lambda i, j: 1 if p[i] == j else 0).det()
        out.append(rf"\epsilon_{{{p[0] + 1} {p[1] + 1} {p[2] + 1}}} = {sgn}")
    return out


def vec_rules(name: str, vals: list[sympy.Expr]) -> list[str]:
    return [f"{name}_{{{k + 1}}} = {cstr(v)}" for k, v in enumerate(vals) if sympy.expand(v) != 0]


DELTA3: list[str] = [rf"\delta_{{{k} {k}}} = 1" for k in (1, 2, 3)]
DELTA4: list[str] = [rf"\delta_{{{k} {k}}} = 1" for k in (1, 2, 3, 4)]
EPS: list[str] = two_rules(r"\eps", EPS2)
ETA: list[str] = [rf"\eta_{{{k} {k}}} = -1" for k in (1, 2, 3)] + [r"\eta_{4 4} = 1"]
SIG: list[str] = mat_rules(r"\sigma", PAULI)
S4: list[str] = mat_rules(r"\s", PAULI + [ID2])
SB4: list[str] = mat_rules(r"\sb", [-m for m in PAULI] + [ID2])
EUNIT: list[sympy.Matrix] = [-I_ * m for m in PAULI] + [ID2]      # e_1, e_2, e_3, e_4 := e_0 = 1
E4: list[str] = mat_rules(r"\e", EUNIT)
E4C: list[str] = mat_rules(r"\ec", [m.conjugate() for m in EUNIT])   # entrywise conjugates (for e^dagger)


def rules(*groups: list[str]) -> cdb.Ex:
    return cdb.Ex("{" + ", ".join(r for g in groups for r in g) + "}")


def residual(expr: str, rs: cdb.Ex) -> dict[tuple[int, ...], sympy.Expr]:
    """Nonzero components of `expr` after evaluation with the rules (empty dict: the identity holds)."""
    ex = cdb.Ex(expr)
    cdb.evaluate(ex, rs, simplify=False)
    return components(ex)


def holds(t: Tally, label: str, expr: str, rs: cdb.Ex) -> None:
    res = residual(expr, rs)
    t.check(res == {}, f"{label}; residual {res}")


def rejects(t: Tally, label: str, expr: str, rs: cdb.Ex) -> None:
    res = residual(expr, rs)
    t.check(res != {}, f"negative control not rejected: {label}")


# ---------------------------------------------------------------- Pauli / Clifford / quaternion units
def check_pauli(t: Tally) -> None:
    new_scope()
    rs = rules(SIG, DELTA3, eps3_rules())
    holds(t, "P1 sigma_j sigma_k + sigma_k sigma_j = 2 delta_jk 1",
          r"\sigma_{j a c} \sigma_{k c b} + \sigma_{k a c} \sigma_{j c b} - 2 \delta_{j k} \delta_{a b}", rs)
    rejects(t, "P1 with -2 delta", r"\sigma_{j a c} \sigma_{k c b} + \sigma_{k a c} \sigma_{j c b} + 2 \delta_{j k} \delta_{a b}", rs)
    holds(t, "P2 sigma_j sigma_k = delta_jk + i eps_jkl sigma_l",
          r"\sigma_{j a c} \sigma_{k c b} - \delta_{j k} \delta_{a b} - I \epsilon_{j k l} \sigma_{l a b}", rs)
    rejects(t, "P2 with -i eps", r"\sigma_{j a c} \sigma_{k c b} - \delta_{j k} \delta_{a b} + I \epsilon_{j k l} \sigma_{l a b}", rs)
    holds(t, "P2 eps_jkl sigma_j sigma_k sigma_l = 6 i 1 (I = sigma_x sigma_y sigma_z = i 1)",
          r"\epsilon_{j k l} \sigma_{j a c} \sigma_{k c d} \sigma_{l d b} - 6 I \delta_{a b}", rs)
    rejects(t, "P2 pseudoscalar -i", r"\epsilon_{j k l} \sigma_{j a c} \sigma_{k c d} \sigma_{l d b} + 6 I \delta_{a b}", rs)
    holds(t, "P4 tr(sigma_i sigma_j sigma_k) = 2 i eps_ijk", r"\sigma_{i a b} \sigma_{j b c} \sigma_{k c a} - 2 I \epsilon_{i j k}", rs)
    rejects(t, "P4 with 2 eps (no i)", r"\sigma_{i a b} \sigma_{j b c} \sigma_{k c a} - 2 \epsilon_{i j k}", rs)
    v = sympy.symbols("v1 v2 v3", real=True)
    rsv = rules(SIG, DELTA3, vec_rules(r"\v", list(v)))
    holds(t, "P5 (v.sigma)^2 = |v|^2 1", r"\v_{j} \v_{k} \sigma_{j a c} \sigma_{k c b} - \v_{j} \v_{j} \delta_{a b}", rsv)
    rejects(t, "P5 (v.sigma)^2 = 2|v|^2 1", r"\v_{j} \v_{k} \sigma_{j a c} \sigma_{k c b} - 2 \v_{j} \v_{j} \delta_{a b}", rsv)
    # quaternion units e_j = -i sigma_j (first three entries of \e)
    rse = rules(E4, DELTA3, eps3_rules())
    holds(t, "P3 e_j e_k = -delta_jk + eps_jkl e_l", r"\e_{j a c} \e_{k c b} + \delta_{j k} \delta_{a b} - \epsilon_{j k l} \e_{l a b}", rse)
    rejects(t, "P3 with +delta", r"\e_{j a c} \e_{k c b} - \delta_{j k} \delta_{a b} - \epsilon_{j k l} \e_{l a b}", rse)
    # e_1 = sigma_z sigma_y, e_2 = sigma_x sigma_z, e_3 = sigma_y sigma_x (the channel table)
    for jj, (x, y) in ((1, (3, 2)), (2, (1, 3)), (3, (2, 1))):
        holds(t, f"channel table: e_{jj} = sigma_{x} sigma_{y}", rf"\e_{{{jj} a b}} - \sigma_{{{x} a c}} \sigma_{{{y} c b}}", rules(E4, SIG))
    rejects(t, "channel table: e_1 = sigma_y sigma_z", r"\e_{1 a b} - \sigma_{2 a c} \sigma_{3 c b}", rules(E4, SIG))


def check_epsilon_abstract(t: Tally) -> None:
    global __cdbkernel__
    __cdbkernel__ = cdb.create_scope()
    cdb.Indices(cdb.Ex("{i,j,k,l,m,n}"), cdb.Ex("name=space, position=fixed"))
    cdb.Integer(cdb.Ex("{i,j,k,l,m,n}"), cdb.Ex("1..3"))
    cdb.KroneckerDelta(cdb.Ex(r"\delta{#}"), cdb.Ex(""))
    cdb.EpsilonTensor(cdb.Ex(r"\epsilon{#}"), cdb.Ex(r"delta=\delta"))

    def red(s: str) -> cdb.Ex:
        ex = cdb.Ex(s)
        cdb.epsilon_to_delta(ex)
        cdb.expand_delta(ex)
        cdb.distribute(ex)
        cdb.eliminate_kronecker(ex)
        cdb.canonicalise(ex)
        cdb.collect_terms(ex)
        return ex
    e1 = red(r"\epsilon^{i j k} \epsilon_{i l m} - \delta^{j}_{l} \delta^{k}_{m} + \delta^{j}_{m} \delta^{k}_{l}")
    t.check(is_zero_form(e1), f"E1 eps_ijk eps_ilm = delta_jl delta_km - delta_jm delta_kl; got {e1.input_form()}")
    e1b = red(r"\epsilon^{i j k} \epsilon_{i l m} - \delta^{j}_{l} \delta^{k}_{m} - \delta^{j}_{m} \delta^{k}_{l}")
    t.check(not is_zero_form(e1b), "negative control: E1 with + delta_jm delta_kl")
    e2 = red(r"\epsilon^{i j k} \epsilon_{i j l} - 2 \delta^{k}_{l}")
    t.check(is_zero_form(e2), f"E1 eps_ijk eps_ijl = 2 delta_kl; got {e2.input_form()}")
    e3 = red(r"\epsilon^{i j k} \epsilon_{i j k} - 6")
    t.check(is_zero_form(e3), f"E1 eps_ijk eps_ijk = 6; got {e3.input_form()}")
    e3b = red(r"\epsilon^{i j k} \epsilon_{i j k} - 3")
    t.check(e3b.input_form() == "3", f"negative control: eps eps = 3 leaves 3; got {e3b.input_form()}")


# ---------------------------------------------------------------- Minkowski / Lorentz
def check_minkowski(t: Tally) -> None:
    new_scope()
    rs = rules(S4, SB4, ETA, EPS, DELTA4)
    holds(t, "L1 (1/2) tr(s_p sb_q) = eta_pq (<X,Y> = (1/2) tr(X adj Y))", r"1/2 \s_{p a b} \sb_{q b a} - \eta_{p q}", rs)
    rejects(t, "L1 with tr(s_p s_q)/2 (no adjugate: Euclidean)", r"1/2 \s_{p a b} \s_{q b a} - \eta_{p q}", rs)
    holds(t, "L2 (1/2) eps_ac eps_bd s_p,ab s_q,cd = eta_pq (det X = eta x x)",
          r"1/2 \eps_{a c} \eps_{b d} \s_{p a b} \s_{q c d} - \eta_{p q}", rs)
    rejects(t, "L2 with +eta replaced by delta (Euclidean)", r"1/2 \eps_{a c} \eps_{b d} \s_{p a b} \s_{q c d} - \delta_{p q}", rs)
    holds(t, "L2 adj s_p = eps s_p^T eps^(-1) = sb_p (eps^(-1) = -eps)", r"- \eps_{a b} \s_{p c b} \eps_{c d} - \sb_{p a d}", rs)
    rejects(t, "L2 adj s_p = eps s_p^T eps", r"\eps_{a b} \s_{p c b} \eps_{c d} - \sb_{p a d}", rs)
    # (X adj X) = det X 1 with symbolic x: s_p sb_q x^p x^q = eta_pq x^p x^q delta
    x = sympy.symbols("x1 x2 x3 x4", real=True)
    rsx = rules(S4, SB4, ETA, EPS, DELTA4, vec_rules(r"\x", list(x)))
    holds(t, "L2 X adj X = (det X) 1", r"\x_{p} \x_{q} \s_{p a c} \sb_{q c b} - \eta_{p q} \x_{p} \x_{q} \delta_{a b}", rsx)
    rejects(t, "L2 X X = (det X) 1", r"\x_{p} \x_{q} \s_{p a c} \s_{q c b} - \eta_{p q} \x_{p} \x_{q} \delta_{a b}", rsx)
    # G eps G^T = det G eps for a symbolic complex G
    g = sympy.Matrix(2, 2, lambda i, j: sympy.Symbol(f"g{i + 1}{j + 1}"))
    detg_raw = g.det()
    assert isinstance(detg_raw, sympy.Expr)   # a 2 x 2 symbolic determinant is an expression
    detg: sympy.Expr = detg_raw
    rsg = rules(EPS, two_rules(r"\G", g))
    holds(t, "L3 G eps G^T = (det G) eps", rf"\G_{{a c}} \eps_{{c d}} \G_{{b d}} - {cstr(detg)} \eps_{{a b}}", rsg)
    rejects(t, "L3 G eps G^T = eps without det G", r"\G_{a c} \eps_{c d} \G_{b d} - \eps_{a b}", rsg)
    # Lorentz map of a symbolic G: Lambda^p_q = (1/2) tr(sb_p G s_q G^dag) and eta Lambda Lambda = |det G|^2 eta
    h = sympy.Matrix(2, 2, lambda i, j: sympy.Symbol(f"h{i + 1}{j + 1}"))   # stands for conj(G) entrywise
    deth_raw = h.det()
    assert isinstance(deth_raw, sympy.Expr)
    deth: sympy.Expr = deth_raw
    lam = sympy.zeros(4, 4)
    sm = PAULI + [ID2]
    sbm = [-m for m in PAULI] + [ID2]
    for p_, q_ in itertools.product(range(4), range(4)):
        lam[p_, q_] = sympy.expand(sympy.Rational(1, 2) * (sbm[p_] * g * sm[q_] * h.T).trace())
    # cross-check Lambda against Cadabra's own index contraction ((G^dag)_{d a} = conj(G_{a d}) = H_{a d})
    lam_cdb = residual(r"1/2 \sb_{p a b} \G_{b c} \s_{q c d} \H_{a d}", rules(SB4, S4, two_rules(r"\G", g), two_rules(r"\H", h)))
    ok = all(sympy.expand(lam_cdb.get((p_ + 1, q_ + 1), sympy.Integer(0)) - lam[p_, q_]) == 0 for p_ in range(4) for q_ in range(4))
    t.check(ok, "L4 Lambda^p_q from Cadabra's contraction equals the sympy trace formula")
    rsL = rules(ETA, two_rules(r"\L", lam))
    holds(t, "L4 eta_pq Lambda^p_r Lambda^q_s = |det G|^2 eta_rs", rf"\eta_{{p q}} \L_{{p r}} \L_{{q s}} - {cstr(detg * deth)} \eta_{{r s}}", rsL)
    rejects(t, "L4 without the conformal factor |det G|^2", r"\eta_{p q} \L_{p r} \L_{q s} - \eta_{r s}", rsL)


# ---------------------------------------------------------------- channels, cup-cap, Bell
def check_channels_bell(t: Tally) -> None:
    new_scope()
    rs = rules(E4, E4C, EPS, DELTA4)
    holds(t, "C1 (1/2) eps_ac eps_bd (e_p)_ab (e_q)_cd = delta_pq (det J = sum Z_a^2)",
          r"1/2 \eps_{a c} \eps_{b d} \e_{p a b} \e_{q c d} - \delta_{p q}", rs)
    rejects(t, "C1 det J = -sum Z^2", r"1/2 \eps_{a c} \eps_{b d} \e_{p a b} \e_{q c d} + \delta_{p q}", rs)
    holds(t, "C1 (1/2) tr(e_p e_q^dag) = delta_pq (channels orthonormal)", r"1/2 \e_{p a b} \ec_{q a b} - \delta_{p q}", rs)
    rejects(t, "C1 (1/2) tr(e_p e_q) = delta_pq (bilinear, no dagger)", r"1/2 \e_{p a b} \e_{q b a} - \delta_{p q}", rs)
    holds(t, "C2 sum_p (e_p)_ac (e_p)_bd = 2 eps_ab eps_cd (2|eps><eps| = sum e_a (x) e_a)",
          r"\e_{p a c} \e_{p b d} - 2 \eps_{a b} \eps_{c d}", rs)
    rejects(t, "C2 with |eps><eps| (factor 1)", r"\e_{p a c} \e_{p b d} - \eps_{a b} \eps_{c d}", rs)
    # Bell: rho_{ab,cd} = (1/4)(delta_ac delta_bd + sum_j (e_j)_ac (e_j)_bd); E_jk = (sigma_j)_ca (sigma_k)_db rho_{ab,cd}
    rsb = rules(SIG, E4, DELTA3, [rf"\dl_{{{k} {k}}} = 1" for k in (1, 2)])
    rho = r"1/4 (\dl_{a c} \dl_{b d} + \e_{j a c} \e_{j b d})"
    holds(t, "B1 E_jk = tr((sigma_j (x) sigma_k) rho) = -delta_jk", rf"\sigma_{{k c a}} \sigma_{{l d b}} {rho} + \delta_{{k l}}", rsb)
    rejects(t, "B1 E_jk = +delta_jk", rf"\sigma_{{k c a}} \sigma_{{l d b}} {rho} - \delta_{{k l}}", rsb)
    holds(t, "B1 marginal tr((sigma_k (x) 1) rho) = 0", rf"\sigma_{{k c a}} \dl_{{d b}} {rho}", rsb)
    holds(t, "B1 tr rho = 1", rf"\dl_{{c a}} \dl_{{d b}} {rho} - 1", rsb)
    rejects(t, "B1 tr rho = 2", rf"\dl_{{c a}} \dl_{{d b}} {rho} - 2", rsb)


# ---------------------------------------------------------------- Killing form
def structure_constants() -> list[str]:
    """[T_p, T_q] = f_{p q r} T_r for T = (sigma_1, sigma_2, sigma_3, 1): f_{jkl} = 2 i eps_jkl, all others 0."""
    out: list[str] = []
    basis = PAULI + [ID2]
    # solve for the coordinates of each commutator in the basis (exact)
    mat = sympy.Matrix([[b[i, j] for b in basis] for i, j in itertools.product(range(2), range(2))])
    for p_, q_ in itertools.product(range(4), range(4)):
        com = basis[p_] * basis[q_] - basis[q_] * basis[p_]
        vec = sympy.Matrix([com[i, j] for i, j in itertools.product(range(2), range(2))])
        coef = mat.solve(vec)
        for r_ in range(4):
            v = sympy.expand(coef[r_])
            if v != 0:
                out.append(rf"\f_{{{p_ + 1} {q_ + 1} {r_ + 1}}} = {cstr(v)}")
    return out


def check_killing(t: Tally) -> None:
    new_scope()
    basis = PAULI + [ID2]
    tp = [b - sympy.Rational(1, 2) * b.trace() * ID2 for b in basis]
    four_tr = sympy.Matrix(4, 4, lambda p_, q_: 4 * (tp[p_] * tp[q_]).trace())
    rs = rules(structure_constants(), two_rules(r"\K", four_tr))
    holds(t, "K1 kappa_pq = f_prs f_qsr (tr ad ad) = 4 tr(T'_p T'_q)", r"\f_{p r s} \f_{q s r} - \K_{p q}", rs)
    rejects(t, "K1 kappa = 2 tr(T'T') (wrong constant)", r"\f_{p r s} \f_{q s r} - 1/2 \K_{p q}", rs)
    kap = residual(r"\f_{p r s} \f_{q s r}", rs)
    t.check(all(k[0] != 4 and k[1] != 4 for k in kap), f"K1 the centre (T_4 = 1) is in the kernel of kappa; {kap}")
    # three readouts with X = x^p T_p (x^4 = t): det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX) = t^2 + (1/8)(-1) kappa(X, X)
    x = sympy.symbols("x1 x2 x3 x4", real=True)
    detx = x[3] ** 2 - x[0] ** 2 - x[1] ** 2 - x[2] ** 2
    rsx = rules(structure_constants(), vec_rules(r"\x", list(x)))
    dx, tx2 = cstr(detx), cstr(sympy.Rational(1, 4) * (2 * x[3]) ** 2)
    holds(t, "K2 det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX)", rf"{dx} - {tx2} + 1/8 \x_{{p}} \x_{{q}} \f_{{p r s}} \f_{{q s r}}", rsx)
    rejects(t, "K2 det X = (1/4)(tr X)^2 - (1/8) kappa(iX, iX)", rf"{dx} - {tx2} - 1/8 \x_{{p}} \x_{{q}} \f_{{p r s}} \f_{{q s r}}", rsx)
    # su(2): A = y^j e_j = -i y.sigma: det A = |y|^2 = -(1/8) kappa(A, A) = -(1/2) tr A^2
    y = sympy.symbols("y1 y2 y3", real=True)
    yy = y[0] ** 2 + y[1] ** 2 + y[2] ** 2
    rsy = rules(structure_constants(), vec_rules(r"\y", [-I_ * v for v in y]), SIG)
    ys = cstr(yy)
    holds(t, "K2 det A = |y|^2 = -(1/8) kappa(A, A) on su(2)", rf"{ys} + 1/8 \y_{{j}} \y_{{k}} \f_{{j r s}} \f_{{k s r}}", rsy)
    holds(t, "K2 -(1/2) tr A^2 = |y|^2 on su(2)", rf"{ys} + 1/2 \y_{{j}} \y_{{k}} \sigma_{{j a b}} \sigma_{{k b a}}", rsy)
    rejects(t, "K2 det A = +(1/8) kappa(A, A)", rf"{ys} - 1/8 \y_{{j}} \y_{{k}} \f_{{j r s}} \f_{{k s r}}", rsy)
    # K3 real Killing form 8 Re tr(AB) on sl(2,C)_R, basis (i sigma_1, i sigma_2, i sigma_3, sigma_1, sigma_2, sigma_3)
    rb = [I_ * m for m in PAULI] + PAULI
    gram = sympy.Matrix(6, 6, lambda i, j: 8 * sympy.re(sympy.expand((rb[i] * rb[j]).trace())))
    # Sylvester: for a diagonal Gram matrix the inertia is the sign count of the diagonal
    t.check(gram.is_diagonal() is True, "K3 Gram matrix in this basis is diagonal")
    diag_entries: list[int] = [int(8 * sympy.re(sympy.expand((m * m).trace()))) for m in rb]   # = gram[i, i]
    pos = sum(1 for val in diag_entries if val > 0)
    neg = sum(1 for val in diag_entries if val < 0)
    t.check((pos, neg) == (3, 3), f"K3 real Killing form inertia (3, 3); got {(pos, neg)}")
    t.check(gram == sympy.diag(-16, -16, -16, 16, 16, 16), f"K3 Gram matrix diag(-16 x3, 16 x3); got {gram}")
    rsk = rules(SIG, [rf"\delta_{{{k} {k}}} = 1" for k in (1, 2, 3)])
    holds(t, "K3 8 tr(sigma_j sigma_k) = 16 delta_jk (boosts positive)", r"8 \sigma_{j a b} \sigma_{k b a} - 16 \delta_{j k}", rsk)
    holds(t, "K3 8 tr((i sigma_j)(i sigma_k)) = -16 delta_jk (rotations negative)", r"- 8 \sigma_{j a b} \sigma_{k b a} + 16 \delta_{j k}", rsk)
    rejects(t, "K3 rotations positive", r"- 8 \sigma_{j a b} \sigma_{k b a} - 16 \delta_{j k}", rsk)


def check_wedge(t: Tally) -> None:
    """W1: W = (1/4)(U adj V - V adj U); -det h = (1/4) kappa_R(W, W) with kappa_R = 8 Re tr (M p.13; C p.12)."""
    new_scope()
    u = sympy.symbols("u1 u2 u3 u4", real=True)
    v = sympy.symbols("w1 w2 w3 w4", real=True)
    eta = sympy.diag(-1, -1, -1, 1)
    uu = sum(eta[k, k] * u[k] ** 2 for k in range(4))
    vv = sum(eta[k, k] * v[k] ** 2 for k in range(4))
    uv = sum(eta[k, k] * u[k] * v[k] for k in range(4))
    mdeth = sympy.expand(uv ** 2 - uu * vv)
    rs = rules(S4, SB4, vec_rules(r"\U", list(u)), vec_rules(r"\V", list(v)))
    wcomp = residual(r"1/4 (\U_{p} \V_{q} \s_{p a c} \sb_{q c b} - \V_{p} \U_{q} \s_{p a c} \sb_{q c b})", rs)
    wm = sympy.Matrix(2, 2, lambda a, b: realify(wcomp.get((a + 1, b + 1), sympy.Integer(0)), tuple(u) + tuple(v)))
    t.check(sympy.expand(wm.trace()) == 0, "W1 W is traceless (lands in sl(2, C))")
    trww = sympy.expand((wm * wm).trace())
    t.check(sympy.expand(sympy.im(trww)) == 0, f"W1 tr(W W) is real for Hermitian U, V; Im = {sympy.im(trww)}")
    kap = sympy.expand(8 * sympy.re(trww))
    t.check(sympy.expand(mdeth - sympy.Rational(1, 4) * kap) == 0, "W1 -det h = (1/4) kappa_R(W, W)")
    t.check(sympy.expand(mdeth - sympy.Rational(1, 8) * kap) != 0, "negative control: -det h = (1/8) kappa_R(W, W) rejected")
    # W4 [corrected]: on the null plane U = 1 + sigma_z, V = sigma_x the root is 0, real, and the plane has no timelike vector
    sub = {u[3]: 1, u[2]: 1, u[0]: 0, u[1]: 0, v[0]: 1, v[1]: 0, v[2]: 0, v[3]: 0}
    a, b = sympy.symbols("a b", real=True)
    q = sympy.expand((a ** 2 * uu + 2 * a * b * uv + b ** 2 * vv).subs(sub))
    t.check(mdeth.subs(sub) == 0, f"W4 null plane: -det h = {mdeth.subs(sub)}, q(a, b) = {q} [1/2]")
    t.check(q == -b ** 2, f"W4 null plane: -det h = {mdeth.subs(sub)}, q(a, b) = {q} [2/2]")


def main() -> None:
    t = Tally("cadabra_fts", EXPECTED_PASSES)
    harness(t)
    check_pauli(t)
    check_epsilon_abstract(t)
    check_minkowski(t)
    check_channels_bell(t)
    check_killing(t)
    check_wedge(t)
    exit_with(t.report())


if __name__ == "__main__":
    main()
