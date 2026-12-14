"""Cadabra confirmation of the nonabelian gluing results (independent of Lean and of the sympy /
Fraction re-checks, which share no code with this script).

1. Symbolic, in index notation (Cadabra substitute / eliminate_kronecker / canonicalise):
   * class function: tr(U X U⁻¹) = tr X;
   * gauge covariance of holonomy around a closed 3-step loop: the gauges cancel and
     tr(h₀ g₀₁ h₁⁻¹ · h₁ g₁₂ h₂⁻¹ · h₂ g₂₀ h₀⁻¹) = tr(g₀₁ g₁₂ g₂₀);
   * along an open path: h_a g h_b⁻¹ · h_b g' h_c⁻¹ = h_a (g g') h_c⁻¹.
2. Components (Cadabra evaluate, exact rationals with I): every distinct SU(2) / SU(3) matrix in
   `NonAbelianLieExamples.lean` satisfies U U† = 1 (‖U U† − 1‖² = tr((UU†)²) − 2 tr(UU†) + n = 0, UU† Hermitian), and the diagonal-cycle
   Wilson loops computed from the file's edge matrices equal the values the Lean theorems state.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
import os
import re
import sys

sys.path[:0] = ["/usr/lib/python3/dist-packages", os.environ.get("CADABRA_SYMPY", "")]
from cadabra2 import *  # noqa: E402,F401,F403
import sympy  # noqa: E402

__cdbkernel__ = create_scope()
ROOT = os.environ.get("CUSTODES_TARGET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
npass = nfail = 0


def ok(label, cond):
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


def form(e):
    return " ".join(e.input_form().split())


# ---- 1. symbolic -------------------------------------------------------------------------------
Indices(Ex(r"{a,b,c,d,e,f,g,h,i,j,k,l,m}"), Ex(r"position=independent"))
KroneckerDelta(Ex(r"\delta{#}"))

ex = Ex(r"U^{a}_{b} X^{b}_{c} V^{c}_{a}")              # V = U⁻¹
substitute(ex, Ex(r"V^{c}_{a} U^{a}_{b} -> \delta^{c}_{b}"))
eliminate_kronecker(ex)
ok("tr(U X U^-1) = tr X", form(ex) == "X^{c}_{c}")

loop = Ex(r"H0^{a}_{b} A^{b}_{c} K1^{c}_{d} H1^{d}_{e} B^{e}_{f} K2^{f}_{g} H2^{g}_{h} C^{h}_{i} K0^{i}_{a}")
for r in (r"K1^{c}_{d} H1^{d}_{e} -> \delta^{c}_{e}", r"K2^{f}_{g} H2^{g}_{h} -> \delta^{f}_{h}",
          r"K0^{i}_{a} H0^{a}_{b} -> \delta^{i}_{b}"):
    substitute(loop, Ex(r))
eliminate_kronecker(loop)
rename_dummies(loop); canonicalise(loop)
want = Ex(r"A^{b}_{c} B^{c}_{f} C^{f}_{b}")
rename_dummies(want); canonicalise(want)
ok("closed-loop holonomy trace is gauge invariant", form(loop) == form(want))

path = Ex(r"Ha^{a}_{b} G^{b}_{c} Kb^{c}_{d} Hb^{d}_{e} F^{e}_{f} Kc^{f}_{g}")
substitute(path, Ex(r"Kb^{c}_{d} Hb^{d}_{e} -> \delta^{c}_{e}"))
eliminate_kronecker(path)
rename_dummies(path); canonicalise(path)
want = Ex(r"Ha^{a}_{b} G^{b}_{c} F^{c}_{f} Kc^{f}_{g}")
rename_dummies(want); canonicalise(want)
ok("open-path holonomy: h_a (g g') h_c^-1", form(path) == form(want))

# ---- 2. components from the Lean file --------------------------------------------------------------
src = open(os.path.join(ROOT, "lean/Custodes/Algebra/NonAbelianLieExamples.lean"), encoding="utf-8").read()
QI = re.compile(r"⟨(-?\d+(?:/\d+)?), (-?\d+(?:/\d+)?)⟩")


def parse_mat(s):
    return [[sympy.Rational(a) + sympy.I * sympy.Rational(b) for a, b in QI.findall(r)] for r in s.split(";")]


def table(name):
    m = re.search(rf"def {name}_tbl : .*?:=\n  \[(.*?)\]\n\n", src, re.S)
    return {(int(u), int(w)): parse_mat(b)
            for u, w, b in re.findall(r"\(\((\d+), (\d+)\), !!\[(.*?)\]\)", m.group(1), re.S)}


def cval(x):
    x = sympy.nsimplify(x) if not isinstance(x, sympy.Basic) else x
    re_, im_ = sympy.re(x), sympy.im(x)
    return f"({re_} + ({im_}) I)"


def rules(mats, coords):
    parts = []
    for name, M in mats.items():
        for i, ci in enumerate(coords):
            for j, cj in enumerate(coords):
                if M[i][j] != 0:
                    parts.append(f"{name}^{{{ci}}}_{{{cj}}} = {cval(M[i][j])}")
    return Ex("{" + ", ".join(parts) + "}")


def value(e):
    s = e.input_form().strip()
    s = re.sub(r"(\d|\))\s*I\b", r"\1*I", s)          # Cadabra writes `7/9 I` for 7/9·i
    return sympy.nsimplify(sympy.sympify(s, locals={"I": sympy.I}) if s else 0)


COORDS = {2: ["p", "q"], 3: ["p", "q", "r"]}
for n in (2, 3):
    # fresh scope per n: an index set declared earlier (the symbolic one above, or the other n's)
    # leaks into component evaluation and gives wrong traces
    __cdbkernel__ = create_scope()
    Coordinate(Ex(r"{p,q,r}"))
    cs = COORDS[n]
    I1, I2, I3, I4 = ("s", "t", "v", "o") if n == 2 else ("w", "x", "y", "z")
    Indices(Ex(r"{%s,%s,%s,%s}" % (I1, I2, I3, I4)),
            Ex(r"values={%s}, position=independent" % ",".join(cs)))
    name = f"su{n}"
    tabs = [table(f"{name}_{k}") for k in ("g1", "g2", "g3", "circle_g")]
    distinct = {}
    for tb in tabs:
        for M in tb.values():
            distinct[str(M)] = M
    bad = 0
    planted = [[sympy.Rational(3, 5) if i == j else 0 for j in range(n)] for i in range(n)]
    planted[0][1] = sympy.Rational(4, 5)   # rows not orthonormal: must be flagged
    for M in list(distinct.values()) + [planted]:
        Md = [[sympy.conjugate(M[j][i]) for j in range(n)] for i in range(n)]
        # A = U U† is Hermitian, so ||A - 1||_F^2 = tr(A A) - 2 tr(A) + n; zero iff U U† = 1
        r_ = rules({"U": M, "W": Md}, cs)
        t1 = Ex(r"U^{%s}_{%s} W^{%s}_{%s}" % (I1, I2, I2, I1))
        evaluate(t1, r_, rhsonly=True)
        t2 = Ex(r"U^{%s}_{%s} W^{%s}_{%s} U^{%s}_{%s} W^{%s}_{%s}" % (I1, I2, I2, I3, I3, I4, I4, I1))
        evaluate(t2, r_, rhsonly=True)
        fails_last = sympy.simplify(value(t2) - 2 * value(t1) + n) != 0
        bad += fails_last
    ok(f"{name}: U U† = 1 (Frobenius norm of U U† - 1 is 0) for all {len(distinct)} distinct matrices"
       " (the planted non-unitary one is the only failure)", bad == 1 and fails_last)
    stated = re.search(rf"theorem {name}_wilson : \(holQ {name}_g1 0 torus_xy\)\.trace = (⟨.*?⟩) ∧\s*"
                       rf"\(holQ {name}_g2 0 torus_xy\)\.trace = (⟨.*?⟩)", src)
    for k, tb in ((1, tabs[0]), (2, tabs[1])):
        A, B, C = tb[(0, 4)], tb[(4, 8)], tb[(0, 8)]
        Cd = [[sympy.conjugate(C[j][i]) for j in range(n)] for i in range(n)]
        w = Ex(r"A^{%s}_{%s} B^{%s}_{%s} C^{%s}_{%s}" % (I1, I2, I2, I3, I3, I1))
        evaluate(w, rules({"A": A, "B": B, "C": Cd}, cs), rhsonly=True)
        want = parse_mat(stated.group(k))[0][0]
        ok(f"{name}: Cadabra Wilson loop g{k} = Lean value {want}", sympy.simplify(value(w) - want) == 0)
    # planted: a wrong stated value must not match
    ok(f"{name}: planted wrong value rejected",
       sympy.simplify(value(w) - (parse_mat(stated.group(2))[0][0] + sympy.Rational(1, 1000))) != 0)

print(f"PASS={npass} FAIL={nfail}")
sys.exit(1 if nfail else 0)
