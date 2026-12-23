#!/usr/bin/env python3
"""Independent check, by the Cadabra computer algebra system, of the tensor identities the Lean algebra files state.

Runs in the project's 3.14t venv and never imports Cadabra. It reads the matrices and the stated values from
the Lean files as text, turns each claim into Cadabra input (index notation, substitution rules and component
rules), sends all of them as one JSON request to tools/independent/cadabra/cadabra_worker.py running under
tools/independent/cadabra/run.sh (the system python3.12 with the Ubuntu cadabra2 module, isolated), and
compares Cadabra's answers with what each claim needs. Each claim is located at its file:line.

Two ways of checking:
  symbolic    abstract indices over a general range (or over 0..n-1 for gl(n)); Cadabra's substitute,
              eliminate_kronecker, rename_dummies, canonicalise and collect_terms must reduce
              (left side - right side) to 0;
  components  Cadabra's evaluate with the matrix entries read from the Lean file as component rules
              (KroneckerDelta and EpsilonTensor are not expanded by evaluate, so delta, epsilon and the
              metric are given as component rules too); every component of (left - right) must be 0.
              boost_wrong states a mismatch: there a nonzero residual is the agreement.

Planted faults (tools/independent/fixtures/cadabra/*.json) edit the Cadabra input of one claim (a sign, an
index symmetry, an index order, a dropped term, a matrix entry); every fault must make Cadabra disagree with
the claim (or refuse the input), else the fault counts as FAIL.

Usage: cadabra_tensors.py [--result FILE] [--no-faults]
Prints one line per claim and fault, then PASS=<n> FAIL=<m>; exit 0 iff FAIL=0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, TypedDict

if sys.version_info >= (3, 13):     # sys._is_gil_enabled exists from 3.13 (the type target is 3.10)
    assert not sys._is_gil_enabled(), "expected the free-threaded build with the GIL off"

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ else HERE.parents[1]
RUN_SH = HERE / "cadabra" / "run.sh"
WORKER = HERE / "cadabra" / "cadabra_worker.py"
FIXTURES = HERE / "fixtures" / "cadabra"
PACKAGE = "cadabra2"

F_KILL = "lean/Custodes/Algebra/Killing.lean"
F_KRON = "lean/Custodes/Algebra/Kronecker.lean"
F_CL3 = "lean/Custodes/Algebra/Cl3.lean"
F_PAULI = "lean/Custodes/Algebra/Pauli.lean"
F_LOR = "lean/Custodes/Algebra/Lorentz.lean"
SCRIPTS = ("tools/independent/cadabra/build_env.sh", "tools/independent/cadabra/cadabra_worker.py",
           "tools/independent/cadabra/requirements-py312.txt", "tools/independent/cadabra/run.sh")
FAMILY = "tensor_identities"


class Tally:
    npass = 0
    nfail = 0


TALLY = Tally()
READ: dict[str, str] = {}


def ok(cond: bool, msg: str) -> bool:
    if cond:
        TALLY.npass += 1
        print(f"PASS {msg}")
    else:
        TALLY.nfail += 1
        print(f"FAIL {msg}")
    return cond


def text(rel: str) -> str:
    if rel not in READ:
        READ[rel] = (ROOT / rel).read_text(encoding="utf-8")
    return READ[rel]


def line_of(rel: str, pattern: str) -> int | None:
    """1-based line of the first match of `pattern` (regex) in file `rel`, or None."""
    for i, ln in enumerate(text(rel).splitlines(), 1):
        if re.search(pattern, ln):
            return i
    return None


def grab(rel: str, pattern: str, flags: int = re.S) -> re.Match[str]:
    m = re.search(pattern, text(rel), flags)
    if m is None:
        raise ValueError(f"{rel}: pattern {pattern!r} not found")
    return m


# ---------------------------------------------------------------- exact entries of Q(i), read from Lean text
C = tuple[Fraction, Fraction]           # (real part, imaginary part)
Mat = list[list[C]]
ZERO: C = (Fraction(0), Fraction(0))
ONE: C = (Fraction(1), Fraction(0))


def entry(s: str) -> C:
    """One matrix entry as Lean writes it here: 0, -2, 3/5, (2 : QI)⁻¹, QI.I, -QI.I."""
    s = s.strip()
    neg = s.startswith("-")
    t = s[1:].strip() if neg else s
    sign = -1 if neg else 1
    if t == "QI.I":
        return (Fraction(0), Fraction(sign))
    m = re.fullmatch(r"\((\d+) : QI\)⁻¹", t)
    if m:
        return (Fraction(sign, int(m.group(1))), Fraction(0))
    if re.fullmatch(r"\d+(/\d+)?", t):
        return (sign * Fraction(t), Fraction(0))
    raise ValueError(f"unsupported matrix entry {s!r}")


def parse_mat(body: str) -> Mat:
    rows = [[entry(x) for x in r.split(",")] for r in body.split(";")]
    if len({len(r) for r in rows}) != 1 or len(rows) != len(rows[0]):
        raise ValueError(f"not a square matrix: {body!r}")
    return rows


def lean_mat(rel: str, name: str) -> Mat:
    """The `!![...]` literal of `def <name> : ... := !![...]`."""
    return parse_mat(grab(rel, rf"def {re.escape(name)} : [^\n]*?:=\s*\n?\s*!!\[(.*?)\]").group(1))


def cmul(a: C, b: C) -> C:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def conj_t(M: Mat) -> Mat:
    n = len(M)
    return [[(M[j][i][0], -M[j][i][1]) for j in range(n)] for i in range(n)]


def scale(c: C, M: Mat) -> Mat:
    return [[cmul(c, x) for x in r] for r in M]


def ident(n: int) -> Mat:
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def cfmt(c: C) -> str:
    """Cadabra input for an exact complex rational."""
    re_, im = c
    parts: list[str] = []
    if re_:
        parts.append(f"({re_})")
    if im:
        parts.append("I" if im == 1 else "(-I)" if im == -1 else f"({im}) I")
    return " + ".join(parts) or "0"


def tensor(head: str, up: tuple[str, ...], down: tuple[str, ...]) -> str:
    s = head
    if up:
        s += "^{" + " ".join(up) + "}"
    if down:
        s += "_{" + " ".join(down) + "}"
    return s


def comp_rules(head: str, mats: dict[str, Mat] | Mat, coords: list[str], upper: bool = False) -> list[str]:
    """Component rules `head_{i j} = value` (`head^{i j}` if upper) for one matrix, or `head^{label}_{i j}` for
    a labelled family."""
    out: list[str] = []
    fam = mats if isinstance(mats, dict) else {"": mats}
    for lab, M in fam.items():
        for i, ci in enumerate(coords):
            for j, cj in enumerate(coords):
                if M[i][j] != ZERO:
                    ix = (tensor(head, (lab,), (ci, cj)) if lab else
                          tensor(head, (ci, cj), ()) if upper else tensor(head, (), (ci, cj)))
                    out.append(f"{ix} = {cfmt(M[i][j])}")
    return out


def diag_rules(head: str, coords: list[str], vals: list[int], up: bool = False) -> list[str]:
    return [f"{tensor(head, (c, c), ()) if up else tensor(head, (), (c, c))} = {v}" for c, v in zip(coords, vals) if v]


def eps_rules(head: str, coords: list[str], up: bool = False) -> list[str]:
    """Levi-Civita components, epsilon(coords in this order) = 1."""
    n = len(coords)
    out: list[str] = []

    def perms(xs: list[int]) -> list[list[int]]:
        if len(xs) <= 1:
            return [xs]
        return [[xs[i]] + p for i in range(len(xs)) for p in perms(xs[:i] + xs[i + 1:])]
    for p in perms(list(range(n))):
        inv = sum(1 for a in range(n) for b in range(a + 1, n) if p[a] > p[b])
        ix = tuple(coords[k] for k in p)
        out.append(f"{tensor(head, ix, ()) if up else tensor(head, (), ix)} = {-1 if inv % 2 else 1}")
    return out


def rules(*groups: list[str]) -> str:
    return "{" + ", ".join(r for g in groups for r in g) + "}"


# ---------------------------------------------------------------- claims
class Check(TypedDict):
    label: str
    ex: str
    steps: list[list[str]]
    expect: str             # "zero" | "nonzero"


class Claim(TypedDict):
    id: str
    srcs: list[tuple[str, str]]   # (file, regex): where the repo states it; every one must be found
    decl: list[list[str]]
    checks: list[Check]
    note: str
    at: list[str]


SYMB = [["distribute"], ["eliminate_kronecker"], ["rename_dummies"], ["canonicalise"], ["collect_terms"]]


def chk(label: str, ex: str, steps: list[list[str]], expect: str = "zero") -> Check:
    return {"label": label, "ex": ex, "steps": steps, "expect": expect}


def claim(cid: str, srcs: list[tuple[str, str]], decl: list[list[str]], checks: list[Check],
          note: str = "") -> Claim:
    return {"id": cid, "srcs": srcs, "decl": decl, "checks": checks, "note": note, "at": []}


def ev(r: str) -> list[list[str]]:
    return [["evaluate", r]]


SPIN = ["p", "q"]
SPACE = ["x", "y", "z"]
MINK = ["t", "x", "y", "z"]
LAB = ["x", "y", "z"]                      # Pauli labels sigma_x, sigma_y, sigma_z


def pauli() -> dict[str, Mat]:
    return {lab: lean_mat(F_PAULI, f"σ{lab}") for lab in LAB}


def killing_closed(n: int, thm: str) -> Claim:
    """kill X Y = tr(adMat X adMat Y) with adMat of Killing.lean, on gl(n) for the n of the theorem."""
    m = grab(F_KILL, rf"theorem {thm} \(X Y : Matrix \(Fin (\d+)\) \(Fin \d+\) K\) :\s*"
                     r"kill X Y = (\d+) \* \(X \* Y\)\.trace - (\d+) \* X\.trace \* Y\.trace")
    nn, c1, c2 = int(m.group(1)), m.group(2), m.group(3)
    if nn != n:
        raise ValueError(f"{F_KILL}: {thm} is about gl({nn}), expected gl({n})")
    # adMat X (i,j) (k,l) = [j = l] X i k - [i = k] X l j  (Killing.lean, def adMat)
    adx = r"(X^{i}_{k} \delta^{l}_{j} - \delta^{i}_{k} X^{l}_{j})"
    ady = r"(Y^{k}_{i} \delta^{j}_{l} - \delta^{k}_{i} Y^{j}_{l})"
    ex = f"{adx} {ady} - {c1} X^{{a}}_{{b}} Y^{{b}}_{{a}} + {c2} X^{{a}}_{{a}} Y^{{b}}_{{b}}"
    return claim(f"killing_closed_gl{n}", [(F_KILL, rf"^theorem {thm} "), (F_KILL, r"^def adMat ")],
                 [["Indices", "{i,j,k,l,a,b}", "position=independent"],
                  ["Integer", "{i,j,k,l,a,b}", f"0..{n - 1}"], ["KroneckerDelta", r"\delta{#}"]],
                 [chk(f"tr(adMat X adMat Y) - ({c1} tr XY - {c2} tr X tr Y)", ex, SYMB)],
                 f"symbolic, indices over 0..{n - 1}")


def kron_claims() -> list[Claim]:
    decl = [["Indices", "{i,j,k,l,a,b,c,d}", "position=free"]]
    post = [["rename_dummies"], ["canonicalise"], ["sort_product"], ["rename_dummies"], ["collect_terms"]]
    kron = "R_{i j k l} -> A_{i k} B_{j l}"     # (A ⊗ₖ B) (i, j) (k, l) = A i k * B j l
    out: list[Claim] = []
    out.append(claim("kron_ptrace2", [(F_KRON, r"^theorem ptrace2_kronecker "), (F_KRON, r"^def ptrace2 ")], decl,
                     [chk("ptrace2(A ⊗ B)_ik - tr B A_ik", "R_{i j k j} - B_{a a} A_{i k}",
                          [["substitute", kron]] + post)], "symbolic"))
    out.append(claim("kron_ptrace1", [(F_KRON, r"^theorem ptrace1_kronecker "), (F_KRON, r"^def ptrace1 ")], decl,
                     [chk("ptrace1(A ⊗ B)_jl - tr A B_jl", "R_{i j i l} - A_{a a} B_{j l}",
                          [["substitute", kron]] + post)], "symbolic"))
    # |J>> <<J| (p) (p') = vecJ J p * star (vecJ J p');  C = entrywise conjugate of J; H = J^dagger
    vv = "R_{i j k l} -> J_{i j} C_{k l}"
    herm = "H_{a b} -> C_{b a}"
    out.append(claim("kron_ptrace2_vecJ", [(F_KRON, r"^theorem ptrace2_vecJ "), (F_KRON, r"^def vecJ ")], decl,
                     [chk("ptrace2 |J>><<J|_ik - (J J^dagger)_ik", "R_{i j k j} - J_{i a} H_{a k}",
                          [["substitute", vv], ["substitute", herm]] + post)], "symbolic"))
    out.append(claim("kron_ptrace1_vecJ", [(F_KRON, r"^theorem ptrace1_vecJ ")], decl,
                     [chk("ptrace1 |J>><<J|_jl - ((J^dagger J)^T)_jl", "R_{i j i l} - T_{j l}",
                          [["substitute", vv], ["substitute", "T_{a b} -> P_{b a}"],
                           ["substitute", "P_{a b} -> H_{a c} J_{c b}"], ["substitute", herm]] + post)],
                     "symbolic"))
    out.append(claim("kron_mulvec_vecJ", [(F_KRON, r"^theorem kronecker_mulVec_vecJ ")], decl,
                     [chk("((A ⊗ B) |J>>)_ij - |A J B^T>>_ij", "R_{i j k l} J_{k l} - A_{i a} J_{a b} U_{b j}",
                          [["substitute", kron], ["substitute", "U_{c d} -> B_{d c}"]] + post)], "symbolic"))
    # (A ⊗ B)^dagger (a, b) (k, l) = conj((A ⊗ B) (k, l) (a, b)) = conj(A k a) conj(B l b)
    out.append(claim("kron_closure", [(F_KRON, r"^theorem closure_kronecker ")], decl,
                     [chk("((A ⊗ B)(A ⊗ B)^dagger - A A^dagger ⊗ B B^dagger)_(ij)(kl)",
                          "R_{i j a b} Q_{a b k l} - X_{i k} Y_{j l}",
                          [["substitute", kron], ["substitute", "Q_{a b c d} -> Ac_{c a} Bc_{d b}"],
                           ["substitute", "X_{a b} -> A_{a c} Ac_{b c}"], ["substitute", "Y_{a b} -> B_{a c} Bc_{b c}"]]
                          + post)], "symbolic"))
    return out


def pauli_scope() -> list[list[str]]:
    return [["Coordinate", "{x,y,z,p,q}"],
            ["Indices", "{a,b,c,d}", "name=space, values={x,y,z}, position=independent"],
            ["Indices", "{i,j,k,l,r,s,t,u,v,w,o}", "name=spinor, values={p,q}, position=independent"]]


def pauli_claims() -> list[Claim]:
    S = pauli()
    eps = eps_rules("E", SPACE, up=True)
    dk = diag_rules("D", SPACE, [1, 1, 1], up=True) + diag_rules("K", SPIN, [1, 1])
    out: list[Claim] = []
    # sigma_a sigma_b = delta_ab 1 + i eps_abc sigma_c: the nine products stated in Pauli.lean
    out.append(claim("pauli_product", [(F_PAULI, r"^theorem σx_sq "), (F_PAULI, r"^theorem σz_σx "),
                                       (F_PAULI, r"^def σy ")], pauli_scope(),
                     [chk("sigma_a sigma_b - delta_ab 1 - i eps_abc sigma_c",
                          r"S^{a}_{r s} S^{b}_{s t} - D^{a b} K_{r t} - I E^{a b c} S^{c}_{r t}",
                          ev(rules(comp_rules("S", S, SPIN), eps, dk)))],
                     "components, Pauli matrices from Pauli.lean"))
    # e_a = (-i) sigma_a; e_a e_b = -delta_ab 1 + eps_abc e_c
    Q: dict[str, Mat] = {}
    for k, lab in enumerate(LAB, 1):
        m = grab(F_PAULI, rf"def e{k} : M2 := \((-?QI\.I)\) • σ{lab}\n")
        Q[lab] = scale(entry(m.group(1)), S[lab])
    out.append(claim("quat_product", [(F_PAULI, r"^theorem e1_sq "), (F_PAULI, r"^theorem e3_e1 "),
                                      (F_PAULI, r"^def e1 ")], pauli_scope(),
                     [chk("e_a e_b + delta_ab 1 - eps_abc e_c",
                          r"Q^{a}_{r s} Q^{b}_{s t} + D^{a b} K_{r t} - E^{a b c} Q^{c}_{r t}",
                          ev(rules(comp_rules("Q", Q, SPIN), eps, dk)))],
                     "components, e_a = -i sigma_a from Pauli.lean"))
    # Clifford relation of Cl(3,0) through bladeM: gamma_a -> sigma_a, so gen_sq and gen_anticomm say
    # sigma_a sigma_b + sigma_b sigma_a = 2 delta_ab 1. Symbolic, from the Pauli product (checked above in
    # components) and the antisymmetry of eps alone.
    bl = grab(F_CL3, r"def bladeM : Fin 8 → M2 := !\[(.*?)\]\n").group(1).split(",")
    if [x.strip() for x in bl[1:4]] != ["σx", "σy", "σz"] or bl[7].strip() != "σx * σy * σz":
        raise ValueError(f"{F_CL3}: bladeM is not [1, σx, σy, σz, ..., σx * σy * σz]")
    out.append(claim("cl3_clifford_relation", [(F_CL3, r"^theorem gen_sq "), (F_CL3, r"^theorem gen_anticomm "),
                                               (F_CL3, r"^def bladeM ")],
                     [["Indices", "{a,b,c,d}", "name=space, position=independent"],
                      ["Indices", "{r,s,t}", "name=spinor, position=independent"],
                      ["AntiSymmetric", "E^{a b c}"], ["Symmetric", "D^{a b}"]],
                     [chk("sigma_a sigma_b + sigma_b sigma_a - 2 delta_ab 1",
                          r"S^{a}_{r s} S^{b}_{s t} + S^{b}_{r s} S^{a}_{s t} - 2 D^{a b} K_{r t}",
                          [["substitute", r"S^{a}_{r s} S^{b}_{s t} -> D^{a b} K_{r t} + I E^{a b c} S^{c}_{r t}"],
                           ["canonicalise"], ["collect_terms"]]),
                      ],
                     "symbolic; the product rule is the claim pauli_product"))
    # pseudoscalar: bladeM 7 = sigma_x sigma_y sigma_z squares to -1
    out.append(claim("cl3_pseudoscalar_sq", [(F_CL3, r"^theorem pseudoscalar_sq "), (F_CL3, r"^def bladeM ")],
                     pauli_scope(),
                     [chk("(sigma_x sigma_y sigma_z)^2 + 1",
                          r"X_{r s} Y_{s t} Z_{t u} X_{u v} Y_{v w} Z_{w o} + K_{r o}",
                          ev(rules(comp_rules("X", S["x"], SPIN), comp_rules("Y", S["y"], SPIN),
                                   comp_rules("Z", S["z"], SPIN), dk)))],
                     "components"))
    # Killing form on the Pauli basis, through adMat (not through the closed form)
    pk = re.findall(r"kill σ(\w) σ(\w) = (\d+)", grab(F_KILL, r"theorem pauli_killing :(.*?):= by").group(1))
    if len(pk) != 6:
        raise ValueError(f"{F_KILL}: pauli_killing does not state 6 values")
    N = [f"N^{{{a} {b}}} = {v}" for a, b, v in pk if v != "0"] + \
        [f"N^{{{b} {a}}} = {v}" for a, b, v in pk if v != "0" and a != b]
    out.append(claim("pauli_killing", [(F_KILL, r"^theorem pauli_killing "), (F_KILL, r"^def adMat ")],
                     pauli_scope(),
                     [chk("tr(adMat sigma_a adMat sigma_b) - stated value",
                          r"(S^{a}_{i k} K_{l j} - K_{i k} S^{a}_{l j}) (S^{b}_{k i} K_{j l} - K_{k i} S^{b}_{j l})"
                          r" - N^{a b}",
                          ev(rules(comp_rules("S", S, SPIN), dk, N)))],
                     "components; the stated values are completed symmetrically"))
    return out


def gm_claims() -> list[Claim]:
    body = grab(F_KILL, r"def gm : Fin 8 → M3 := !\[(.*?)\]\n").group(1)
    mats = [parse_mat(x) for x in re.findall(r"!!\[(.*?)\]", body)]
    if len(mats) != 8:
        raise ValueError(f"{F_KILL}: gm does not list 8 matrices")
    labs = [f"g{k}" for k in range(1, 9)]
    co = ["p", "q", "w"]
    G = dict(zip(labs, mats))
    decl = [["Coordinate", "{" + ",".join(labs + co) + "}"],
            ["Indices", "{A,B}", "name=label, values={" + ",".join(labs) + "}, position=independent"],
            ["Indices", "{i,j,k,l,r,s}", "name=row, values={p,q,w}, position=independent"]]
    K = diag_rules("K", co, [1, 1, 1])
    out: list[Claim] = []
    for cid, thm, ex in (
            ("gm_trace_pairs", "gm_trace_pairs", r"G^{A}_{r s} G^{B}_{s r} - N^{A B}"),
            ("gm_killing", "gm_killing",
             r"(G^{A}_{i k} K_{l j} - K_{i k} G^{A}_{l j}) (G^{B}_{k i} K_{j l} - K_{k i} G^{B}_{j l}) - N^{A B}")):
        m = grab(F_KILL, rf"theorem {thm} :.*?if ab\.1 = ab\.2 then \(if ab\.1 = (\d) then (\d+) else (\d+)\) else 0")
        last, vlast, v = int(m.group(1)), m.group(2), m.group(3)
        N = [f"N^{{{x} {x}}} = {vlast if k == last else v}" for k, x in enumerate(labs)]
        out.append(claim(cid, [(F_KILL, rf"^theorem {thm} "), (F_KILL, r"^def gm ")]
                         + ([(F_KILL, r"^def adMat ")] if cid == "gm_killing" else []), decl,
                         [chk("value on (lambda_A, lambda_B) - stated value", ex,
                              ev(rules(comp_rules("G", G, co), K, N)))],
                         "components, Gell-Mann matrices (lambda_8' = diag(1,1,-2)) from Killing.lean"))
    return out


def mink_scope() -> list[list[str]]:
    return [["Coordinate", "{t,x,y,z,p,q}"],
            ["Indices", "{a,b,c,d,e,f,g,h,m,n}", "name=mink, values={t,x,y,z}, position=independent"],
            ["Indices", "{i,j,k,l,r,s,u,v}", "name=spinor, values={p,q}, position=independent"]]


def lorentz_claims() -> list[Claim]:
    S = pauli()
    lst = [x.strip() for x in grab(F_LOR, r"def σ' : Fin 4 → M2 := !\[(.*?)\]\n").group(1).split(",")]
    if lst != ["1", "σx", "σy", "σz"]:
        raise ValueError(f"{F_LOR}: σ' is not ![1, σx, σy, σz]")
    T = {"t": ident(2), "x": S["x"], "y": S["y"], "z": S["z"]}
    eta = [int(x) for x in grab(F_LOR, r"def η : Matrix \(Fin 4\) \(Fin 4\) ℚ := Matrix\.diagonal !\[(.*?)\]")
           .group(1).split(",")]
    e2 = eps_rules("N", SPIN)
    tr = comp_rules("T", T, SPIN)
    vsym = [f"V^{{{c}}} = v{k}" for k, c in enumerate(MINK)]
    det = r"1/2 N_{r s} N_{u v} M_{r u} M_{s v}"
    out: list[Claim] = []
    # completeness of the Pauli basis, for a general X: X = 1/2 sum_mu tr(sigma'_mu X) sigma'_mu
    if not re.search(r"X = ∑ μ, \(\(2 : QI\)⁻¹ \* \(σ' μ \* X\)\.trace\) • σ' μ", text(F_LOR)):
        raise ValueError(f"{F_LOR}: pauli_expand statement changed")
    xs = [f"X_{{{a} {b}}} = x{k}" for k, (a, b) in enumerate([(a, b) for a in SPIN for b in SPIN])]
    out.append(claim("pauli_expand", [(F_LOR, r"^theorem pauli_expand "), (F_LOR, r"^def σ' ")], mink_scope(),
                     [chk("X - 1/2 tr(sigma'_m X) sigma'_m", r"X_{i j} - 1/2 T^{m}_{r s} X_{s r} T^{m}_{i j}",
                          ev(rules(tr, xs)))], "components, X with symbolic entries"))
    # det herm(x) = x0^2 - x1^2 - x2^2 - x3^2, signs read from the statement
    st = grab(F_LOR, r"theorem det_herm \(x : Fin 4 → QI\) :\s*\(herm x\)\.det = (.*?) := by").group(1)
    sg = re.fullmatch(r"x 0 \^ 2 ([+-]) x 1 \^ 2 ([+-]) x 2 \^ 2 ([+-]) x 3 \^ 2", st.strip())
    if sg is None:
        raise ValueError(f"{F_LOR}: det_herm statement changed")
    gd = [1] + [1 if s == "+" else -1 for s in sg.groups()]
    out.append(claim("det_herm", [(F_LOR, r"^theorem det_herm "), (F_LOR, r"^def herm ")], mink_scope(),
                     [chk("det(x^m sigma'_m) - stated form",
                          r"1/2 N_{r s} N_{u v} V^{m} T^{m}_{r u} V^{n} T^{n}_{s v} - G_{m n} V^{m} V^{n}",
                          ev(rules(tr, e2, vsym, diag_rules("G", MINK, gd))))],
                     "components, x symbolic; det of a 2x2 matrix as 1/2 eps eps M M"))
    # det carrier Z = sum Z_a^2, carrier Z = Z0 1 + Z1 e1 + Z2 e2 + Z3 e3
    if not re.search(r"Z 0 • 1 \+ Z 1 • e1 \+ Z 2 • e2 \+ Z 3 • e3", text(F_PAULI)) or \
            not re.search(r"\(carrier Z\)\.det = Z 0 \^ 2 \+ Z 1 \^ 2 \+ Z 2 \^ 2 \+ Z 3 \^ 2", text(F_PAULI)):
        raise ValueError(f"{F_PAULI}: carrier or det_carrier statement changed")
    Bm: dict[str, Mat] = {"t": ident(2)}
    for k, lab in enumerate(LAB, 1):
        m = grab(F_PAULI, rf"def e{k} : M2 := \((-?QI\.I)\) • σ{lab}\n")
        Bm[lab] = scale(entry(m.group(1)), S[lab])
    out.append(claim("det_carrier", [(F_PAULI, r"^theorem det_carrier "), (F_PAULI, r"^def carrier ")],
                     mink_scope(),
                     [chk("det(Z^m e_m) - sum_m Z_m^2",
                          r"1/2 N_{r s} N_{u v} V^{m} B^{m}_{r u} V^{n} B^{n}_{s v} - V^{m} V^{m}",
                          ev(rules(comp_rules("B", Bm, SPIN), e2, vsym)))],
                     "components, Z symbolic (no conjugation, as stated)"))
    # congr_herm: M herm(x) M^dagger = herm(lorentzOf M x) for a general M (entries and their conjugates as
    # independent symbols)
    msym = [f"M_{{{a} {b}}} = m{k}" for k, (a, b) in enumerate([(a, b) for a in SPIN for b in SPIN])]
    wsym = [f"W_{{{a} {b}}} = w{k}" for k, (a, b) in enumerate([(b, a) for a in SPIN for b in SPIN])]
    lof = r"1/2 T^{m}_{r s} M_{s i} T^{n}_{i j} W_{j r}"
    out.append(claim("congr_herm", [(F_LOR, r"^theorem congr_herm "), (F_LOR, r"^def lorentzOf ")], mink_scope(),
                     [chk("M herm(x) M^dagger - herm(lorentzOf M x)",
                          rf"M_{{k l}} V^{{a}} T^{{a}}_{{l u}} W_{{u v}} - ({lof}) V^{{n}} T^{{m}}_{{k v}}",
                          ev(rules(tr, vsym, msym, wsym)))],
                     "components, M, M^dagger and x symbolic"))
    for cid, mname, lname, thm, expect in (("lorentz_boost_cert", "boostM", "boostΛ", "boost_cert", "zero"),
                                           ("lorentz_rotZ_cert", "rotZM", "rotZΛ", "rotZ_cert", "zero"),
                                           ("lorentz_rotY_cert", "rotYM", "rotYΛ", "rotY_cert", "zero"),
                                           ("lorentz_boost_wrong", "boostM", "rotZΛ", "boost_wrong", "nonzero")):
        M = lean_mat(F_LOR, mname)
        L = lean_mat(F_LOR, lname)
        Lr = comp_rules("L", L, MINK)
        Mr = comp_rules("M", M, SPIN) + comp_rules("W", conj_t(M), SPIN)
        # the same Lambda with both indices up, to match the free indices of sigma'^m ... sigma'^n
        r_all = rules(tr, comp_rules("L", L, MINK, upper=True), Mr)
        checks = [chk("Lambda_mn - 1/2 tr(sigma'_m M sigma'_n M^dagger)", rf"L^{{m n}} - {lof}", ev(r_all), expect)]
        if expect == "zero":
            checks += [
                chk("det M - 1", f"{det} - 1", ev(rules(Mr, e2))),
                chk("Lambda^T eta Lambda - eta", r"L_{m a} G_{m n} L_{n b} - G_{a b}",
                    ev(rules(Lr, diag_rules("G", MINK, eta)))),
                chk("det Lambda - 1", r"1/24 F_{a b c d} F_{e f g h} L_{a e} L_{b f} L_{c g} L_{d h} - 1",
                    ev(rules(Lr, eps_rules("F", MINK)))),
                chk("M herm(x) M^dagger - herm(Lambda x)",
                    r"M_{k l} V^{a} T^{a}_{l u} W_{u v} - L_{m n} V^{n} T^{m}_{k v}", ev(rules(tr, Lr, Mr, vsym))),
            ]
        out.append(claim(cid, [(F_LOR, rf"^theorem {thm} "), (F_LOR, rf"^def {mname} "), (F_LOR, rf"^def {lname} "),
                               (F_LOR, r"^def checkSpin ")], mink_scope(), checks,
                         "components; Lambda_00 > 0 is an order condition, not a tensor identity, and is not checked"
                         if expect == "zero" else "components; the mismatch the theorem states must show"))
    return out


def claims() -> list[Claim]:
    return [killing_closed(2, "kill_closed_two"), killing_closed(3, "kill_closed_three")] + kron_claims() + \
        pauli_claims() + gm_claims() + lorentz_claims()


# ---------------------------------------------------------------- Cadabra
def worker_cmd() -> list[str]:
    cmd = ["bash", str(RUN_SH)]
    sr = shutil.which("systemd-run")
    if sr and subprocess.run([sr, "--user", "--scope", "-q", "true"], capture_output=True).returncode == 0:
        cmd = [sr, "--user", "--scope", "-q", "-p", "MemoryMax=40G", "--"] + cmd
    return cmd


# The worker's reply and the fault fixtures are JSON read from another process / a data file: json.loads types
# them as Any, and their fields are used as cadabra_worker.py and README_cadabra.md describe.
Reply = dict[str, Any]
Fault = dict[str, Any]


def run_cadabra(cl: list[Claim]) -> tuple[Reply, float]:
    req = {"claims": [{"id": c["id"], "decl": c["decl"],
                       "checks": [{"label": k["label"], "ex": k["ex"], "steps": k["steps"]} for k in c["checks"]]}
                      for c in cl]}
    t = time.time()
    p = subprocess.run(worker_cmd(), input=json.dumps(req), capture_output=True, text=True)
    wall = time.time() - t
    if p.returncode != 0 or not p.stdout.strip():
        return {"error": f"worker exit {p.returncode}: {p.stderr.strip()[-400:]}", "claims": []}, wall
    rep: Reply = json.loads(p.stdout.strip().splitlines()[-1])
    return rep, wall


def verdict(c: Claim, got: Reply | None) -> tuple[bool, str]:
    """(agrees, why) for one claim and the worker's answer for it."""
    if got is None:
        return False, "no answer from Cadabra"
    if got.get("error"):
        return False, f"Cadabra error: {got['error']}"
    res: list[dict[str, Any]] = got.get("checks", [])
    if len(res) != len(c["checks"]):
        return False, f"{len(res)} answers for {len(c['checks'])} checks"
    bad: list[str] = []
    for k, r in zip(c["checks"], res):
        zero = bool(r.get("zero"))
        if zero != (k["expect"] == "zero"):
            bad.append(f"{k['label']}: residual {str(r.get('form'))[:160]}")
    if bad:
        return False, "; ".join(bad)
    return True, ", ".join(f"{k['label']}: {'0' if k['expect'] == 'zero' else 'nonzero, as stated'}"
                           for k in c["checks"])


def apply_fault(c: Claim, f: Fault) -> Claim:
    """Replace f["replace"][0] by f["replace"][1] in every string of the claim's Cadabra input; the number of
    replacements must equal f["count"], so a fault that no longer applies is reported, never silently void."""
    old, new = str(f["replace"][0]), str(f["replace"][1])
    n = 0

    def sub(s: str) -> str:
        nonlocal n
        n += s.count(old)
        return s.replace(old, new)
    bad: Claim = json.loads(json.dumps(c))
    bad["decl"] = [[sub(x) for x in d] for d in bad["decl"]]
    for k in bad["checks"]:
        k["ex"] = sub(k["ex"])
        k["steps"] = [[sub(x) for x in st] for st in k["steps"]]
    if n != int(f["count"]):
        raise ValueError(f"fault {f['id']}: {n} replacements, fixture says {f['count']}")
    bad["id"] = f["id"]
    return bad


def package_version(module: str | None) -> str | None:
    """The dpkg version of cadabra2, provided the module Cadabra was imported from belongs to that package."""
    try:
        if module is None:
            return None
        owner = subprocess.run(["dpkg-query", "-S", module], capture_output=True, text=True)
        if owner.returncode != 0 or not owner.stdout.startswith(f"{PACKAGE}:"):
            return None
        v = subprocess.run(["dpkg-query", "-W", "-f=${Version}", PACKAGE], capture_output=True, text=True)
        return v.stdout.strip() if v.returncode == 0 else None
    except OSError:
        return None


def sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--result", help="write the tool step result JSON here")
    ap.add_argument("--no-faults", action="store_true")
    a = ap.parse_args()

    CL = claims()
    for c in CL:      # every claim must still be stated where we say it is
        c["at"] = [f"{f}:{ln}" if (ln := line_of(f, rx)) else f"{f} (statement {rx!r} NOT FOUND)"
                   for f, rx in c["srcs"]]
    rep, wall = run_cadabra(CL)
    module: str | None = rep.get("module")
    version = package_version(module)
    print(f"# cadabra2 {version} from {module}: {len(CL)} claims, wall {wall:.1f} s, "
          f"peak RSS {rep.get('peak_rss_kb')} kB" + (f", ERROR {rep['error']}" if rep.get("error") else ""))
    by_id: dict[str, Reply] = {r["id"]: r for r in rep.get("claims", [])}
    checked: list[str] = []
    for c in CL:
        good, why = verdict(c, by_id.get(c["id"]))
        found = all("NOT FOUND" not in x for x in c["at"])
        checked.append(c["id"])
        ok(good and found, f"{c['id']} at {', '.join(c['at'])} [{c['note']}]: {why}")

    faults: list[dict[str, object]] = []
    if not a.no_faults:
        fx: list[tuple[Path, Fault]] = [(fp, json.loads(fp.read_text())) for fp in sorted(FIXTURES.glob("*.json"))]
        cmap = {c["id"]: c for c in CL}
        bad_claims: list[Claim] = []
        problems: dict[str, str] = {}
        for fp, f in fx:
            try:
                bad_claims.append(apply_fault(cmap[f["claim"]], f))
            except (KeyError, ValueError) as e:
                problems[f["id"]] = f"fixture does not apply: {e}"
        frep, fwall = run_cadabra(bad_claims)
        print(f"# planted faults: {len(fx)}, wall {fwall:.1f} s" + (f", ERROR {frep['error']}" if frep.get("error") else ""))
        fby: dict[str, Reply] = {r["id"]: r for r in frep.get("claims", [])}
        bmap = {b["id"]: b for b in bad_claims}
        for fp, f in fx:
            if f["id"] in problems:
                caught, why = False, problems[f["id"]]
            elif frep.get("error") or (fby.get(f["id"]) or {}).get("error") or f["id"] not in fby:
                # a fault counts as caught only by a nonzero residual: a Cadabra error (sympy missing, a parse
                # failure) refuses every input alike and proves nothing about the planted fault
                got = fby.get(f["id"])
                err = frep.get("error") or (got or {}).get("error") or "no answer from Cadabra"
                caught, why = False, f"Cadabra error, not a residual: {err}"
            else:
                agrees, why = verdict(bmap[f["id"]], fby.get(f["id"]))
                caught = not agrees
                if not caught:
                    why = "Cadabra still agrees with the claim: " + why
            ok(caught, f"fault {f['id']} ({fp.name}: {f['describe']}): {'caught' if caught else 'NOT caught'}: {why}")
            faults.append({"id": f["id"], "caught": caught, "why": why})

    print(f"PASS={TALLY.npass} FAIL={TALLY.nfail}")
    if a.result:
        files = sorted({f for c in CL for f, _ in c["srcs"]} | set(SCRIPTS))
        result = {"tool": "cadabra", "interpreter": "cadabra", "version": version,
                  "command": [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:],
                  "scope_actual": {"files": {f: sha256(f) for f in files}, "families": [FAMILY],
                                   "items": sorted(checked)},
                  "coverage": {"checked": len(checked), "in_scope": len(CL)},
                  "result": {"pass": TALLY.npass, "fail": TALLY.nfail, "exit": 0 if TALLY.nfail == 0 else 1},
                  "faults": faults}
        Path(a.result).write_text(json.dumps(result, indent=1) + "\n")
    return 0 if TALLY.nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
