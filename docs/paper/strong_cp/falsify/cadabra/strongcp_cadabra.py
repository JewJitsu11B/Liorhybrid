"""Cadabra2 second implementation of the tensor-index identities of "Strong CP as a Property of the Algebraic Medium".

Abstract index computations use Cadabra's canonicaliser (Butler-Portugal) with declared index symmetries; the
component identities use Cadabra's `evaluate` with the explicit components of Lemma 4.1.

  T1  Lemma 4.2: eps^{mu nu rho sigma} S_{ab} = 0 for a symmetric S contracted into any two slots of eps (6 slot pairs)
  T2  Lemma 4.2: a totally antisymmetric A^{mu nu rho sigma} contracted with a symmetric g in any two slots vanishes
  T3  Lemma 4.1 / Def. 2.7: g^{mu nu} F_{mu nu} = 0 (the metric cannot contract F with itself; it needs two F's)
  T4  Lemma 4.1: F_{mn} F^{mn} = -2(|E|^2 - |B|^2) with F_{0j} = E_j, F_{jk} = -eps_{jkl} B_l, eta = diag(1,-1,-1,-1)
  T5  Lemma 4.1: eps^{mnrs} F_{mn} F_{rs} = -8 E.B with eps^{0123} = +1
  T6  Lemma 4.1: with eps_{0123} = +1 (so eps^{0123} = -1 after raising with eta) the same contraction is +8 E.B
  T7  Lemma 4.2: the totally antisymmetric part of F_{mn}F_{rs} has the single independent component
      (1/24) sum_perm sgn F F = -(1/3) E.B at (0,1,2,3), i.e. Alt(F F) = -(E.B/3) eps
Run: /usr/bin/python3.12 strongcp_cadabra.py     Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
import itertools
import sys
from typing import Any

import cadabra2 as cdb  # pyright: ignore[reportMissingImports]  # Cadabra ships no stubs

__cdbkernel__: Any = cdb.create_scope()
PASSES: list[int] = [0]
FAILS: list[int] = [0]

COMPONENTS = (r"F_{t x}=Ex1, F_{t y}=Ex2, F_{t z}=Ex3, F_{x t}=-Ex1, F_{y t}=-Ex2, F_{z t}=-Ex3, "
              r"F_{x y}=-Bx3, F_{y x}=Bx3, F_{y z}=-Bx1, F_{z y}=Bx1, F_{z x}=-Bx2, F_{x z}=Bx2")
E2MB2 = r"(Ex1**2 + Ex2**2 + Ex3**2 - Bx1**2 - Bx2**2 - Bx3**2)"
EDOTB = r"(Ex1 Bx1 + Ex2 Bx2 + Ex3 Bx3)"


def tally(ok: bool) -> str:
    if ok:
        PASSES[0] += 1
        return "PASS"
    FAILS[0] += 1
    return "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def selftest() -> None:
    """Unit test of the harness (silent): a false check is counted and reported as FAIL, and fails the run."""
    PASSES[0], FAILS[0] = 7, 5
    assert tally(False) == "FAIL" and (PASSES[0], FAILS[0]) == (7, 6)
    assert tally(True) == "PASS" and (PASSES[0], FAILS[0]) == (8, 6)
    PASSES[0], FAILS[0] = 0, 0
    assert (exit_code(0), exit_code(1), exit_code(3)) == (0, 1, 1)


def check(ok: bool, label: str) -> None:
    print(tally(ok), label)


def ex(s: str) -> Any:
    return cdb.Ex(s)


def is_zero(e: Any) -> bool:
    return str(e).strip() == "0"


def main() -> None:
    selftest()
    cdb.Indices(ex(r"{\mu,\nu,\rho,\sigma,\alpha,\beta}"), ex(r"vector"))
    cdb.EpsilonTensor(ex(r"\epsilon^{\mu\nu\rho\sigma}"))
    cdb.Symmetric(ex(r"S_{\mu\nu}"))
    cdb.Symmetric(ex(r"g^{\mu\nu}"))
    cdb.AntiSymmetric(ex(r"A^{\mu\nu\rho\sigma}"))
    cdb.AntiSymmetric(ex(r"F_{\mu\nu}"))
    slots = [r"\mu", r"\nu", r"\rho", r"\sigma"]
    res1, res2 = [], []
    for i, j in itertools.combinations(range(4), 2):
        e = ex(r"\epsilon^{\mu\nu\rho\sigma} S_{" + slots[i] + slots[j] + "}")
        cdb.canonicalise(e)
        res1.append(is_zero(e))
        a = ex(r"A^{\mu\nu\rho\sigma} S_{" + slots[i] + slots[j] + "}")
        cdb.canonicalise(a)
        res2.append(is_zero(a))
    check(all(res1), "T1 eps contracted with a symmetric S in each of the 6 slot pairs vanishes")
    check(all(res2), "T2 a totally antisymmetric A contracted with a symmetric S in each slot pair vanishes")
    gf = ex(r"g^{\mu\nu} F_{\mu\nu}")
    cdb.canonicalise(gf)
    check(is_zero(gf), "T3 g^{mu nu} F_{mu nu} = 0")
    # components
    cdb.Coordinate(ex(r"{t,x,y,z}"))
    cdb.Indices(ex(r"{a,b,c,d,e,f,h,k}"), ex(r"position=independent, values={t,x,y,z}"))
    eta = r"\eta^{t t}=1, \eta^{x x}=-1, \eta^{y y}=-1, \eta^{z z}=-1"
    ff = ex(r"F_{a b} F_{c d} \eta^{a c} \eta^{b d} + 2 " + E2MB2)
    cdb.evaluate(ff, ex("{" + COMPONENTS + ", " + eta + "}"), rhsonly=False)
    check(is_zero(ff), f"T4 F_mn F^mn + 2(|E|^2 - |B|^2) = {ff}")
    cdb.EpsilonTensor(ex(r"\varepsilon^{a b c d}"))
    cdb.EpsilonTensor(ex(r"\varepsilon_{a b c d}"))
    eff = ex(r"\varepsilon^{a b c d} F_{a b} F_{c d} + 8 " + EDOTB)
    cdb.evaluate(eff, ex("{" + COMPONENTS + r", \varepsilon^{t x y z}=1}"), rhsonly=False)
    check(is_zero(eff), f"T5 eps^mnrs F_mn F_rs + 8 E.B = {eff}  (eps^0123 = +1)")
    # lowering all four indices with eta multiplies eps by det(eta) = -1: eps_{0123} = +1 means eps^{0123} = -1
    eff2 = ex(r"\varepsilon_{a b c d} \eta^{a e} \eta^{b f} \eta^{c h} \eta^{d k} F_{e f} F_{h k} - 8 " + EDOTB)
    cdb.evaluate(eff2, ex("{" + COMPONENTS + ", " + eta + r", \varepsilon_{t x y z}=1}"), rhsonly=False)
    check(is_zero(eff2), f"T6 with eps_0123 = +1 (eps^0123 = -1): eps F F - 8 E.B = {eff2}")
    perms = list(itertools.permutations("txyz"))
    terms = []
    for p in perms:
        sgn = 1
        idx = ["txyz".index(c) for c in p]
        for u in range(4):
            for v in range(u + 1, 4):
                if idx[u] > idx[v]:
                    sgn = -sgn
        terms.append(("+" if sgn > 0 else "-") + r" F_{" + p[0] + " " + p[1] + r"} F_{" + p[2] + " " + p[3] + "}")
    alt = ex("(" + " ".join(terms) + r")/24 + " + EDOTB + "/3")
    cdb.substitute(alt, ex("{" + COMPONENTS + "}"))
    cdb.distribute(alt)
    cdb.sort_product(alt)
    cdb.collect_terms(alt)
    check(is_zero(alt), f"T7 Alt(F F)_0123 + E.B/3 = {alt}")
    print("Cadabra2 (python module) 2.4.5.4")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
