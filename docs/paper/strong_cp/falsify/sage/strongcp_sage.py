"""SageMath second implementation for "Strong CP as a Property of the Algebraic Medium".

Uses Sage's root systems, WeylCharacterRing (Freudenthal multiplicities, branching rules) and CliffordAlgebra,
independent of the hand-written root-system code in strong_cp_checks.py, strong_cp_realforms.py and
strong_cp_windings.py.

  S1  dimensions 14, 52, 78, 133, 248 and root counts 12, 48, 72, 126, 240 (Prop. 2.2, W13)
  S2  smallest nontrivial irreducible representations 7, 26, 27, 56, 248 (W14)
  S3  Frobenius-Schur indicators: 7 real, 26 real, 27 complex, 56 quaternionic, 248 real (W15, Table 4)
  S4  maximal compact subalgebras so(9), so(10)+u(1), so(12)+su(2), so(16) as the branchings of the adjoint:
      52 = 36 + 16 (B4), 78 = 45 + 1 + 16 + 16bar (D5 x T1), 133 = (66,1) + (1,3) + (32,2) (D6 x A1),
      248 = 120 + 128 (D8); the noncompact parts 16, 32, 64, 128 are spinors (W3-W9)
  S5  spinor reality: Spin(9) 16 real, Spin(10) 16 complex, Spin(12) 32 quaternionic, Spin(16) 128 real (W10-W11)
  S6  App. B.2 branchings: 248 = (133,1)+(1,3)+(56,2) (E7 x A1); 133 = 78+1+27+27bar (E6); 78 = 52+26 and 27 = 26+1 (F4);
      52 = (14,1)+(7,5)+(1,3) under the maximal G2 x A1 c F4 (these two were cited, not computed, in the scripts)
  S7  Prop. 2.6: the irreducible G2 representations of dimension <= 16 are 1, 7, 14; Dynkin indices ind 14 / ind 7 = 4
  S8  Lemma 2.4 / App. B.2: Cl(1,7), Cl(1,8), Cl(1,9) have dimensions 256, 512, 1024; omega^2 = -1, +1, +1; omega is
      central in Cl(1,8) and not in Cl(1,7), Cl(1,9)
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH python strongcp_sage.py      Prints PASS n / FAIL m; exit 0 iff FAIL 0.
"""
import sys
from typing import Any

from sage.all import QQ, CliffordAlgebra, QuadraticForm, RootSystem, WeylCharacterRing, branching_rule  # pyright: ignore[reportMissingImports]  # sage ships no stubs

from sage.version import version  # pyright: ignore[reportMissingImports]  # sage ships no stubs

PASSES: list[int] = [0]
FAILS: list[int] = [0]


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


def ring(ct: str) -> Any:
    return WeylCharacterRing(ct, style="coroots")


def fund(R: Any, k: int) -> Any:
    return R(R.space().fundamental_weights()[k])


def adjoint(R: Any) -> Any:
    # the adjoint is the irreducible representation whose degree is the dimension: find it among the fundamentals
    rank = R.cartan_type().rank()
    dimg = len(RootSystem(R.cartan_type()).ambient_space().roots()) + rank
    for k in range(1, rank + 1):
        chi = fund(R, k)
        if chi.degree() == dimg:
            return chi
    raise ValueError("adjoint not fundamental")


def degree_of(chi: Any) -> int:
    return int(chi.degree())


def degrees(chi: Any) -> list[int]:
    """Degrees of the irreducible constituents, with multiplicity, sorted."""
    out: list[int] = []
    for w, m in chi.monomial_coefficients().items():
        d = int(chi.parent()(w).degree())
        out += [d] * int(m)
    return sorted(out)


def main() -> None:
    selftest()
    types = ["G2", "F4", "E6", "E7", "E8"]
    nroots = [len(RootSystem(t).ambient_space().roots()) for t in types]
    ranks = [int(t[1]) for t in types]
    check(nroots == [12, 48, 72, 126, 240] and [a + r for a, r in zip(nroots, ranks)] == [14, 52, 78, 133, 248],
          f"S1 root counts {nroots}, dimensions {[a + r for a, r in zip(nroots, ranks)]}")
    mins: dict[str, Any] = {}
    for t in types:
        R = ring(t)
        best = min((fund(R, k) for k in range(1, int(t[1]) + 1)), key=degree_of)
        mins[t] = best
    check([int(mins[t].degree()) for t in types] == [7, 26, 27, 56, 248], f"S2 minimal irreps {[int(mins[t].degree()) for t in types]}")
    fs = [int(mins[t].frobenius_schur_indicator()) for t in types]
    check(fs == [1, 1, 0, -1, 1], f"S3 Frobenius-Schur indicators {fs} (1 real, 0 complex, -1 quaternionic)")
    # S4: branchings of the adjoint to the maximal compact (same complexification as the symmetric pair)
    F4, B4 = ring("F4"), ring("B4")
    b = adjoint(F4).branch(B4, rule=branching_rule("F4", "B4", "extended"))
    check(degrees(b) == [16, 36], f"S4 F4 -> B4: 52 = {degrees(b)}")
    spin9 = fund(B4, 4)
    check(int(spin9.degree()) == 16 and any(B4(w) == spin9 for w in b.monomial_coefficients()), "S4 the 16 is the spinor of Spin(9)")
    E6, D5 = ring("E6"), ring("D5")
    b6 = adjoint(E6).branch(D5, rule="levi")
    check(degrees(b6) == [1, 16, 16, 45], f"S4 E6 -> D5 (x T1): 78 = {degrees(b6)}")
    s16, s16b = fund(D5, 4), fund(D5, 5)
    present = [D5(w) for w in b6.monomial_coefficients()]
    check(s16 in present and s16b in present, "S4 the two 16s of E6 -> D5 are the two half-spinors 16, 16bar (opposite chirality)")
    E7, D6A1 = ring("E7"), ring("D6xA1")
    b7 = adjoint(E7).branch(D6A1, rule=branching_rule("E7", "D6xA1", "extended"))
    check(degrees(b7) == [3, 64, 66], f"S4 E7 -> D6 x A1: 133 = {degrees(b7)}  [(66,1)+(1,3)+(32,2)]")
    E8, D8 = ring("E8"), ring("D8")
    b8 = adjoint(E8).branch(D8, rule=branching_rule("E8", "D8", "extended"))
    check(degrees(b8) == [120, 128], f"S4 E8 -> D8: 248 = {degrees(b8)}")
    hs = [fund(D8, 7), fund(D8, 8)]
    pres8 = [D8(w) for w in b8.monomial_coefficients()]
    check(sum(1 for h in hs if h in pres8) == 1, "S4 the 128 is ONE half-spinor of Spin(16) (one Weyl spinor)")
    # S5: spinor reality
    D6 = ring("D6")
    fs_sp = [int(fund(B4, 4).frobenius_schur_indicator()), int(fund(D5, 5).frobenius_schur_indicator()),
             int(fund(D6, 6).frobenius_schur_indicator()), int(fund(D8, 8).frobenius_schur_indicator())]
    check(fs_sp == [1, 0, -1, 1] and [int(fund(B4, 4).degree()), int(fund(D5, 5).degree()), int(fund(D6, 6).degree()), int(fund(D8, 8).degree())] == [16, 16, 32, 128],
          f"S5 spinor FS indicators Spin(9), Spin(10), Spin(12), Spin(16): {fs_sp} (real, complex, quaternionic, real)")
    # S6: App. B.2 branchings
    E7A1 = ring("E7xA1")
    c1 = adjoint(E8).branch(E7A1, rule=branching_rule("E8", "E7xA1", "extended"))
    check(degrees(c1) == [3, 112, 133], f"S6 E8 -> E7 x A1: 248 = {degrees(c1)}  [(133,1)+(1,3)+(56,2)]")
    c2 = adjoint(E7).branch(E6, rule="levi")
    check(degrees(c2) == [1, 27, 27, 78], f"S6 E7 -> E6 (x T1): 133 = {degrees(c2)}")
    c3 = adjoint(E6).branch(F4, rule=branching_rule("E6", "F4", "symmetric"))
    c4 = mins["E6"].branch(F4, rule=branching_rule("E6", "F4", "symmetric"))
    check(degrees(c3) == [26, 52] and degrees(c4) == [1, 26], f"S6 E6 -> F4: 78 = {degrees(c3)}, 27 = {degrees(c4)}")
    G2A1 = ring("G2xA1")
    c5 = adjoint(F4).branch(G2A1, rule=branching_rule("F4", "G2xA1", "miscellaneous"))
    dims5 = degrees(c5)
    check(dims5 == [3, 14, 35], f"S6 F4 -> G2 x A1 (maximal): 52 = {dims5}  [(1,3)+(14,1)+(7,5)]")
    # S7: G2 irreps of small dimension; Dynkin index ratio
    G2 = ring("G2")
    fw = G2.space().fundamental_weights()
    small = sorted({int(G2(a * fw[1] + c * fw[2]).degree()) for a in range(4) for c in range(4)})
    check([d for d in small if d <= 16] == [1, 7, 14] and min(d for d in small if d > 16) == 27, f"S7 G2 irreps of dim <= 16: {[d for d in small if d <= 16]}; next 27")

    def index(chi: Any) -> Any:
        """Dynkin index up to a common factor: sum over weights of (mu, mu) * multiplicity / dim g."""
        sp_ = chi.parent().space()
        return sum(m * sp_(w).inner_product(sp_(w)) for w, m in chi.weight_multiplicities().items())

    i7, i14 = index(fund(G2, 1)), index(fund(G2, 2))
    check(i14 / i7 == 4, f"S7 ind(14)/ind(7) = {i14 / i7}")
    # S8: Clifford algebras
    res = []
    for p_, q_ in ((1, 7), (1, 8), (1, 9)):
        Q = QuadraticForm(QQ, p_ + q_, [x for i in range(p_ + q_) for x in ([1 if i < p_ else -1] + [0] * (p_ + q_ - 1 - i))])
        Cl = CliffordAlgebra(Q)
        gens = Cl.gens()
        om = Cl.one()
        for g in gens:
            om = om * g
        sq = om * om
        central = all(om * g == g * om for g in gens)
        res.append((int(Cl.dimension()), sq, central))
    check([r[0] for r in res] == [256, 512, 1024], f"S8 dimensions {[r[0] for r in res]}")
    check(res[0][1] == -res[0][1].parent().one() and res[1][1] == res[1][1].parent().one() and res[2][1] == res[2][1].parent().one(),
          "S8 omega^2 = -1 in Cl(1,7), +1 in Cl(1,8), +1 in Cl(1,9)")
    check([r[2] for r in res] == [False, True, False], f"S8 omega central: {[r[2] for r in res]} (only Cl(1,8), odd dimension)")
    print(f"SageMath {version}")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


if __name__ == "__main__":
    main()
