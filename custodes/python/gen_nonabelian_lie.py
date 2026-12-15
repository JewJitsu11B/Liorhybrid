"""Generate `lean/Custodes/Algebra/NonAbelianLieExamples.lean`: SU(2) and SU(3) gluing certificates.

All matrices have Gaussian-rational entries (exact, sympy). For each group:
* torus (the 3×3 nerve of `NonAbelianExamples`): flat bundles g1 with holonomies (D, D) and g2 with
  (D, D') around the two cycles, D' = P D P⁻¹ a permutation of the diagonal phases (P ∈ SU(n)).
  The holonomies around the generating cycles x, y are conjugate (so their Wilson loops agree); the
  Wilson loop around the diagonal cycle differs, so the bundles are inequivalent over SU(n, ℂ).
* g3 = h h⁻¹ on the torus for an explicit non-diagonal gauge h (trivial, with its certificate);
* circle: a single non-diagonal transition function (a unit quaternion for SU(2), a rational
  rotation in SO(3) ⊂ SU(3)) with holonomy ≠ 1 (obstructed).
Usage: python3 gen_nonabelian_lie.py > ../lean/Custodes/Algebra/NonAbelianLieExamples.lean
"""
from __future__ import annotations

import importlib
from typing import Any, TypedDict, cast

# sympy ships neither inline types (py.typed) nor stubs, so its objects are Any at this boundary.
sp: Any = importlib.import_module("sympy")
Mat = Any            # a sympy Matrix (or sympy scalar): untyped library object

Edge = tuple[int, int]
Tri = tuple[int, int, int]
Loop = list[tuple[int, bool]]
Table = dict[Edge, Mat]


def _int_tuples(v: object, k: int) -> list[tuple[int, ...]]:
    """`v` checked to be a list of k-tuples of ints (bools allowed, they are ints)."""
    assert isinstance(v, list)
    out: list[tuple[int, ...]] = []
    for t in cast(list[object], v):
        assert isinstance(t, tuple) and len(cast(tuple[object, ...], t)) == k
        items = cast(tuple[object, ...], t)
        assert all(isinstance(x, int) for x in items)
        out.append(tuple(x for x in items if isinstance(x, int)))
    return out


def _edges(v: object) -> list[Edge]:
    return [(a, b) for a, b in _int_tuples(v, 2)]


def _tris(v: object) -> list[Tri]:
    return [(a, b, c) for a, b, c in _int_tuples(v, 3)]


def _loop(v: object) -> Loop:
    return [(a, bool(f)) for a, f in _int_tuples(v, 2)]


# The torus nerve and its loops are shared with gen_nonabelian.py. That sibling script lives on a
# .pth path that mypy treats as an untyped installed package, so it is imported dynamically and its
# data checked for shape here.
_nonabelian = importlib.import_module("gen_nonabelian")
TORUS_E = _edges(_nonabelian.TORUS_E)
TORUS_T = _tris(_nonabelian.TORUS_T)
LOOP_X = _loop(_nonabelian.LOOP_X)
LOOP_Y = _loop(_nonabelian.LOOP_Y)

I = sp.I
LOOP_XY: Loop = [(4, True), (8, True), (0, False)]  # (0,0) → (1,1) → (2,2) → (0,0)
LOOP_C: Loop = [(1, True), (2, True), (0, False)]
CIRCLE_E: list[Edge] = [(0, 1), (1, 2), (0, 2)]


def dag(M: Mat) -> Mat:
    return M.H


def is_su(M: Mat) -> bool:
    n = M.shape[0]
    return bool(sp.simplify(M * dag(M) - sp.eye(n)) == sp.zeros(n) and sp.simplify(M.det() - 1) == 0)


def flat_torus(a: Mat, b: Mat, n: int) -> Table:
    assert sp.simplify(a * b - b * a) == sp.zeros(n)

    def pw(M: Mat, k: int) -> Mat:
        return sp.eye(n) if k == 0 else (M if k == 1 else dag(M))
    g: Table = {}
    for u, w in TORUS_E:
        xu, yu, xw, yw = u // 3, u % 3, w // 3, w % 3
        for dx, dy in [(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)]:
            if ((xu + dx) % 3, (yu + dy) % 3) == (xw, yw):
                g[(u, w)] = sp.simplify(pw(a, (xu + dx - xw) // 3) * pw(b, (yu + dy - yw) // 3))
                break
    for i, j, k in TORUS_T:
        assert sp.simplify(g[(i, j)] * g[(j, k)] - g[(i, k)]) == sp.zeros(n)
    return g


def hol(g: Table, a: int, path: Loop, n: int) -> Mat:
    out = sp.eye(n)
    for b, f in path:
        out = out * (g[(a, b)] if f else dag(g[(b, a)]))
        a = b
    return sp.simplify(out)


def quat(a: Mat, b: Mat, c: Mat, d: Mat) -> Mat:
    return sp.Matrix([[a + b * I, c + d * I], [-c + d * I, a - b * I]])


class Group(TypedDict):
    n: int
    D: Mat
    P: Mat
    circ: Mat
    hs: list[Mat]


z: Mat = sp.Rational(3, 5) + sp.Rational(4, 5) * I
w: Mat = sp.Rational(5, 13) + sp.Rational(12, 13) * I
R: Mat = sp.Matrix([[sp.Rational(2, 3), -sp.Rational(2, 3), sp.Rational(1, 3)],
                    [sp.Rational(2, 3), sp.Rational(1, 3), -sp.Rational(2, 3)],
                    [sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(2, 3)]])
GROUPS: dict[str, Group] = {
    "su2": Group(n=2, D=sp.diag(z, sp.conjugate(z)), P=sp.Matrix([[0, 1], [-1, 0]]),
                circ=quat(*[sp.Rational(1, 2)] * 4),
                hs=[quat(sp.Rational(3, 5), sp.Rational(4, 5), 0, 0), quat(0, sp.Rational(3, 5), 0, sp.Rational(4, 5)),
                    quat(sp.Rational(2, 3), sp.Rational(1, 3), sp.Rational(2, 3), 0), quat(*[sp.Rational(1, 2)] * 4)]),
    "su3": Group(n=3, D=sp.diag(z, w, sp.conjugate(z * w)), P=sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
                circ=R,
                hs=[R, sp.diag(z, w, sp.conjugate(z * w)), R * sp.diag(w, sp.conjugate(z), sp.conjugate(w) * z),
                    sp.diag(I, -I, 1) * R.T]),
}


def build(G: Group) -> tuple[Table, Table, Table, list[Mat], Table, Mat, Mat]:
    n, D, P = G["n"], G["D"], G["P"]
    Dp = sp.simplify(P * D * dag(P))
    for m in (D, P, Dp, G["circ"], *G["hs"]):
        assert is_su(m), m
    g1, g2 = flat_torus(D, D, n), flat_torus(D, Dp, n)
    hv = [G["hs"][(3 * v + 1) % len(G["hs"])] * (G["hs"][v % len(G["hs"])]) for v in range(9)]
    for m in hv:
        assert is_su(m)
    g3: Table = {(u, w_): sp.simplify(hv[u] * dag(hv[w_])) for u, w_ in TORUS_E}
    t1, t2 = hol(g1, 0, LOOP_XY, n).trace(), hol(g2, 0, LOOP_XY, n).trace()
    assert sp.simplify(t1 - t2) != 0
    # per-loop conjugacy: x by 1, y by P
    assert hol(g1, 0, LOOP_X, n) == hol(g2, 0, LOOP_X, n)
    assert sp.simplify(P * hol(g1, 0, LOOP_Y, n) - hol(g2, 0, LOOP_Y, n) * P) == sp.zeros(n)
    gc: Table = {(0, 1): G["circ"], (1, 2): sp.eye(n), (0, 2): sp.eye(n)}
    assert hol(gc, 0, LOOP_C, n) != sp.eye(n)
    return g1, g2, g3, hv, gc, sp.simplify(t1), sp.simplify(t2)


def qi(x: Mat) -> str:
    x = sp.expand(x)
    re, im = sp.re(x), sp.im(x)
    return f"⟨{sp.Rational(re)}, {sp.Rational(im)}⟩"


def mat(M: Mat) -> str:
    n = M.shape[0]
    return "!![" + "; ".join(", ".join(qi(M[i, j]) for j in range(n)) for i in range(n)) + "]"


def table(name: str, n: int, g: Table) -> str:
    body = ",\n    ".join(f"(({u}, {w_}), {mat(M)})" for (u, w_), M in sorted(g.items()))
    return (f"def {name}_tbl : List ((Fin {len_v(name)} × Fin {len_v(name)}) × Matrix (Fin {n}) (Fin {n}) QI) :=\n"
            f"  [{body}]\n\n"
            f"def {name} (i j : Fin {len_v(name)}) : Matrix (Fin {n}) (Fin {n}) QI :=\n"
            f"  ({name}_tbl.lookup (i, j)).getD 1\n")


def len_v(name: str) -> int:
    return 3 if "circle" in name else 9


def main() -> None:
    out = ['''import Custodes.Algebra.NonAbelianLie
import Custodes.Algebra.NonAbelianExamples

/-! # SU(2) and SU(3) gluing: certified examples

GENERATED by `python/gen_nonabelian_lie.py`; do not edit. The structure group is all of
`SU(n, ℂ)`; data are exact `ℚ(i)` matrices. For `G ∈ {su2, su3}`:
* `G_x_conj`, `G_y_conj`: around each cycle of the torus separately, the bundles `G_g1`, `G_g2`
  have conjugate holonomies, so the Wilson loops of the generating cycles agree;
* `G_inequiv`: they are still inequivalent over `SU(n, ℂ)`: the Wilson loop around the diagonal cycle
  differs (`G_wilson`);
* `G_g1_obstructed`: `G_g1` admits no global gauge;
* `G_g3_trivial`: `G_g3` is trivialized by an explicit `SU(n)` gauge over `ℚ(i)`;
* `G_circle_obstructed`: a single non-diagonal transition function on the circle (a unit quaternion
  for SU(2), a rational rotation in SO(3) ⊂ SU(3)) with nontrivial holonomy. -/

set_option maxRecDepth 100000

namespace Custodes.NonAbelian.Lie.Examples

open Matrix Custodes Custodes.NonAbelian Custodes.NonAbelian.Lie Custodes.NonAbelian.Examples

def torus_xy : List (Fin 9 × Bool) := [(4, true), (8, true), (0, false)]
''']
    for name, G in GROUPS.items():
        n = G["n"]
        g1, g2, g3, hv, gc, t1, t2 = build(G)
        hq = "![" + ", ".join(mat(M) for M in hv) + "]"
        out.append(f"/-! ## {name.upper()} -/\n")
        out.append(table(f"{name}_g1", n, g1))
        out.append(table(f"{name}_g2", n, g2))
        out.append(table(f"{name}_g3", n, g3))
        out.append(table(f"{name}_circle_g", n, gc))
        out.append(f"def {name}_P : Matrix (Fin {n}) (Fin {n}) QI := {mat(G['P'])}\n")
        out.append(f'''theorem {name}_g1_flat : IsCocycle torus (liftC {name}_g1) := cocycle_of_checkQ (by decide +kernel)
theorem {name}_g2_flat : IsCocycle torus (liftC {name}_g2) := cocycle_of_checkQ (by decide +kernel)
theorem {name}_g3_flat : IsCocycle torus (liftC {name}_g3) := cocycle_of_checkQ (by decide +kernel)

/-- Around the first cycle the holonomies agree. -/
theorem {name}_x_conj : ∃ u : SU {n}, u * hol (liftC {name}_g1) 0 torus_x * u⁻¹ =
    hol (liftC {name}_g2) 0 torus_x :=
  conj_of_checkQ (c := 1) (by decide +kernel) (by decide +kernel) (by decide +kernel)

/-- Around the second cycle they are conjugate by a permutation matrix in `SU({n})`. -/
theorem {name}_y_conj : ∃ u : SU {n}, u * hol (liftC {name}_g1) 0 torus_y * u⁻¹ =
    hol (liftC {name}_g2) 0 torus_y :=
  conj_of_checkQ (c := {name}_P) (by decide +kernel) (by decide +kernel) (by decide +kernel)

/-- The Wilson loops around the diagonal cycle: `{qi(t1)}` and `{qi(t2)}`. -/
theorem {name}_wilson : (holQ {name}_g1 0 torus_xy).trace = {qi(t1)} ∧
    (holQ {name}_g2 0 torus_xy).trace = {qi(t2)} := by decide +kernel

/-- **Inequivalent over `SU({n}, ℂ)`**, although the Wilson loops of the generating cycles `x`, `y` agree. -/
theorem {name}_inequiv : ¬ Cohom torus (liftC {name}_g1) (liftC {name}_g2) :=
  not_cohom_of_trace (a := 0) (p := torus_xy) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by rw [{name}_wilson.1, {name}_wilson.2]; decide +kernel)

theorem {name}_g1_obstructed : ¬ IsTrivial torus (liftC {name}_g1) :=
  obstructed_of_checkQ (a := 0) (p := torus_x) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)

theorem {name}_g3_trivial : IsTrivial torus (liftC {name}_g3) :=
  trivial_of_checkQ (hq := {hq}) (by decide +kernel)

theorem {name}_circle_obstructed : ¬ IsTrivial circle (liftC {name}_circle_g) :=
  obstructed_of_checkQ (a := 0) (p := circle_loop) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)
''')
    out.append("end Custodes.NonAbelian.Lie.Examples")
    print("\n".join(out))


if __name__ == "__main__":
    main()
